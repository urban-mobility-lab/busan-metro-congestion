"""사전 추론 예측 결과 기반 자연어 질의응답(AUI) 서비스.

읽기 전용 예측 조회 도구만 허용하는 컨텍스트 격리 에이전트로,
Ollama Stateless `/api/chat` 호출과 `session_id`별 멀티턴 세션 분리를 수행한다.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import requests

from busan_metro_congestion.api.calendar import CalendarRepository
from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.predictions import (
    KST,
    PredictionStore,
    far_date_notice_days_from_env,
)
from busan_metro_congestion.api.prompting import build_runtime_addendum
from busan_metro_congestion.api.rate_limit import SlidingWindowRateLimiter
from busan_metro_congestion.api.schemas import (
    ChatBackendInfo,
    ChatResponse,
    ChatToolTrace,
)
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.api.tools import (
    ToolExecutor,
    ToolRegistry,
    build_prediction_tools,
    to_ollama_tools,
)
from busan_metro_congestion.config import ARTIFACTS_DIR, PROJECT_ROOT

DEFAULT_SKILL_PATH = PROJECT_ROOT / "skills" / "busan-metro" / "SKILL.md"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:12b"
DEFAULT_NUM_CTX = 16384
DEFAULT_TEMPERATURE = 0.1
DEFAULT_NUM_PREDICT = 4096
DEFAULT_MAX_TOOL_ROUNDS = 6
DEFAULT_SESSION_TTL_SECONDS = 1800
DEFAULT_MAX_SESSION_TURNS = 10
DEFAULT_MAX_SESSIONS = 1000
DEFAULT_GPU_LOCK_PATH = ARTIFACTS_DIR / ".gpu.lock"
OLLAMA_BACKEND_ID = "ollama"
GEMINI_BACKEND_ID = "gemini"
QUOTA_KEY = "all"


def _window_label(seconds: float) -> str:
    if seconds == 86400:
        return "하루"
    if seconds == 60:
        return "1분"
    return f"{int(seconds)}초"


class LlmUnavailableError(RuntimeError):
    """로컬 LLM 백엔드(Ollama) 연결 실패 또는 응답 오류."""


class ChatCompletionClient(Protocol):
    """Stateless Chat Completion 백엔드 프로토콜 (Ollama / 오프라인 테스트 모킹 교체용)."""

    model_name: str

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """단일 Stateless 채팅 요청을 수행하고 Ollama 호환 message dict를 반환한다."""


class OllamaChatClient:
    """Stateless `/api/chat` 기반 Ollama HTTP 클라이언트 (일시 오류 1회 재시도)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_name: str | None = None,
        num_ctx: int | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        keep_alive: str = "10m",
        timeout_seconds: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        ).rstrip("/")
        self.model_name = (
            model_name or os.getenv("AUI_OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
        )
        self.num_ctx = (
            num_ctx
            if num_ctx is not None
            else int(os.getenv("AUI_NUM_CTX", str(DEFAULT_NUM_CTX)))
        )
        self.temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("AUI_TEMPERATURE", str(DEFAULT_TEMPERATURE)))
        )
        self.num_predict = (
            num_predict
            if num_predict is not None
            else int(os.getenv("AUI_NUM_PREDICT", str(DEFAULT_NUM_PREDICT)))
        )
        self.keep_alive = keep_alive
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
            "messages": messages,
            "tools": tools,
        }
        url = f"{self.base_url}/api/chat"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
                if resp.status_code >= 500:
                    raise requests.HTTPError(
                        f"Ollama server error: HTTP {resp.status_code}",
                        response=resp,
                    )
                resp.raise_for_status()
                body = resp.json()
                message = body.get("message") if isinstance(body, dict) else None
                if not isinstance(message, dict):
                    raise LlmUnavailableError("Ollama 응답 형식이 올바르지 않습니다.")
                return message
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.2)
                    continue
                break
        raise LlmUnavailableError(
            "자연어 응답 서버에 연결하지 못해 답할 수 없습니다. 잠시 후 다시 시도해 주세요."
        ) from last_exc


@dataclass(frozen=True)
class ChatBackend:
    """질문마다 고를 수 있는 응답 생성 백엔드.

    `client`가 `None`이면 설정(API 키 등)이 없어 선택할 수 없는 백엔드다.
    `quotas`는 백엔드 전체(모든 클라이언트 합산) 호출 상한이다.
    """

    id: str
    label: str
    model: str
    client: ChatCompletionClient | None
    uses_local_gpu: bool
    sends_to_external: bool
    quotas: tuple[SlidingWindowRateLimiter, ...] = field(default=())

    def info(self) -> ChatBackendInfo:
        return ChatBackendInfo(
            id=self.id,
            label=self.label,
            model=self.model,
            available=self.client is not None,
            uses_local_gpu=self.uses_local_gpu,
            sends_to_external=self.sends_to_external,
        )


def ollama_backend(client: ChatCompletionClient | None = None) -> ChatBackend:
    resolved = client or OllamaChatClient()
    return ChatBackend(
        id=OLLAMA_BACKEND_ID,
        label="로컬 Gemma (Ollama)",
        model=resolved.model_name,
        client=resolved,
        uses_local_gpu=True,
        sends_to_external=False,
    )


@dataclass
class _SessionEntry:
    messages: list[dict[str, Any]]
    updated_at: float


class SessionStore:
    """`session_id`별 멀티턴 대화 컨텍스트 격리 저장소 (TTL + 슬라이딩 윈도우)."""

    def __init__(
        self,
        *,
        ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        max_turns: int = DEFAULT_MAX_SESSION_TURNS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_messages = max_turns * 2
        self._max_sessions = max_sessions
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionEntry] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, entry in self._sessions.items()
            if (now - entry.updated_at) > self._ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]
        if len(self._sessions) > self._max_sessions:
            oldest = sorted(self._sessions.items(), key=lambda item: item[1].updated_at)
            for sid, _ in oldest[: len(self._sessions) - self._max_sessions]:
                del self._sessions[sid]

    def get_history(self, session_id: str) -> list[dict[str, Any]]:
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            entry = self._sessions.get(session_id)
            if entry is None:
                return []
            return [dict(m) for m in entry.messages]

    def append_turn(
        self, session_id: str, user_message: str, assistant_answer: str
    ) -> None:
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            existing = self._sessions.get(session_id)
            history = list(existing.messages) if existing is not None else []
            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": assistant_answer})
            if self._max_messages <= 0:
                history = []
            elif len(history) > self._max_messages:
                history = history[-self._max_messages :]
            self._sessions[session_id] = _SessionEntry(messages=history, updated_at=now)
            self._prune_locked(now)

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


class AuiChatService:
    """`SKILL.md` 기반 자연어 AUI 질의응답 오케스트레이터.

    - 읽기 전용 도구만 허용(도구 실행부 `ToolExecutor`가 허용 목록을 결정)
    - 매 요청마다 `SKILL.md` + 현재 시각(KST) + 달력 표 + `model-info` 선주입
    - `session_id`별 멀티턴 대화 분리, LLM 백엔드에는 항상 Stateless 호출
    - 질문마다 백엔드(Ollama·Gemini)를 고를 수 있고, GPU 학습 락은 로컬 GPU 백엔드에만 적용
    """

    def __init__(
        self,
        *,
        stations: StationRepository,
        store: PredictionStore,
        llm_client: ChatCompletionClient | None = None,
        backends: Sequence[ChatBackend] | None = None,
        default_backend: str = OLLAMA_BACKEND_ID,
        tool_executor: ToolExecutor | None = None,
        calendar: CalendarRepository | None = None,
        skill_path: Path = DEFAULT_SKILL_PATH,
        session_store: SessionStore | None = None,
        gpu_lock_path: Path | None = None,
        now_provider: Callable[[], dt.datetime] | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    ) -> None:
        self._store = store
        resolved_backends = (
            list(backends) if backends is not None else [ollama_backend(llm_client)]
        )
        self._backends = {b.id: b for b in resolved_backends}
        if len(self._backends) != len(resolved_backends):
            raise ValueError("자연어 AUI 백엔드 ID가 중복되었습니다.")
        default = self._backends.get(default_backend)
        if default is None or default.client is None:
            raise ValueError(
                f"기본 자연어 AUI 백엔드 {default_backend!r}을(를) 쓸 수 없습니다. "
                "AUI_LLM_BACKEND와 해당 백엔드 설정(GEMINI_API_KEY 등)을 확인하세요."
            )
        self._default_backend = default_backend
        self._now_provider = now_provider or (lambda: dt.datetime.now(KST))
        self._tools: ToolExecutor = tool_executor or ToolRegistry(
            build_prediction_tools(
                stations=stations,
                store=store,
                calendar=calendar or CalendarRepository(),
                now_provider=self._now_provider,
                far_date_notice_days=far_date_notice_days_from_env(),
            )
        )
        self._skill_path = Path(skill_path)
        self._skill_text = self._skill_path.read_text(encoding="utf-8")
        self._sessions = session_store or SessionStore()
        env_lock = os.getenv("BUSAN_METRO_GPU_LOCK_PATH")
        self._gpu_lock_path = (
            gpu_lock_path
            if gpu_lock_path is not None
            else (Path(env_lock) if env_lock else DEFAULT_GPU_LOCK_PATH)
        )
        self._max_tool_rounds = max_tool_rounds

    @property
    def gpu_lock_path(self) -> Path:
        return self._gpu_lock_path

    @property
    def default_backend(self) -> str:
        return self._default_backend

    def backend_infos(self) -> list[ChatBackendInfo]:
        return [b.info() for b in self._backends.values()]

    def _resolve_backend(self, backend: str | None) -> ChatBackend:
        chosen = self._backends.get(backend or self._default_backend)
        if chosen is None or chosen.client is None:
            raise ApiError(
                422,
                "BACKEND_UNAVAILABLE",
                f"선택한 응답 모델({backend})을 지금 쓸 수 없습니다. 다른 모델을 골라 주세요.",
            )
        if chosen.uses_local_gpu and self._gpu_lock_path.exists():
            raise ApiError(
                503,
                "MODEL_UPDATING",
                "예측 모델 정기 갱신 중입니다. 잠시 후 다시 시도해 주세요.",
            )
        for quota in chosen.quotas:
            retry_after = quota.acquire(QUOTA_KEY)
            if retry_after is not None:
                raise ApiError(
                    429,
                    "RATE_LIMITED",
                    f"{chosen.label} 호출 한도({quota.limit}회/"
                    f"{_window_label(quota.window_seconds)})에 도달했습니다. "
                    f"{retry_after}초 후 다시 시도하거나 다른 모델을 골라 주세요.",
                    headers={"Retry-After": str(retry_after)},
                )
        return chosen

    def _build_system_prompt(self, tool_names: list[str]) -> str:
        return self._skill_text + build_runtime_addendum(
            now=self._now_provider(), store=self._store, tool_names=tool_names
        )

    def ask(
        self,
        *,
        message: str,
        session_id: str | None = None,
        backend: str | None = None,
    ) -> ChatResponse:
        chosen = self._resolve_backend(backend)
        llm = chosen.client
        assert llm is not None

        sid = (
            session_id.strip()
            if session_id and session_id.strip()
            else uuid.uuid4().hex
        )
        definitions = self._tools.definitions()
        tools = to_ollama_tools(definitions)
        system_prompt = self._build_system_prompt([d.name for d in definitions])
        history = self._sessions.get_history(sid)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": message},
        ]

        t0 = time.monotonic()
        traces: list[ChatToolTrace] = []
        answer = ""

        try:
            for _ in range(self._max_tool_rounds):
                assistant_msg = llm.chat(messages=messages, tools=tools)
                messages.append(assistant_msg)
                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    answer = str(assistant_msg.get("content") or "").strip()
                    break

                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    fn_args = fn.get("arguments") or {}
                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except json.JSONDecodeError:
                            fn_args = {}
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                    result = self._tools.execute(fn_name, fn_args)
                    traces.append(
                        ChatToolTrace(
                            tool=fn_name,
                            arguments=fn_args,
                            status_code=result.status_code,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": fn_name,
                            "content": json.dumps(
                                result.to_payload(), ensure_ascii=False
                            ),
                        }
                    )
            else:
                answer = "도구 호출 횟수 한도를 초과해 답변을 완료하지 못했습니다. 질문을 더 구체적으로 말씀해 주세요."
        except LlmUnavailableError as exc:
            raise ApiError(503, "LLM_UNAVAILABLE", str(exc)) from exc

        if not answer:
            answer = "응답을 생성하지 못했습니다. 잠시 후 다시 질문해 주세요."

        self._sessions.append_turn(sid, message, answer)
        elapsed_ms = int(round((time.monotonic() - t0) * 1000))
        return ChatResponse(
            session_id=sid,
            answer=answer,
            model=llm.model_name,
            backend=chosen.id,
            elapsed_ms=elapsed_ms,
            tool_calls=traces,
        )

    def clear_session(self, session_id: str) -> bool:
        return self._sessions.clear(session_id.strip())
