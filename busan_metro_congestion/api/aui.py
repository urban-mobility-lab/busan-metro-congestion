"""사전 추론 예측 결과 기반 자연어 질의응답(AUI) 서비스.

읽기 전용 예측 조회 도구만 허용하는 컨텍스트 격리 에이전트로,
Ollama Stateless `/api/chat` 호출과 `session_id`별 멀티턴 세션 분리를 수행한다.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import requests

from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.predictions import (
    KST,
    PredictionStore,
    PredictionStoreUnavailableError,
    kst_naive_to_aware,
    utc_naive_to_kst,
)
from busan_metro_congestion.api.schemas import (
    ChatResponse,
    ChatToolTrace,
    HourlyPrediction,
    ModelInfo,
    PredictionResponse,
    Station,
)
from busan_metro_congestion.api.stations import StationRepository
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

ALL_HOURS = list(range(1, 25))
VALID_LINE_NUMS = range(1, 5)
_WEEKDAYS_KO = ("월", "화", "수", "목", "금", "토", "일")
_LINE_SUFFIX_RE = re.compile(r"\s*\(?\s*([1-4])\s*호선\s*\)?\s*")

# skills/busan-metro/SKILL.md §3 공식 별칭 및 모호 지명 매핑
_STATION_ALIASES: dict[str, str] = {
    "벡스코": "시립미술관",
    "bexco": "시립미술관",
    "센텀": "센텀시티",
    "신세계센텀": "센텀시티",
    "경성대": "경성대부경대",
    "부경대": "경성대부경대",
    "국제금융센터": "국제금융센터부산은행",
    "bifc": "국제금융센터부산은행",
    "부산은행": "국제금융센터부산은행",
    "문현금융단지": "국제금융센터부산은행",
    "부산시청": "시청",
    "해운대해수욕장": "해운대",
    "남포동": "남포",
    "biff광장": "남포",
    "자갈치시장": "자갈치",
    "동래온천": "온천장",
    "부산ktx역": "부산역",
    "ktx부산역": "부산역",
    "구포시장": "구포",
    "구포ktx": "구포",
    "양산캠퍼스": "부산대양산캠퍼스",
    "부산대병원(양산)": "부산대양산캠퍼스",
}

_AMBIGUOUS_ALIASES: dict[str, tuple[str, ...]] = {
    "광안리": ("광안", "금련산"),
    "사직야구장": ("사직", "종합운동장"),
}

AUI_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {"get_model_info", "search_stations", "list_stations", "get_predictions"}
)

AUI_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_model_info",
            "description": (
                "GET /api/v1/model-info — 최신 모델 버전, 생성 시각, 예측 가능 기간"
                "(available_from~available_to)을 다시 확인한다."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_stations",
            "description": (
                "역 이름·별칭·부분 일치로 부산 도시철도 1~4호선 역을 검색한다. "
                "환승역은 호선별 station_id를 모두 돌려주며, 후보가 여러 개면 함께 반환한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "검색할 역 이름 또는 별칭 (예: '서면역', '벡스코', '부산', '다대포')",
                    },
                    "line_num": {
                        "type": "integer",
                        "description": "특정 호선(1~4)으로 제한할 때만 지정.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_stations",
            "description": (
                "GET /api/v1/stations — 특정 호선 전체 역 목록 조회용. "
                "개별 역 찾기는 search_stations를 우선 사용한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "line_num": {
                        "type": "integer",
                        "description": "호선 번호 (1~4). 생략 시 전체 역 반환.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_predictions",
            "description": (
                "GET /api/v1/predictions — 특정 역·날짜·시간대의 예측 승객 수"
                "(시간당 승차+하차 합계)와 결정론적 집계 요약(summary)을 조회한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "station_id": {
                        "type": "integer",
                        "description": "역 번호 (필수, 예: 서면 1호선=119)",
                    },
                    "date": {
                        "type": "string",
                        "description": "조회 운행일 YYYY-MM-DD (필수, KST)",
                    },
                    "hour": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": (
                            "조회 시간대 1~24 정수 리스트. 생략 시 1~24 전체 반환. "
                            "hour=24는 다음 날 00~01시."
                        ),
                    },
                },
                "required": ["station_id", "date"],
            },
        },
    },
]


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


def build_calendar_table(now_kst: dt.datetime, days: int = 14) -> str:
    """기준 시각(KST)부터 향후 N일의 날짜·요일·상대 표현 표를 생성한다."""
    today = now_kst.date()
    monday_this_week = today - dt.timedelta(days=today.weekday())
    lines = ["| 날짜 | 요일 | 상대 표현 |", "| --- | --- | --- |"]
    for offset in range(days):
        d = today + dt.timedelta(days=offset)
        dow = _WEEKDAYS_KO[d.weekday()]
        week_diff = (d - monday_this_week).days // 7
        tags: list[str] = []
        if offset == 0:
            tags.append("오늘")
        elif offset == 1:
            tags.append("내일")
        elif offset == 2:
            tags.append("모레")
        if week_diff == 0:
            tags.append(f"이번 주 {dow}요일")
        elif week_diff == 1:
            tags.append(f"다음 주 {dow}요일")
        elif week_diff == 2:
            tags.append(f"다다음 주 {dow}요일")
        lines.append(f"| {d.isoformat()} | {dow} | {', '.join(tags)} |")
    return "\n".join(lines)


def query_station_predictions(
    *,
    stations: StationRepository,
    store: PredictionStore,
    station_id: int,
    date: dt.date,
    hour: list[int] | None = None,
) -> PredictionResponse:
    """`/api/v1/predictions`와 AUI 도구가 공유하는 예측 조회·검증 핵심 로직."""
    hours = sorted(set(hour)) if hour else ALL_HOURS
    invalid = [h for h in hours if not 1 <= h <= 24]
    if invalid:
        raise ApiError(
            422,
            "INVALID_HOUR",
            f"hour는 1부터 24 사이여야 합니다. 받은 값: {invalid}",
        )

    station = stations.get(station_id)
    if station is None:
        raise ApiError(
            404,
            "STATION_NOT_FOUND",
            f"역 번호 {station_id}을(를) 찾을 수 없습니다.",
        )

    info = store.info()
    rows = store.query(station_id, date)
    if rows.is_empty():
        raise ApiError(
            422,
            "DATE_OUT_OF_RANGE",
            f"{date.isoformat()}은(는) 예측 가능 기간"
            f"({info.available_from.isoformat()} ~ "
            f"{info.available_to.isoformat()})을 벗어났습니다.",
        )

    by_hour = {int(r["target_hour"]): r for r in rows.iter_rows(named=True)}
    missing = [h for h in hours if h not in by_hour]
    if missing:
        raise PredictionStoreUnavailableError(
            f"역 {station_id} {date.isoformat()} 예측에 시간대가 없습니다: {missing}"
        )

    selected = [by_hour[h] for h in hours]
    latest = max(selected, key=lambda r: r["generated_at"])
    return PredictionResponse(
        **station.model_dump(),
        date=date,
        model_version=str(latest["model_version"]),
        generated_at=utc_naive_to_kst(latest["generated_at"]),
        predictions=[
            HourlyPrediction(
                hour=int(r["target_hour"]),
                target_datetime=kst_naive_to_aware(r["target_datetime"]),
                predicted_passengers=round(float(r["predicted_passengers"]), 1),
            )
            for r in selected
        ],
    )


def summarize_predictions(response: PredictionResponse) -> dict[str, Any]:
    """LLM의 다항 덧셈·최소/최대 오차를 없애기 위한 결정론적 요약 통계를 계산한다."""
    items = response.predictions
    by_hour = {item.hour: item.predicted_passengers for item in items}
    selected_sum = round(sum(item.predicted_passengers for item in items), 1)
    summary: dict[str, Any] = {
        "count": len(items),
        "selected_sum": selected_sum,
        "selected_sum_rounded": round(selected_sum),
    }

    # 출근(7,8)·퇴근(18,19) 구간이 모두 포함된 경우 구간 합계도 사전 계산
    if 7 in by_hour and 8 in by_hour:
        commute_sum = round(by_hour[7] + by_hour[8], 1)
        summary["commute_07_09_sum"] = commute_sum
        summary["commute_07_09_sum_rounded"] = round(commute_sum)
    if 18 in by_hour and 19 in by_hour:
        evening_sum = round(by_hour[18] + by_hour[19], 1)
        summary["evening_18_20_sum"] = evening_sum
        summary["evening_18_20_sum_rounded"] = round(evening_sum)

    # 운행 시간대(05~익일 01시, hour 5~24) 전체가 있으면 하루 합계·피크·한산 TOP3 제공
    if all(h in by_hour for h in range(5, 25)):
        daily_sum = round(sum(by_hour[h] for h in range(5, 25)), 1)
        summary["daily_sum_05_24"] = daily_sum
        summary["daily_sum_05_24_rounded"] = round(daily_sum)
        peak_h = max(range(5, 25), key=lambda h: by_hour[h])
        summary["peak_hour_05_24"] = {
            "hour": peak_h,
            "predicted_passengers": by_hour[peak_h],
            "rounded": round(by_hour[peak_h]),
        }
    if all(h in by_hour for h in range(6, 22)):
        quiet_hours = sorted(range(6, 22), key=lambda h: by_hour[h])[:3]
        summary["quiet_top3_06_21"] = [
            {
                "hour": h,
                "predicted_passengers": by_hour[h],
                "rounded": round(by_hour[h]),
            }
            for h in quiet_hours
        ]
    return summary


def search_stations_structured(
    stations: StationRepository,
    *,
    query: str,
    line_num: int | None = None,
) -> dict[str, Any]:
    """`SKILL.md` §3 역 이름 정규화 규칙에 따라 후보 역을 압축 검색한다."""
    if line_num is not None and line_num not in VALID_LINE_NUMS:
        raise ApiError(
            422,
            "INVALID_LINE",
            f"line_num은 1부터 4 사이여야 합니다. 받은 값: {line_num}",
        )

    raw = query.strip()
    if not raw:
        return {"query": query, "match_type": "not_found", "matches": []}

    extracted_line = line_num
    line_match = _LINE_SUFFIX_RE.search(raw)
    if line_match and extracted_line is None:
        extracted_line = int(line_match.group(1))
    cleaned = _LINE_SUFFIX_RE.sub("", raw).strip()
    if not cleaned:
        return {"query": query, "match_type": "not_found", "matches": []}

    pool = stations.all(extracted_line)
    all_pool = stations.all(None)

    def _dump(items: list[Station]) -> list[dict[str, Any]]:
        return [s.model_dump() for s in items]

    # 1. 입력 그대로 정확 일치 (예: "부산역")
    exact_raw = [s for s in pool if s.station_name == cleaned]
    if exact_raw:
        other = [
            s
            for s in all_pool
            if cleaned in s.station_name and s.station_name != cleaned
        ]
        res: dict[str, Any] = {
            "query": query,
            "match_type": "exact",
            "matches": _dump(exact_raw),
        }
        if other:
            res["other_candidates"] = _dump(other)
        return res

    # 2. 끝의 '역' 접미어 제거 후 정확 일치 (예: "서면역" -> "서면")
    stripped = (
        cleaned[:-1].strip() if cleaned.endswith("역") and len(cleaned) > 1 else cleaned
    )
    exact_stripped = [s for s in pool if s.station_name == stripped]
    if exact_stripped:
        other = [
            s
            for s in all_pool
            if stripped in s.station_name and s.station_name != stripped
        ]
        res = {
            "query": query,
            "match_type": "exact",
            "matches": _dump(exact_stripped),
        }
        if other:
            res["other_candidates"] = _dump(other)
        return res

    # 3. 공식 별칭 및 모호 지명 매핑 (원문과 '역' 제거본 모두 확인)
    raw_key = cleaned.replace(" ", "").lower()
    stripped_key = stripped.replace(" ", "").lower()
    alias_keys = (raw_key,) if raw_key == stripped_key else (raw_key, stripped_key)

    for key in alias_keys:
        if key in _AMBIGUOUS_ALIASES:
            names = _AMBIGUOUS_ALIASES[key]
            ambiguous = [s for s in pool if s.station_name in names]
            if not ambiguous:
                return {"query": query, "match_type": "not_found", "matches": []}
            return {
                "query": query,
                "match_type": "ambiguous_alias",
                "matches": _dump(ambiguous),
                "note": "후보가 여러 개이므로 조회 전에 어느 역인지 사용자에게 되물어야 합니다.",
            }

    for key in alias_keys:
        alias_target = _STATION_ALIASES.get(key)
        if alias_target is not None:
            matched = [s for s in pool if s.station_name == alias_target]
            if not matched:
                return {"query": query, "match_type": "not_found", "matches": []}
            return {
                "query": query,
                "match_type": "alias",
                "alias_resolved_to": alias_target,
                "matches": _dump(matched),
            }

    # 4. 부분 일치
    partial = [s for s in pool if stripped in s.station_name]
    if partial:
        unique_names = {s.station_name for s in partial}
        match_type = "partial_single" if len(unique_names) == 1 else "partial_multiple"
        res = {
            "query": query,
            "match_type": match_type,
            "matches": _dump(partial),
        }
        if match_type == "partial_multiple":
            res["note"] = (
                "부분 일치 후보가 여러 개이므로 get_predictions를 호출하지 말고 후보를 나열해 되물어야 합니다."
            )
        return res

    return {"query": query, "match_type": "not_found", "matches": []}


def _parse_int_arg(value: Any, field_name: str) -> int:
    if isinstance(value, (bool, float)):
        raise ApiError(
            422,
            "INVALID_REQUEST",
            f"요청 값이 올바르지 않습니다. {field_name} 값의 형식이 올바르지 않습니다.",
        )
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(
            422,
            "INVALID_REQUEST",
            f"요청 값이 올바르지 않습니다. {field_name} 값의 형식이 올바르지 않습니다.",
        ) from exc


class AuiChatService:
    """PR #38 `SKILL.md` 기반 자연어 AUI 질의응답 오케스트레이터.

    - 읽기 전용 4개 도구만 허용(Allowlist)
    - 매 요청마다 `SKILL.md` + 현재 시각(KST) + 14일 달력 표 + `model-info` 선주입
    - `session_id`별 멀티턴 대화 분리, 추론 서버(Ollama)에는 항상 Stateless 호출
    """

    def __init__(
        self,
        *,
        stations: StationRepository,
        store: PredictionStore,
        llm_client: ChatCompletionClient | None = None,
        skill_path: Path = DEFAULT_SKILL_PATH,
        session_store: SessionStore | None = None,
        gpu_lock_path: Path | None = None,
        now_provider: Callable[[], dt.datetime] | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    ) -> None:
        self._stations = stations
        self._store = store
        self._llm = llm_client or OllamaChatClient()
        self._skill_path = Path(skill_path)
        self._skill_text = self._skill_path.read_text(encoding="utf-8")
        self._sessions = session_store or SessionStore()
        env_lock = os.getenv("BUSAN_METRO_GPU_LOCK_PATH")
        self._gpu_lock_path = (
            gpu_lock_path
            if gpu_lock_path is not None
            else (Path(env_lock) if env_lock else DEFAULT_GPU_LOCK_PATH)
        )
        self._now_provider = now_provider or (lambda: dt.datetime.now(KST))
        self._max_tool_rounds = max_tool_rounds

    @property
    def gpu_lock_path(self) -> Path:
        return self._gpu_lock_path

    def _build_system_prompt(self) -> str:
        now_kst = self._now_provider().astimezone(KST)
        dow = _WEEKDAYS_KO[now_kst.weekday()]
        calendar_md = build_calendar_table(now_kst, days=14)

        try:
            info = self._store.info()
            model_info_block = (
                f"- 저장소 상태: **정상 준비됨**\n"
                f"- `model_version`: `{info.model_version}`\n"
                f"- `generated_at`: `{info.generated_at.isoformat()}`\n"
                f"- 예측 가능 기간: **`{info.available_from.isoformat()}` ~ `{info.available_to.isoformat()}`**\n"
                f"- 저장소 역 수: {info.station_count}개, 행 수: {info.row_count}행\n"
                "- 위 `model-info`가 이미 제공되었으므로 별도 확인이 필요하지 않으면 `get_model_info`를 중복 호출하지 않는다."
            )
        except PredictionStoreUnavailableError:
            model_info_block = (
                "- 저장소 상태: **`503 PREDICTION_NOT_READY` (예측 저장소 미준비)**\n"
                "- 예측 수치 조회가 필요한 질문이면 재시도하지 말고 "
                "'예측이 아직 준비되지 않아 조회할 수 없다'고 안내한다."
            )

        runtime_addendum = (
            "\n\n---\n"
            "## 실행 환경 정보 및 도구 사용 규칙 (런타임 자동 주입)\n"
            f"- 현재 날짜·시각(KST): **{now_kst.strftime('%Y-%m-%d')}({dow}) {now_kst.strftime('%H:%M:%S')}+09:00**\n"
            "- 상대 날짜('내일', '이번 주 목요일', '다음 주 목요일' 등)는 반드시 아래 달력 표에서 찾아 사용한다(직접 암산 금지).\n\n"
            f"{calendar_md}\n\n"
            "### 현재 예측 저장소 메타데이터 (`model-info`)\n"
            f"{model_info_block}\n\n"
            "### 도구 및 답변 품질 규칙\n"
            "1. API 호출은 셸 `curl` 대신 제공된 읽기 전용 도구(`search_stations`, `list_stations`, `get_predictions`, `get_model_info`)만 사용한다.\n"
            "2. 개별 역 조회 시 `list_stations` 대신 **`search_stations(query)`를 우선 호출**한다. 특정 호선 전체 역 목록을 물을 때만 `list_stations(line_num)`을 사용한다.\n"
            "3. `get_predictions` 응답의 `summary` 필드(`selected_sum_rounded`, `daily_sum_05_24_rounded`, `commute_07_09_sum_rounded`, `evening_18_20_sum_rounded`, `quiet_top3_06_21`, `peak_hour_05_24`)가 있으면 합계·최소·최대를 직접 암산하지 말고 **`summary` 값을 그대로 사용**한다.\n"
            "4. 답변 마지막 줄에는 **이번 답변에서 실제로 적용한 가정만** 적는다. 질문과 무관한 예시 문구(예: 출근 시간 질문이 아닌데 '출근 시간은 07~09시로 보았습니다')를 복사하지 않는다.\n"
            "5. 한산한 시간 추천 시 '06~22시 중에서 골랐으며, 이용 인원이 적다는 뜻일 뿐 열차 좌석 여유를 보장하지 않는다'를 마지막에 빠짐없이 적는다.\n"
        )
        return self._skill_text + runtime_addendum

    def _execute_tool(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], ChatToolTrace]:
        if tool_name not in AUI_ALLOWED_TOOLS:
            payload = {
                "status_code": 403,
                "body": {
                    "code": "TOOL_NOT_ALLOWED",
                    "message": f"허용되지 않은 도구 호출입니다: {tool_name}",
                },
            }
            return payload, ChatToolTrace(
                tool=tool_name, arguments=arguments, status_code=403
            )

        try:
            if tool_name == "get_model_info":
                info = ModelInfo(**dataclasses.asdict(self._store.info()))
                body = json.loads(info.model_dump_json())
                return {"status_code": 200, "body": body}, ChatToolTrace(
                    tool=tool_name, arguments=arguments, status_code=200
                )

            if tool_name == "search_stations":
                query = str(arguments.get("query") or "")
                line_num = arguments.get("line_num")
                if line_num is not None:
                    line_num = _parse_int_arg(line_num, "line_num")
                body = search_stations_structured(
                    self._stations, query=query, line_num=line_num
                )
                return {"status_code": 200, "body": body}, ChatToolTrace(
                    tool=tool_name, arguments=arguments, status_code=200
                )

            if tool_name == "list_stations":
                line_num = arguments.get("line_num")
                if line_num is not None:
                    line_num = _parse_int_arg(line_num, "line_num")
                    if line_num not in VALID_LINE_NUMS:
                        raise ApiError(
                            422,
                            "INVALID_LINE",
                            f"line_num은 1부터 4 사이여야 합니다. 받은 값: {line_num}",
                        )
                items = [s.model_dump() for s in self._stations.all(line_num)]
                return {"status_code": 200, "body": items}, ChatToolTrace(
                    tool=tool_name, arguments=arguments, status_code=200
                )

            if tool_name == "get_predictions":
                raw_sid = arguments.get("station_id")
                raw_date = arguments.get("date")
                if raw_sid is None:
                    raise ApiError(
                        422,
                        "INVALID_REQUEST",
                        "요청 값이 올바르지 않습니다. station_id 값이 필요합니다.",
                    )
                if raw_date is None:
                    raise ApiError(
                        422,
                        "INVALID_REQUEST",
                        "요청 값이 올바르지 않습니다. date 값이 필요합니다.",
                    )
                station_id = _parse_int_arg(raw_sid, "station_id")
                try:
                    parsed_date = dt.date.fromisoformat(str(raw_date))
                except ValueError as exc:
                    raise ApiError(
                        422,
                        "INVALID_REQUEST",
                        "요청 값이 올바르지 않습니다. date 값의 형식이 올바르지 않습니다.",
                    ) from exc

                raw_hour = arguments.get("hour")
                hours: list[int] | None
                if raw_hour is None:
                    hours = None
                elif isinstance(raw_hour, int) and not isinstance(raw_hour, bool):
                    hours = [raw_hour]
                elif isinstance(raw_hour, list):
                    hours = [_parse_int_arg(h, "hour") for h in raw_hour]
                else:
                    raise ApiError(
                        422,
                        "INVALID_REQUEST",
                        "요청 값이 올바르지 않습니다. hour 값의 형식이 올바르지 않습니다.",
                    )

                pred_resp = query_station_predictions(
                    stations=self._stations,
                    store=self._store,
                    station_id=station_id,
                    date=parsed_date,
                    hour=hours,
                )
                body = json.loads(pred_resp.model_dump_json())
                body["summary"] = summarize_predictions(pred_resp)
                return {"status_code": 200, "body": body}, ChatToolTrace(
                    tool=tool_name, arguments=arguments, status_code=200
                )

        except ApiError as exc:
            return (
                {
                    "status_code": exc.status_code,
                    "body": {"code": exc.code, "message": exc.message},
                },
                ChatToolTrace(
                    tool=tool_name, arguments=arguments, status_code=exc.status_code
                ),
            )
        except PredictionStoreUnavailableError:
            return (
                {
                    "status_code": 503,
                    "body": {
                        "code": "PREDICTION_NOT_READY",
                        "message": "예측 모델이 준비되지 않았습니다. 잠시 후 다시 시도해 주세요.",
                    },
                },
                ChatToolTrace(tool=tool_name, arguments=arguments, status_code=503),
            )

        raise AssertionError(f"Unhandled tool: {tool_name}")

    def ask(self, *, message: str, session_id: str | None = None) -> ChatResponse:
        if self._gpu_lock_path.exists():
            raise ApiError(
                503,
                "MODEL_UPDATING",
                "예측 모델 정기 갱신 중입니다. 잠시 후 다시 시도해 주세요.",
            )

        sid = (
            session_id.strip()
            if session_id and session_id.strip()
            else uuid.uuid4().hex
        )
        system_prompt = self._build_system_prompt()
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
                assistant_msg = self._llm.chat(
                    messages=messages, tools=AUI_TOOL_DEFINITIONS
                )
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
                    tool_out, trace = self._execute_tool(fn_name, fn_args)
                    traces.append(trace)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": fn_name,
                            "content": json.dumps(tool_out, ensure_ascii=False),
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
            model=self._llm.model_name,
            elapsed_ms=elapsed_ms,
            tool_calls=traces,
        )

    def clear_session(self, session_id: str) -> bool:
        return self._sessions.clear(session_id.strip())
