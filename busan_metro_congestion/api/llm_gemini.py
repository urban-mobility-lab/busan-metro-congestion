"""Google Gemini API(`generateContent` REST) 기반 자연어 AUI 백엔드.

`aui.ChatCompletionClient` 프로토콜을 구현한다. AUI 대화 루프는 Ollama 형식 메시지를 쓰므로
요청 때 Gemini 형식(`systemInstruction`, `contents`, `functionDeclarations`)으로 바꾸고,
응답의 `functionCall`을 Ollama 형식 `tool_calls`로 되돌린다.

Gemini 3 이후 모델은 함수 호출 다음 요청에 모델이 준 부분(`thoughtSignature` 포함)을
그대로 돌려보내야 하므로, 어시스턴트 메시지에 원본 `content`를 함께 담아 다음 요청에 재사용한다.
API 키(`GEMINI_API_KEY`)는 요청 헤더로만 보내고 오류 메시지·로그에 남기지 않는다.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import requests

from busan_metro_congestion.api.aui import LlmUnavailableError
from busan_metro_congestion.config import PROJECT_ROOT

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_MODEL_ENV = "AUI_GEMINI_MODEL"
GEMINI_BASE_URL_ENV = "AUI_GEMINI_BASE_URL"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_CONTENT_KEY = "gemini_content"
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def load_gemini_api_key(env_path: Path | None = None) -> str | None:
    """환경 변수 또는 `.env`의 `GEMINI_API_KEY`. 없거나 공백이면 `None`(Gemini 백엔드 비활성)."""
    from dotenv import load_dotenv

    target_env = env_path if env_path is not None else PROJECT_ROOT / ".env"
    if target_env.exists():
        load_dotenv(target_env)
    key = os.getenv(GEMINI_API_KEY_ENV, "").strip()
    return key or None


def _function_declarations(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    declarations = []
    for tool in tools:
        fn = tool.get("function") or {}
        parameters = dict(fn.get("parameters") or {"type": "object", "properties": {}})
        if not parameters.get("required"):
            parameters.pop("required", None)
        declarations.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": parameters,
            }
        )
    return declarations


def _tool_response(message: Mapping[str, Any]) -> dict[str, Any]:
    raw = message.get("content")
    try:
        response = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        response = {"content": raw}
    if not isinstance(response, dict):
        response = {"content": response}
    return {
        "functionResponse": {
            "name": str(message.get("tool_name") or ""),
            "response": response,
        }
    }


def _model_content(message: Mapping[str, Any]) -> dict[str, Any]:
    original = message.get(GEMINI_CONTENT_KEY)
    if isinstance(original, dict):
        return original
    parts: list[dict[str, Any]] = []
    if message.get("content"):
        parts.append({"text": str(message["content"])})
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        parts.append(
            {
                "functionCall": {
                    "name": fn.get("name", ""),
                    "args": fn.get("arguments") or {},
                }
            }
        )
    return {"role": "model", "parts": parts or [{"text": ""}]}


def to_gemini_request(
    messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Ollama 형식 대화·도구를 Gemini `generateContent` 요청 본문으로 바꾼다.

    연속된 `tool` 메시지는 하나의 사용자 턴(`functionResponse` 부분 여러 개)으로 묶는다.
    """
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []
    pending_responses: list[dict[str, Any]] = []

    def flush_responses() -> None:
        if pending_responses:
            contents.append({"role": "user", "parts": list(pending_responses)})
            pending_responses.clear()

    for message in messages:
        role = message.get("role")
        if role == "tool":
            pending_responses.append(_tool_response(message))
            continue
        flush_responses()
        if role == "system":
            system_texts.append(str(message.get("content") or ""))
        elif role == "assistant":
            contents.append(_model_content(message))
        else:
            contents.append(
                {"role": "user", "parts": [{"text": str(message.get("content") or "")}]}
            )
    flush_responses()

    body: dict[str, Any] = {"contents": contents}
    if system_texts:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
    declarations = _function_declarations(tools)
    if declarations:
        body["tools"] = [{"functionDeclarations": declarations}]
    return body


def from_gemini_response(body: Mapping[str, Any]) -> dict[str, Any]:
    """Gemini 응답의 첫 후보를 Ollama 형식 어시스턴트 메시지로 바꾼다.

    차단·빈 응답이면 내용이 빈 메시지를 돌려주고, AUI가 "응답을 생성하지 못했다"고 안내한다.
    """
    candidates = body.get("candidates") or []
    content = candidates[0].get("content") if candidates else None
    if not isinstance(content, dict):
        return {"role": "assistant", "content": ""}
    texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for part in content.get("parts") or []:
        if "functionCall" in part:
            call = part["functionCall"] or {}
            tool_calls.append(
                {
                    "function": {
                        "name": str(call.get("name") or ""),
                        "arguments": call.get("args") or {},
                    }
                }
            )
        elif "text" in part and not part.get("thought"):
            texts.append(str(part["text"]))
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(texts),
        GEMINI_CONTENT_KEY: {"role": "model", "parts": content.get("parts") or []},
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


class GeminiChatClient:
    """Stateless Gemini `generateContent` 클라이언트 (일시 오류 1회 재시도)."""

    uses_local_gpu = False

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError(f"Gemini 백엔드에는 {GEMINI_API_KEY_ENV}가 필요합니다.")
        self._api_key = api_key.strip()
        self.model_name = (
            model_name or os.getenv(GEMINI_MODEL_ENV) or DEFAULT_GEMINI_MODEL
        ).strip()
        self.base_url = (
            base_url or os.getenv(GEMINI_BASE_URL_ENV) or DEFAULT_GEMINI_BASE_URL
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        url = f"{self.base_url}/models/{self.model_name}:generateContent"
        payload = to_gemini_request(messages, tools)
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    url, json=payload, headers=headers, timeout=self.timeout_seconds
                )
            except requests.RequestException:
                status = None
            else:
                status = resp.status_code
                if status < 400:
                    try:
                        return from_gemini_response(resp.json())
                    except ValueError:
                        status = None
            if attempt < self.max_retries and (
                status is None or status in _RETRY_STATUSES
            ):
                time.sleep(0.2)
                continue
            break
        raise LlmUnavailableError(
            "Gemini 응답 서버에 연결하지 못해 답할 수 없습니다. 잠시 후 다시 시도해 주세요."
            if status is None or status >= 500
            else f"Gemini API가 요청을 거절했습니다 (HTTP {status})."
        )
