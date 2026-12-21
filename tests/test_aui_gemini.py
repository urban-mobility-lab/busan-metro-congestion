"""Gemini API 백엔드와 질문별 백엔드 선택 테스트.

Gemini 실호출 없이 `requests.post`를 대신하는 기록용 함수와 응답 픽스처,
`data/samples/predictions/predictions_sample.parquet`, `data/reference/`만 사용한다.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import requests
from fastapi.testclient import TestClient

from busan_metro_congestion.api import llm_gemini
from busan_metro_congestion.api.app import create_app
from busan_metro_congestion.api.aui import LlmUnavailableError
from busan_metro_congestion.api.llm_gemini import (
    GEMINI_API_KEY_ENV,
    GEMINI_CONTENT_KEY,
    GeminiChatClient,
    from_gemini_response,
    load_gemini_api_key,
    to_gemini_request,
)
from busan_metro_congestion.api.predictions import KST
from busan_metro_congestion.config import SAMPLES_DIR

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
FIXED_NOW = dt.datetime(2026, 11, 30, 19, 0, 0, tzinfo=KST)
API_KEY = "test-gemini-key-123"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_predictions",
            "description": "예측 조회",
            "parameters": {
                "type": "object",
                "properties": {"station_id": {"type": "integer"}},
                "required": ["station_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_info",
            "description": "모델 정보",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
SIGNED_CALL = {
    "role": "model",
    "parts": [
        {
            "functionCall": {"name": "get_predictions", "args": {"station_id": 119}},
            "thoughtSignature": "sig-A",
        },
        {"functionCall": {"name": "get_model_info", "args": {}}},
    ],
}


class _Resp:
    def __init__(self, status_code: int, body: Any) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakePost:
    """`requests.post` 대체: 순서대로 응답하고 요청을 기록한다."""

    def __init__(self, responses: list[_Resp | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> _Resp:
        self.calls.append({"url": url, **kwargs})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _candidate(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"candidates": [{"content": {"role": "model", "parts": parts}}]}


@pytest.fixture
def fake_post(monkeypatch: pytest.MonkeyPatch):
    def install(responses: list[_Resp | Exception]) -> FakePost:
        fake = FakePost(responses)
        monkeypatch.setattr(llm_gemini.requests, "post", fake)
        monkeypatch.setattr(llm_gemini.time, "sleep", lambda _: None)
        return fake

    return install


def test_request_conversion_groups_tool_results_and_keeps_signatures() -> None:
    assistant = from_gemini_response(_candidate(SIGNED_CALL["parts"]))
    messages = [
        {"role": "system", "content": "SKILL 규칙"},
        {"role": "user", "content": "이전 질문"},
        {"role": "assistant", "content": "이전 답"},
        {"role": "user", "content": "내일 서면역 몇 명?"},
        assistant,
        {
            "role": "tool",
            "tool_name": "get_predictions",
            "content": json.dumps({"status_code": 200, "body": {"v": 1}}),
        },
        {
            "role": "tool",
            "tool_name": "get_model_info",
            "content": json.dumps({"status_code": 503, "body": {"code": "X"}}),
        },
    ]
    body = to_gemini_request(messages, TOOLS)

    assert body["systemInstruction"] == {"parts": [{"text": "SKILL 규칙"}]}
    assert [c["role"] for c in body["contents"]] == [
        "user",
        "model",
        "user",
        "model",
        "user",
    ]
    assert body["contents"][1] == {"role": "model", "parts": [{"text": "이전 답"}]}
    assert body["contents"][3] == SIGNED_CALL
    assert body["contents"][4]["parts"] == [
        {
            "functionResponse": {
                "name": "get_predictions",
                "response": {"status_code": 200, "body": {"v": 1}},
            }
        },
        {
            "functionResponse": {
                "name": "get_model_info",
                "response": {"status_code": 503, "body": {"code": "X"}},
            }
        },
    ]
    declarations = body["tools"][0]["functionDeclarations"]
    assert [d["name"] for d in declarations] == ["get_predictions", "get_model_info"]
    assert declarations[0]["parameters"]["required"] == ["station_id"]
    assert "required" not in declarations[1]["parameters"]


def test_response_conversion_to_ollama_tool_calls_and_text() -> None:
    calls = from_gemini_response(_candidate(SIGNED_CALL["parts"]))
    assert calls["tool_calls"] == [
        {"function": {"name": "get_predictions", "arguments": {"station_id": 119}}},
        {"function": {"name": "get_model_info", "arguments": {}}},
    ]
    assert calls[GEMINI_CONTENT_KEY] == SIGNED_CALL

    text = from_gemini_response(
        _candidate(
            [
                {"text": "생각 중", "thought": True},
                {"text": "약 "},
                {"text": "4,196명입니다.", "thoughtSignature": "sig-B"},
            ]
        )
    )
    assert text["content"] == "약 4,196명입니다."
    assert "tool_calls" not in text

    blocked = from_gemini_response({"promptFeedback": {"blockReason": "SAFETY"}})
    assert blocked == {"role": "assistant", "content": ""}


def test_client_sends_key_in_header_and_model_in_url(fake_post) -> None:
    fake = fake_post([_Resp(200, _candidate([{"text": "안녕하세요"}]))])
    client = GeminiChatClient(
        api_key=f"  {API_KEY} ", model_name="gemini-test", base_url="https://g.test/v1/"
    )
    message = client.chat(messages=[{"role": "user", "content": "hi"}], tools=TOOLS)

    assert message["content"] == "안녕하세요"
    call = fake.calls[0]
    assert call["url"] == "https://g.test/v1/models/gemini-test:generateContent"
    assert call["headers"]["x-goog-api-key"] == API_KEY
    assert API_KEY not in call["url"]
    assert API_KEY not in json.dumps(call["json"])


@pytest.mark.parametrize(
    "first",
    [
        _Resp(429, {}),
        _Resp(503, {}),
        requests.ConnectionError("boom"),
        _Resp(200, ValueError("bad json")),
    ],
)
def test_client_retries_transient_errors_once(fake_post, first: Any) -> None:
    fake = fake_post([first, _Resp(200, _candidate([{"text": "재시도 성공"}]))])
    client = GeminiChatClient(api_key=API_KEY)
    message = client.chat(messages=[{"role": "user", "content": "hi"}], tools=[])
    assert message["content"] == "재시도 성공"
    assert len(fake.calls) == 2


@pytest.mark.parametrize(
    ("responses", "calls", "message"),
    [
        ([_Resp(500, {}), _Resp(502, {})], 2, "연결하지 못해"),
        ([_Resp(400, {"error": {"message": API_KEY}})], 1, "HTTP 400"),
        ([_Resp(403, {})], 1, "HTTP 403"),
    ],
)
def test_client_failures_raise_without_leaking_key(
    fake_post, responses: list[_Resp], calls: int, message: str
) -> None:
    fake = fake_post(responses)
    client = GeminiChatClient(api_key=API_KEY)
    with pytest.raises(LlmUnavailableError) as excinfo:
        client.chat(messages=[{"role": "user", "content": "hi"}], tools=[])
    assert message in str(excinfo.value)
    assert API_KEY not in str(excinfo.value)
    assert len(fake.calls) == calls


def test_key_loader_reads_env_file_and_rejects_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(GEMINI_API_KEY_ENV, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{GEMINI_API_KEY_ENV}= {API_KEY} \n", encoding="utf-8")
    assert load_gemini_api_key(env_file) == API_KEY

    monkeypatch.setenv(GEMINI_API_KEY_ENV, "   ")
    assert load_gemini_api_key(tmp_path / "missing.env") is None
    with pytest.raises(ValueError, match=GEMINI_API_KEY_ENV):
        GeminiChatClient(api_key=" ")


class ScriptedLlm:
    def __init__(self, model_name: str, responses: list[dict[str, Any]]) -> None:
        self.model_name = model_name
        self._responses = list(responses)
        self.calls = 0

    def chat(self, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]]):
        self.calls += 1
        return self._responses.pop(0)


def _answer(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def _app(
    tmp_path: Path,
    *,
    ollama: ScriptedLlm,
    gemini: ScriptedLlm | None,
    gpu_locked: bool = False,
    **kwargs: Any,
):
    store = tmp_path / "predictions.parquet"
    shutil.copyfile(SAMPLE_PATH, store)
    lock = tmp_path / ".gpu.lock"
    if gpu_locked:
        lock.write_text("training", encoding="utf-8")
    return TestClient(
        create_app(
            predictions_path=store,
            chat_backend=ollama,
            gemini_backend=gemini,
            gpu_lock_path=lock,
            now_provider=lambda: FIXED_NOW,
            checkpoint_dir=tmp_path / "checkpoints",
            metrics_path=tmp_path / "metrics.json",
            ops_dir=tmp_path / "ops",
            web_dir=None,
            chat_rate_limit_per_minute=0,
            **kwargs,
        )
    )


def test_request_backend_selection_and_gpu_lock_only_for_ollama(
    tmp_path: Path,
) -> None:
    ollama = ScriptedLlm("gemma-test", [_answer("로컬 답")])
    gemini = ScriptedLlm("gemini-test", [_answer("제미나이 답"), _answer("갱신 중 답")])
    client = _app(tmp_path, ollama=ollama, gemini=gemini)

    local = client.post("/api/v1/chat", json={"message": "안녕"}).json()
    assert (local["backend"], local["model"], local["answer"]) == (
        "ollama",
        "gemma-test",
        "로컬 답",
    )
    remote = client.post(
        "/api/v1/chat", json={"message": "안녕", "backend": "gemini"}
    ).json()
    assert (remote["backend"], remote["model"]) == ("gemini", "gemini-test")

    (tmp_path / ".gpu.lock").write_text("training", encoding="utf-8")
    blocked = client.post("/api/v1/chat", json={"message": "안녕"})
    assert blocked.status_code == 503
    assert blocked.json()["code"] == "MODEL_UPDATING"
    during = client.post("/api/v1/chat", json={"message": "안녕", "backend": "gemini"})
    assert during.status_code == 200
    assert during.json()["answer"] == "갱신 중 답"
    assert (ollama.calls, gemini.calls) == (1, 2)


def test_backends_listing_and_unconfigured_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(GEMINI_API_KEY_ENV, "")
    ollama = ScriptedLlm("gemma-test", [])
    client = _app(tmp_path, ollama=ollama, gemini=None)

    listing = client.get("/api/v1/chat/backends").json()
    assert listing["default"] == "ollama"
    by_id = {b["id"]: b for b in listing["backends"]}
    assert by_id["ollama"]["available"] is True
    assert by_id["ollama"]["uses_local_gpu"] is True
    assert by_id["ollama"]["sends_to_external"] is False
    assert by_id["gemini"]["available"] is False
    assert by_id["gemini"]["sends_to_external"] is True

    response = client.post(
        "/api/v1/chat", json={"message": "안녕", "backend": "gemini"}
    )
    assert response.status_code == 422
    assert response.json()["code"] == "BACKEND_UNAVAILABLE"
    invalid = client.post("/api/v1/chat", json={"message": "안녕", "backend": "gpt"})
    assert invalid.status_code == 422
    assert invalid.json()["code"] == "INVALID_REQUEST"
    assert ollama.calls == 0

    with pytest.raises(ValueError, match="AUI_LLM_BACKEND"):
        _app(tmp_path, ollama=ollama, gemini=None, default_chat_backend="gemini")


def test_gemini_quota_blocks_before_calling_api(tmp_path: Path) -> None:
    gemini = ScriptedLlm("gemini-test", [_answer("1"), _answer("2")])
    client = _app(
        tmp_path,
        ollama=ScriptedLlm("gemma-test", [_answer("로컬")]),
        gemini=gemini,
        default_chat_backend="gemini",
        gemini_daily_limit=2,
        gemini_rate_limit_per_minute=0,
    )
    assert client.post("/api/v1/chat", json={"message": "a"}).status_code == 200
    assert client.post("/api/v1/chat", json={"message": "b"}).status_code == 200
    limited = client.post("/api/v1/chat", json={"message": "c"})
    assert limited.status_code == 429
    assert limited.json()["code"] == "RATE_LIMITED"
    assert "하루" in limited.json()["message"]
    assert int(limited.headers["retry-after"]) >= 1
    assert gemini.calls == 2

    local = client.post("/api/v1/chat", json={"message": "d", "backend": "ollama"})
    assert local.status_code == 200
    assert local.json()["backend"] == "ollama"


def test_gemini_tool_loop_runs_registry_and_returns_signed_history(
    tmp_path: Path, fake_post
) -> None:
    fake = fake_post(
        [
            _Resp(200, _candidate(SIGNED_CALL["parts"][:1])),
            _Resp(200, _candidate([{"text": "서면역 08시 약 4,196명입니다."}])),
        ]
    )
    client = _app(
        tmp_path,
        ollama=ScriptedLlm("gemma-test", []),
        gemini=GeminiChatClient(api_key=API_KEY, model_name="gemini-test"),
    )
    body = client.post(
        "/api/v1/chat", json={"message": "내일 서면역 8시", "backend": "gemini"}
    ).json()

    assert body["answer"] == "서면역 08시 약 4,196명입니다."
    assert [t["tool"] for t in body["tool_calls"]] == ["get_predictions"]
    second = fake.calls[1]["json"]["contents"]
    assert second[-2] == {"role": "model", "parts": SIGNED_CALL["parts"][:1]}
    response = second[-1]["parts"][0]["functionResponse"]
    assert response["name"] == "get_predictions"
    assert response["response"]["status_code"] == 422
    assert response["response"]["body"]["code"] == "INVALID_REQUEST"
