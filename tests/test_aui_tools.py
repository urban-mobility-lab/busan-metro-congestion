"""자연어 AUI·MCP 공용 도구 레지스트리와 도구 실행부 교체 구조 테스트.

외부 LLM 호출 없이 스크립트된 가짜 LLM과
`data/samples/predictions/predictions_sample.parquet`, `data/reference/`만 사용한다.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from busan_metro_congestion.api.aui import AuiChatService
from busan_metro_congestion.api.calendar import CalendarRepository
from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.predictions import (
    KST,
    PredictionStore,
    PredictionStoreUnavailableError,
)
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.api.tools import (
    ToolDefinition,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    build_prediction_tools,
    to_ollama_tools,
)
from busan_metro_congestion.config import SAMPLES_DIR

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
FIXED_NOW = dt.datetime(2026, 11, 30, 19, 0, 0, tzinfo=KST)


class ScriptedLlm:
    model_name = "scripted-test"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.calls.append(
            {"messages": json.loads(json.dumps(messages)), "tools": tools}
        )
        return self._responses.pop(0)


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    target = tmp_path / "predictions.parquet"
    shutil.copyfile(SAMPLE_PATH, target)
    return target


def _spec(name: str, handler: Any) -> ToolSpec:
    return ToolSpec(
        ToolDefinition(
            name=name,
            description=f"{name} 설명",
            input_schema={"type": "object", "properties": {}, "required": []},
        ),
        handler,
    )


def test_registry_rejects_duplicate_names_and_unknown_tools() -> None:
    with pytest.raises(ValueError, match="중복"):
        ToolRegistry([_spec("a", lambda _: 1), _spec("a", lambda _: 2)])

    called: list[str] = []
    registry = ToolRegistry([_spec("a", lambda _: called.append("a"))])
    result = registry.execute("emit_promotion_decision", {"decision": "promote"})
    assert result.status_code == 403
    assert result.body["code"] == "TOOL_NOT_ALLOWED"
    assert called == []


def test_registry_converts_handler_failures_to_structured_results() -> None:
    def raise_api(_: Mapping[str, Any]) -> Any:
        raise ApiError(404, "STATION_NOT_FOUND", "역 번호 999을(를) 찾을 수 없습니다.")

    def raise_store(_: Mapping[str, Any]) -> Any:
        raise PredictionStoreUnavailableError("parquet 없음")

    registry = ToolRegistry([_spec("api", raise_api), _spec("store", raise_store)])
    api = registry.execute("api", {})
    assert (api.status_code, api.body["code"]) == (404, "STATION_NOT_FOUND")

    # 저장소 내부 사유(파일 경로 등)는 노출하지 않고 고정 안내 문구만 돌려준다
    store = registry.execute("store", {})
    assert (store.status_code, store.body["code"]) == (503, "PREDICTION_NOT_READY")
    assert "parquet" not in store.body["message"]


def test_prediction_tool_schemas_are_consistent_for_function_calling(
    store_path: Path,
) -> None:
    definitions = ToolRegistry(
        build_prediction_tools(
            stations=StationRepository(),
            store=PredictionStore(store_path),
            calendar=CalendarRepository(),
            now_provider=lambda: FIXED_NOW,
        )
    ).definitions()
    for d in definitions:
        schema = d.input_schema
        assert schema["type"] == "object"
        assert set(schema["required"]) <= set(schema["properties"]), d.name
        for prop in schema["properties"].values():
            assert prop.get("description"), d.name

    ollama = to_ollama_tools(definitions)
    assert [t["function"]["name"] for t in ollama] == [d.name for d in definitions]
    assert all(t["type"] == "function" for t in ollama)
    assert [t["function"]["parameters"] for t in ollama] == [
        d.input_schema for d in definitions
    ]


class RecordingExecutor:
    """레지스트리 대신 주입하는 실행기 (MCP 클라이언트 등 교체 지점 검증용)."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, dict[str, Any]]] = []

    def definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="remote_lookup",
                description="원격 조회",
                input_schema={
                    "type": "object",
                    "properties": {"q": {"type": "string", "description": "질의"}},
                    "required": ["q"],
                },
            )
        ]

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        self.executed.append((name, dict(arguments)))
        return ToolResult(207, {"echo": arguments.get("q")})


def test_chat_service_routes_tools_through_injected_executor(
    store_path: Path, tmp_path: Path
) -> None:
    executor = RecordingExecutor()
    llm = ScriptedLlm(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "remote_lookup", "arguments": {"q": "서면"}}}
                ],
            },
            {"role": "assistant", "content": "완료"},
        ]
    )
    service = AuiChatService(
        stations=StationRepository(),
        store=PredictionStore(store_path),
        llm_client=llm,
        tool_executor=executor,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    response = service.ask(message="서면")

    assert executor.executed == [("remote_lookup", {"q": "서면"})]
    assert [(t.tool, t.status_code) for t in response.tool_calls] == [
        ("remote_lookup", 207)
    ]
    # LLM에는 주입한 실행기의 도구만 노출되고, 프롬프트의 허용 도구 목록도 같다
    assert [t["function"]["name"] for t in llm.calls[0]["tools"]] == ["remote_lookup"]
    system_prompt = llm.calls[0]["messages"][0]["content"]
    assert "도구(`remote_lookup`)만 사용한다" in system_prompt
    assert "`get_predictions`)만 사용한다" not in system_prompt

    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert json.loads(tool_msg["content"]) == {
        "status_code": 207,
        "body": {"echo": "서면"},
    }
