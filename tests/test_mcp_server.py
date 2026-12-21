"""MCP 서버(도구·프롬프트·리소스, Streamable HTTP 인증·요청 제한, stdio 실행) 테스트.

외부 호출 없이 SDK in-memory 세션, ASGI 직접 호출, 로컬 하위 프로세스와
`data/samples/predictions/predictions_sample.parquet`, `data/reference/`만 사용한다.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
import httpx2
import pytest
from fastapi.testclient import TestClient
from mcp import Client, ClientSession, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

from busan_metro_congestion.api.app import create_app
from busan_metro_congestion.api.calendar import CalendarRepository
from busan_metro_congestion.api.mcp_server import (
    GUIDE_PROMPT_NAME,
    MCP_RATE_LIMIT_ENV,
    MCP_TOKEN_ENV,
    MODEL_INFO_URI,
    STATIONS_URI,
    BearerTokenGuard,
    build_mcp_server,
    mcp_rate_limit_from_env,
    mcp_token_from_env,
)
from busan_metro_congestion.api.predictions import KST, PredictionStore
from busan_metro_congestion.api.rate_limit import SlidingWindowRateLimiter
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.api.tools import ToolRegistry, build_prediction_tools
from busan_metro_congestion.config import PROJECT_ROOT, SAMPLES_DIR

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
SKILL_PATH = PROJECT_ROOT / "skills" / "busan-metro" / "SKILL.md"
FIXED_NOW = dt.datetime(2026, 11, 30, 19, 0, 0, tzinfo=KST)
TOKEN = "test-mcp-token"

TOOL_CALLS: list[tuple[str, dict[str, Any]]] = [
    ("get_model_info", {}),
    ("search_stations", {"query": "서면"}),
    ("list_stations", {"line_num": 4}),
    ("get_predictions", {"station_id": 119, "date": "2026-12-01", "hour": [8, 9]}),
    (
        "get_predictions_by_minute",
        {"station_id": 119, "date": "2026-12-01", "times": ["08:10", "24:00"]},
    ),
    ("get_calendar", {"date_from": "2026-12-01", "date_to": "2026-12-07"}),
]


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    target = tmp_path / "predictions.parquet"
    shutil.copyfile(SAMPLE_PATH, target)
    return target


def _registry(store: PredictionStore) -> ToolRegistry:
    return ToolRegistry(
        build_prediction_tools(
            stations=StationRepository(),
            store=store,
            calendar=CalendarRepository(),
            now_provider=lambda: FIXED_NOW,
        )
    )


def _run_with_client(
    store: PredictionStore, body: Callable[[Client, ToolRegistry], Awaitable[Any]]
) -> Any:
    registry = _registry(store)
    server = build_mcp_server(
        registry=registry, store=store, now_provider=lambda: FIXED_NOW
    )

    async def main() -> Any:
        async with Client(server) as client:
            return await body(client, registry)

    return anyio.run(main)


def test_tools_list_matches_registry_definitions(store_path: Path) -> None:
    async def body(client: Client, registry: ToolRegistry) -> None:
        listed = (await client.list_tools()).tools
        expected = registry.definitions()
        assert [t.name for t in listed] == [d.name for d in expected]
        for tool, definition in zip(listed, expected):
            assert tool.description == definition.description
            assert tool.input_schema == definition.input_schema
            assert tool.annotations.read_only_hint is True

    _run_with_client(PredictionStore(store_path), body)


@pytest.mark.parametrize(("name", "arguments"), TOOL_CALLS)
def test_tool_call_returns_registry_body(
    store_path: Path, name: str, arguments: dict[str, Any]
) -> None:
    async def body(client: Client, registry: ToolRegistry) -> None:
        expected = registry.execute(name, arguments)
        assert expected.status_code == 200
        result = await client.call_tool(name, arguments)
        assert result.is_error is False
        assert json.loads(result.content[0].text) == expected.body
        if isinstance(expected.body, dict):
            assert result.structured_content == expected.body
        else:
            assert result.structured_content == {"result": expected.body}

    _run_with_client(PredictionStore(store_path), body)


@pytest.mark.parametrize(
    ("name", "arguments", "status_code", "code"),
    [
        (
            "get_predictions",
            {"station_id": 119, "date": "2027-06-15"},
            422,
            "DATE_OUT_OF_RANGE",
        ),
        (
            "get_predictions",
            {"station_id": 999999, "date": "2026-12-01"},
            404,
            "STATION_NOT_FOUND",
        ),
        (
            "get_predictions_by_minute",
            {"station_id": 119, "date": "2026-12-01", "times": ["04:59"]},
            422,
            "INVALID_TIME",
        ),
        ("get_predictions", {"station_id": 119}, 422, "INVALID_REQUEST"),
        ("delete_predictions", {}, 403, "TOOL_NOT_ALLOWED"),
    ],
)
def test_tool_errors_become_is_error_results(
    store_path: Path,
    name: str,
    arguments: dict[str, Any],
    status_code: int,
    code: str,
) -> None:
    async def body(client: Client, registry: ToolRegistry) -> None:
        result = await client.call_tool(name, arguments)
        assert result.is_error is True
        payload = json.loads(result.content[0].text)
        assert payload["code"] == code
        assert payload["status_code"] == status_code
        assert payload["message"]
        assert result.structured_content == payload

    _run_with_client(PredictionStore(store_path), body)


def test_unready_store_reports_prediction_not_ready(tmp_path: Path) -> None:
    async def body(client: Client, registry: ToolRegistry) -> None:
        result = await client.call_tool(
            "get_predictions", {"station_id": 119, "date": "2026-12-01"}
        )
        assert result.is_error is True
        assert result.structured_content["code"] == "PREDICTION_NOT_READY"
        assert result.structured_content["status_code"] == 503
        with pytest.raises(MCPError) as excinfo:
            await client.read_resource(MODEL_INFO_URI)
        assert excinfo.value.data["code"] == "PREDICTION_NOT_READY"
        stations = await client.read_resource(STATIONS_URI)
        assert json.loads(stations.contents[0].text)

    _run_with_client(PredictionStore(tmp_path / "missing.parquet"), body)


def test_guide_prompt_has_skill_and_injected_runtime(store_path: Path) -> None:
    async def body(client: Client, registry: ToolRegistry) -> str:
        prompts = (await client.list_prompts()).prompts
        assert [p.name for p in prompts] == [GUIDE_PROMPT_NAME]
        result = await client.get_prompt(GUIDE_PROMPT_NAME)
        with pytest.raises(MCPError):
            await client.get_prompt("unknown-guide")
        return result.messages[0].content.text

    text = _run_with_client(PredictionStore(store_path), body)
    assert text.startswith(SKILL_PATH.read_text(encoding="utf-8"))
    assert "2026-11-30(월) 19:00:00+09:00" in text
    assert "`2026-12-01` ~ `2026-12-05`" in text
    assert "`get_predictions_by_minute`" in text


def test_resources_match_tool_bodies(store_path: Path) -> None:
    async def body(client: Client, registry: ToolRegistry) -> None:
        listed = (await client.list_resources()).resources
        assert sorted(str(r.uri) for r in listed) == sorted(
            [STATIONS_URI, MODEL_INFO_URI]
        )
        info = await client.read_resource(MODEL_INFO_URI)
        assert json.loads(info.contents[0].text) == (
            registry.execute("get_model_info", {}).body
        )
        stations = await client.read_resource(STATIONS_URI)
        assert json.loads(stations.contents[0].text) == (
            registry.execute("list_stations", {}).body
        )
        with pytest.raises(MCPError):
            await client.read_resource("busan-metro://unknown")

    _run_with_client(PredictionStore(store_path), body)


def _app(store_path: Path, tmp_path: Path, **kwargs: Any) -> Any:
    gpu_lock = tmp_path / ".gpu.lock"
    gpu_lock.write_text("training", encoding="utf-8")
    return create_app(
        predictions_path=store_path,
        gpu_lock_path=gpu_lock,
        now_provider=lambda: FIXED_NOW,
        web_dir=None,
        **kwargs,
    )


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": f"Bearer {TOKEN}x"},
    ],
)
def test_http_rejects_missing_or_wrong_token(
    store_path: Path, tmp_path: Path, headers: dict[str, str]
) -> None:
    client = TestClient(_app(store_path, tmp_path, mcp_token=TOKEN))
    response = client.post("/mcp", json={}, headers=headers)
    assert response.status_code == 401
    assert response.json()["code"] == "UNAUTHORIZED"
    assert response.headers["www-authenticate"].startswith("Bearer")
    assert TOKEN not in response.text


def test_http_rate_limit_counts_requests_per_client(
    store_path: Path, tmp_path: Path
) -> None:
    client = TestClient(
        _app(store_path, tmp_path, mcp_token=TOKEN, mcp_rate_limit_per_minute=2)
    )
    assert client.post("/mcp", json={}).status_code == 401
    assert client.post("/mcp", json={}).status_code == 401
    limited = client.post("/mcp", json={}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert limited.status_code == 429
    assert limited.json()["code"] == "RATE_LIMITED"
    assert int(limited.headers["retry-after"]) >= 1


def test_http_without_token_does_not_expose_mcp(
    store_path: Path, tmp_path: Path
) -> None:
    client = TestClient(_app(store_path, tmp_path, mcp_token=""))
    assert client.post("/mcp", json={}).status_code == 404
    with pytest.raises(ValueError, match=MCP_TOKEN_ENV):
        BearerTokenGuard(
            lambda scope, receive, send: None,
            token="  ",
            limiter=SlidingWindowRateLimiter(limit=0),
        )


def test_http_session_answers_during_model_update(
    store_path: Path, tmp_path: Path
) -> None:
    app = _app(store_path, tmp_path, mcp_token=TOKEN)
    expected = _registry(PredictionStore(store_path)).execute(*TOOL_CALLS[3]).body

    async def main() -> Any:
        async with app.router.lifespan_context(app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                base_url="http://testserver",
                headers={"Authorization": f"Bearer {TOKEN}"},
            ) as http_client:
                async with streamable_http_client(
                    "http://testserver/mcp", http_client=http_client
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        return await session.call_tool(*TOOL_CALLS[3])

    result = anyio.run(main)
    assert result.is_error is False
    assert json.loads(result.content[0].text) == expected

    chat = TestClient(app).post("/api/v1/chat", json={"message": "내일 서면역"})
    assert chat.status_code == 503
    assert chat.json()["code"] == "MODEL_UPDATING"


def test_stdio_console_entry_serves_tools(store_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "from busan_metro_congestion.api.mcp_server import cli_main; cli_main()",
            "--predictions",
            str(store_path),
        ],
        cwd=str(PROJECT_ROOT),
    )

    async def main() -> Any:
        async with Client(params) as client:
            names = [t.name for t in (await client.list_tools()).tools]
            info = await client.call_tool("get_model_info", {})
            return names, info

    names, info = anyio.run(main)
    assert "get_predictions_by_minute" in names
    assert info.is_error is False
    assert info.structured_content["available_from"] == "2026-12-01"


def test_env_settings_parse_and_fail_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MCP_TOKEN_ENV, "   ")
    assert mcp_token_from_env() is None
    monkeypatch.setenv(MCP_TOKEN_ENV, " abc ")
    assert mcp_token_from_env() == "abc"
    monkeypatch.setenv(MCP_RATE_LIMIT_ENV, "30")
    assert mcp_rate_limit_from_env() == 30
    monkeypatch.setenv(MCP_RATE_LIMIT_ENV, "many")
    with pytest.raises(ValueError, match=MCP_RATE_LIMIT_ENV):
        mcp_rate_limit_from_env()
