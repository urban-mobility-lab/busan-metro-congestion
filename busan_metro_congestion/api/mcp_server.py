"""사전 예측 결과 조회 도구를 개인 AI 비서에 노출하는 MCP 서버.

자연어 AUI와 같은 `ToolRegistry`의 이름·설명·입력 스키마(JSON Schema)를 그대로 MCP 도구로
내보낸다. 예측 조회는 GPU를 쓰지 않으므로 모델 갱신 중(`.gpu.lock`)에도 응답한다.

- stdio: `uv run busan-metro-mcp` (같은 PC의 비서가 하위 프로세스로 실행)
- Streamable HTTP: `api/app.py`의 `/mcp` (Bearer 토큰 필수, `docs/API_SPEC.md` MCP 절)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hmac
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import (
    StreamableHTTPASGIApp,
    StreamableHTTPSessionManager,
)
from mcp.shared.exceptions import MCPError
from starlette.types import ASGIApp, Receive, Scope, Send

from busan_metro_congestion.api.calendar import CALENDAR_MASTER_PATH, CalendarRepository
from busan_metro_congestion.api.predictions import (
    DEFAULT_PREDICTIONS_PATH,
    KST,
    PredictionStore,
    far_date_notice_days_from_env,
)
from busan_metro_congestion.api.prompting import build_runtime_addendum
from busan_metro_congestion.api.rate_limit import SlidingWindowRateLimiter
from busan_metro_congestion.api.stations import STATION_MASTER_PATH, StationRepository
from busan_metro_congestion.api.tools import (
    ToolRegistry,
    ToolResult,
    build_prediction_tools,
)
from busan_metro_congestion.config import PROJECT_ROOT

SERVER_NAME = "busan-metro"
SERVER_VERSION = "1"
GUIDE_PROMPT_NAME = "busan-metro-guide"
STATIONS_URI = "busan-metro://stations"
MODEL_INFO_URI = "busan-metro://model-info"
DEFAULT_SKILL_PATH = PROJECT_ROOT / "skills" / "busan-metro" / "SKILL.md"
MCP_TOKEN_ENV = "BUSAN_METRO_MCP_TOKEN"
MCP_RATE_LIMIT_ENV = "BUSAN_METRO_MCP_RATE_LIMIT_PER_MINUTE"
DEFAULT_MCP_RATE_LIMIT_PER_MINUTE = 60

_SERVER_INSTRUCTIONS = (
    "부산 도시철도 1~4호선 역의 시간대별 예측 승객 수(시간당 승차+하차 합계)를 "
    "사전 예측 결과에서 읽기 전용으로 조회한다. 답변 규칙과 현재 날짜·예측 가능 기간은 "
    f"`{GUIDE_PROMPT_NAME}` 프롬프트에 있다."
)

_RESOURCES = {
    STATIONS_URI: ("stations", "부산 도시철도 1~4호선 역 목록", "list_stations"),
    MODEL_INFO_URI: (
        "model-info",
        "최신 예측 모델 버전, 생성 시각, 예측 가능 기간",
        "get_model_info",
    ),
}


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def to_call_tool_result(result: ToolResult) -> types.CallToolResult:
    """레지스트리 실행 결과를 MCP 도구 결과로 바꾼다.

    성공하면 본문을 그대로(객체가 아니면 `{"result": 본문}`) 구조화 결과로, 같은 본문을
    JSON 텍스트로 함께 돌려준다. 실패하면 `isError`와 `{code, message, status_code}`를 돌려준다.
    """
    if result.status_code >= 400:
        payload = {**result.body, "status_code": result.status_code}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=_json_text(payload))],
            structured_content=payload,
            is_error=True,
        )
    structured = (
        result.body if isinstance(result.body, dict) else {"result": result.body}
    )
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=_json_text(result.body))],
        structured_content=structured,
        is_error=False,
    )


def build_mcp_server(
    *,
    registry: ToolRegistry,
    store: PredictionStore,
    now_provider: Callable[[], dt.datetime],
    skill_path: Path = DEFAULT_SKILL_PATH,
) -> Server:
    """레지스트리 도구, 안내 프롬프트, 역 목록·model-info 리소스를 제공하는 MCP 서버."""
    skill_text = Path(skill_path).read_text(encoding="utf-8")
    tools = [
        types.Tool(
            name=d.name,
            description=d.description,
            input_schema=d.input_schema,
            annotations=types.ToolAnnotations(
                read_only_hint=True, destructive_hint=False, open_world_hint=False
            ),
        )
        for d in registry.definitions()
    ]
    guide = types.Prompt(
        name=GUIDE_PROMPT_NAME,
        description=(
            "부산 도시철도 예측 조회 답변 규칙(Skill)과 현재 KST 날짜·가까운 날짜 달력표·"
            "예측 가능 기간·도구 사용 규칙"
        ),
    )
    resources = [
        types.Resource(
            uri=uri, name=name, description=description, mime_type="application/json"
        )
        for uri, (name, description, _) in _RESOURCES.items()
    ]

    async def on_list_tools(
        ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(
        ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        arguments = dict(params.arguments or {})
        result = await anyio.to_thread.run_sync(
            registry.execute, params.name, arguments
        )
        return to_call_tool_result(result)

    async def on_list_prompts(
        ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=[guide])

    async def on_get_prompt(
        ctx: Any, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        if params.name != GUIDE_PROMPT_NAME:
            raise MCPError(
                types.INVALID_PARAMS, f"알 수 없는 프롬프트입니다: {params.name}"
            )
        text = skill_text + build_runtime_addendum(
            now=now_provider(), store=store, tool_names=sorted(registry.names)
        )
        return types.GetPromptResult(
            description=guide.description,
            messages=[
                types.PromptMessage(
                    role="user", content=types.TextContent(type="text", text=text)
                )
            ],
        )

    async def on_list_resources(
        ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=resources)

    async def on_read_resource(
        ctx: Any, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        uri = str(params.uri)
        entry = _RESOURCES.get(uri)
        if entry is None:
            raise MCPError(types.INVALID_PARAMS, f"알 수 없는 리소스입니다: {uri}")
        result = await anyio.to_thread.run_sync(registry.execute, entry[2], {})
        if result.status_code >= 400:
            raise MCPError(
                types.INTERNAL_ERROR,
                result.body["message"],
                {**result.body, "status_code": result.status_code},
            )
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=uri, mime_type="application/json", text=_json_text(result.body)
                )
            ]
        )

    return Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        instructions=_SERVER_INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        on_list_prompts=on_list_prompts,
        on_get_prompt=on_get_prompt,
        on_list_resources=on_list_resources,
        on_read_resource=on_read_resource,
    )


def mcp_token_from_env() -> str | None:
    """원격 MCP Bearer 토큰. 없거나 공백이면 `None`(HTTP 노출 안 함)."""
    raw = os.getenv(MCP_TOKEN_ENV)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def mcp_rate_limit_from_env() -> int:
    raw = os.getenv(MCP_RATE_LIMIT_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_MCP_RATE_LIMIT_PER_MINUTE
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{MCP_RATE_LIMIT_ENV}는 정수여야 합니다. 받은 값: {raw!r}"
        ) from exc


async def _send_json_error(
    send: Send,
    status_code: int,
    code: str,
    message: str,
    headers: Sequence[tuple[str, str]] = (),
) -> None:
    body = _json_text({"code": code, "message": message}).encode("utf-8")
    raw_headers = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode("ascii")),
        *((k.encode("latin-1"), v.encode("latin-1")) for k, v in headers),
    ]
    await send(
        {"type": "http.response.start", "status": status_code, "headers": raw_headers}
    )
    await send({"type": "http.response.body", "body": body})


class BearerTokenGuard:
    """IP별 요청 제한과 Bearer 토큰 검사를 통과한 요청만 MCP 앱으로 넘기는 ASGI 래퍼.

    요청 제한을 먼저 검사해 토큰 대입 시도도 제한한다. 토큰 값은 응답·로그에 남기지 않는다.
    """

    def __init__(
        self, app: ASGIApp, *, token: str, limiter: SlidingWindowRateLimiter
    ) -> None:
        if not token or not token.strip():
            raise ValueError(
                f"원격 MCP에는 Bearer 토큰이 필요합니다. {MCP_TOKEN_ENV}를 설정하세요."
            )
        self._app = app
        self._token = token.strip().encode("utf-8")
        self._limiter = limiter

    def _authorized(self, scope: Scope) -> bool:
        for name, value in scope.get("headers", []):
            if name.lower() != b"authorization":
                continue
            scheme, _, credentials = value.partition(b" ")
            if scheme.lower() != b"bearer":
                return False
            return hmac.compare_digest(credentials.strip(), self._token)
        return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        client = scope.get("client")
        retry_after = self._limiter.acquire(client[0] if client else "unknown")
        if retry_after is not None:
            await _send_json_error(
                send,
                429,
                "RATE_LIMITED",
                f"요청이 너무 잦습니다. {retry_after}초 후 다시 시도해 주세요. "
                f"(1분에 {self._limiter.limit}회까지)",
                [("retry-after", str(retry_after))],
            )
            return
        if not self._authorized(scope):
            await _send_json_error(
                send,
                401,
                "UNAUTHORIZED",
                "MCP 접근 토큰이 없거나 올바르지 않습니다.",
                [("www-authenticate", 'Bearer realm="busan-metro-mcp"')],
            )
            return
        await self._app(scope, receive, send)


def build_http_transport(
    server: Server, *, token: str, limiter: SlidingWindowRateLimiter
) -> tuple[BearerTokenGuard, StreamableHTTPSessionManager]:
    """Streamable HTTP(JSON 응답) ASGI 앱과, 앱 수명 동안 실행할 세션 관리자를 만든다."""
    manager = StreamableHTTPSessionManager(app=server, json_response=True)
    guarded = BearerTokenGuard(
        StreamableHTTPASGIApp(manager), token=token, limiter=limiter
    )
    return guarded, manager


async def _run_stdio(server: Server) -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def cli_main(argv: Sequence[str] | None = None) -> None:
    """`busan-metro-mcp`: stdio MCP 서버 실행 (원격 HTTP는 API 서버의 `/mcp`)."""
    parser = argparse.ArgumentParser(
        prog="busan-metro-mcp",
        description="부산 도시철도 예측 조회 MCP 서버 (stdio)",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help="예측 저장소 Parquet 경로 (기본: 운영 예측 파일)",
    )
    args = parser.parse_args(argv)
    now_provider = lambda: dt.datetime.now(KST)  # noqa: E731
    store = PredictionStore(args.predictions)
    registry = ToolRegistry(
        build_prediction_tools(
            stations=StationRepository(STATION_MASTER_PATH),
            store=store,
            calendar=CalendarRepository(CALENDAR_MASTER_PATH),
            now_provider=now_provider,
            far_date_notice_days=far_date_notice_days_from_env(),
        )
    )
    server = build_mcp_server(registry=registry, store=store, now_provider=now_provider)
    anyio.run(_run_stdio, server)
