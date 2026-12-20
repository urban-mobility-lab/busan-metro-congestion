"""벤치마크용 시험 MCP 서버: AUI와 같은 `ToolRegistry`를 그대로 MCP 도구로 노출한다.

도구 결과는 AUI가 LLM에 넘기는 도구 메시지와 같은 문자열
(`json.dumps(ToolResult.to_payload(), ensure_ascii=False)`)을 TextContent로 돌려준다.

실행 (mcp는 프로젝트 의존성에 넣지 않고 임시 설치):
  uv run --with mcp python scratch/mcp-aui-integration/bench/mcp_server.py --predictions P stdio
  uv run --with mcp python scratch/mcp-aui-integration/bench/mcp_server.py --predictions P http --port 8765
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server

from busan_metro_congestion.api.calendar import CalendarRepository
from busan_metro_congestion.api.predictions import KST, PredictionStore
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.api.tools import ToolRegistry, build_prediction_tools


def tool_message(registry: ToolRegistry, name: str, arguments: dict) -> str:
    """AUI(`aui.py`)가 LLM 도구 메시지로 넣는 문자열과 같은 형식."""
    return json.dumps(registry.execute(name, arguments).to_payload(), ensure_ascii=False)


def build_registry(predictions: Path) -> ToolRegistry:
    return ToolRegistry(
        build_prediction_tools(
            stations=StationRepository(),
            store=PredictionStore(predictions),
            calendar=CalendarRepository(),
            now_provider=lambda: dt.datetime.now(KST),
        )
    )


def build_server(registry: ToolRegistry) -> Server:
    tools = [
        types.Tool(name=d.name, description=d.description, inputSchema=d.input_schema)
        for d in registry.definitions()
    ]

    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        result = registry.execute(params.name, dict(params.arguments or {}))
        text = json.dumps(result.to_payload(), ensure_ascii=False)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            isError=result.status_code >= 400,
        )

    return Server(
        "busan-metro-bench",
        version="0.0.0",
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def run_stdio(server: Server) -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("transport", choices=["stdio", "http"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--json-response", action="store_true", help="SSE 대신 JSON 응답")
    args = parser.parse_args()
    server = build_server(build_registry(args.predictions))
    if args.transport == "stdio":
        anyio.run(run_stdio, server)
    else:
        import uvicorn

        app = server.streamable_http_app(json_response=args.json_response)
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
