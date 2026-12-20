"""도구 계층 응답속도 비교: 직접 호출 vs MCP(stdio·Streamable HTTP) vs 기존 REST.

LLM 없이 "도구 호출 1회가 LLM에 넘길 문자열을 받기까지" 걸리는 시간만 잰다.
- direct    : 같은 프로세스에서 ToolRegistry.execute + json.dumps (지금 AUI 방식)
- mcp_stdio : 서브프로세스 MCP 서버, stdio JSON-RPC
- mcp_http_sse / mcp_http_json : 별도 프로세스 MCP 서버, Streamable HTTP (SSE 응답 / JSON 응답)
- rest_http : 기존 FastAPI /api/v1 (참고: MCP 프로토콜 없이 HTTP만 거칠 때)

실행:
  uv run --with mcp python scratch/mcp-aui-integration/bench/run_bench.py \
      --predictions <parquet> --date 2026-12-01 --label sample --out <json>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from busan_metro_congestion.config import PROJECT_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_server import build_registry, tool_message  # noqa: E402

SERVER = Path(__file__).resolve().parent / "mcp_server.py"


def scenarios(date: dt.date) -> list[dict[str, Any]]:
    d = date.isoformat()
    d_to = (date + dt.timedelta(days=29)).isoformat()
    return [
        {"id": "model_info", "tool": "get_model_info", "args": {}, "rest": ("/model-info", {})},
        {"id": "search_stations", "tool": "search_stations", "args": {"query": "서면"}, "rest": None},
        {
            "id": "pred_1hour",
            "tool": "get_predictions",
            "args": {"station_id": 119, "date": d, "hour": [8]},
            "rest": ("/predictions", {"station_id": 119, "date": d, "hour": 8}),
        },
        {
            "id": "pred_day",
            "tool": "get_predictions",
            "args": {"station_id": 119, "date": d},
            "rest": ("/predictions", {"station_id": 119, "date": d}),
        },
        {
            "id": "minute_10m_day",
            "tool": "get_predictions_by_minute",
            "args": {"station_id": 119, "date": d},
            "rest": ("/predictions/minutely", {"station_id": 119, "date": d}),
        },
        {
            "id": "calendar_30d",
            "tool": "get_calendar",
            "args": {"date_from": d, "date_to": d_to},
            "rest": ("/calendar", {"date_from": d, "date_to": d_to}),
        },
    ]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, timeout: float = 60.0) -> float:
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return time.perf_counter() - start
        except OSError:
            time.sleep(0.02)
    raise TimeoutError(f"port {port} not ready")


@contextmanager
def background(cmd: list[str]):
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def stats_ms(samples_ns: list[int]) -> dict[str, float]:
    ms = sorted(s / 1e6 for s in samples_ns)
    q = statistics.quantiles(ms, n=100)
    return {
        "n": len(ms),
        "p50": round(statistics.median(ms), 3),
        "p95": round(q[94], 3),
        "mean": round(statistics.fmean(ms), 3),
        "min": round(ms[0], 3),
    }


def text_of(result: Any) -> str:
    return "".join(c.text for c in result.content if getattr(c, "type", "") == "text")


async def time_async(fn: Callable[[], Awaitable[str]], warmup: int, n: int) -> tuple[list[int], str]:
    out = ""
    for _ in range(warmup):
        out = await fn()
    samples = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        out = await fn()
        samples.append(time.perf_counter_ns() - t0)
    return samples, out


def time_sync(fn: Callable[[], str], warmup: int, n: int) -> tuple[list[int], str]:
    out = ""
    for _ in range(warmup):
        out = fn()
    samples = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        out = fn()
        samples.append(time.perf_counter_ns() - t0)
    return samples, out


async def bench_session(session: ClientSession, scs, warmup, n) -> dict[str, Any]:
    res = {}
    for sc in scs:
        async def call(sc=sc) -> str:
            return text_of(await session.call_tool(sc["tool"], sc["args"]))

        samples, out = await time_async(call, warmup, n)
        res[sc["id"]] = {"stats": stats_ms(samples), "bytes": len(out.encode()), "_out": out}
    return res


async def stdio_cold(predictions: Path, repeats: int) -> list[dict[str, float]]:
    """호스트가 서버를 띄우는 순간부터: 프로세스 시작 → initialize → tools/list → 첫 pred_day 호출."""
    rows = []
    for _ in range(repeats):
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER), "--predictions", str(predictions), "stdio"],
            cwd=str(PROJECT_ROOT),
            env=dict(os.environ),
        )
        t0 = time.perf_counter()
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            t_init = time.perf_counter()
            await session.list_tools()
            t_list = time.perf_counter()
            await session.call_tool("get_model_info", {})
            t_first = time.perf_counter()
        rows.append(
            {
                "initialize_s": round(t_init - t0, 3),
                "list_tools_s": round(t_list - t_init, 3),
                "first_call_store_load_s": round(t_first - t_list, 3),
                "total_s": round(t_first - t0, 3),
            }
        )
    return rows


async def http_connect_cold(url: str, repeats: int) -> list[dict[str, float]]:
    """서버는 이미 떠 있고 저장소도 적재된 상태에서 새 클라이언트 세션 연결 비용."""
    rows = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        async with streamable_http_client(url) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            t_init = time.perf_counter()
            await session.list_tools()
            t_list = time.perf_counter()
        rows.append({"initialize_s": round(t_init - t0, 4), "list_tools_s": round(t_list - t_init, 4)})
    return rows


async def run_mcp(args, scs) -> dict[str, Any]:
    results: dict[str, Any] = {}

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER), "--predictions", str(args.predictions), "stdio"],
        cwd=str(PROJECT_ROOT),
        env=dict(os.environ),
    )
    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        results["mcp_stdio"] = await bench_session(session, scs, args.warmup, args.n)
    results["_cold_mcp_stdio"] = await stdio_cold(args.predictions, args.cold_repeats)

    for arm, flag in (("mcp_http_sse", []), ("mcp_http_json", ["--json-response"])):
        port = free_port()
        cmd = [sys.executable, str(SERVER), "--predictions", str(args.predictions), "http", "--port", str(port), *flag]
        with background(cmd):
            wait_port(port)
            url = f"http://127.0.0.1:{port}/mcp"
            async with AsyncExitStack() as stack:
                read, write = await stack.enter_async_context(streamable_http_client(url))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                results[arm] = await bench_session(session, scs, args.warmup, args.n)
            results[f"_cold_{arm}_connect"] = await http_connect_cold(url, args.cold_repeats)
    return results


def run_direct(args, scs) -> dict[str, Any]:
    registry = build_registry(args.predictions)
    res = {}
    for sc in scs:
        samples, out = time_sync(lambda sc=sc: tool_message(registry, sc["tool"], sc["args"]), args.warmup, args.n)
        res[sc["id"]] = {"stats": stats_ms(samples), "bytes": len(out.encode()), "_out": out}
    cold = []
    for _ in range(args.cold_repeats):
        t0 = time.perf_counter()
        fresh = build_registry(args.predictions)
        tool_message(fresh, "get_model_info", {})
        cold.append({"first_call_store_load_s": round(time.perf_counter() - t0, 3)})
    return {"direct": res, "_cold_direct": cold}


def run_rest(args, scs) -> dict[str, Any]:
    port = free_port()
    launcher = (
        "import sys, uvicorn; from pathlib import Path;"
        "from busan_metro_congestion.api.app import create_app;"
        "uvicorn.run(create_app(predictions_path=Path(sys.argv[1]), gpu_lock_path=Path(sys.argv[2])),"
        " host='127.0.0.1', port=int(sys.argv[3]), log_level='warning')"
    )
    lock = Path(args.out).with_suffix(".nolock")
    res = {}
    with background([sys.executable, "-c", launcher, str(args.predictions), str(lock), str(port)]):
        wait_port(port)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/v1") as client:
            for sc in scs:
                if sc["rest"] is None:
                    continue
                path, params = sc["rest"]

                def call(path=path, params=params) -> str:
                    r = client.get(path, params=params)
                    r.raise_for_status()
                    return r.text

                samples, out = time_sync(call, args.warmup, args.n)
                res[sc["id"]] = {"stats": stats_ms(samples), "bytes": len(out.encode())}
    return {"rest_http": res}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--date", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--cold-repeats", type=int, default=5)
    args = parser.parse_args()
    args.predictions = args.predictions.resolve()
    scs = scenarios(args.date)

    results: dict[str, Any] = {}
    results.update(run_direct(args, scs))
    results.update(anyio.run(run_mcp, args, scs))
    results.update(run_rest(args, scs))

    # 같은 입력이면 MCP가 돌려준 문자열이 직접 호출 문자열과 같아야 한다
    parity = {}
    for arm in ("mcp_stdio", "mcp_http_sse", "mcp_http_json"):
        parity[arm] = all(results[arm][sc["id"]]["_out"] == results["direct"][sc["id"]]["_out"] for sc in scs)
    for arm in ("direct", "mcp_stdio", "mcp_http_sse", "mcp_http_json"):
        for v in results[arm].values():
            v.pop("_out", None)

    import importlib.metadata as md

    report = {
        "label": args.label,
        "predictions": args.predictions.name,
        "date": args.date.isoformat(),
        "warmup": args.warmup,
        "n": args.n,
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "mcp": md.version("mcp"),
            "fastapi": md.version("fastapi"),
            "polars": md.version("polars"),
        },
        "parity_with_direct": parity,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"parity": parity, "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
