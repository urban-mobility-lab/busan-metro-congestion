"""사전 추론 혼잡도 예측 결과 조회 REST API.

실행: `uv run uvicorn busan_metro_congestion.api.app:app`
문서: 서버 실행 후 `/docs` (Swagger UI), `/openapi.json`
명세: `docs/API_SPEC.md`
WebUI: 서버 실행 후 `/ui/` (`web/` 정적 파일, `/`는 `/ui/`로 이동)
MCP: `BUSAN_METRO_MCP_TOKEN`을 설정하면 `/mcp` (Streamable HTTP, Bearer 토큰 필수)
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import os
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from busan_metro_congestion.api.aui import (
    DEFAULT_SKILL_PATH,
    GEMINI_BACKEND_ID,
    OLLAMA_BACKEND_ID,
    AuiChatService,
    ChatBackend,
    ChatCompletionClient,
    ollama_backend,
)
from busan_metro_congestion.api.baseline import BaselineProfileStore
from busan_metro_congestion.api.calendar import (
    CALENDAR_MASTER_PATH,
    CalendarRepository,
    validate_calendar_span,
)
from busan_metro_congestion.api.errors import ApiError, register_error_handlers
from busan_metro_congestion.api.llm_gemini import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_ENV,
    GeminiChatClient,
    load_gemini_api_key,
)
from busan_metro_congestion.api.mcp_server import (
    build_http_transport,
    build_mcp_server,
    mcp_rate_limit_from_env,
    mcp_token_from_env,
)
from busan_metro_congestion.api.network import query_network_predictions
from busan_metro_congestion.api.ops_status import read_ops_status
from busan_metro_congestion.api.predictions import (
    DEFAULT_PREDICTIONS_PATH,
    KST,
    PredictionStore,
    far_date_notice_days_from_env,
)
from busan_metro_congestion.api.rate_limit import (
    SlidingWindowRateLimiter,
    parse_exempt_networks,
)
from busan_metro_congestion.api.schemas import (
    CalendarDay,
    ChatBackendsResponse,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    MinutePredictionResponse,
    ModelInfo,
    NetworkPredictionResponse,
    OpsStatusResponse,
    PredictionResponse,
    SessionClearResponse,
    Station,
)
from busan_metro_congestion.api.stations import STATION_MASTER_PATH, StationRepository
from busan_metro_congestion.api.tools import (
    ToolRegistry,
    build_prediction_tools,
    query_minute_predictions,
    query_station_predictions,
)
from busan_metro_congestion.config import PROJECT_ROOT
from busan_metro_congestion.modeling.predict import DEFAULT_CHECKPOINT_DIR
from busan_metro_congestion.ops.orchestrator import (
    DEFAULT_METRICS_PATH,
    DEFAULT_OPS_DIR,
)

VALID_LINE_NUMS = range(1, 5)
DEFAULT_WEB_DIR = PROJECT_ROOT / "web"
WEBUI_MOUNT_PATH = "/ui"
MCP_HTTP_PATH = "/mcp"
DEFAULT_CORS_ORIGINS = ("https://urban-mobility-lab.github.io",)
DEFAULT_CHAT_RATE_LIMIT_PER_MINUTE = 6
DEFAULT_GEMINI_DAILY_LIMIT = 200
DEFAULT_GEMINI_RATE_LIMIT_PER_MINUTE = 10
CHAT_BACKEND_ENV = "AUI_LLM_BACKEND"


def _int_from_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name}는 정수여야 합니다. 받은 값: {raw!r}") from exc


def _gemini_backend(
    client: ChatCompletionClient | None, *, daily_limit: int, per_minute: int
) -> ChatBackend:
    return ChatBackend(
        id=GEMINI_BACKEND_ID,
        label="Gemini",
        model=client.model_name
        if client is not None
        else (os.getenv(GEMINI_MODEL_ENV) or DEFAULT_GEMINI_MODEL),
        client=client,
        uses_local_gpu=False,
        sends_to_external=True,
        quotas=(
            SlidingWindowRateLimiter(limit=per_minute, window_seconds=60.0),
            SlidingWindowRateLimiter(limit=daily_limit, window_seconds=86400.0),
        ),
    )


def _cors_origins_from_env() -> list[str]:
    raw = os.getenv("BUSAN_METRO_CORS_ORIGINS")
    if raw is None:
        return list(DEFAULT_CORS_ORIGINS)
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def _rate_limit_exempt_from_env() -> list[str]:
    return os.getenv("AUI_RATE_LIMIT_EXEMPT", "").split(",")


def _chat_rate_limit_from_env() -> int:
    raw = os.getenv("AUI_RATE_LIMIT_PER_MINUTE")
    if raw is None or not raw.strip():
        return DEFAULT_CHAT_RATE_LIMIT_PER_MINUTE
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"AUI_RATE_LIMIT_PER_MINUTE는 정수여야 합니다. 받은 값: {raw!r}"
        ) from exc


def _responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    return {status: {"model": ErrorResponse} for status in statuses}


def create_app(
    *,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    station_master_path: Path = STATION_MASTER_PATH,
    chat_backend: ChatCompletionClient | None = None,
    skill_path: Path = DEFAULT_SKILL_PATH,
    gpu_lock_path: Path | None = None,
    now_provider: Callable[[], dt.datetime] | None = None,
    calendar_path: Path = CALENDAR_MASTER_PATH,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    ops_dir: Path = DEFAULT_OPS_DIR,
    web_dir: Path | None = DEFAULT_WEB_DIR,
    cors_origins: Sequence[str] | None = None,
    chat_rate_limit_per_minute: int | None = None,
    chat_rate_limit_exempt: Sequence[str] | None = None,
    far_date_notice_days: int | None = None,
    mcp_token: str | None = None,
    mcp_rate_limit_per_minute: int | None = None,
    gemini_backend: ChatCompletionClient | None = None,
    default_chat_backend: str | None = None,
    gemini_daily_limit: int | None = None,
    gemini_rate_limit_per_minute: int | None = None,
) -> FastAPI:
    stations = StationRepository(station_master_path)
    store = PredictionStore(predictions_path)
    calendar = CalendarRepository(calendar_path)
    baselines = BaselineProfileStore(checkpoint_dir)
    resolved_now = now_provider or (lambda: dt.datetime.now(KST))
    notice_days = (
        far_date_notice_days
        if far_date_notice_days is not None
        else far_date_notice_days_from_env()
    )
    tool_registry = ToolRegistry(
        build_prediction_tools(
            stations=stations,
            store=store,
            calendar=calendar,
            now_provider=resolved_now,
            far_date_notice_days=notice_days,
        )
    )
    exempt_networks = parse_exempt_networks(
        chat_rate_limit_exempt
        if chat_rate_limit_exempt is not None
        else _rate_limit_exempt_from_env()
    )
    chat_limiter = SlidingWindowRateLimiter(
        limit=chat_rate_limit_per_minute
        if chat_rate_limit_per_minute is not None
        else _chat_rate_limit_from_env(),
        window_seconds=60.0,
        exempt_networks=exempt_networks,
    )
    allowed_origins = (
        list(cors_origins) if cors_origins is not None else _cors_origins_from_env()
    )
    if gemini_backend is None:
        gemini_key = load_gemini_api_key()
        gemini_backend = GeminiChatClient(api_key=gemini_key) if gemini_key else None
    aui_service = AuiChatService(
        stations=stations,
        store=store,
        backends=[
            ollama_backend(chat_backend),
            _gemini_backend(
                gemini_backend,
                daily_limit=gemini_daily_limit
                if gemini_daily_limit is not None
                else _int_from_env(
                    "AUI_GEMINI_DAILY_LIMIT", DEFAULT_GEMINI_DAILY_LIMIT
                ),
                per_minute=gemini_rate_limit_per_minute
                if gemini_rate_limit_per_minute is not None
                else _int_from_env(
                    "AUI_GEMINI_RATE_LIMIT_PER_MINUTE",
                    DEFAULT_GEMINI_RATE_LIMIT_PER_MINUTE,
                ),
            ),
        ],
        default_backend=default_chat_backend
        or os.getenv(CHAT_BACKEND_ENV, "").strip()
        or OLLAMA_BACKEND_ID,
        tool_executor=tool_registry,
        skill_path=skill_path,
        gpu_lock_path=gpu_lock_path,
        now_provider=resolved_now,
    )

    resolved_mcp_token = mcp_token if mcp_token is not None else mcp_token_from_env()
    mcp_transport = None
    if resolved_mcp_token:
        mcp_transport = build_http_transport(
            build_mcp_server(
                registry=tool_registry,
                store=store,
                now_provider=resolved_now,
                skill_path=skill_path,
            ),
            token=resolved_mcp_token,
            limiter=SlidingWindowRateLimiter(
                limit=mcp_rate_limit_per_minute
                if mcp_rate_limit_per_minute is not None
                else mcp_rate_limit_from_env(),
                window_seconds=60.0,
                exempt_networks=exempt_networks,
            ),
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if mcp_transport is None:
            yield
            return
        async with mcp_transport[1].run():
            yield

    app = FastAPI(
        lifespan=lifespan,
        title="부산 지하철 혼잡도 예측 결과 조회 및 자연어 AUI API",
        version="1",
        description=(
            "배치 추론이 사전 적재한 예측 결과에서 역·날짜·시간대별 예측 승객 수를 "
            "조회하고, 로컬 LLM(Ollama) 또는 Gemini API 기반 자연어 질의응답을 "
            "제공합니다. 시간은 KST입니다."
        ),
    )
    register_error_handlers(app)
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type"],
            max_age=600,
        )
    router = APIRouter(prefix="/api/v1")

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @router.get("/stations", response_model=list[Station], responses=_responses(422))
    def list_stations(
        line_num: Annotated[
            int | None, Query(description="호선 번호 1~4. 생략하면 전체")
        ] = None,
    ) -> list[Station]:
        if line_num is not None and line_num not in VALID_LINE_NUMS:
            raise ApiError(
                422,
                "INVALID_LINE",
                f"line_num은 1부터 4 사이여야 합니다. 받은 값: {line_num}",
            )
        return stations.all(line_num)

    @router.get("/model-info", response_model=ModelInfo, responses=_responses(503))
    def model_info() -> ModelInfo:
        return ModelInfo(**dataclasses.asdict(store.info()))

    @router.get(
        "/predictions",
        response_model=PredictionResponse,
        responses=_responses(404, 422, 503),
    )
    def predictions(
        station_id: Annotated[int, Query(description="역 번호")],
        date: Annotated[dt.date, Query(description="조회 운행일 (YYYY-MM-DD, KST)")],
        hour: Annotated[
            list[int] | None,
            Query(description="시간대 1~24, 반복 가능. 생략하면 1~24 전체"),
        ] = None,
    ) -> PredictionResponse:
        return query_station_predictions(
            stations=stations,
            store=store,
            station_id=station_id,
            date=date,
            hour=hour,
            far_date_notice_days=notice_days,
        )

    @router.get(
        "/predictions/minutely",
        response_model=MinutePredictionResponse,
        responses=_responses(404, 422, 503),
    )
    def minute_predictions(
        station_id: Annotated[int, Query(description="역 번호")],
        date: Annotated[dt.date, Query(description="조회 운행일 (YYYY-MM-DD, KST)")],
        time: Annotated[
            list[str] | None,
            Query(
                description="시각 HH:MM (05:00~24:00), 반복 가능. 있으면 step_minutes 무시"
            ),
        ] = None,
        step_minutes: Annotated[
            int | None,
            Query(description="time이 없을 때 슬롯 간격(분): 5, 10, 15, 30. 기본 10"),
        ] = None,
    ) -> MinutePredictionResponse:
        return query_minute_predictions(
            stations=stations,
            store=store,
            station_id=station_id,
            date=date,
            times=time,
            step_minutes=step_minutes,
            far_date_notice_days=notice_days,
        )

    @router.get(
        "/predictions/network",
        response_model=NetworkPredictionResponse,
        responses=_responses(422, 503),
    )
    def network_predictions(
        date: Annotated[dt.date, Query(description="조회 운행일 (YYYY-MM-DD, KST)")],
    ) -> NetworkPredictionResponse:
        return query_network_predictions(
            store=store,
            calendar=calendar,
            baselines=baselines,
            date=date,
            far_date_notice_days=notice_days,
        )

    @router.get(
        "/calendar", response_model=list[CalendarDay], responses=_responses(422)
    )
    def calendar_days(
        date_from: Annotated[dt.date, Query(description="시작일 (YYYY-MM-DD)")],
        date_to: Annotated[dt.date, Query(description="종료일 (YYYY-MM-DD, 포함)")],
    ) -> list[CalendarDay]:
        validate_calendar_span(date_from, date_to)
        return calendar.between(date_from, date_to)

    @router.get("/ops/status", response_model=OpsStatusResponse)
    def ops_status() -> OpsStatusResponse:
        return read_ops_status(
            metrics_path=metrics_path,
            checkpoint_dir=checkpoint_dir,
            ops_dir=ops_dir,
            gpu_lock_path=aui_service.gpu_lock_path,
        )

    @router.post(
        "/chat",
        response_model=ChatResponse,
        responses=_responses(422, 429, 503),
    )
    def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
        client_ip = http_request.client.host if http_request.client else "unknown"
        retry_after = chat_limiter.acquire(client_ip)
        if retry_after is not None:
            raise ApiError(
                429,
                "RATE_LIMITED",
                f"질문이 너무 잦습니다. {retry_after}초 후 다시 시도해 주세요. "
                f"(1분에 {chat_limiter.limit}회까지)",
                headers={"Retry-After": str(retry_after)},
            )
        return aui_service.ask(
            message=request.message,
            session_id=request.session_id,
            backend=request.backend,
        )

    @router.get("/chat/backends", response_model=ChatBackendsResponse)
    def chat_backends() -> ChatBackendsResponse:
        return ChatBackendsResponse(
            default=aui_service.default_backend,
            backends=aui_service.backend_infos(),
        )

    @router.delete(
        "/chat/{session_id}",
        response_model=SessionClearResponse,
    )
    def clear_chat_session(session_id: str) -> SessionClearResponse:
        cleared = aui_service.clear_session(session_id)
        return SessionClearResponse(session_id=session_id, cleared=cleared)

    app.include_router(router)
    if mcp_transport is not None:
        app.add_route(MCP_HTTP_PATH, mcp_transport[0], include_in_schema=False)

    if web_dir is not None and Path(web_dir).is_dir():

        @app.get("/", include_in_schema=False)
        def webui_root() -> RedirectResponse:
            return RedirectResponse(f"{WEBUI_MOUNT_PATH}/")

        app.mount(
            WEBUI_MOUNT_PATH,
            StaticFiles(directory=web_dir, html=True),
            name="webui",
        )
    return app


app = create_app()
