"""사전 추론 혼잡도 예측 결과 조회 REST API.

실행: `uv run uvicorn busan_metro_congestion.api.app:app`
문서: 서버 실행 후 `/docs` (Swagger UI), `/openapi.json`
명세: `docs/API_SPEC.md`
WebUI: 서버 실행 후 `/ui/` (`web/` 정적 파일, `/`는 `/ui/`로 이동)
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, Query
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from busan_metro_congestion.api.aui import (
    DEFAULT_SKILL_PATH,
    AuiChatService,
    ChatCompletionClient,
    query_station_predictions,
)
from busan_metro_congestion.api.baseline import BaselineProfileStore
from busan_metro_congestion.api.calendar import (
    CALENDAR_MASTER_PATH,
    MAX_CALENDAR_SPAN_DAYS,
    CalendarRepository,
)
from busan_metro_congestion.api.errors import ApiError, register_error_handlers
from busan_metro_congestion.api.network import query_network_predictions
from busan_metro_congestion.api.ops_status import read_ops_status
from busan_metro_congestion.api.predictions import (
    DEFAULT_PREDICTIONS_PATH,
    PredictionStore,
)
from busan_metro_congestion.api.schemas import (
    CalendarDay,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    NetworkPredictionResponse,
    OpsStatusResponse,
    PredictionResponse,
    SessionClearResponse,
    Station,
)
from busan_metro_congestion.api.stations import STATION_MASTER_PATH, StationRepository
from busan_metro_congestion.config import PROJECT_ROOT
from busan_metro_congestion.modeling.predict import DEFAULT_CHECKPOINT_DIR
from busan_metro_congestion.ops.orchestrator import (
    DEFAULT_METRICS_PATH,
    DEFAULT_OPS_DIR,
)

VALID_LINE_NUMS = range(1, 5)
DEFAULT_WEB_DIR = PROJECT_ROOT / "web"
WEBUI_MOUNT_PATH = "/ui"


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
) -> FastAPI:
    stations = StationRepository(station_master_path)
    store = PredictionStore(predictions_path)
    calendar = CalendarRepository(calendar_path)
    baselines = BaselineProfileStore(checkpoint_dir)
    aui_service = AuiChatService(
        stations=stations,
        store=store,
        llm_client=chat_backend,
        skill_path=skill_path,
        gpu_lock_path=gpu_lock_path,
        now_provider=now_provider,
    )

    app = FastAPI(
        title="부산 지하철 혼잡도 예측 결과 조회 및 자연어 AUI API",
        version="1",
        description=(
            "배치 추론이 사전 적재한 예측 결과에서 역·날짜·시간대별 예측 승객 수를 "
            "조회하고, 로컬 LLM(Ollama) 기반 자연어 질의응답을 제공합니다. 시간은 KST입니다."
        ),
    )
    register_error_handlers(app)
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
            store=store, calendar=calendar, baselines=baselines, date=date
        )

    @router.get(
        "/calendar", response_model=list[CalendarDay], responses=_responses(422)
    )
    def calendar_days(
        date_from: Annotated[dt.date, Query(description="시작일 (YYYY-MM-DD)")],
        date_to: Annotated[dt.date, Query(description="종료일 (YYYY-MM-DD, 포함)")],
    ) -> list[CalendarDay]:
        span = (date_to - date_from).days
        if span < 0 or span >= MAX_CALENDAR_SPAN_DAYS:
            raise ApiError(
                422,
                "INVALID_DATE_RANGE",
                "date_to는 date_from 이후여야 하며 조회 기간은 "
                f"최대 {MAX_CALENDAR_SPAN_DAYS}일입니다.",
            )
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
        responses=_responses(422, 503),
    )
    def chat(request: ChatRequest) -> ChatResponse:
        return aui_service.ask(
            message=request.message,
            session_id=request.session_id,
        )

    @router.delete(
        "/chat/{session_id}",
        response_model=SessionClearResponse,
    )
    def clear_chat_session(session_id: str) -> SessionClearResponse:
        cleared = aui_service.clear_session(session_id)
        return SessionClearResponse(session_id=session_id, cleared=cleared)

    app.include_router(router)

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
