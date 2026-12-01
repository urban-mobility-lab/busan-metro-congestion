"""사전 추론 혼잡도 예측 결과 조회 REST API.

실행: `uv run uvicorn busan_metro_congestion.api.app:app`
문서: 서버 실행 후 `/docs` (Swagger UI), `/openapi.json`
명세: `docs/API_SPEC.md`
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, Query

from busan_metro_congestion.api.aui import (
    DEFAULT_SKILL_PATH,
    AuiChatService,
    ChatCompletionClient,
    query_station_predictions,
)
from busan_metro_congestion.api.errors import ApiError, register_error_handlers
from busan_metro_congestion.api.predictions import (
    DEFAULT_PREDICTIONS_PATH,
    PredictionStore,
)
from busan_metro_congestion.api.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
    SessionClearResponse,
    Station,
)
from busan_metro_congestion.api.stations import STATION_MASTER_PATH, StationRepository

VALID_LINE_NUMS = range(1, 5)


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
) -> FastAPI:
    stations = StationRepository(station_master_path)
    store = PredictionStore(predictions_path)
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
    return app


app = create_app()
