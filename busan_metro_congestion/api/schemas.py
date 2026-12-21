"""API 요청/응답 스키마."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Station(BaseModel):
    station_id: int = Field(description="역 번호")
    station_name: str = Field(description="역 이름")
    line_num: int = Field(description="호선 번호 (1~4)")
    lat: float = Field(description="위도 (WGS84)")
    lng: float = Field(description="경도 (WGS84)")


class HourlyPrediction(BaseModel):
    hour: int = Field(
        ge=1,
        le=24,
        description="시간대 (KST). 8은 08~09시, 24는 다음 날 00~01시",
    )
    target_datetime: dt.datetime = Field(
        description="시간대 시작 시각 (KST, 24시는 익일 00:00)"
    )
    predicted_passengers: float = Field(ge=0, description="예측 승객 수")


class PredictionResponse(Station):
    date: dt.date = Field(description="조회 운행일 (KST)")
    model_version: str = Field(description="모델 버전")
    generated_at: dt.datetime = Field(description="배치 생성 시각 (KST)")
    lead_days: int = Field(
        description="예측 거리: 운행일 - 배치 생성일 (KST 날짜 기준 일수)"
    )
    far_date_notice: bool = Field(
        description=(
            "예측 거리가 안내 기준 일수 이상이면 true. "
            "먼 날짜 예측은 가까운 날짜보다 정확도가 낮을 수 있음을 안내한다"
        )
    )
    predictions: list[HourlyPrediction]


class MinuteSlot(BaseModel):
    time: str = Field(description="시각 HH:MM (KST). 24:00은 다음 날 00:00")
    target_datetime: dt.datetime = Field(description="시각 (KST)")
    value: int = Field(
        ge=0,
        description="그 시각 무렵의 시간당 환산 승객 수 (그 몇 분 동안의 인원이 아님)",
    )
    is_interpolated: bool = Field(
        description="보간값이면 true. 매시 30분은 시간대 예측값과 같아 false"
    )
    source_hours: list[int] = Field(description="보간에 쓰인 시간대 (1~24)")


class MinuteSlotValue(BaseModel):
    time: str = Field(description="시각 HH:MM (KST)")
    value: int = Field(ge=0, description="시간당 환산 승객 수")


class MinuteSummary(BaseModel):
    count: int = Field(description="슬롯 수")
    peak_slot: MinuteSlotValue = Field(
        description="값이 가장 큰 슬롯 (같으면 이른 시각)"
    )
    quiet_top3_slots_06_22: list[MinuteSlotValue] | None = Field(
        description=(
            "06:00~21:59 슬롯 중 값이 작은 3개. "
            "간격(step_minutes) 조회일 때만 제공하고 특정 시각(times) 조회는 null"
        )
    )


class MinutePredictionResponse(Station):
    date: dt.date = Field(description="조회 운행일 (KST)")
    model_version: str = Field(description="모델 버전")
    generated_at: dt.datetime = Field(description="배치 생성 시각 (KST)")
    lead_days: int = Field(
        description="예측 거리: 운행일 - 배치 생성일 (KST 날짜 기준 일수)"
    )
    far_date_notice: bool = Field(description="먼 날짜 안내 여부")
    method: Literal["pchip"] = Field(description="보간 방법 (단조 3차 Hermite)")
    anchor: Literal["hour_center"] = Field(
        description="시간대 h의 예측값을 h:30에 두고 보간"
    )
    basis: Literal["hourly_rate"] = Field(description="값의 의미: 시간당 환산 인원")
    step_minutes: int | None = Field(
        description="슬롯 간격(분). 특정 시각(times) 조회면 null"
    )
    slots: list[MinuteSlot]
    summary: MinuteSummary


class ModelInfo(BaseModel):
    model_version: str = Field(description="모델 버전")
    generated_at: dt.datetime = Field(description="배치 생성 시각 (KST)")
    available_from: dt.date = Field(description="예측 가능 기간 시작일")
    available_to: dt.date = Field(description="예측 가능 기간 종료일")
    station_count: int = Field(description="저장소의 고유 역 수")
    row_count: int = Field(description="저장소 전체 행 수")


class HealthResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    code: str = Field(description="오류 코드")
    message: str = Field(description="사용자에게 보여줄 한국어 메시지")


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=1000,
        description="사용자 자연어 질문 (예: '내일 서면역 8시 몇 명?')",
    )
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="멀티턴 대화를 이어가기 위한 세션 ID. 생략 시 서버가 새로 발급",
    )
    backend: Literal["ollama", "gemini"] | None = Field(
        default=None,
        description="응답 생성 백엔드. 생략 시 서버 기본값(`AUI_LLM_BACKEND`)",
    )

    @field_validator("message")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("질문 내용은 비어 있을 수 없습니다.")
        return stripped


class ChatToolTrace(BaseModel):
    tool: str = Field(description="호출된 읽기 전용 도구 이름")
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="도구 호출 인자"
    )
    status_code: int = Field(description="도구 실행 HTTP 동등 상태 코드")


class ChatResponse(BaseModel):
    session_id: str = Field(description="세션 ID (후속 질문 시 동일 값 전달)")
    answer: str = Field(description="한국어 자연어 답변")
    model: str = Field(description="응답 생성에 사용된 LLM 모델명")
    backend: str = Field(description="응답 생성에 사용된 백엔드 (`ollama`, `gemini`)")
    elapsed_ms: int = Field(ge=0, description="질의응답 총 소요 시간 (밀리초)")
    tool_calls: list[ChatToolTrace] = Field(
        default_factory=list, description="이번 턴에 실행된 읽기 전용 도구 호출 기록"
    )


class ChatBackendInfo(BaseModel):
    id: str = Field(description="백엔드 ID (`ChatRequest.backend` 값)")
    label: str = Field(description="화면 표시 이름")
    model: str = Field(description="사용 모델명")
    available: bool = Field(description="지금 선택할 수 있는지 (키 미설정이면 false)")
    uses_local_gpu: bool = Field(
        description="로컬 GPU 사용 여부 (true면 모델 갱신 중 503 MODEL_UPDATING)"
    )
    sends_to_external: bool = Field(description="질문이 외부 서비스로 전송되는지")


class ChatBackendsResponse(BaseModel):
    default: str = Field(description="`backend`를 생략했을 때 쓰는 백엔드 ID")
    backends: list[ChatBackendInfo]


class SessionClearResponse(BaseModel):
    session_id: str = Field(description="초기화 대상 세션 ID")
    cleared: bool = Field(description="기존 세션 존재 및 삭제 여부")


DayType = Literal["weekday", "saturday", "sunday_holiday"]


class CalendarDay(BaseModel):
    date: dt.date = Field(description="운행일 (KST)")
    weekday: int = Field(ge=1, le=7, description="ISO 요일 번호 (월=1 … 일=7)")
    is_weekend: bool = Field(description="토·일 여부")
    is_holiday: bool | None = Field(
        description="법정 공휴일·대체공휴일 여부. 달력 마스터 범위 밖이면 null"
    )
    day_type: DayType = Field(
        description="요일 유형 (weekday=평일, saturday=토요일, sunday_holiday=일·공휴일)"
    )


class CongestionThresholds(BaseModel):
    moderate: float = Field(description="'보통' 하한 (운행 시간대 예측값 p50)")
    caution: float = Field(description="'주의' 하한 (운행 시간대 예측값 p78)")
    crowded: float = Field(description="'혼잡' 하한 (운행 시간대 예측값 p92)")


class StationDayPrediction(BaseModel):
    station_id: int = Field(description="역 번호")
    station_name: str = Field(description="역 이름")
    line_num: int = Field(description="호선 번호 (1~4)")
    predicted_passengers: list[float] = Field(
        min_length=24,
        max_length=24,
        description="시간대 1~24 예측 승객 수 (index 0 = 01~02시, 23 = 익일 00~01시)",
    )
    baseline_passengers: list[float] | None = Field(
        description=(
            "같은 요일 유형의 학습 기간 평균 승객 수 (시간대 1~24). "
            "활성 체크포인트 프로파일이 없으면 null"
        )
    )


class NetworkPredictionResponse(CalendarDay):
    model_version: str = Field(description="모델 버전")
    generated_at: dt.datetime = Field(description="배치 생성 시각 (KST)")
    lead_days: int = Field(
        description="예측 거리: 운행일 - 배치 생성일 (KST 날짜 기준 일수)"
    )
    far_date_notice: bool = Field(
        description=(
            "예측 거리가 안내 기준 일수 이상이면 true. "
            "먼 날짜 예측은 가까운 날짜보다 정확도가 낮을 수 있음을 안내한다"
        )
    )
    congestion_thresholds: CongestionThresholds = Field(
        description="저장소 전체 운행 시간대(05~24시) 예측값 분위수 기반 상대 등급 경계"
    )
    stations: list[StationDayPrediction]


class OpsModelSummary(BaseModel):
    model_version: str | None = Field(description="활성 모델 버전")
    feature_set: str | None = Field(description="학습 피처 세트")
    primary_tier: str | None = Field(description="주 추론 Tier")
    trained_at: dt.datetime | None = Field(description="학습 완료 시각")
    train_date_from: dt.date | None = Field(description="학습 데이터 시작일")
    train_date_to: dt.date | None = Field(description="학습 데이터 종료일")
    metrics: dict[str, float] | None = Field(
        description="주 Tier 정확 트랙 앙상블 검증 지표 (rmse, mae, wape, peak_mae, r2 등)"
    )
    promotion_decision: str | None = Field(description="최근 승격 게이트 판정")


class OpsRunSummary(BaseModel):
    workflow: str = Field(description="sync_and_train 또는 batch_predict")
    status: str | None = Field(description="실행 결과 상태")
    ops_state: str | None = Field(description="운영 상태 (normal/degraded/blocked)")
    action: str | None = Field(description="오케스트레이터 조치")
    promoted: bool | None = Field(description="모델 승격 여부")
    executed_at: dt.datetime | None = Field(description="실행 시각")
    agent_summary: str | None = Field(description="AI Supervisor 자연어 보고 요약")


class OpsStatusResponse(BaseModel):
    model: OpsModelSummary | None = Field(
        description="활성 모델 요약. 산출물이 없으면 null"
    )
    training_in_progress: bool = Field(description="GPU 학습 락 활성 여부")
    last_runs: list[OpsRunSummary] = Field(
        description="워크플로별 최근 운영 실행 기록 (기록이 없으면 생략)"
    )
