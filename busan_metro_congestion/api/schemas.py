"""API 요청/응답 스키마."""

from __future__ import annotations

import datetime as dt
from typing import Any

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
    predictions: list[HourlyPrediction]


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
    model: str = Field(description="응답 생성에 사용된 로컬 LLM 모델명")
    elapsed_ms: int = Field(ge=0, description="질의응답 총 소요 시간 (밀리초)")
    tool_calls: list[ChatToolTrace] = Field(
        default_factory=list, description="이번 턴에 실행된 읽기 전용 도구 호출 기록"
    )


class SessionClearResponse(BaseModel):
    session_id: str = Field(description="초기화 대상 세션 ID")
    cleared: bool = Field(description="기존 세션 존재 및 삭제 여부")
