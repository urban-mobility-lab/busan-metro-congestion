"""자연어 AUI·MCP 공용 런타임 프롬프트 (현재 시각, 달력표, 예측 저장소 메타데이터, 도구 규칙)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable

from busan_metro_congestion.api.predictions import (
    KST,
    PredictionStore,
    PredictionStoreUnavailableError,
)

WEEKDAYS_KO = ("월", "화", "수", "목", "금", "토", "일")
CALENDAR_TABLE_DAYS = 14


def build_calendar_table(now_kst: dt.datetime, days: int = CALENDAR_TABLE_DAYS) -> str:
    """기준 시각(KST)부터 향후 N일의 날짜·요일·상대 표현 표를 생성한다."""
    today = now_kst.date()
    monday_this_week = today - dt.timedelta(days=today.weekday())
    lines = ["| 날짜 | 요일 | 상대 표현 |", "| --- | --- | --- |"]
    for offset in range(days):
        d = today + dt.timedelta(days=offset)
        dow = WEEKDAYS_KO[d.weekday()]
        week_diff = (d - monday_this_week).days // 7
        tags: list[str] = []
        if offset == 0:
            tags.append("오늘")
        elif offset == 1:
            tags.append("내일")
        elif offset == 2:
            tags.append("모레")
        if week_diff == 0:
            tags.append(f"이번 주 {dow}요일")
        elif week_diff == 1:
            tags.append(f"다음 주 {dow}요일")
        elif week_diff == 2:
            tags.append(f"다다음 주 {dow}요일")
        lines.append(f"| {d.isoformat()} | {dow} | {', '.join(tags)} |")
    return "\n".join(lines)


def _model_info_block(store: PredictionStore) -> str:
    try:
        info = store.info()
    except PredictionStoreUnavailableError:
        return (
            "- 저장소 상태: **`503 PREDICTION_NOT_READY` (예측 저장소 미준비)**\n"
            "- 예측 수치 조회가 필요한 질문이면 재시도하지 말고 "
            "'예측이 아직 준비되지 않아 조회할 수 없다'고 안내한다."
        )
    return (
        f"- 저장소 상태: **정상 준비됨**\n"
        f"- `model_version`: `{info.model_version}`\n"
        f"- `generated_at`: `{info.generated_at.isoformat()}`\n"
        f"- 예측 가능 기간: **`{info.available_from.isoformat()}` ~ `{info.available_to.isoformat()}`**\n"
        f"- 저장소 역 수: {info.station_count}개, 행 수: {info.row_count}행\n"
        "- 위 `model-info`가 이미 제공되었으므로 별도 확인이 필요하지 않으면 `get_model_info`를 중복 호출하지 않는다."
    )


def build_runtime_addendum(
    *, now: dt.datetime, store: PredictionStore, tool_names: Iterable[str]
) -> str:
    """SKILL.md 뒤에 붙이는 실행 환경 정보와 도구 사용 규칙."""
    now_kst = now.astimezone(KST)
    dow = WEEKDAYS_KO[now_kst.weekday()]
    tools_md = ", ".join(f"`{name}`" for name in tool_names)
    return (
        "\n\n---\n"
        "## 실행 환경 정보 및 도구 사용 규칙 (런타임 자동 주입)\n"
        f"- 현재 날짜·시각(KST): **{now_kst.strftime('%Y-%m-%d')}({dow}) {now_kst.strftime('%H:%M:%S')}+09:00**\n"
        f"- 가까운 상대 날짜('내일', '이번 주 목요일', '다음 주 목요일' 등)는 아래 달력 표(오늘부터 {CALENDAR_TABLE_DAYS}일)에서 찾는다. "
        "표에 없는 날짜나 '3월 둘째 주 토요일'처럼 먼 날짜는 `get_calendar`로 요일·공휴일을 확인한다. 날짜·요일을 직접 암산하지 않는다.\n"
        "- 이 표는 날짜 해석용일 뿐 예측 가능 기간이 아니다. 예측 가능 기간은 아래 `model-info`의 `available_from`~`available_to`다.\n\n"
        f"{build_calendar_table(now_kst)}\n\n"
        "### 현재 예측 저장소 메타데이터 (`model-info`)\n"
        f"{_model_info_block(store)}\n\n"
        "### 도구 및 답변 품질 규칙\n"
        f"1. API 호출은 셸 `curl` 대신 제공된 읽기 전용 도구({tools_md})만 사용한다.\n"
        "2. 개별 역 조회 시 `list_stations` 대신 **`search_stations(query)`를 우선 호출**한다. 특정 호선 전체 역 목록을 물을 때만 `list_stations(line_num)`을 사용한다.\n"
        "3. 명시적 합계 질문('하루 총합', '총 몇 명', '합계')으로 `get_predictions`를 호출한 경우, 응답의 `summary` 필드(`selected_sum_rounded`, `daily_sum_05_24_rounded`, `commute_07_09_sum_rounded`, `evening_18_20_sum_rounded`, `quiet_top3_06_21`, `peak_hour_05_24`)가 있으면 합계·최소·최대를 직접 암산하지 말고 **`summary` 값을 그대로 사용**한다.\n"
        "4. 답변 마지막 줄에는 **이번 답변에서 실제로 적용한 가정만** 적는다. 질문과 무관한 예시 문구(예: 출근 시간 질문이 아닌데 '출근 시간은 07~09시로 보았습니다')를 복사하지 않는다.\n"
        "5. 한산한 시간 추천 시 '06~22시 중에서 골랐으며, 이용 인원이 적다는 뜻일 뿐 열차 좌석 여유를 보장하지 않는다'를 마지막에 빠짐없이 적는다.\n"
        "6. 출근·퇴근·점심·오후 2시 같은 시간대 이용객 질문, 피크 시각('언제 제일 붐벼?'), 한산한 시간 추천('언제 가면 한산해?'), 역·시간대 비교 등 일반 질문에는 기본으로 `get_predictions_by_minute`를 쓴다(기본 10분 간격, WebUI와 동일 보간). 이때 `get_predictions`를 함께 중복 호출하지 않는다. "
        "값은 '그 시각 무렵의 시간당 환산 인원'이므로 'HH:MM 무렵 시간당 약 N명(시간대 예측을 보간한 값)'으로 말하고 '○분 동안 ○명'으로 말하지 않는다. "
        "피크·한산 시각은 `summary.peak_slot`·`quiet_top3_slots_06_22`를 그대로 쓰고 구간·시각 질문에는 10분 간격 추이 표를 함께 보여 준다. "
        "`get_predictions`(1시간 단위)는 질문에 '하루 총합', '총 몇 명', '합계'처럼 누적 합계를 명시적으로 요구하거나, 자정 직후·새벽(`hour=24`, 00~05시)을 물을 때만 쓴다.\n"
        "7. 예측 응답의 `far_date_notice`가 `true`면 답변에 '예측 생성일로부터 `lead_days`일 뒤의 예측이라 가까운 날짜보다 정확도가 낮을 수 있다'를 한 줄로 적는다. `false`면 적지 않는다.\n"
    )
