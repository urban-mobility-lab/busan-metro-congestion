"""자연어 AUI·MCP 공용 읽기 전용 예측 조회 도구 레지스트리.

도구의 이름·설명·입력 스키마(JSON Schema)와 실행 함수를 한 곳에 정의한다.
LLM 백엔드(Ollama 등)와 MCP 서버는 같은 레지스트리를 각자 형식으로 변환해 쓴다.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from busan_metro_congestion.api.calendar import (
    MAX_CALENDAR_SPAN_DAYS,
    CalendarRepository,
    validate_calendar_span,
)
from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.interpolation import (
    SERVICE_END_MINUTES,
    SERVICE_START_MINUTES,
    eval_pchip_at_minutes,
    is_knot,
    normalize_series,
    source_hours,
)
from busan_metro_congestion.api.predictions import (
    DEFAULT_FAR_DATE_NOTICE_DAYS,
    KST,
    PredictionStore,
    PredictionStoreUnavailableError,
    forecast_lead,
    kst_naive_to_aware,
    utc_naive_to_kst,
)
from busan_metro_congestion.api.prompting import WEEKDAYS_KO
from busan_metro_congestion.api.schemas import (
    HourlyPrediction,
    MinutePredictionResponse,
    MinuteSlot,
    MinuteSlotValue,
    MinuteSummary,
    ModelInfo,
    PredictionResponse,
    Station,
)
from busan_metro_congestion.api.stations import StationRepository

ALL_HOURS = list(range(1, 25))
VALID_LINE_NUMS = range(1, 5)
_LINE_SUFFIX_RE = re.compile(r"\s*\(?\s*([1-4])\s*호선\s*\)?\s*")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
ALLOWED_STEP_MINUTES = (5, 10, 15, 30)
DEFAULT_STEP_MINUTES = 10
QUIET_WINDOW_MINUTES = (360, 1320)

# skills/busan-metro/SKILL.md §3 공식 별칭 및 모호 지명 매핑
STATION_ALIASES: dict[str, str] = {
    "벡스코": "시립미술관",
    "bexco": "시립미술관",
    "센텀": "센텀시티",
    "신세계센텀": "센텀시티",
    "경성대": "경성대부경대",
    "부경대": "경성대부경대",
    "국제금융센터": "국제금융센터부산은행",
    "bifc": "국제금융센터부산은행",
    "부산은행": "국제금융센터부산은행",
    "문현금융단지": "국제금융센터부산은행",
    "부산시청": "시청",
    "해운대해수욕장": "해운대",
    "남포동": "남포",
    "biff광장": "남포",
    "자갈치시장": "자갈치",
    "동래온천": "온천장",
    "부산ktx역": "부산역",
    "ktx부산역": "부산역",
    "구포시장": "구포",
    "구포ktx": "구포",
    "양산캠퍼스": "부산대양산캠퍼스",
    "부산대병원(양산)": "부산대양산캠퍼스",
}

AMBIGUOUS_ALIASES: dict[str, tuple[str, ...]] = {
    "광안리": ("광안", "금련산"),
    "사직야구장": ("사직", "종합운동장"),
}


@dataclass(frozen=True)
class ToolDefinition:
    """LLM·MCP에 노출하는 도구 명세 (실행 함수 제외)."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """도구 실행 결과. `status_code`는 같은 조회를 REST로 했을 때의 HTTP 상태 코드다."""

    status_code: int
    body: Any

    def to_payload(self) -> dict[str, Any]:
        return {"status_code": self.status_code, "body": self.body}


ToolHandler = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True)
class ToolSpec:
    definition: ToolDefinition
    handler: ToolHandler


class ToolExecutor(Protocol):
    """도구 목록 조회와 실행을 제공하는 백엔드 (같은 프로세스 실행 / MCP 클라이언트 교체용)."""

    def definitions(self) -> list[ToolDefinition]:
        """LLM에 노출할 도구 명세 목록."""

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """도구를 실행한다. 허용되지 않은 도구·인자 오류도 예외 대신 결과로 돌려준다."""


class ToolRegistry:
    """같은 프로세스에서 도구를 직접 실행하는 `ToolExecutor` 구현이자 허용 목록."""

    def __init__(self, specs: Sequence[ToolSpec]) -> None:
        by_name: dict[str, ToolSpec] = {}
        for spec in specs:
            name = spec.definition.name
            if name in by_name:
                raise ValueError(f"도구 이름이 중복되었습니다: {name}")
            by_name[name] = spec
        self._by_name = by_name

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._by_name)

    def definitions(self) -> list[ToolDefinition]:
        return [spec.definition for spec in self._by_name.values()]

    def execute(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        spec = self._by_name.get(name)
        if spec is None:
            return ToolResult(
                403,
                {
                    "code": "TOOL_NOT_ALLOWED",
                    "message": f"허용되지 않은 도구 호출입니다: {name}",
                },
            )
        try:
            return ToolResult(200, spec.handler(arguments))
        except ApiError as exc:
            return ToolResult(
                exc.status_code, {"code": exc.code, "message": exc.message}
            )
        except PredictionStoreUnavailableError:
            return ToolResult(
                503,
                {
                    "code": "PREDICTION_NOT_READY",
                    "message": "예측 모델이 준비되지 않았습니다. 잠시 후 다시 시도해 주세요.",
                },
            )


def to_ollama_tools(definitions: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
    """도구 명세를 Ollama `/api/chat`의 function calling 형식으로 바꾼다."""
    return [
        {
            "type": "function",
            "function": {
                "name": d.name,
                "description": d.description,
                "parameters": d.input_schema,
            },
        }
        for d in definitions
    ]


def query_station_predictions(
    *,
    stations: StationRepository,
    store: PredictionStore,
    station_id: int,
    date: dt.date,
    hour: list[int] | None = None,
    far_date_notice_days: int = DEFAULT_FAR_DATE_NOTICE_DAYS,
) -> PredictionResponse:
    """`/api/v1/predictions`와 `get_predictions` 도구가 공유하는 예측 조회·검증 핵심 로직."""
    hours = sorted(set(hour)) if hour else ALL_HOURS
    invalid = [h for h in hours if not 1 <= h <= 24]
    if invalid:
        raise ApiError(
            422,
            "INVALID_HOUR",
            f"hour는 1부터 24 사이여야 합니다. 받은 값: {invalid}",
        )

    station = stations.get(station_id)
    if station is None:
        raise ApiError(
            404,
            "STATION_NOT_FOUND",
            f"역 번호 {station_id}을(를) 찾을 수 없습니다.",
        )

    info = store.info()
    rows = store.query(station_id, date)
    if rows.is_empty():
        raise ApiError(
            422,
            "DATE_OUT_OF_RANGE",
            f"{date.isoformat()}은(는) 예측 가능 기간"
            f"({info.available_from.isoformat()} ~ "
            f"{info.available_to.isoformat()})을 벗어났습니다.",
        )

    by_hour = {int(r["target_hour"]): r for r in rows.iter_rows(named=True)}
    missing = [h for h in hours if h not in by_hour]
    if missing:
        raise PredictionStoreUnavailableError(
            f"역 {station_id} {date.isoformat()} 예측에 시간대가 없습니다: {missing}"
        )

    selected = [by_hour[h] for h in hours]
    latest = max(selected, key=lambda r: r["generated_at"])
    generated_at = utc_naive_to_kst(latest["generated_at"])
    lead_days, far_date_notice = forecast_lead(date, generated_at, far_date_notice_days)
    return PredictionResponse(
        **station.model_dump(),
        date=date,
        model_version=str(latest["model_version"]),
        generated_at=generated_at,
        lead_days=lead_days,
        far_date_notice=far_date_notice,
        predictions=[
            HourlyPrediction(
                hour=int(r["target_hour"]),
                target_datetime=kst_naive_to_aware(r["target_datetime"]),
                predicted_passengers=round(float(r["predicted_passengers"]), 1),
            )
            for r in selected
        ],
    )


def summarize_predictions(response: PredictionResponse) -> dict[str, Any]:
    """LLM의 다항 덧셈·최소/최대 오차를 없애기 위한 결정론적 요약 통계를 계산한다."""
    items = response.predictions
    by_hour = {item.hour: item.predicted_passengers for item in items}
    selected_sum = round(sum(item.predicted_passengers for item in items), 1)
    summary: dict[str, Any] = {
        "count": len(items),
        "selected_sum": selected_sum,
        "selected_sum_rounded": round(selected_sum),
    }

    # 출근(7,8)·퇴근(18,19) 구간이 모두 포함된 경우 구간 합계도 사전 계산
    if 7 in by_hour and 8 in by_hour:
        commute_sum = round(by_hour[7] + by_hour[8], 1)
        summary["commute_07_09_sum"] = commute_sum
        summary["commute_07_09_sum_rounded"] = round(commute_sum)
    if 18 in by_hour and 19 in by_hour:
        evening_sum = round(by_hour[18] + by_hour[19], 1)
        summary["evening_18_20_sum"] = evening_sum
        summary["evening_18_20_sum_rounded"] = round(evening_sum)

    # 운행 시간대(05~익일 01시, hour 5~24) 전체가 있으면 하루 합계·피크·한산 TOP3 제공
    if all(h in by_hour for h in range(5, 25)):
        daily_sum = round(sum(by_hour[h] for h in range(5, 25)), 1)
        summary["daily_sum_05_24"] = daily_sum
        summary["daily_sum_05_24_rounded"] = round(daily_sum)
        peak_h = max(range(5, 25), key=lambda h: by_hour[h])
        summary["peak_hour_05_24"] = {
            "hour": peak_h,
            "predicted_passengers": by_hour[peak_h],
            "rounded": round(by_hour[peak_h]),
        }
    if all(h in by_hour for h in range(6, 22)):
        quiet_hours = sorted(range(6, 22), key=lambda h: by_hour[h])[:3]
        summary["quiet_top3_06_21"] = [
            {
                "hour": h,
                "predicted_passengers": by_hour[h],
                "rounded": round(by_hour[h]),
            }
            for h in quiet_hours
        ]
    return summary


def search_stations_structured(
    stations: StationRepository,
    *,
    query: str,
    line_num: int | None = None,
) -> dict[str, Any]:
    """`SKILL.md` §3 역 이름 정규화 규칙에 따라 후보 역을 압축 검색한다."""
    if line_num is not None and line_num not in VALID_LINE_NUMS:
        raise ApiError(
            422,
            "INVALID_LINE",
            f"line_num은 1부터 4 사이여야 합니다. 받은 값: {line_num}",
        )

    raw = query.strip()
    if not raw:
        return {"query": query, "match_type": "not_found", "matches": []}

    extracted_line = line_num
    line_match = _LINE_SUFFIX_RE.search(raw)
    if line_match and extracted_line is None:
        extracted_line = int(line_match.group(1))
    cleaned = _LINE_SUFFIX_RE.sub("", raw).strip()
    if not cleaned:
        return {"query": query, "match_type": "not_found", "matches": []}

    pool = stations.all(extracted_line)
    all_pool = stations.all(None)

    def _dump(items: list[Station]) -> list[dict[str, Any]]:
        return [s.model_dump() for s in items]

    # 1. 입력 그대로 정확 일치 (예: "부산역")
    exact_raw = [s for s in pool if s.station_name == cleaned]
    if exact_raw:
        other = [
            s
            for s in all_pool
            if cleaned in s.station_name and s.station_name != cleaned
        ]
        res: dict[str, Any] = {
            "query": query,
            "match_type": "exact",
            "matches": _dump(exact_raw),
        }
        if other:
            res["other_candidates"] = _dump(other)
        return res

    # 2. 끝의 '역' 접미어 제거 후 정확 일치 (예: "서면역" -> "서면")
    stripped = (
        cleaned[:-1].strip() if cleaned.endswith("역") and len(cleaned) > 1 else cleaned
    )
    exact_stripped = [s for s in pool if s.station_name == stripped]
    if exact_stripped:
        other = [
            s
            for s in all_pool
            if stripped in s.station_name and s.station_name != stripped
        ]
        res = {
            "query": query,
            "match_type": "exact",
            "matches": _dump(exact_stripped),
        }
        if other:
            res["other_candidates"] = _dump(other)
        return res

    # 3. 공식 별칭 및 모호 지명 매핑 (원문과 '역' 제거본 모두 확인)
    raw_key = cleaned.replace(" ", "").lower()
    stripped_key = stripped.replace(" ", "").lower()
    alias_keys = (raw_key,) if raw_key == stripped_key else (raw_key, stripped_key)

    for key in alias_keys:
        if key in AMBIGUOUS_ALIASES:
            names = AMBIGUOUS_ALIASES[key]
            ambiguous = [s for s in pool if s.station_name in names]
            if not ambiguous:
                return {"query": query, "match_type": "not_found", "matches": []}
            return {
                "query": query,
                "match_type": "ambiguous_alias",
                "matches": _dump(ambiguous),
                "note": "후보가 여러 개이므로 조회 전에 어느 역인지 사용자에게 되물어야 합니다.",
            }

    for key in alias_keys:
        alias_target = STATION_ALIASES.get(key)
        if alias_target is not None:
            matched = [s for s in pool if s.station_name == alias_target]
            if not matched:
                return {"query": query, "match_type": "not_found", "matches": []}
            return {
                "query": query,
                "match_type": "alias",
                "alias_resolved_to": alias_target,
                "matches": _dump(matched),
            }

    # 4. 부분 일치
    partial = [s for s in pool if stripped in s.station_name]
    if partial:
        unique_names = {s.station_name for s in partial}
        match_type = "partial_single" if len(unique_names) == 1 else "partial_multiple"
        res = {
            "query": query,
            "match_type": match_type,
            "matches": _dump(partial),
        }
        if match_type == "partial_multiple":
            res["note"] = (
                "부분 일치 후보가 여러 개이므로 get_predictions를 호출하지 말고 후보를 나열해 되물어야 합니다."
            )
        return res

    return {"query": query, "match_type": "not_found", "matches": []}


def parse_int_arg(value: Any, field_name: str) -> int:
    """LLM 도구 인자를 정수로 바꾼다. bool·float·변환 불가 값은 `INVALID_REQUEST`."""
    if isinstance(value, (bool, float)):
        raise ApiError(
            422,
            "INVALID_REQUEST",
            f"요청 값이 올바르지 않습니다. {field_name} 값의 형식이 올바르지 않습니다.",
        )
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(
            422,
            "INVALID_REQUEST",
            f"요청 값이 올바르지 않습니다. {field_name} 값의 형식이 올바르지 않습니다.",
        ) from exc


def require_arg(arguments: Mapping[str, Any], field_name: str) -> Any:
    value = arguments.get(field_name)
    if value is None:
        raise ApiError(
            422,
            "INVALID_REQUEST",
            f"요청 값이 올바르지 않습니다. {field_name} 값이 필요합니다.",
        )
    return value


def parse_date_arg(value: Any, field_name: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError as exc:
        raise ApiError(
            422,
            "INVALID_REQUEST",
            f"요청 값이 올바르지 않습니다. {field_name} 값의 형식이 올바르지 않습니다.",
        ) from exc


def parse_line_num_arg(value: Any) -> int | None:
    if value is None:
        return None
    line_num = parse_int_arg(value, "line_num")
    if line_num not in VALID_LINE_NUMS:
        raise ApiError(
            422,
            "INVALID_LINE",
            f"line_num은 1부터 4 사이여야 합니다. 받은 값: {line_num}",
        )
    return line_num


def _parse_hours_arg(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, list):
        return [parse_int_arg(h, "hour") for h in value]
    raise ApiError(
        422,
        "INVALID_REQUEST",
        "요청 값이 올바르지 않습니다. hour 값의 형식이 올바르지 않습니다.",
    )


def _to_json(model: Any) -> Any:
    return json.loads(model.model_dump_json())


def _invalid_time(message: str) -> ApiError:
    return ApiError(422, "INVALID_TIME", message)


def parse_minute_times(values: Sequence[str]) -> list[int]:
    """`HH:MM` 목록을 운행일 0시 기준 분으로 바꾼다. 05:00~24:00 밖이면 `INVALID_TIME`."""
    minutes: set[int] = set()
    for raw in values:
        match = _TIME_RE.match(str(raw).strip())
        if match is None or int(match.group(2)) >= 60:
            raise _invalid_time(
                f"시각은 HH:MM 형식이어야 합니다(예: 08:10). 받은 값: {raw!r}"
            )
        total = int(match.group(1)) * 60 + int(match.group(2))
        if not SERVICE_START_MINUTES <= total <= SERVICE_END_MINUTES:
            raise _invalid_time(
                f"분 단위 조회는 05:00부터 24:00 사이만 가능합니다. 받은 값: {raw!r}"
            )
        minutes.add(total)
    return sorted(minutes)


def _validate_step(step_minutes: int) -> int:
    if step_minutes not in ALLOWED_STEP_MINUTES:
        allowed = ", ".join(str(s) for s in ALLOWED_STEP_MINUTES)
        raise _invalid_time(
            f"step_minutes는 {allowed} 중 하나여야 합니다. 받은 값: {step_minutes}"
        )
    return step_minutes


def _format_minutes(total: int) -> str:
    return f"{total // 60:02d}:{total % 60:02d}"


def query_minute_predictions(
    *,
    stations: StationRepository,
    store: PredictionStore,
    station_id: int,
    date: dt.date,
    times: Sequence[str] | None = None,
    step_minutes: int | None = None,
    far_date_notice_days: int = DEFAULT_FAR_DATE_NOTICE_DAYS,
) -> MinutePredictionResponse:
    """`/api/v1/predictions/minutely`와 `get_predictions_by_minute` 도구의 공용 조회 로직.

    `times`가 있으면 그 시각만, 없거나 비어 있으면 05:00~24:00을 `step_minutes`(기본 10분)
    간격으로 보간한다. `times`가 있으면 `step_minutes`는 쓰지 않는다.
    """
    if times:
        minutes = parse_minute_times(times)
        step = None
    else:
        step = _validate_step(
            DEFAULT_STEP_MINUTES if step_minutes is None else step_minutes
        )
        minutes = list(range(SERVICE_START_MINUTES, SERVICE_END_MINUTES + 1, step))

    hourly = query_station_predictions(
        stations=stations,
        store=store,
        station_id=station_id,
        date=date,
        far_date_notice_days=far_date_notice_days,
    )
    series = normalize_series([p.predicted_passengers for p in hourly.predictions])
    day_start = dt.datetime.combine(date, dt.time(), tzinfo=KST)
    slots = [
        MinuteSlot(
            time=_format_minutes(m),
            target_datetime=day_start + dt.timedelta(minutes=m),
            value=eval_pchip_at_minutes(series, m),
            is_interpolated=not is_knot(m),
            source_hours=source_hours(m),
        )
        for m in minutes
    ]

    peak = slots[0]
    for slot in slots[1:]:
        if slot.value > peak.value:
            peak = slot
    quiet: list[MinuteSlotValue] | None = None
    if step is not None:
        lo, hi = QUIET_WINDOW_MINUTES
        window = [(s, m) for s, m in zip(slots, minutes) if lo <= m < hi]
        quiet = [
            MinuteSlotValue(time=s.time, value=s.value)
            for s, _ in sorted(window, key=lambda item: (item[0].value, item[1]))[:3]
        ]

    return MinutePredictionResponse(
        **hourly.model_dump(
            include={
                "station_id",
                "station_name",
                "line_num",
                "lat",
                "lng",
                "date",
                "model_version",
                "generated_at",
                "lead_days",
                "far_date_notice",
            }
        ),
        method="pchip",
        anchor="hour_center",
        basis="hourly_rate",
        step_minutes=step,
        slots=slots,
        summary=MinuteSummary(
            count=len(slots),
            peak_slot=MinuteSlotValue(time=peak.time, value=peak.value),
            quiet_top3_slots_06_22=quiet,
        ),
    )


def calendar_days_with_context(
    *,
    calendar: CalendarRepository,
    store: PredictionStore,
    today: dt.date,
    date_from: dt.date,
    date_to: dt.date,
) -> dict[str, Any]:
    """날짜 범위의 요일·공휴일에 오늘 기준 일수와 예측 가능 기간 포함 여부를 붙인다.

    달력 마스터 범위 밖 날짜도 요일만으로 채우고 `is_holiday`를 null로 둔다.
    """
    validate_calendar_span(date_from, date_to)
    try:
        info = store.info()
        prediction_range: dict[str, str] | None = {
            "available_from": info.available_from.isoformat(),
            "available_to": info.available_to.isoformat(),
        }
    except PredictionStoreUnavailableError:
        info = None
        prediction_range = None

    days: list[dict[str, Any]] = []
    for offset in range((date_to - date_from).days + 1):
        d = date_from + dt.timedelta(days=offset)
        item = calendar.get(d).model_dump(mode="json")
        item["weekday_ko"] = WEEKDAYS_KO[d.weekday()]
        item["days_from_today"] = (d - today).days
        item["in_prediction_range"] = (
            None if info is None else info.available_from <= d <= info.available_to
        )
        days.append(item)
    return {
        "today": today.isoformat(),
        "prediction_range": prediction_range,
        "days": days,
    }


def build_prediction_tools(
    *,
    stations: StationRepository,
    store: PredictionStore,
    calendar: CalendarRepository,
    now_provider: Callable[[], dt.datetime],
    far_date_notice_days: int = DEFAULT_FAR_DATE_NOTICE_DAYS,
) -> list[ToolSpec]:
    """사전 예측 결과 조회용 읽기 전용 도구 명세와 실행 함수를 만든다."""

    def get_model_info(_: Mapping[str, Any]) -> Any:
        return _to_json(ModelInfo(**dataclasses.asdict(store.info())))

    def search_stations(arguments: Mapping[str, Any]) -> Any:
        line_num = arguments.get("line_num")
        return search_stations_structured(
            stations,
            query=str(arguments.get("query") or ""),
            line_num=None if line_num is None else parse_int_arg(line_num, "line_num"),
        )

    def list_stations(arguments: Mapping[str, Any]) -> Any:
        line_num = parse_line_num_arg(arguments.get("line_num"))
        return [s.model_dump() for s in stations.all(line_num)]

    def get_predictions(arguments: Mapping[str, Any]) -> Any:
        raw_sid = require_arg(arguments, "station_id")
        raw_date = require_arg(arguments, "date")
        response = query_station_predictions(
            stations=stations,
            store=store,
            station_id=parse_int_arg(raw_sid, "station_id"),
            date=parse_date_arg(raw_date, "date"),
            hour=_parse_hours_arg(arguments.get("hour")),
            far_date_notice_days=far_date_notice_days,
        )
        body = _to_json(response)
        body["summary"] = summarize_predictions(response)
        return body

    def get_predictions_by_minute(arguments: Mapping[str, Any]) -> Any:
        raw_sid = require_arg(arguments, "station_id")
        raw_date = require_arg(arguments, "date")
        raw_times = arguments.get("times")
        if raw_times is None:
            times = None
        elif isinstance(raw_times, str):
            times = [raw_times]
        elif isinstance(raw_times, list) and all(isinstance(v, str) for v in raw_times):
            times = raw_times
        else:
            raise ApiError(
                422,
                "INVALID_REQUEST",
                "요청 값이 올바르지 않습니다. times 값의 형식이 올바르지 않습니다.",
            )
        raw_step = arguments.get("step_minutes")
        response = query_minute_predictions(
            stations=stations,
            store=store,
            station_id=parse_int_arg(raw_sid, "station_id"),
            date=parse_date_arg(raw_date, "date"),
            times=times,
            step_minutes=None
            if raw_step is None
            else parse_int_arg(raw_step, "step_minutes"),
            far_date_notice_days=far_date_notice_days,
        )
        return _to_json(response)

    def get_calendar(arguments: Mapping[str, Any]) -> Any:
        date_from = parse_date_arg(require_arg(arguments, "date_from"), "date_from")
        raw_to = arguments.get("date_to")
        date_to = date_from if raw_to is None else parse_date_arg(raw_to, "date_to")
        return calendar_days_with_context(
            calendar=calendar,
            store=store,
            today=now_provider().astimezone(KST).date(),
            date_from=date_from,
            date_to=date_to,
        )

    return [
        ToolSpec(
            ToolDefinition(
                name="get_model_info",
                description=(
                    "GET /api/v1/model-info — 최신 모델 버전, 생성 시각, 예측 가능 기간"
                    "(available_from~available_to)을 다시 확인한다."
                ),
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            get_model_info,
        ),
        ToolSpec(
            ToolDefinition(
                name="search_stations",
                description=(
                    "역 이름·별칭·부분 일치로 부산 도시철도 1~4호선 역을 검색한다. "
                    "환승역은 호선별 station_id를 모두 돌려주며, 후보가 여러 개면 함께 반환한다."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "검색할 역 이름 또는 별칭 (예: '서면역', '벡스코', '부산', '다대포')",
                        },
                        "line_num": {
                            "type": "integer",
                            "description": "특정 호선(1~4)으로 제한할 때만 지정.",
                        },
                    },
                    "required": ["query"],
                },
            ),
            search_stations,
        ),
        ToolSpec(
            ToolDefinition(
                name="list_stations",
                description=(
                    "GET /api/v1/stations — 특정 호선 전체 역 목록 조회용. "
                    "개별 역 찾기는 search_stations를 우선 사용한다."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "line_num": {
                            "type": "integer",
                            "description": "호선 번호 (1~4). 생략 시 전체 역 반환.",
                        }
                    },
                    "required": [],
                },
            ),
            list_stations,
        ),
        ToolSpec(
            ToolDefinition(
                name="get_predictions",
                description=(
                    "GET /api/v1/predictions — 특정 역·날짜의 1시간 단위 예측 승객 수"
                    "(시간당 승차+하차 합계)와 누적 합계 요약(summary)을 조회한다. "
                    "질문에 '하루 총합', '총 몇 명', '합계'처럼 누적 합계를 명시적으로 요구하거나 "
                    "자정 직후(hour=24, 00~05시)를 물을 때만 사용한다. 출근·퇴근·특정 시각 이용객·"
                    "피크·한산·역 비교 등 일반 질문은 get_predictions_by_minute만 사용한다."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "station_id": {
                            "type": "integer",
                            "description": "역 번호 (필수, 예: 서면 1호선=119)",
                        },
                        "date": {
                            "type": "string",
                            "description": "조회 운행일 YYYY-MM-DD (필수, KST)",
                        },
                        "hour": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": (
                                "조회 시간대 1~24 정수 리스트. 생략 시 1~24 전체 반환. "
                                "hour=24는 다음 날 00~01시."
                            ),
                        },
                    },
                    "required": ["station_id", "date"],
                },
            ),
            get_predictions,
        ),
        ToolSpec(
            ToolDefinition(
                name="get_predictions_by_minute",
                description=(
                    "GET /api/v1/predictions/minutely — 시간대 예측을 분 단위(기본 10분, "
                    "WebUI와 동일 PCHIP 보간)로 세분화한 '그 시각 무렵의 시간당 환산 승객 수'를 "
                    "조회한다. 출근·퇴근·특정 시각 이용객, 피크 시각, 한산한 시간 추천, 역·시간대 "
                    "비교 등 일반 질문의 기본 조회 도구로 단독 사용한다. 값은 그 몇 분 동안의 인원이 아니다. "
                    "summary.peak_slot·quiet_top3_slots_06_22를 그대로 쓴다."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "station_id": {
                            "type": "integer",
                            "description": "역 번호 (필수)",
                        },
                        "date": {
                            "type": "string",
                            "description": "조회 운행일 YYYY-MM-DD (필수, KST)",
                        },
                        "times": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "특정 시각 HH:MM 목록 (05:00~24:00, 예: ['08:10']). "
                                "생략하면 step_minutes 간격 전체"
                            ),
                        },
                        "step_minutes": {
                            "type": "integer",
                            "description": (
                                "times를 생략할 때 슬롯 간격(분): "
                                f"{', '.join(str(s) for s in ALLOWED_STEP_MINUTES)}. "
                                f"기본 {DEFAULT_STEP_MINUTES}"
                            ),
                        },
                    },
                    "required": ["station_id", "date"],
                },
            ),
            get_predictions_by_minute,
        ),
        ToolSpec(
            ToolDefinition(
                name="get_calendar",
                description=(
                    "날짜 범위의 요일·주말·공휴일(day_type)과 오늘부터의 일수(days_from_today), "
                    "예측 가능 기간 포함 여부(in_prediction_range)를 조회한다. "
                    "프롬프트 달력 표에 없는 날짜나 '3월 둘째 주 토요일'처럼 먼 날짜를 "
                    "해석할 때 사용한다."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "date_from": {
                            "type": "string",
                            "description": "시작일 YYYY-MM-DD (필수)",
                        },
                        "date_to": {
                            "type": "string",
                            "description": (
                                "종료일 YYYY-MM-DD (포함). 생략 시 date_from 하루. "
                                f"최대 {MAX_CALENDAR_SPAN_DAYS}일"
                            ),
                        },
                    },
                    "required": ["date_from"],
                },
            ),
            get_calendar,
        ),
    ]
