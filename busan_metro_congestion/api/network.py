"""운행일 하루의 전 역 시간대 예측을 한 번에 돌려주는 노선망 조회."""

from __future__ import annotations

import datetime as dt

from busan_metro_congestion.api.baseline import BaselineProfileStore
from busan_metro_congestion.api.calendar import DAY_TYPE_CODES, CalendarRepository
from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.predictions import (
    DEFAULT_FAR_DATE_NOTICE_DAYS,
    PredictionStore,
    PredictionStoreUnavailableError,
    forecast_lead,
    utc_naive_to_kst,
)
from busan_metro_congestion.api.schemas import (
    CongestionThresholds,
    NetworkPredictionResponse,
    StationDayPrediction,
)

HOURS = list(range(1, 25))


def query_network_predictions(
    *,
    store: PredictionStore,
    calendar: CalendarRepository,
    baselines: BaselineProfileStore,
    date: dt.date,
    far_date_notice_days: int = DEFAULT_FAR_DATE_NOTICE_DAYS,
) -> NetworkPredictionResponse:
    info = store.info()
    rows = store.query_date(date)
    if rows.is_empty():
        raise ApiError(
            422,
            "DATE_OUT_OF_RANGE",
            f"{date.isoformat()}은(는) 예측 가능 기간"
            f"({info.available_from.isoformat()} ~ "
            f"{info.available_to.isoformat()})을 벗어났습니다.",
        )

    day = calendar.get(date)
    baseline_by_station = baselines.for_day_type(DAY_TYPE_CODES[day.day_type])

    stations: list[StationDayPrediction] = []
    for (station_id,), group in rows.group_by(["station_id"], maintain_order=True):
        hours = group["target_hour"].to_list()
        if hours != HOURS:
            missing = sorted(set(HOURS) - set(hours))
            raise PredictionStoreUnavailableError(
                f"역 {station_id} {date.isoformat()} 예측에 시간대가 없습니다: {missing}"
            )
        first = group.row(0, named=True)
        stations.append(
            StationDayPrediction(
                station_id=int(station_id),
                station_name=str(first["station_name"]),
                line_num=int(first["line_num"]),
                predicted_passengers=[
                    round(float(v), 1) for v in group["predicted_passengers"]
                ],
                baseline_passengers=baseline_by_station.get(int(station_id)),
            )
        )

    latest = rows.sort("generated_at").row(-1, named=True)
    generated_at = utc_naive_to_kst(latest["generated_at"])
    lead_days, far_date_notice = forecast_lead(date, generated_at, far_date_notice_days)
    return NetworkPredictionResponse(
        **day.model_dump(),
        model_version=str(latest["model_version"]),
        generated_at=generated_at,
        lead_days=lead_days,
        far_date_notice=far_date_notice,
        congestion_thresholds=CongestionThresholds(**store.congestion_thresholds()),
        stations=stations,
    )
