"""운영 주 모델 입력(같은 요일 1년 전·2년 전 실적)의 값·공개 시점·전환 경계·실패 경로를 검증합니다."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from busan_metro_congestion.preprocess.gap_safe import TARGET_COL
from busan_metro_congestion.preprocess.same_week import (
    MAX_HISTORY_GAP_DAYS,
    SAME_WEEK_FEATURES,
    add_same_week_features,
    attach_inference_same_week_features,
)

START = date(2023, 1, 1)
DAYS = 800
MAX_ACTUAL = START + timedelta(days=DAYS - 1)
YEAR_PLUS_WEEK = 371


def _history(stations: tuple[int, ...] = (101, 102)) -> pl.DataFrame:
    """값으로 (역, 날짜, 시간)을 되찾을 수 있는 실적 테이블: 역*1e6 + 날짜 순번*100 + 시간."""
    rows = [
        {
            "station_id": stn,
            "date": START + timedelta(days=d),
            "hour": h,
            TARGET_COL: float(stn * 1_000_000 + d * 100 + h),
            "is_holiday": d % 7 == 0,
        }
        for stn in stations
        for d in range(DAYS)
        for h in (8, 18)
    ]
    return pl.DataFrame(rows).with_columns(
        pl.col("station_id").cast(pl.Int64),
        pl.col("hour").cast(pl.Int8),
        pl.col(TARGET_COL).cast(pl.Float32),
    )


def _decode_day(value: float, station_id: int) -> date:
    return START + timedelta(days=int(round(value - station_id * 1_000_000)) // 100)


def _grid(gaps: range, stations: tuple[int, ...] = (101, 102)) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "station_id": stn,
                "target_date": MAX_ACTUAL + timedelta(days=g),
                "target_hour": h,
            }
            for stn in stations
            for g in gaps
            for h in (8, 18)
        ]
    ).with_columns(
        pl.col("station_id").cast(pl.Int64), pl.col("target_hour").cast(pl.Int8)
    )


def test_training_features_shift_exactly_one_or_two_years_and_validate_years():
    hist = _history()
    out = add_same_week_features(hist, years=1)
    assert out.height == hist.height
    assert out.select(SAME_WEEK_FEATURES).dtypes == [pl.Float32] * 3

    row = out.filter(
        (pl.col("station_id") == 102)
        & (pl.col("date") == START + timedelta(days=400))
        & (pl.col("hour") == 18)
    ).row(0, named=True)
    assert _decode_day(row["lag_364d"], 102) == START + timedelta(days=36)
    assert _decode_day(row["lag_371d"], 102) == START + timedelta(days=29)
    assert row["lag_364d_is_holiday"] == float(36 % 7 == 0)

    # 실적 이전 구간은 결측으로 남고 임의 대치하지 않는다
    early = out.filter(pl.col("date") < START + timedelta(days=YEAR_PLUS_WEEK))
    assert early["lag_371d"].null_count() == early.height

    two = add_same_week_features(hist, years=2).filter(
        (pl.col("station_id") == 101) & (pl.col("date") == START + timedelta(days=750))
    )
    assert {_decode_day(v, 101) for v in two["lag_364d"].to_list()} == {
        START + timedelta(days=750 - 728)
    }
    assert {_decode_day(v, 101) for v in two["lag_371d"].to_list()} == {
        START + timedelta(days=750 - 735)
    }

    for bad in (0, 3):
        with pytest.raises(ValueError, match="years"):
            add_same_week_features(hist, years=bad)


def test_inference_uses_only_published_actuals_and_switches_at_364_365():
    hist = _history()
    grid = _grid(range(-3, MAX_HISTORY_GAP_DAYS + 4))
    out, max_actual = attach_inference_same_week_features(grid, hist)
    assert max_actual == MAX_ACTUAL
    assert out.height == grid.height

    for stn in (101, 102):
        sub = out.filter(pl.col("station_id") == stn)
        gaps = sub["_gap_days"].to_numpy()
        years = sub["_history_years"].to_numpy()
        np.testing.assert_array_equal(
            years[(gaps >= -3) & (gaps <= 364)].astype(int), 1
        )
        np.testing.assert_array_equal(
            years[(gaps >= 365) & (gaps <= MAX_HISTORY_GAP_DAYS)].astype(int), 2
        )

        for r in sub.filter(pl.col("_history_years").is_not_null()).iter_rows(
            named=True
        ):
            lag = 364 * r["_history_years"]
            src = _decode_day(r["lag_364d"], stn)
            prev = _decode_day(r["lag_371d"], stn)
            assert src == r["target_date"] - timedelta(days=lag)
            assert prev == r["target_date"] - timedelta(days=lag + 7)
            # 입력에 쓴 실적은 모두 마지막 공개 실적일 이전
            assert src <= MAX_ACTUAL and prev <= MAX_ACTUAL

    over = out.filter(pl.col("_gap_days") > MAX_HISTORY_GAP_DAYS)
    assert over.height == 2 * 3 * 2
    assert over["_history_years"].null_count() == over.height
    assert not over["_tier1b_eligible"].any()
    assert over.select(SAME_WEEK_FEATURES).null_count().row(0) == (over.height,) * 3
    assert out.filter(pl.col("_gap_days") <= MAX_HISTORY_GAP_DAYS)[
        "_tier1b_eligible"
    ].all()


def test_inference_eligibility_limits_missing_actuals_and_errors():
    hist = _history()
    grid = _grid(range(1, 400), stations=(101, 102, 999))

    # 학습하지 않은 역, 사용자 지정 공백 한도, 실적 결측은 주 모델 대상에서 빠진다
    holed = hist.filter(
        ~(
            (pl.col("station_id") == 102)
            & (pl.col("date") == MAX_ACTUAL - timedelta(days=300))
        )
    )
    out, _ = attach_inference_same_week_features(
        grid, holed, trained_station_ids={101, 102}, max_gap_days=380
    )
    eligible = out.filter(pl.col("_tier1b_eligible"))
    assert set(eligible["station_id"].to_list()) == {101, 102}
    assert eligible["_gap_days"].max() == 380
    hole_target = MAX_ACTUAL + timedelta(days=64)
    hole_rows = out.filter(
        (pl.col("station_id") == 102) & (pl.col("target_date") == hole_target)
    )
    assert hole_rows["lag_364d"].null_count() == hole_rows.height == 2
    assert not hole_rows["_tier1b_eligible"].any()
    # 결측 날짜는 1주 뒤 예측일의 lag_371d에도 영향
    week_after = out.filter(
        (pl.col("station_id") == 102)
        & (pl.col("target_date") == hole_target + timedelta(days=7))
    )
    assert not week_after["_tier1b_eligible"].any()
    assert out.filter(pl.col("station_id") == 999)["_tier1b_eligible"].sum() == 0

    for bad_gap in (0, MAX_HISTORY_GAP_DAYS + 1):
        with pytest.raises(ValueError, match="max_gap_days"):
            attach_inference_same_week_features(grid, hist, max_gap_days=bad_gap)
    with pytest.raises(ValueError, match="비어 있습니다"):
        attach_inference_same_week_features(grid, hist.head(0))
    with pytest.raises(ValueError, match="Date 타입"):
        attach_inference_same_week_features(
            grid, hist.with_columns(pl.col("date").cast(pl.String))
        )
