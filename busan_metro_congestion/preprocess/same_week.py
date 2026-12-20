"""
운영 주 모델(Tier 1b) 입력: 예측일과 같은 요일의 1년 전·2년 전 확정 실적

공공데이터 포털 실적은 최대 약 2개월 늦게 공개되므로, 예측일 D와 마지막 공개 실적일 사이의
실적 공백(L = D - 마지막 실적일)은 예측 거리보다 길다. 주 모델은 예측 거리와 무관하게
같은 입력 3종(같은 요일 1년 전 실적, 그 1주 전 실적, 1년 전 날의 공휴일 여부)만 사용한다.

- L <= 364일: D-364, D-371 실적을 사용한다.
- 364 < L <= 728일: 1년 전 실적이 아직 공개되지 않았으므로 같은 자리에 D-728, D-735 실적을 넣는다.
- L > 728일, 실적 결측, 학습에 없던 역: 주 모델 대상에서 제외하고 Tier 0(달력+평균 프로파일)으로 예측한다.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from busan_metro_congestion.preprocess.gap_safe import (
    KEYS,
    TARGET_COL,
    TIER0_FEATURES,
)

YEAR_LAG_DAYS = 364
WEEK_DAYS = 7
MAX_LAG_YEARS = 2
MAX_HISTORY_GAP_DAYS = YEAR_LAG_DAYS * MAX_LAG_YEARS
MIN_MAIN_TIER_HISTORY_DAYS = YEAR_LAG_DAYS + WEEK_DAYS + 1

SAME_WEEK_FEATURES = ["lag_364d", "lag_371d", "lag_364d_is_holiday"]
MAIN_TIER_FEATURES = TIER0_FEATURES + SAME_WEEK_FEATURES


def _history_table(history_df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    return history_df.select(
        pl.col("station_id").cast(pl.Int64),
        pl.col("date").cast(pl.Date),
        pl.col("hour").cast(pl.Int8),
        pl.col(target_col).cast(pl.Float32).alias("_val"),
        pl.col("is_holiday").cast(pl.Float32).alias("_is_hol"),
    )


def _same_week_lookup(hist: pl.DataFrame, years: int, suffix: str = "") -> pl.DataFrame:
    """`years`년 전 같은 요일 실적과 그 1주 전 실적을 예측일 기준으로 옮긴 조회 테이블을 만듭니다."""
    lag = YEAR_LAG_DAYS * years
    cur = hist.select(
        "station_id",
        (pl.col("date") + pl.duration(days=lag)).alias("date"),
        "hour",
        pl.col("_val").alias(f"lag_364d{suffix}"),
        pl.col("_is_hol").alias(f"lag_364d_is_holiday{suffix}"),
    )
    prev = hist.select(
        "station_id",
        (pl.col("date") + pl.duration(days=lag + WEEK_DAYS)).alias("date"),
        "hour",
        pl.col("_val").alias(f"lag_371d{suffix}"),
    )
    return cur.join(prev, on=KEYS, how="full", coalesce=True)


def _join_lookup(
    df: pl.DataFrame,
    lookup: pl.DataFrame,
    date_col: str,
    hour_col: str,
) -> pl.DataFrame:
    renamed = lookup.rename({"date": date_col, "hour": hour_col}).with_columns(
        pl.col("station_id").cast(df["station_id"].dtype),
        pl.col(hour_col).cast(df[hour_col].dtype),
    )
    return df.join(
        renamed,
        on=["station_id", date_col, hour_col],
        how="left",
        maintain_order="left",
    )


def add_same_week_features(
    df: pl.DataFrame,
    years: int = 1,
    target_col: str = TARGET_COL,
) -> pl.DataFrame:
    """
    학습·평가 테이블에 같은 테이블의 실적으로 `years`년 전 같은 요일 입력 3종을 붙입니다.

    `years=2`는 1년이 넘는 예측에서 주 모델이 받는 입력(2년 전 실적)을 평가할 때 사용하며,
    열 이름은 주 모델 입력과 같게 유지합니다.
    """
    if years not in range(1, MAX_LAG_YEARS + 1):
        raise ValueError(f"years는 1 이상 {MAX_LAG_YEARS} 이하여야 합니다: {years}")
    lookup = _same_week_lookup(_history_table(df, target_col), years)
    res = _join_lookup(
        df.drop(SAME_WEEK_FEATURES, strict=False), lookup, "date", "hour"
    )
    return res.with_columns(pl.col(SAME_WEEK_FEATURES).cast(pl.Float32))


def attach_inference_same_week_features(
    target_grid_df: pl.DataFrame,
    history_df: pl.DataFrame,
    trained_station_ids: set[int] | None = None,
    max_gap_days: int = MAX_HISTORY_GAP_DAYS,
    date_col: str = "target_date",
    hour_col: str = "target_hour",
    target_col: str = TARGET_COL,
) -> tuple[pl.DataFrame, date]:
    """
    미래 예측 그리드에 공개된 실적만으로 주 모델 입력 3종과 행별 주 모델 적격 마스크를 붙입니다.

    추가 열:
    - `_gap_days`: 실적 공백 L(예측일 - 마지막 실적일)
    - `_history_years`: 입력에 쓴 실적의 연차(1 또는 2, 사용할 수 없으면 null)
    - `_tier1b_eligible`: 학습된 역이고 L <= max_gap_days이며 입력 3종이 모두 있는 행

    반환값:
        (입력·마스크가 붙은 DataFrame, history_df의 마지막 실적일)
    """
    if not 1 <= max_gap_days <= MAX_HISTORY_GAP_DAYS:
        raise ValueError(
            f"max_gap_days는 1 이상 {MAX_HISTORY_GAP_DAYS} 이하여야 합니다: {max_gap_days}"
        )
    if len(history_df) == 0:
        raise ValueError("과거 실적 테이블(history_df)이 비어 있습니다.")

    max_actual_raw = history_df["date"].max()
    if not isinstance(max_actual_raw, date):
        raise ValueError(
            "과거 실적 테이블의 'date' 컬럼이 유효한 Date 타입이 아닙니다."
        )

    hist = _history_table(history_df, target_col)
    res = target_grid_df.drop(
        [*SAME_WEEK_FEATURES, "_gap_days", "_history_years", "_tier1b_eligible"],
        strict=False,
    ).with_columns(
        (pl.col(date_col) - pl.lit(max_actual_raw))
        .dt.total_days()
        .cast(pl.Int32)
        .alias("_gap_days")
    )
    for years in range(1, MAX_LAG_YEARS + 1):
        res = _join_lookup(
            res,
            _same_week_lookup(hist, years, suffix=f"__y{years}"),
            date_col,
            hour_col,
        )

    gap = pl.col("_gap_days")
    years_expr = (
        pl.when(gap > max_gap_days)
        .then(None)
        .when(gap <= YEAR_LAG_DAYS)
        .then(pl.lit(1))
        .otherwise(pl.lit(2))
        .cast(pl.Int8)
    )
    picked = [
        pl.when(years_expr == 1)
        .then(pl.col(f"{c}__y1"))
        .when(years_expr == 2)
        .then(pl.col(f"{c}__y2"))
        .otherwise(None)
        .cast(pl.Float32)
        .alias(c)
        for c in SAME_WEEK_FEATURES
    ]
    trained = (
        pl.col("station_id").is_in(sorted(trained_station_ids))
        if trained_station_ids is not None
        else pl.lit(True)
    )
    res = (
        res.with_columns(*picked, years_expr.alias("_history_years"))
        .drop(
            [
                f"{c}__y{y}"
                for c in SAME_WEEK_FEATURES
                for y in range(1, MAX_LAG_YEARS + 1)
            ]
        )
        .with_columns(
            (
                trained
                & pl.col("_history_years").is_not_null()
                & pl.all_horizontal(
                    [pl.col(c).is_not_null() for c in SAME_WEEK_FEATURES]
                )
            ).alias("_tier1b_eligible")
        )
    )
    return res, max_actual_raw
