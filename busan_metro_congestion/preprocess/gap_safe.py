"""
공백기 내성(Gap-Safe) 운영 피처 엔지니어링 및 역별 기저 프로파일 인코더

공공데이터 포털의 월별 지연 갱신(최대 60일) + 미래 14일 배치 추론(총 74일)을
완전히 커버하기 위해 77일(11주) 이전 확정 실적과 전년 동기(52~53주 전) 실적만 사용합니다.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from busan_metro_congestion.modeling.baseline import OPERATIONAL_FEATURES

TARGET_COL = "accumulated_passengers"
KEYS = ["station_id", "date", "hour"]

# 11주(77일) = 최대 60일 공공데이터 지연 + 14일 미래 배치 추론(74일)을 요일 정렬 유지하며 커버
GAP_DAYS = 77
YOY_LAG_DAYS = 364
YOY_PREV_LAG_DAYS = 371
MIN_TIER1B_HISTORY_DAYS = 372

PROFILE_FEATURES = [
    "profile_stn_daytype_hour",
    "profile_stn_weekday_hour",
]

TIER0_FEATURES = OPERATIONAL_FEATURES + PROFILE_FEATURES

GAP_SAFE_RECENT_FEATURES = [
    "lag_77d",
    "lag_84d",
    "lag_91d",
    "lag_98d",
    "mean_4w_77d",
    "lag_77d_is_holiday",
    "mean_7d_77d",
    "total_7d_77d",
    "trend_7d_77d",
]

GAP_SAFE_YOY_FEATURES = [
    "lag_364d",
    "lag_371d",
    "lag_364d_is_holiday",
    "yoy_station_ratio_77d",
    "yoy_scaled_lag_364d",
]

GAP_SAFE_HISTORY_FEATURES = GAP_SAFE_RECENT_FEATURES + GAP_SAFE_YOY_FEATURES
TIER1B_FEATURES = TIER0_FEATURES + GAP_SAFE_HISTORY_FEATURES


def _shift_date(days: int, date_col: str = "date") -> pl.Expr:
    return (pl.col(date_col) + pl.duration(days=days)).alias(date_col)


def add_day_type(df: pl.DataFrame, date_col: str = "date") -> pl.DataFrame:
    """요일 정수(weekday_num: 월=1..일=7) 및 요일 유형(day_type: 0=평일, 1=토, 2=일·공휴일)을 추가합니다."""
    wd = pl.col(date_col).dt.weekday()
    is_hol = (
        pl.col("is_holiday").cast(pl.Boolean)
        if "is_holiday" in df.columns
        else pl.lit(False)
    )
    day_type = (
        pl.when(is_hol | (wd == 7))
        .then(pl.lit(2, dtype=pl.Int8))
        .when(wd == 6)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("day_type")
    )
    return df.with_columns(wd.cast(pl.Int8).alias("weekday_num"), day_type)


class StationProfileEncoder:
    """
    학습 구간만으로 (역×요일유형×시간대), (역×요일×시간대) 기저 프로파일을 산출하는 인코더.

    - 학습 행(fit_transform): 날짜 단위 K-Fold OOF 계산으로 동일 날짜 누출 차단
    - 평가/추론 행(transform): 학습 전체 집계 매핑을 O(1) 조인 (미관측 역은 전역 평균으로 폴백)
    """

    def __init__(
        self,
        smoothing: float = 5.0,
        n_splits: int = 5,
        seed: int = 42,
    ) -> None:
        self.smoothing = float(smoothing)
        self.n_splits = int(n_splits)
        self.seed = int(seed)
        self.global_mean: float = 0.0
        self.station_means: pl.DataFrame | None = None
        self.daytype_profile: pl.DataFrame | None = None
        self.weekday_profile: pl.DataFrame | None = None

    @staticmethod
    def _aggregate_profile(
        src: pl.DataFrame,
        station_means: pl.DataFrame,
        global_mean: float,
        group_cols: list[str],
        out_col: str,
        target_col: str,
        smoothing: float,
    ) -> pl.DataFrame:
        return (
            src.group_by(group_cols)
            .agg(
                pl.col(target_col).cast(pl.Float64).sum().alias("_s"),
                pl.len().alias("_n"),
            )
            .join(station_means, on="station_id", how="left")
            .with_columns(
                (
                    (
                        pl.col("_s")
                        + smoothing * pl.col("_stn_mean").fill_null(global_mean)
                    )
                    / (pl.col("_n") + smoothing)
                )
                .cast(pl.Float32)
                .alias(out_col)
            )
            .select([*group_cols, out_col])
        )

    def fit_transform(
        self,
        df: pl.DataFrame,
        target_col: str = TARGET_COL,
        date_col: str = "date",
        hour_col: str = "hour",
    ) -> pl.DataFrame:
        """날짜 단위 K-Fold OOF 프로파일을 학습 데이터에 부착하고 전체 학습 매핑을 저장합니다."""
        if len(df) == 0:
            raise ValueError(
                "빈 DataFrame으로 StationProfileEncoder를 학습할 수 없습니다."
            )

        work = (
            add_day_type(df, date_col=date_col)
            if "day_type" not in df.columns or "weekday_num" not in df.columns
            else df
        )
        work = work.drop(PROFILE_FEATURES, strict=False)

        self.global_mean = float(work[target_col].cast(pl.Float64).mean() or 0.0)
        self.station_means = work.group_by("station_id").agg(
            pl.col(target_col).cast(pl.Float64).mean().alias("_stn_mean")
        )
        self.daytype_profile = self._aggregate_profile(
            work,
            self.station_means,
            self.global_mean,
            ["station_id", "day_type", hour_col],
            "profile_stn_daytype_hour",
            target_col,
            self.smoothing,
        ).rename({hour_col: "hour"})
        self.weekday_profile = self._aggregate_profile(
            work,
            self.station_means,
            self.global_mean,
            ["station_id", "weekday_num", hour_col],
            "profile_stn_weekday_hour",
            target_col,
            self.smoothing,
        ).rename({hour_col: "hour"})

        unique_dates = work[date_col].unique().sort().to_numpy()
        eff_splits = min(self.n_splits, len(unique_dates))
        if eff_splits < 2:
            return self.transform(work, date_col=date_col, hour_col=hour_col)

        rng = np.random.default_rng(self.seed)
        folds = rng.integers(0, eff_splits, size=len(unique_dates))
        # 모든 폴드가 최소 1개 날짜를 갖도록 순환 보정
        if len(np.unique(folds)) < eff_splits:
            folds = np.arange(len(unique_dates)) % eff_splits
        date_fold = pl.DataFrame({date_col: unique_dates, "_fold": folds})
        tr = work.join(date_fold, on=date_col, how="left")

        fold_frames: list[pl.DataFrame] = []
        for k in range(eff_splits):
            fit_part = tr.filter(pl.col("_fold") != k)
            val_part = tr.filter(pl.col("_fold") == k)
            if len(val_part) == 0:
                continue
            fit_stn_means = fit_part.group_by("station_id").agg(
                pl.col(target_col).cast(pl.Float64).mean().alias("_stn_mean")
            )
            fit_global = float(
                fit_part[target_col].cast(pl.Float64).mean() or self.global_mean
            )
            p1 = self._aggregate_profile(
                fit_part,
                fit_stn_means,
                fit_global,
                ["station_id", "day_type", hour_col],
                "profile_stn_daytype_hour",
                target_col,
                self.smoothing,
            )
            p2 = self._aggregate_profile(
                fit_part,
                fit_stn_means,
                fit_global,
                ["station_id", "weekday_num", hour_col],
                "profile_stn_weekday_hour",
                target_col,
                self.smoothing,
            )
            merged = (
                val_part.join(p1, on=["station_id", "day_type", hour_col], how="left")
                .join(p2, on=["station_id", "weekday_num", hour_col], how="left")
                .join(fit_stn_means, on="station_id", how="left")
                .with_columns(
                    pl.col("profile_stn_daytype_hour")
                    .fill_null(pl.col("_stn_mean"))
                    .fill_null(fit_global)
                    .cast(pl.Float32),
                    pl.col("profile_stn_weekday_hour")
                    .fill_null(pl.col("profile_stn_daytype_hour"))
                    .fill_null(pl.col("_stn_mean"))
                    .fill_null(fit_global)
                    .cast(pl.Float32),
                )
                .drop(["_fold", "_stn_mean"])
            )
            fold_frames.append(merged)

        return pl.concat(fold_frames).sort(["station_id", date_col, hour_col])

    def transform(
        self,
        df: pl.DataFrame,
        date_col: str = "date",
        hour_col: str = "hour",
    ) -> pl.DataFrame:
        """저장된 학습 프로파일 매핑을 평가·추론 데이터에 부착합니다."""
        if (
            self.daytype_profile is None
            or self.weekday_profile is None
            or self.station_means is None
        ):
            raise RuntimeError("StationProfileEncoder가 아직 fit되지 않았습니다.")

        work = (
            add_day_type(df, date_col=date_col)
            if "day_type" not in df.columns or "weekday_num" not in df.columns
            else df
        )
        work = work.drop(PROFILE_FEATURES, strict=False)

        p1 = self.daytype_profile.rename({"hour": hour_col}).with_columns(
            pl.col("station_id").cast(work["station_id"].dtype),
            pl.col(hour_col).cast(work[hour_col].dtype),
        )
        p2 = self.weekday_profile.rename({"hour": hour_col}).with_columns(
            pl.col("station_id").cast(work["station_id"].dtype),
            pl.col(hour_col).cast(work[hour_col].dtype),
        )
        stn_m = self.station_means.with_columns(
            pl.col("station_id").cast(work["station_id"].dtype)
        )

        return (
            work.join(
                p1,
                on=["station_id", "day_type", hour_col],
                how="left",
                maintain_order="left",
            )
            .join(
                p2,
                on=["station_id", "weekday_num", hour_col],
                how="left",
                maintain_order="left",
            )
            .join(stn_m, on="station_id", how="left", maintain_order="left")
            .with_columns(
                pl.col("profile_stn_daytype_hour")
                .fill_null(pl.col("_stn_mean"))
                .fill_null(self.global_mean)
                .cast(pl.Float32),
                pl.col("profile_stn_weekday_hour")
                .fill_null(pl.col("profile_stn_daytype_hour"))
                .fill_null(pl.col("_stn_mean"))
                .fill_null(self.global_mean)
                .cast(pl.Float32),
            )
            .drop("_stn_mean")
        )

    def save_mapping(self, path: Path | str) -> Path:
        """프로파일 매핑 테이블을 단일 Parquet 파일로 영속화합니다."""
        if (
            self.daytype_profile is None
            or self.weekday_profile is None
            or self.station_means is None
        ):
            raise RuntimeError(
                "저장할 프로파일 매핑이 없습니다. 먼저 fit_transform을 실행하세요."
            )

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        dt_df = self.daytype_profile.select(
            pl.lit("daytype").alias("kind"),
            pl.col("station_id").cast(pl.Int64),
            pl.col("day_type").cast(pl.Int8).alias("key"),
            pl.col("hour").cast(pl.Int8),
            pl.col("profile_stn_daytype_hour").cast(pl.Float64).alias("value"),
        )
        wd_df = self.weekday_profile.select(
            pl.lit("weekday").alias("kind"),
            pl.col("station_id").cast(pl.Int64),
            pl.col("weekday_num").cast(pl.Int8).alias("key"),
            pl.col("hour").cast(pl.Int8),
            pl.col("profile_stn_weekday_hour").cast(pl.Float64).alias("value"),
        )
        stn_df = self.station_means.select(
            pl.lit("station_mean").alias("kind"),
            pl.col("station_id").cast(pl.Int64),
            pl.lit(-1, dtype=pl.Int8).alias("key"),
            pl.lit(0, dtype=pl.Int8).alias("hour"),
            pl.col("_stn_mean").cast(pl.Float64).alias("value"),
        )
        glob_df = pl.DataFrame(
            {
                "kind": ["global_mean"],
                "station_id": pl.Series([-1], dtype=pl.Int64),
                "key": pl.Series([-1], dtype=pl.Int8),
                "hour": pl.Series([0], dtype=pl.Int8),
                "value": pl.Series([self.global_mean], dtype=pl.Float64),
            }
        )
        pl.concat([dt_df, wd_df, stn_df, glob_df]).write_parquet(target)
        return target

    @classmethod
    def load_mapping(cls, path: Path | str) -> StationProfileEncoder:
        """저장된 Parquet 파일에서 StationProfileEncoder를 복원합니다."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"역사 프로파일 매핑 파일이 존재하지 않습니다: {p}")

        raw = pl.read_parquet(p)
        enc = cls()
        glob_rows = raw.filter(pl.col("kind") == "global_mean")
        if len(glob_rows) == 0:
            raise ValueError(f"프로파일 매핑 파일에 global_mean이 누락되었습니다: {p}")
        enc.global_mean = float(glob_rows["value"][0])

        enc.station_means = raw.filter(pl.col("kind") == "station_mean").select(
            pl.col("station_id").cast(pl.Int64),
            pl.col("value").cast(pl.Float64).alias("_stn_mean"),
        )
        enc.daytype_profile = raw.filter(pl.col("kind") == "daytype").select(
            pl.col("station_id").cast(pl.Int64),
            pl.col("key").cast(pl.Int8).alias("day_type"),
            pl.col("hour").cast(pl.Int8),
            pl.col("value").cast(pl.Float32).alias("profile_stn_daytype_hour"),
        )
        enc.weekday_profile = raw.filter(pl.col("kind") == "weekday").select(
            pl.col("station_id").cast(pl.Int64),
            pl.col("key").cast(pl.Int8).alias("weekday_num"),
            pl.col("hour").cast(pl.Int8),
            pl.col("value").cast(pl.Float32).alias("profile_stn_weekday_hour"),
        )
        return enc


def _compute_history_lookup_tables(
    history_df: pl.DataFrame,
    gap_days: int = GAP_DAYS,
    target_col: str = TARGET_COL,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """실적 테이블로부터 시프트 조인용 일별·시간별 롤링 룩업 테이블을 생성합니다."""
    hist = history_df.select(
        [
            pl.col("station_id").cast(pl.Int64),
            pl.col("date").cast(pl.Date),
            pl.col("hour").cast(pl.Int8),
            pl.col(target_col).cast(pl.Float64).alias("_val"),
            pl.col("is_holiday").cast(pl.Float32).alias("_is_hol"),
        ]
    ).sort(["station_id", "date", "hour"])

    holidays = hist.select("date", "_is_hol").unique("date")

    same_hour_7d = hist.sort("date").select(
        "station_id",
        _shift_date(gap_days),
        "hour",
        pl.col("_val")
        .rolling_mean_by(pl.col("date"), window_size="7d")
        .over(["station_id", "hour"])
        .alias("mean_7d_77d"),
    )

    daily = (
        hist.group_by(["station_id", "date"])
        .agg(pl.col("_val").sum().alias("_total"))
        .sort("date")
        .with_columns(
            pl.col("_total")
            .rolling_sum_by(pl.col("date"), window_size="7d")
            .over("station_id")
            .alias("total_7d"),
            pl.col("_total")
            .rolling_mean_by(pl.col("date"), window_size="28d")
            .over("station_id")
            .alias("mean_28d_daily"),
        )
    )
    prev_7d = daily.select(
        "station_id", _shift_date(7), pl.col("total_7d").alias("_prev_7d")
    )
    totals_gap = (
        daily.join(prev_7d, on=["station_id", "date"], how="left")
        .with_columns(
            pl.when(pl.col("_prev_7d") > 0)
            .then(pl.col("total_7d") / pl.col("_prev_7d"))
            .otherwise(1.0)
            .alias("trend_7d_77d")
        )
        .select(
            "station_id",
            _shift_date(gap_days),
            pl.col("total_7d").alias("total_7d_77d"),
            "trend_7d_77d",
            pl.col("mean_28d_daily").alias("_recent_28d_gap"),
        )
    )
    yoy_prev_28 = daily.select(
        "station_id",
        _shift_date(gap_days + YOY_LAG_DAYS),
        pl.col("mean_28d_daily").alias("_yoy_28d_gap"),
    )
    return (
        hist,
        holidays,
        same_hour_7d,
        totals_gap.join(yoy_prev_28, on=["station_id", "date"], how="left"),
    )


def add_gap_safe_features(
    df: pl.DataFrame,
    gap_days: int = GAP_DAYS,
    target_col: str = TARGET_COL,
) -> pl.DataFrame:
    """
    학습/평가용 전체 피처 테이블에 D-gap_days 이전 확정 실적과 전년 동기(YoY) 피처 14종을 추가합니다.
    """
    res = add_day_type(df, date_col="date").drop(
        GAP_SAFE_HISTORY_FEATURES, strict=False
    )
    hist, holidays, same_hour_7d, totals_and_yoy = _compute_history_lookup_tables(
        df, gap_days=gap_days, target_col=target_col
    )

    lag_offsets = (
        (gap_days, "lag_77d"),
        (gap_days + 7, "lag_84d"),
        (gap_days + 14, "lag_91d"),
        (gap_days + 21, "lag_98d"),
        (YOY_LAG_DAYS, "lag_364d"),
        (YOY_PREV_LAG_DAYS, "lag_371d"),
    )
    for offset, col_name in lag_offsets:
        lagged = hist.select(
            "station_id", _shift_date(offset), "hour", pl.col("_val").alias(col_name)
        )
        res = res.join(lagged, on=KEYS, how="left")

    for offset, col_name in (
        (gap_days, "lag_77d_is_holiday"),
        (YOY_LAG_DAYS, "lag_364d_is_holiday"),
    ):
        res = res.join(
            holidays.select(_shift_date(offset), pl.col("_is_hol").alias(col_name)),
            on="date",
            how="left",
        )

    res = (
        res.join(same_hour_7d, on=KEYS, how="left")
        .join(totals_and_yoy, on=["station_id", "date"], how="left")
        .with_columns(
            pl.mean_horizontal("lag_77d", "lag_84d", "lag_91d", "lag_98d").alias(
                "mean_4w_77d"
            ),
            pl.when(pl.col("_yoy_28d_gap") > 0)
            .then((pl.col("_recent_28d_gap") / pl.col("_yoy_28d_gap")).clip(0.5, 2.0))
            .otherwise(1.0)
            .alias("yoy_station_ratio_77d"),
        )
        .with_columns(
            (pl.col("lag_364d") * pl.col("yoy_station_ratio_77d")).alias(
                "yoy_scaled_lag_364d"
            )
        )
        .drop(["_recent_28d_gap", "_yoy_28d_gap"])
    )
    return res.with_columns(pl.col(GAP_SAFE_HISTORY_FEATURES).cast(pl.Float32)).sort(
        KEYS
    )


def attach_inference_gap_safe_features(
    target_grid_df: pl.DataFrame,
    history_df: pl.DataFrame,
    trained_station_ids: set[int] | None = None,
    gap_days: int = GAP_DAYS,
    date_col: str = "target_date",
    hour_col: str = "target_hour",
) -> tuple[pl.DataFrame, date]:
    """
    미래 배치 추론 그리드(target_grid_df)에 과거 확정 실적(history_df)으로부터
    Gap-Safe 77d + YoY 피처 14종과 행별 Tier 1b 적격 마스크('_tier1b_eligible')를 부착합니다.

    반환값:
        (피처·마스크가 부착된 DataFrame, history_df의 max_actual_date)
    """
    if len(history_df) == 0:
        raise ValueError("과거 실적 테이블(history_df)이 비어 있습니다.")

    max_actual_raw = history_df["date"].max()
    if not isinstance(max_actual_raw, date):
        raise ValueError(
            "과거 실적 테이블의 'date' 컬럼이 유효한 Date 타입이 아닙니다."
        )

    res = add_day_type(target_grid_df, date_col=date_col).drop(
        [*GAP_SAFE_HISTORY_FEATURES, "_gap_days", "_tier1b_eligible"], strict=False
    )

    hist, holidays, same_hour_7d, totals_and_yoy = _compute_history_lookup_tables(
        history_df, gap_days=gap_days, target_col=TARGET_COL
    )

    # 추론 그리드의 date_col / hour_col 이름에 맞춰 조인
    lag_offsets = (
        (gap_days, "lag_77d"),
        (gap_days + 7, "lag_84d"),
        (gap_days + 14, "lag_91d"),
        (gap_days + 21, "lag_98d"),
        (YOY_LAG_DAYS, "lag_364d"),
        (YOY_PREV_LAG_DAYS, "lag_371d"),
    )
    for offset, col_name in lag_offsets:
        lagged = hist.select(
            pl.col("station_id").cast(res["station_id"].dtype),
            (pl.col("date") + pl.duration(days=offset)).alias(date_col),
            pl.col("hour").cast(res[hour_col].dtype).alias(hour_col),
            pl.col("_val").alias(col_name),
        )
        res = res.join(
            lagged,
            on=["station_id", date_col, hour_col],
            how="left",
            maintain_order="left",
        )

    for offset, col_name in (
        (gap_days, "lag_77d_is_holiday"),
        (YOY_LAG_DAYS, "lag_364d_is_holiday"),
    ):
        res = res.join(
            holidays.select(
                (pl.col("date") + pl.duration(days=offset)).alias(date_col),
                pl.col("_is_hol").alias(col_name),
            ),
            on=date_col,
            how="left",
            maintain_order="left",
        )

    sh_renamed = same_hour_7d.select(
        pl.col("station_id").cast(res["station_id"].dtype),
        pl.col("date").alias(date_col),
        pl.col("hour").cast(res[hour_col].dtype).alias(hour_col),
        pl.col("mean_7d_77d"),
    )
    tot_renamed = totals_and_yoy.select(
        pl.col("station_id").cast(res["station_id"].dtype),
        pl.col("date").alias(date_col),
        pl.col("total_7d_77d"),
        pl.col("trend_7d_77d"),
        pl.col("_recent_28d_gap"),
        pl.col("_yoy_28d_gap"),
    )

    res = (
        res.join(
            sh_renamed,
            on=["station_id", date_col, hour_col],
            how="left",
            maintain_order="left",
        )
        .join(
            tot_renamed,
            on=["station_id", date_col],
            how="left",
            maintain_order="left",
        )
        .with_columns(
            pl.mean_horizontal("lag_77d", "lag_84d", "lag_91d", "lag_98d").alias(
                "mean_4w_77d"
            ),
            pl.when(pl.col("_yoy_28d_gap") > 0)
            .then((pl.col("_recent_28d_gap") / pl.col("_yoy_28d_gap")).clip(0.5, 2.0))
            .otherwise(1.0)
            .alias("yoy_station_ratio_77d"),
        )
        .with_columns(
            (pl.col("lag_364d") * pl.col("yoy_station_ratio_77d")).alias(
                "yoy_scaled_lag_364d"
            )
        )
        .drop(["_recent_28d_gap", "_yoy_28d_gap"])
        .with_columns(pl.col(GAP_SAFE_HISTORY_FEATURES).cast(pl.Float32))
    )

    # 인코더 7일 창(D-(gap+6)..D-gap, D-370..D-364)의 완전성까지 역×날짜 단위로 검사
    hist_day_complete = (
        hist.group_by(["station_id", "date"])
        .agg(pl.len().alias("_hcnt"))
        .filter(pl.col("_hcnt") == 24)
        .select("station_id", "date")
    )
    complete_pairs = set(
        zip(
            hist_day_complete["station_id"].to_list(),
            hist_day_complete["date"].to_list(),
        )
    )

    unique_pairs = res.select(["station_id", date_col]).unique()
    enc_offsets = list(range(-(gap_days + 6), -gap_days + 1)) + list(
        range(-(YOY_LAG_DAYS + 6), -YOY_LAG_DAYS + 1)
    )
    eligible_flags: list[bool] = []
    for stn_id, tgt_d in zip(
        unique_pairs["station_id"].to_list(), unique_pairs[date_col].to_list()
    ):
        if trained_station_ids is not None and int(stn_id) not in trained_station_ids:
            eligible_flags.append(False)
            continue
        if (tgt_d - max_actual_raw).days > gap_days:
            eligible_flags.append(False)
            continue
        ok = all(
            (int(stn_id), tgt_d + timedelta(days=off)) in complete_pairs
            for off in enc_offsets
        )
        eligible_flags.append(ok)

    pair_flags = unique_pairs.with_columns(
        pl.Series("_enc_complete", eligible_flags, dtype=pl.Boolean)
    )
    no_feature_nulls = pl.all_horizontal(
        [pl.col(c).is_not_null() for c in GAP_SAFE_HISTORY_FEATURES]
    )

    res = (
        res.join(
            pair_flags,
            on=["station_id", date_col],
            how="left",
            maintain_order="left",
        )
        .with_columns(
            (pl.col(date_col) - pl.lit(max_actual_raw))
            .dt.total_days()
            .cast(pl.Int32)
            .alias("_gap_days"),
            (pl.col("_enc_complete").fill_null(False) & no_feature_nulls).alias(
                "_tier1b_eligible"
            ),
        )
        .drop("_enc_complete")
    )
    return res, max_actual_raw
