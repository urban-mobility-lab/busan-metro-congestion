"""
공백기 내성(Gap-Safe 77d + YoY) 피처, Day-Ahead 신경망(Tier 0 / Tier 1b),
결정론적 3구간 승격 게이트 단위 테스트
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from busan_metro_congestion.modeling.day_ahead_net import (
    DayAheadBundle,
    DayAheadNet,
    fit_day_ahead_bundle,
    load_day_ahead_config,
    predict_day_ahead_bundle,
)
from busan_metro_congestion.modeling.metrics import calculate_rmse
from busan_metro_congestion.modeling.promotion_gate import (
    compute_eval_diagnostics,
    evaluate_promotion_gate,
)
from busan_metro_congestion.preprocess.gap_safe import (
    GAP_DAYS,
    GAP_SAFE_HISTORY_FEATURES,
    PROFILE_FEATURES,
    TARGET_COL,
    YOY_LAG_DAYS,
    StationProfileEncoder,
    add_day_type,
    add_gap_safe_features,
    attach_inference_gap_safe_features,
)

CPU = torch.device("cpu")


def make_synthetic_operational_df(
    start: date,
    days: int,
    stations: tuple[int, ...] = (101, 102),
) -> pl.DataFrame:
    """역×일×24시간 완전 격자의 합성 운영 피처 테이블을 생성합니다."""
    rows: list[dict] = []
    rng = np.random.default_rng(7)
    for stn in stations:
        for d_off in range(days):
            cur = start + timedelta(days=d_off)
            wd = cur.weekday()
            is_wknd = wd >= 5
            is_hol = (cur.month == 1 and cur.day == 1) or (
                cur.day == 15 and cur.month == 8
            )
            is_eve = (cur + timedelta(days=1)).month == 1 and (
                cur + timedelta(days=1)
            ).day == 1
            season = (cur.month % 12) // 3 + 1
            m_rad = 2.0 * math.pi * cur.month / 12.0
            w_rad = 2.0 * math.pi * wd / 7.0
            for hr in range(1, 25):
                h_rad = 2.0 * math.pi * hr / 24.0
                base = (
                    120.0 * (stn % 100) + 15.0 * hr + (40.0 if not is_wknd else -20.0)
                )
                rows.append(
                    {
                        "station_id": stn,
                        "line_num": 1,
                        "datetime": datetime(cur.year, cur.month, cur.day)
                        + timedelta(hours=hr - 1),
                        "date": cur,
                        "hour": hr,
                        TARGET_COL: max(base + float(rng.normal(0.0, 5.0)), 0.0),
                        "station_target_encoded": 150.0,
                        "is_weekend": is_wknd,
                        "is_holiday": is_hol,
                        "is_holiday_eve": is_eve,
                        "season": season,
                        "hour_sin": math.sin(h_rad),
                        "hour_cos": math.cos(h_rad),
                        "month_sin": math.sin(m_rad),
                        "month_cos": math.cos(m_rad),
                        "weekday_sin": math.sin(w_rad),
                        "weekday_cos": math.cos(w_rad),
                    }
                )
    return pl.DataFrame(rows).with_columns(
        pl.col("station_id").cast(pl.Int64),
        pl.col("line_num").cast(pl.Int8),
        pl.col("hour").cast(pl.Int8),
        pl.col("season").cast(pl.Int8),
        pl.col(TARGET_COL).cast(pl.Float32),
        pl.col("station_target_encoded").cast(pl.Float32),
        pl.col("hour_sin").cast(pl.Float32),
        pl.col("hour_cos").cast(pl.Float32),
        pl.col("month_sin").cast(pl.Float32),
        pl.col("month_cos").cast(pl.Float32),
        pl.col("weekday_sin").cast(pl.Float32),
        pl.col("weekday_cos").cast(pl.Float32),
    )


def test_add_day_type_classification_and_missing_holiday():
    """평일/토요일/일요일/평일 공휴일 분류 및 is_holiday 컬럼 부재 시 기본 동작을 검증합니다."""
    # 2024-01-01(월, 공휴일), 2024-01-02(화, 평일), 2024-01-06(토), 2024-01-07(일)
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 6),
                date(2024, 1, 7),
            ],
            "is_holiday": [True, False, False, False],
        }
    )
    out = add_day_type(df)
    assert out["weekday_num"].to_list() == [1, 2, 6, 7]
    assert out["day_type"].to_list() == [2, 0, 1, 2]

    out_no_hol = add_day_type(df.drop("is_holiday"))
    assert out_no_hol["day_type"].to_list() == [0, 0, 1, 2]


def test_gap_safe_features_values_boundaries_yoy_ratio_and_station_isolation():
    """Gap-Safe 14개 피처의 수식 정합성, 77일 공백 양·음 경계, YoY 비율 클리핑 및 다중 역 격리를 검증합니다."""
    # 490일(> 77 + 364 + 28) 구간을 사용해 _yoy_28d_gap 비율 계산과 클리핑까지 모두 실행
    base_df = make_synthetic_operational_df(
        date(2023, 1, 1), days=490, stations=(101, 102, 103)
    )
    # 2024년 이후 역별 성장률을 다르게 부여:
    # - 역 101: ×1.4 (클리핑 범위 [0.5, 2.0] 내부)
    # - 역 102: ×5.0 (상한 2.0 클리핑)
    # - 역 103: ×0.1 (하한 0.5 클리핑)
    df = base_df.with_columns(
        pl.when(pl.col("date") >= date(2024, 1, 1))
        .then(
            pl.when(pl.col("station_id") == 101)
            .then(pl.col(TARGET_COL) * 1.4)
            .when(pl.col("station_id") == 102)
            .then(pl.col(TARGET_COL) * 5.0)
            .otherwise(pl.col(TARGET_COL) * 0.1)
        )
        .otherwise(pl.col(TARGET_COL))
        .cast(pl.Float32)
        .alias(TARGET_COL)
    )
    target_day = date(
        2024, 5, 1
    )  # 시작일 + 486일 (D-77 = 2024-02-14, D-441 = 2023-02-15)
    target_hour = 9

    enriched = add_gap_safe_features(df, gap_days=GAP_DAYS)
    row101 = enriched.filter(
        (pl.col("station_id") == 101)
        & (pl.col("date") == target_day)
        & (pl.col("hour") == target_hour)
    )
    assert len(row101) == 1
    assert (
        row101.select(GAP_SAFE_HISTORY_FEATURES).null_count().sum_horizontal().item()
        == 0
    )

    def _val(stn: int, d: date, hr: int) -> float:
        return float(
            df.filter(
                (pl.col("station_id") == stn)
                & (pl.col("date") == d)
                & (pl.col("hour") == hr)
            )[TARGET_COL][0]
        )

    def _daily_sum(stn: int, d: date) -> float:
        return float(
            df.filter((pl.col("station_id") == stn) & (pl.col("date") == d))[
                TARGET_COL
            ].sum()
        )

    # 1) 14개 피처 수식 정합성 직접 검증
    lag_days = (77, 84, 91, 98, 364, 371)
    for ld in lag_days:
        assert row101[f"lag_{ld}d"][0] == pytest.approx(
            _val(101, target_day - timedelta(days=ld), target_hour), rel=1e-4
        )
    expected_mean_4w = np.mean(
        [
            _val(101, target_day - timedelta(days=ld), target_hour)
            for ld in (77, 84, 91, 98)
        ]
    )
    assert row101["mean_4w_77d"][0] == pytest.approx(expected_mean_4w, rel=1e-4)

    expected_mean_7d = np.mean(
        [
            _val(101, target_day - timedelta(days=GAP_DAYS + k), target_hour)
            for k in range(7)
        ]
    )
    assert row101["mean_7d_77d"][0] == pytest.approx(expected_mean_7d, rel=1e-4)

    recent_7d_total = sum(
        _daily_sum(101, target_day - timedelta(days=GAP_DAYS + k)) for k in range(7)
    )
    prev_7d_total = sum(
        _daily_sum(101, target_day - timedelta(days=GAP_DAYS + 7 + k)) for k in range(7)
    )
    assert row101["total_7d_77d"][0] == pytest.approx(recent_7d_total, rel=1e-4)
    assert row101["trend_7d_77d"][0] == pytest.approx(
        recent_7d_total / prev_7d_total, rel=1e-4
    )

    recent_28d_mean = np.mean(
        [_daily_sum(101, target_day - timedelta(days=GAP_DAYS + k)) for k in range(28)]
    )
    yoy_28d_mean = np.mean(
        [
            _daily_sum(101, target_day - timedelta(days=GAP_DAYS + YOY_LAG_DAYS + k))
            for k in range(28)
        ]
    )
    expected_ratio_101 = float(np.clip(recent_28d_mean / yoy_28d_mean, 0.5, 2.0))
    assert 1.2 < expected_ratio_101 < 1.6
    assert row101["yoy_station_ratio_77d"][0] == pytest.approx(
        expected_ratio_101, rel=1e-4
    )
    assert row101["yoy_scaled_lag_364d"][0] == pytest.approx(
        row101["lag_364d"][0] * expected_ratio_101, rel=1e-4
    )

    # 2) YoY 비율 상·하한 클리핑(2.0 / 0.5) 검증
    ratio_102 = enriched.filter(
        (pl.col("station_id") == 102)
        & (pl.col("date") == target_day)
        & (pl.col("hour") == target_hour)
    )["yoy_station_ratio_77d"][0]
    ratio_103 = enriched.filter(
        (pl.col("station_id") == 103)
        & (pl.col("date") == target_day)
        & (pl.col("hour") == target_hour)
    )["yoy_station_ratio_77d"][0]
    assert ratio_102 == pytest.approx(2.0, abs=1e-5)
    assert ratio_103 == pytest.approx(0.5, abs=1e-5)

    # 3) 공휴일 래그 검증 (D = 2024-03-18 -> D-77 = 2024-01-01 신정 공휴일)
    hol_check = enriched.filter(
        (pl.col("station_id") == 101)
        & (pl.col("date") == date(2024, 1, 1) + timedelta(days=GAP_DAYS))
        & (pl.col("hour") == target_hour)
    )
    assert hol_check["lag_77d_is_holiday"][0] == pytest.approx(1.0)
    yoy_hol_check = enriched.filter(
        (pl.col("station_id") == 101)
        & (pl.col("date") == date(2023, 1, 1) + timedelta(days=YOY_LAG_DAYS))
        & (pl.col("hour") == target_hour)
    )
    assert yoy_hol_check["lag_364d_is_holiday"][0] == pytest.approx(1.0)

    # 4) 음성 경계(누출 차단): D-(GAP_DAYS-1) 이후 실적·공휴일 극단 변조 시 완전 불변
    mutated_future = df.with_columns(
        pl.when(pl.col("date") >= target_day - timedelta(days=GAP_DAYS - 1))
        .then(pl.col(TARGET_COL) * 500.0 + 99999.0)
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL),
        pl.when(pl.col("date") >= target_day - timedelta(days=GAP_DAYS - 1))
        .then(~pl.col("is_holiday"))
        .otherwise(pl.col("is_holiday"))
        .alias("is_holiday"),
    )
    before_t = enriched.filter(pl.col("date") == target_day).select(
        GAP_SAFE_HISTORY_FEATURES
    )
    after_future = (
        add_gap_safe_features(mutated_future, gap_days=GAP_DAYS)
        .filter(pl.col("date") == target_day)
        .select(GAP_SAFE_HISTORY_FEATURES)
    )
    assert before_t.equals(after_future)

    # 5) 양성 경계: 정확히 D-GAP_DAYS 실적을 변조하면 lag_77d·mean_4w_77d·mean_7d_77d·total_7d_77d가 변함
    mutated_exact = df.with_columns(
        pl.when(
            (pl.col("station_id") == 101)
            & (pl.col("date") == target_day - timedelta(days=GAP_DAYS))
        )
        .then(pl.col(TARGET_COL) + 5000.0)
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    after_exact = add_gap_safe_features(mutated_exact, gap_days=GAP_DAYS).filter(
        (pl.col("station_id") == 101)
        & (pl.col("date") == target_day)
        & (pl.col("hour") == target_hour)
    )
    for col in ("lag_77d", "mean_4w_77d", "mean_7d_77d", "total_7d_77d"):
        assert after_exact[col][0] > row101[col][0]

    # 6) 다중 역 격리: 역 102만 극단 변조해도 역 101의 14개 피처는 완전 불변
    mutated_other_stn = df.with_columns(
        pl.when(pl.col("station_id") == 102)
        .then(pl.col(TARGET_COL) * 100.0 + 77777.0)
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    after_other_stn = add_gap_safe_features(
        mutated_other_stn, gap_days=GAP_DAYS
    ).filter((pl.col("station_id") == 101) & (pl.col("date") == target_day))
    before_101 = enriched.filter(
        (pl.col("station_id") == 101) & (pl.col("date") == target_day)
    )
    assert before_101.select(GAP_SAFE_HISTORY_FEATURES).equals(
        after_other_stn.select(GAP_SAFE_HISTORY_FEATURES)
    )

    # 7) 분모 0 방어: 모든 과거 실적이 0이면 trend_7d_77d == 1.0, yoy_station_ratio_77d == 1.0
    zero_df = df.filter(pl.col("station_id") == 101).with_columns(
        pl.lit(0.0, dtype=pl.Float32).alias(TARGET_COL)
    )
    zero_row = add_gap_safe_features(zero_df, gap_days=GAP_DAYS).filter(
        (pl.col("date") == target_day) & (pl.col("hour") == target_hour)
    )
    assert zero_row["trend_7d_77d"][0] == pytest.approx(1.0)
    assert zero_row["yoy_station_ratio_77d"][0] == pytest.approx(1.0)


def test_station_profile_encoder_oof_leakage_fallback_hierarchy_and_errors(
    tmp_path: Path,
):
    """StationProfileEncoder의 날짜 단위 K-Fold OOF 누출 차단, 3단계 폴백, 영속화 및 실패 경로를 검증합니다."""
    train = make_synthetic_operational_df(
        date(2024, 1, 1), days=20, stations=(101, 102)
    )
    spike_day = date(2024, 1, 10)
    train_spiked = train.with_columns(
        pl.when((pl.col("station_id") == 101) & (pl.col("date") == spike_day))
        .then(pl.lit(1_000_000.0, dtype=pl.Float32))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )

    # 1) 진짜 날짜 단위 OOF 누출 차단 검증:
    #    spike_day의 타깃을 100만으로 변조해도 spike_day 자체 행의 OOF 프로파일은 불변이어야 하며,
    #    다른 폴드에 속한 날짜들은 영향을 받아야 함
    enc_clean = StationProfileEncoder(smoothing=5.0, n_splits=5, seed=42)
    enc_spiked = StationProfileEncoder(smoothing=5.0, n_splits=5, seed=42)
    tr_clean = enc_clean.fit_transform(train)
    tr_spiked = enc_spiked.fit_transform(train_spiked)

    assert tr_clean.select(PROFILE_FEATURES).null_count().sum_horizontal().item() == 0
    same_day_clean = tr_clean.filter(
        (pl.col("station_id") == 101) & (pl.col("date") == spike_day)
    ).select(PROFILE_FEATURES)
    same_day_spiked = tr_spiked.filter(
        (pl.col("station_id") == 101) & (pl.col("date") == spike_day)
    ).select(PROFILE_FEATURES)
    assert same_day_clean.equals(same_day_spiked)

    other_days_clean = tr_clean.filter(
        (pl.col("station_id") == 101) & (pl.col("date") != spike_day)
    ).select(PROFILE_FEATURES)
    other_days_spiked = tr_spiked.filter(
        (pl.col("station_id") == 101) & (pl.col("date") != spike_day)
    ).select(PROFILE_FEATURES)
    assert not other_days_clean.equals(other_days_spiked)

    # 2) 스무딩 수식 정합성 및 3단계 폴백 계층 검증
    #    화요일(2024-01-02)과 수요일(2024-01-03)만 학습해
    #    - 관측 (역101, 화요일/평일): (sum + smoothing * stn_mean) / (n + smoothing) 수식 직접 대조
    #    - 목요일(미관측 weekday, 관측 daytype=0) -> profile_stn_daytype_hour 폴백
    #    - 토요일(미관측 weekday & daytype=1) -> _stn_mean 폴백
    #    - 미관측 역 999 -> global_mean 폴백
    narrow_train = make_synthetic_operational_df(
        date(2024, 1, 2), days=2, stations=(101, 102)
    ).with_columns(pl.lit(False).alias("is_holiday"))
    enc_narrow = StationProfileEncoder(smoothing=5.0, n_splits=5, seed=42)
    enc_narrow.fit_transform(narrow_train)

    test_probe = pl.concat(
        [
            make_synthetic_operational_df(
                date(2024, 1, 2), days=1, stations=(101,)
            ),  # 화(관측 wd=2 & dt=0)
            make_synthetic_operational_df(
                date(2024, 1, 4), days=1, stations=(101,)
            ),  # 목(미관측 wd, 관측 dt=0)
            make_synthetic_operational_df(
                date(2024, 1, 6), days=1, stations=(101,)
            ),  # 토(미관측 wd & dt=1)
            make_synthetic_operational_df(
                date(2024, 1, 4), days=1, stations=(999,)
            ),  # 미관측 역
        ]
    ).with_columns(pl.lit(False).alias("is_holiday"))
    te_out = enc_narrow.transform(test_probe)

    stn_101_mean = float(
        narrow_train.filter(pl.col("station_id") == 101)[TARGET_COL].mean()
    )
    # 관측 (역101, 화요일/평일, 9시) 스무딩 수식 직접 검증
    obs_dt_vals = narrow_train.filter(
        (pl.col("station_id") == 101) & (pl.col("hour") == 9)
    )[TARGET_COL].to_numpy()
    expected_dt_9 = (float(obs_dt_vals.sum()) + 5.0 * stn_101_mean) / (
        len(obs_dt_vals) + 5.0
    )
    obs_wd_vals = narrow_train.filter(
        (pl.col("station_id") == 101)
        & (pl.col("date") == date(2024, 1, 2))
        & (pl.col("hour") == 9)
    )[TARGET_COL].to_numpy()
    expected_wd_9 = (float(obs_wd_vals.sum()) + 5.0 * stn_101_mean) / (
        len(obs_wd_vals) + 5.0
    )
    tue_101_h9 = te_out.filter(
        (pl.col("station_id") == 101)
        & (pl.col("date") == date(2024, 1, 2))
        & (pl.col("hour") == 9)
    )
    assert tue_101_h9["profile_stn_daytype_hour"][0] == pytest.approx(
        expected_dt_9, rel=1e-5
    )
    assert tue_101_h9["profile_stn_weekday_hour"][0] == pytest.approx(
        expected_wd_9, rel=1e-5
    )

    thu_101 = te_out.filter(
        (pl.col("station_id") == 101) & (pl.col("date") == date(2024, 1, 4))
    )
    # 미관측 weekday -> profile_stn_daytype_hour로 폴백
    np.testing.assert_allclose(
        thu_101["profile_stn_weekday_hour"].to_numpy(),
        thu_101["profile_stn_daytype_hour"].to_numpy(),
        rtol=1e-5,
    )

    sat_101 = te_out.filter(
        (pl.col("station_id") == 101) & (pl.col("date") == date(2024, 1, 6))
    )
    np.testing.assert_allclose(
        sat_101["profile_stn_daytype_hour"].to_numpy(), stn_101_mean, rtol=1e-4
    )
    np.testing.assert_allclose(
        sat_101["profile_stn_weekday_hour"].to_numpy(), stn_101_mean, rtol=1e-4
    )

    unseen_999 = te_out.filter(pl.col("station_id") == 999)
    for col in PROFILE_FEATURES:
        np.testing.assert_allclose(
            unseen_999[col].to_numpy(), enc_narrow.global_mean, rtol=1e-4
        )

    # 3) Parquet 저장·복원 정합성 및 transform() 입력 행 순서 보존(maintain_order='left')
    saved = enc_clean.save_mapping(tmp_path / "station_profiles.parquet")
    reloaded = StationProfileEncoder.load_mapping(saved)
    test_eval = make_synthetic_operational_df(
        date(2024, 2, 1), days=5, stations=(101, 999)
    )
    transformed_clean = enc_clean.transform(test_eval)
    assert transformed_clean.select(PROFILE_FEATURES).equals(
        reloaded.transform(test_eval).select(PROFILE_FEATURES)
    )
    perm_enc = np.random.default_rng(17).permutation(len(test_eval)).tolist()
    shuffled_eval = test_eval[perm_enc]
    transformed_shuffled = reloaded.transform(shuffled_eval)
    assert transformed_shuffled.select(["station_id", "date", "hour"]).equals(
        shuffled_eval.select(["station_id", "date", "hour"])
    )
    assert transformed_shuffled.select(PROFILE_FEATURES).equals(
        transformed_clean[perm_enc].select(PROFILE_FEATURES)
    )

    # 4) 단일 날짜(eff_splits < 2) 및 실패 경로 검증
    single_day = make_synthetic_operational_df(
        date(2024, 1, 2), days=1, stations=(101,)
    )
    enc_single = StationProfileEncoder(smoothing=5.0, n_splits=5, seed=42)
    single_out = enc_single.fit_transform(single_day)
    assert single_out.select(PROFILE_FEATURES).null_count().sum_horizontal().item() == 0

    with pytest.raises(ValueError, match="빈 DataFrame"):
        StationProfileEncoder().fit_transform(single_day.head(0))

    unfitted = StationProfileEncoder()
    with pytest.raises(RuntimeError, match="fit"):
        unfitted.transform(single_day)
    with pytest.raises(RuntimeError, match="매핑이 없습니다"):
        unfitted.save_mapping(tmp_path / "fail.parquet")

    with pytest.raises(FileNotFoundError, match="존재하지 않습니다"):
        StationProfileEncoder.load_mapping(tmp_path / "missing_profiles.parquet")

    corrupt_path = tmp_path / "corrupt_profiles.parquet"
    pl.read_parquet(saved).filter(pl.col("kind") != "global_mean").write_parquet(
        corrupt_path
    )
    with pytest.raises(ValueError, match="global_mean"):
        StationProfileEncoder.load_mapping(corrupt_path)


def test_day_ahead_bundle_tier0_and_tier1b_learning_leakage_fallbacks_and_errors(
    tmp_path: Path,
):
    """Tier 0 / Tier 1b Day-Ahead 신경망의 학습·멀티시드·<UNK>·행 정렬·부분일 폴백·누출 차단·실패 경로를 검증합니다."""
    df = make_synthetic_operational_df(date(2023, 1, 1), days=480, stations=(101, 102))
    enriched = add_gap_safe_features(add_day_type(df), gap_days=GAP_DAYS)
    split_day = date(2024, 4, 10)
    train_df = enriched.filter(pl.col("date") <= split_day)
    test_df = enriched.filter(pl.col("date") > split_day)
    y_test = test_df[TARGET_COL].to_numpy().astype(np.float64)

    # 1. Tier 0 (Zero-Lag): 멀티 시드 학습, <UNK> 동기화, 학습 품질, 행 셔플 정렬, 직렬화
    b0 = fit_day_ahead_bundle(
        train_df,
        mode="zero_lag",
        hidden_dim=16,
        embedding_dim=8,
        epochs=3,
        batch_size=32,
        seeds=(42, 43),
        device=CPU,
    )
    assert len(b0.models) == 2
    for m in b0.models:
        expected_unk = m.embedding.weight[: m.n_stations].mean(dim=0)
        assert torch.allclose(m.embedding.weight[m.n_stations], expected_unk, atol=1e-6)

    p0 = predict_day_ahead_bundle(b0, test_df, device=CPU)
    assert len(p0) == len(test_df)
    assert np.isfinite(p0).all() and (p0 >= 0.0).all()
    assert calculate_rmse(y_test, p0) < float(np.std(y_test))

    # 셔플된 target_df에서도 행 단위 1:1 정렬 일치 및 다중 배치(batch_size < N) 수치 일치 검증
    perm = np.random.default_rng(123).permutation(len(test_df))
    shuffled_test = test_df[perm.tolist()]
    p0_shuffled = predict_day_ahead_bundle(b0, shuffled_test, device=CPU)
    np.testing.assert_allclose(p0_shuffled, p0[perm], rtol=1e-5, atol=1e-4)

    p0_batched = predict_day_ahead_bundle(b0, test_df, batch_size=4, device=CPU)
    np.testing.assert_allclose(p0_batched, p0, rtol=1e-5, atol=1e-4)

    # 동일 시드 재현성(결정론성) 및 상이 시드 구별 검증
    b0_same_a = fit_day_ahead_bundle(
        train_df.filter(pl.col("date") <= date(2023, 1, 20)),
        mode="zero_lag",
        gap_days=GAP_DAYS,
        hidden_dim=12,
        embedding_dim=6,
        num_layers=1,
        dropout=0.0,
        lr=3e-3,
        weight_decay=1e-4,
        epochs=2,
        batch_size=16,
        seeds=(42,),
        device=CPU,
    )
    b0_same_b = fit_day_ahead_bundle(
        train_df.filter(pl.col("date") <= date(2023, 1, 20)),
        mode="zero_lag",
        gap_days=GAP_DAYS,
        hidden_dim=12,
        embedding_dim=6,
        num_layers=1,
        dropout=0.0,
        lr=3e-3,
        weight_decay=1e-4,
        epochs=2,
        batch_size=16,
        seeds=(42,),
        device=CPU,
    )
    b0_diff = fit_day_ahead_bundle(
        train_df.filter(pl.col("date") <= date(2023, 1, 20)),
        mode="zero_lag",
        gap_days=GAP_DAYS,
        hidden_dim=12,
        embedding_dim=6,
        num_layers=1,
        dropout=0.0,
        lr=3e-3,
        weight_decay=1e-4,
        epochs=2,
        batch_size=16,
        seeds=(99,),
        device=CPU,
    )
    p0_repro_a = predict_day_ahead_bundle(b0_same_a, test_df.head(48), device=CPU)
    p0_repro_b = predict_day_ahead_bundle(b0_same_b, test_df.head(48), device=CPU)
    p0_repro_diff = predict_day_ahead_bundle(b0_diff, test_df.head(48), device=CPU)
    np.testing.assert_allclose(p0_repro_a, p0_repro_b, rtol=1e-6, atol=1e-6)
    assert not np.allclose(p0_repro_a, p0_repro_diff)

    ckpt0 = b0.save(tmp_path / "tier0_day_ahead.pt")
    b0_loaded = DayAheadBundle.load(ckpt0, device=CPU)
    p0_loaded = predict_day_ahead_bundle(b0_loaded, test_df, device=CPU)
    np.testing.assert_allclose(p0, p0_loaded, rtol=1e-5, atol=1e-4)

    # 미관측 역(999) 추론: <UNK> 슬롯 기반 유한·양수 범위
    unseen_test = make_synthetic_operational_df(
        date(2024, 4, 11), days=2, stations=(999,)
    )
    p0_unseen = predict_day_ahead_bundle(b0_loaded, unseen_test, device=CPU)
    assert len(p0_unseen) == len(unseen_test)
    assert np.isfinite(p0_unseen).all() and float(p0_unseen.mean()) > 100.0

    # 빈 DataFrame 및 부분 시간대 폴백(전부 불완전 / 완전+부분 혼합)의 정확한 prof_dt 폴백 수식 대조
    assert len(predict_day_ahead_bundle(b0_loaded, test_df.head(0), device=CPU)) == 0

    def _expected_prof_dt_fallback(
        bundle: DayAheadBundle, sub_df: pl.DataFrame
    ) -> np.ndarray:
        work = add_day_type(sub_df) if "day_type" not in sub_df.columns else sub_df
        s_idx = np.array(
            [
                bundle.station_to_idx.get(int(s), bundle.unk_idx)
                for s in work["station_id"].to_list()
            ],
            dtype=np.int64,
        )
        dt_arr = work["day_type"].to_numpy().astype(np.int64)
        hr_arr = np.clip(work["hour"].to_numpy().astype(np.int64) - 1, 0, 23)
        return np.clip(
            bundle.prof_dt[s_idx, dt_arr, hr_arr].astype(np.float64), 0.0, None
        )

    partial_only = test_df.filter(pl.col("hour") <= 5)
    p0_partial = predict_day_ahead_bundle(b0_loaded, partial_only, device=CPU)
    np.testing.assert_allclose(
        p0_partial,
        _expected_prof_dt_fallback(b0_loaded, partial_only),
        rtol=1e-5,
        atol=1e-4,
    )

    first_test_day = test_df["date"].min()
    complete_part = test_df.filter(pl.col("date") == first_test_day)
    partial_part = test_df.filter(
        (pl.col("date") > first_test_day) & (pl.col("hour") <= 3)
    )
    mixed_df = pl.concat([complete_part, partial_part])
    p0_mixed = predict_day_ahead_bundle(b0_loaded, mixed_df, device=CPU)
    assert len(p0_mixed) == len(mixed_df)
    # 완전일 행은 신경망 예측과 일치, 부분일 행은 prof_dt 폴백 수식과 정확히 일치해야 함
    expected_complete = predict_day_ahead_bundle(b0_loaded, complete_part, device=CPU)
    expected_partial = _expected_prof_dt_fallback(b0_loaded, partial_part)
    np.testing.assert_allclose(
        p0_mixed[: len(complete_part)], expected_complete, rtol=1e-5, atol=1e-4
    )
    np.testing.assert_allclose(
        p0_mixed[len(complete_part) :], expected_partial, rtol=1e-5, atol=1e-4
    )

    # 2. Tier 1b (Gap-Safe 77d + YoY): 멀티 시드 학습, 음·양성 경계, 역 격리, 인코더 결측 폴백, 직렬화
    t1_train = train_df.filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in GAP_SAFE_HISTORY_FEATURES])
    )
    b1 = fit_day_ahead_bundle(
        t1_train,
        mode="gap77_yoy",
        history_df=enriched,
        gap_days=GAP_DAYS,
        hidden_dim=16,
        embedding_dim=8,
        epochs=3,
        batch_size=32,
        seeds=(42, 43),
        device=CPU,
    )
    assert len(b1.models) == 2
    p1 = predict_day_ahead_bundle(b1, test_df, history_df=enriched, device=CPU)
    assert len(p1) == len(test_df)
    assert np.isfinite(p1).all() and (p1 >= 0.0).all()
    assert calculate_rmse(y_test, p1) < float(np.std(y_test))

    # Tier 1b 음성 경계(누출 차단): 공백 구간(D-(GAP_DAYS-1) 이후) 미래 실적 변조 시 예측 완전 불변
    probe_day = test_df["date"].min()
    assert isinstance(probe_day, date)
    probe_df = test_df.filter(pl.col("date") == probe_day)
    mutated_hist = enriched.with_columns(
        pl.when(pl.col("date") >= probe_day - timedelta(days=GAP_DAYS - 1))
        .then(pl.lit(999_999.0, dtype=pl.Float32))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    p1_clean = predict_day_ahead_bundle(b1, probe_df, history_df=enriched, device=CPU)
    p1_mutated = predict_day_ahead_bundle(
        b1, probe_df, history_df=mutated_hist, device=CPU
    )
    np.testing.assert_allclose(p1_clean, p1_mutated, rtol=1e-6, atol=1e-6)

    # Tier 1b 양성 경계: 정확히 D-GAP_DAYS 이력을 변조하면 인코더 입력 변화로 예측이 실제로 변경됨
    mutated_exact_hist = enriched.with_columns(
        pl.when(pl.col("date") == probe_day - timedelta(days=GAP_DAYS))
        .then(pl.col(TARGET_COL) * 5.0 + 2000.0)
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    p1_exact_mutated = predict_day_ahead_bundle(
        b1, probe_df, history_df=mutated_exact_hist, device=CPU
    )
    assert not np.allclose(p1_clean, p1_exact_mutated)

    # Tier 1b 역사 경계 격리: 역 102 이력만 극단 변조해도 역 101 예측은 완전 불변
    mutated_stn102_hist = enriched.with_columns(
        pl.when(pl.col("station_id") == 102)
        .then(pl.col(TARGET_COL) * 10.0 + 5000.0)
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    probe_101 = probe_df.filter(pl.col("station_id") == 101)
    p1_101_clean = predict_day_ahead_bundle(
        b1, probe_101, history_df=enriched, device=CPU
    )
    p1_101_other_mutated = predict_day_ahead_bundle(
        b1, probe_101, history_df=mutated_stn102_hist, device=CPU
    )
    np.testing.assert_allclose(p1_101_clean, p1_101_other_mutated, rtol=1e-6, atol=1e-6)

    # 인코더 창이 결측인 행(valid_mask=False)은 base_ratio * scale 폴백 수식과 정확히 일치
    incomplete_hist = enriched.filter(
        pl.col("date") != probe_day - timedelta(days=GAP_DAYS + 2)
    )
    p1_fallback = predict_day_ahead_bundle(
        b1, probe_df, history_df=incomplete_hist, device=CPU
    )
    expected_t1_fallback = np.clip(
        0.5 * _expected_prof_dt_fallback(b1, probe_df)
        + 0.5 * probe_df["yoy_scaled_lag_364d"].to_numpy().astype(np.float64),
        0.0,
        None,
    )
    np.testing.assert_allclose(p1_fallback, expected_t1_fallback, rtol=1e-5, atol=1e-4)

    # history_df=None일 때 train_df 자체를 이력으로 사용하는 경로 및 non_zero_yoy 필터 검증
    b1_self_hist = fit_day_ahead_bundle(
        train_df,
        mode="gap77_yoy",
        history_df=None,
        gap_days=GAP_DAYS,
        hidden_dim=12,
        embedding_dim=6,
        num_layers=1,
        dropout=0.0,
        lr=2e-3,
        weight_decay=1e-4,
        epochs=1,
        batch_size=32,
        seeds=(42,),
        device=CPU,
    )
    assert len(b1_self_hist.models) == 1
    p1_self_hist = predict_day_ahead_bundle(
        b1_self_hist, probe_df, history_df=enriched, device=CPU
    )
    assert len(p1_self_hist) == len(probe_df) and np.isfinite(p1_self_hist).all()

    zero_yoy_train = t1_train.with_columns(
        pl.lit(0.0, dtype=pl.Float32).alias("lag_364d")
    )
    with pytest.raises(ValueError, match="유효 168시간 인코더"):
        fit_day_ahead_bundle(
            zero_yoy_train,
            mode="gap77_yoy",
            history_df=enriched,
            gap_days=GAP_DAYS,
            hidden_dim=12,
            embedding_dim=6,
            num_layers=1,
            dropout=0.0,
            lr=2e-3,
            weight_decay=1e-4,
            epochs=1,
            batch_size=32,
            seeds=(42,),
            device=CPU,
        )

    ckpt1 = b1.save(tmp_path / "tier1b_day_ahead.pt")
    b1_loaded = DayAheadBundle.load(ckpt1, device=CPU)
    p1_loaded = predict_day_ahead_bundle(
        b1_loaded, test_df, history_df=enriched, device=CPU
    )
    np.testing.assert_allclose(p1, p1_loaded, rtol=1e-5, atol=1e-4)

    # 3. 실패 경로 검증
    with pytest.raises(ValueError, match="지원하지 않는"):
        fit_day_ahead_bundle(train_df, mode="invalid", device=CPU)

    with pytest.raises(ValueError, match="완전 격자"):
        fit_day_ahead_bundle(train_df.filter(pl.col("hour") <= 5), device=CPU)

    short_t1 = enriched.filter(pl.col("date") <= date(2023, 2, 10)).with_columns(
        *[pl.lit(100.0, dtype=pl.Float32).alias(c) for c in GAP_SAFE_HISTORY_FEATURES]
    )
    with pytest.raises(ValueError, match="유효 168시간 인코더"):
        fit_day_ahead_bundle(
            short_t1, mode="gap77_yoy", history_df=short_t1, epochs=1, device=CPU
        )

    with pytest.raises(ValueError, match="history_df"):
        predict_day_ahead_bundle(b1_loaded, probe_df, history_df=None, device=CPU)

    with pytest.raises(FileNotFoundError, match="체크포인트가 없습니다"):
        DayAheadBundle.load(tmp_path / "missing_da.pt", device=CPU)

    seq_net = DayAheadNet(
        n_stations=2,
        encoder_dim=16,
        decoder_dim=18,
        hidden_dim=16,
        embedding_dim=8,
        num_layers=1,
        dropout=0.0,
    )
    with pytest.raises(ValueError, match="encoder_x"):
        seq_net(None, torch.zeros((1, 24, 18)), torch.zeros((1,), dtype=torch.long))


def test_day_ahead_config_loading_and_strict_validation(tmp_path: Path):
    """Day-Ahead 모델이 configs/config.yaml의 티어별 설정을 로드·병합하고 누락 시 실패함을 검증합니다."""
    # 운영 configs/config.yaml 필수 키·양수 범위 정상 로드 검증 (우연한 티어 간 값 차이에는 비의존)
    required_keys = {
        "hidden_dim",
        "embedding_dim",
        "num_layers",
        "dropout",
        "lr",
        "weight_decay",
        "epochs",
        "batch_size",
        "seeds",
    }
    for mode in ("zero_lag", "gap77_yoy"):
        cfg_da, gap = load_day_ahead_config(mode)
        assert gap > 0
        assert required_keys.issubset(cfg_da.keys())
        assert int(cfg_da["hidden_dim"]) > 0
        assert int(cfg_da["epochs"]) > 0
        assert len(cfg_da["seeds"]) >= 1

    # 사용자 지정 YAML에서 Tier 0 / Tier 1b 하이퍼파라미터를 격리 로드해 번들 학습에 반영하는지 검증
    custom_cfg = {
        "model": {
            "gap_days": 84,
            "tier0": {
                "day_ahead": {
                    "hidden_dim": 14,
                    "embedding_dim": 7,
                    "num_layers": 1,
                    "dropout": 0.05,
                    "lr": 0.004,
                    "weight_decay": 0.0001,
                    "epochs": 1,
                    "batch_size": 16,
                    "seeds": [99, 100],
                }
            },
            "tier1b": {
                "day_ahead": {
                    "hidden_dim": 20,
                    "embedding_dim": 10,
                    "num_layers": 2,
                    "dropout": 0.2,
                    "lr": 0.002,
                    "weight_decay": 0.0002,
                    "epochs": 1,
                    "batch_size": 16,
                    "seeds": [42],
                }
            },
        }
    }
    cfg_path = tmp_path / "da_custom.yaml"
    cfg_path.write_text(yaml.safe_dump(custom_cfg), encoding="utf-8")

    # 1) Tier 0 (zero_lag) YAML 자동 로드
    train_df = make_synthetic_operational_df(
        date(2024, 1, 1), days=10, stations=(101, 102)
    )
    bundle_t0 = fit_day_ahead_bundle(
        train_df,
        mode="zero_lag",
        config_path=cfg_path,
        device=CPU,
    )
    assert bundle_t0.gap_days == 84
    assert bundle_t0.arch_config["hidden_dim"] == 14
    assert bundle_t0.arch_config["embedding_dim"] == 7
    assert bundle_t0.arch_config["num_layers"] == 1
    assert bundle_t0.arch_config["dropout"] == pytest.approx(0.05)
    assert len(bundle_t0.models) == 2

    # 2) Tier 1b (gap77_yoy) YAML 자동 로드
    t1_raw = make_synthetic_operational_df(date(2023, 1, 1), days=400, stations=(101,))
    t1_enriched = add_gap_safe_features(add_day_type(t1_raw), gap_days=84)
    t1_valid = t1_enriched.filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in GAP_SAFE_HISTORY_FEATURES])
    )
    bundle_t1 = fit_day_ahead_bundle(
        t1_valid,
        mode="gap77_yoy",
        history_df=t1_enriched,
        config_path=cfg_path,
        device=CPU,
    )
    assert bundle_t1.gap_days == 84
    assert bundle_t1.arch_config["hidden_dim"] == 20
    assert bundle_t1.arch_config["embedding_dim"] == 10
    assert bundle_t1.arch_config["num_layers"] == 2
    assert bundle_t1.arch_config["dropout"] == pytest.approx(0.2)
    assert len(bundle_t1.models) == 1

    # 3) 부분 인자 오버라이드: 명시 인자는 유지하고 미지정 인자만 YAML에서 로드
    bundle_partial = fit_day_ahead_bundle(
        train_df,
        mode="zero_lag",
        hidden_dim=10,
        seeds=(7,),
        config_path=cfg_path,
        device=CPU,
    )
    assert bundle_partial.arch_config["hidden_dim"] == 10
    assert len(bundle_partial.models) == 1
    assert bundle_partial.arch_config["embedding_dim"] == 7
    assert bundle_partial.gap_days == 84

    # 4) 모든 하이퍼파라미터 명시 전달 시(need_cfg=False) config_path 미존재여도 파일 접근 없이 정상 실행
    bundle_explicit = fit_day_ahead_bundle(
        train_df,
        mode="zero_lag",
        gap_days=77,
        hidden_dim=8,
        embedding_dim=4,
        num_layers=1,
        dropout=0.0,
        lr=0.003,
        weight_decay=0.0001,
        epochs=1,
        batch_size=16,
        seeds=(42,),
        config_path=tmp_path / "non_existent_should_not_be_opened.yaml",
        device=CPU,
    )
    assert bundle_explicit.arch_config["hidden_dim"] == 8
    assert bundle_explicit.gap_days == 77

    # 5) 실패 경로: 미지원 모드, 미존재 파일, 필수 섹션(gap_days / tier / day_ahead) 및 키 누락·null 값
    with pytest.raises(ValueError, match="지원하지 않는"):
        load_day_ahead_config("unknown", config_path=cfg_path)
    with pytest.raises(FileNotFoundError):
        load_day_ahead_config("zero_lag", config_path=tmp_path / "missing.yaml")

    no_gap_cfg = tmp_path / "no_gap.yaml"
    no_gap_cfg.write_text(
        yaml.safe_dump({"model": {"tier0": {"day_ahead": {}}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="gap_days"):
        load_day_ahead_config("zero_lag", config_path=no_gap_cfg)

    no_tier_cfg = tmp_path / "no_tier.yaml"
    no_tier_cfg.write_text(
        yaml.safe_dump({"model": {"gap_days": 77}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="model.tier1b"):
        load_day_ahead_config("gap77_yoy", config_path=no_tier_cfg)

    no_da_cfg = tmp_path / "no_da.yaml"
    no_da_cfg.write_text(
        yaml.safe_dump({"model": {"gap_days": 77, "tier0": {}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="day_ahead"):
        load_day_ahead_config("zero_lag", config_path=no_da_cfg)

    missing_key_cfg = tmp_path / "missing_key.yaml"
    missing_key_cfg.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "gap_days": 77,
                    "tier0": {"day_ahead": {"hidden_dim": None}},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="필수 키가 누락"):
        load_day_ahead_config("zero_lag", config_path=missing_key_cfg)


def test_attach_inference_gap_safe_features_parity_completeness_and_errors():
    """추론용 Gap-Safe 피처와 학습용 피처의 수치 정합성, 77일 경계·인코더 창 완전성·실패 경로를 검증합니다."""
    full = make_synthetic_operational_df(
        date(2023, 1, 1), days=500, stations=(101, 102)
    )
    target_day = date(2024, 5, 1)  # 시작일 + 486일
    history = full.filter(pl.col("date") <= target_day - timedelta(days=10))
    max_actual = history["date"].max()
    assert isinstance(max_actual, date)

    # 1) 학습(add_gap_safe_features) vs 추론(attach_inference_gap_safe_features) 수치 완전 일치
    train_feats = (
        add_gap_safe_features(full, gap_days=GAP_DAYS)
        .filter(pl.col("date") == target_day)
        .sort(["station_id", "date", "hour"])
    )
    inf_grid = (
        full.filter(pl.col("date") == target_day)
        .rename({"date": "target_date", "hour": "target_hour"})
        .drop(TARGET_COL)
    )
    inf_feats, reported_max = attach_inference_gap_safe_features(
        inf_grid, history, trained_station_ids={101, 102}, gap_days=GAP_DAYS
    )
    assert reported_max == max_actual
    inf_sorted = inf_feats.sort(["station_id", "target_date", "target_hour"])
    assert inf_sorted["_tier1b_eligible"].all()
    for col in GAP_SAFE_HISTORY_FEATURES:
        np.testing.assert_allclose(
            inf_sorted[col].to_numpy(),
            train_feats[col].to_numpy(),
            rtol=1e-5,
            atol=1e-4,
        )

    # 1-b) 비정렬(shuffled) target_grid_df 입력 시 행 순서가 정확히 보존됨을 검증
    perm = np.random.default_rng(99).permutation(len(inf_grid)).tolist()
    shuffled_grid = inf_grid[perm]
    shuffled_out, _ = attach_inference_gap_safe_features(
        shuffled_grid, history, trained_station_ids={101, 102}, gap_days=GAP_DAYS
    )
    assert shuffled_out.select(["station_id", "target_date", "target_hour"]).equals(
        shuffled_grid.select(["station_id", "target_date", "target_hour"])
    )

    # 2) 정확히 77일(적격) vs 78일(비적격), 미관측 역(999), trained_station_ids=None 검증
    exact_gap_day = max_actual + timedelta(days=GAP_DAYS)
    over_gap_day = max_actual + timedelta(days=GAP_DAYS + 1)
    g1 = make_synthetic_operational_df(exact_gap_day, days=1, stations=(101, 999))
    g2 = make_synthetic_operational_df(over_gap_day, days=1, stations=(101,))
    grid = (
        pl.concat([g1, g2])
        .rename({"date": "target_date", "hour": "target_hour"})
        .drop(TARGET_COL)
    )
    enriched, _ = attach_inference_gap_safe_features(
        grid, history, trained_station_ids={101}, gap_days=GAP_DAYS
    )
    assert all(
        enriched.filter(
            (pl.col("station_id") == 101) & (pl.col("target_date") == exact_gap_day)
        )["_tier1b_eligible"].to_list()
    )
    assert not any(
        enriched.filter(
            (pl.col("station_id") == 101) & (pl.col("target_date") == over_gap_day)
        )["_tier1b_eligible"].to_list()
    )
    assert not any(
        enriched.filter(pl.col("station_id") == 999)["_tier1b_eligible"].to_list()
    )

    # trained_station_ids=None이면 이력이 완전한 역은 적격
    enriched_no_filter, _ = attach_inference_gap_safe_features(
        inf_grid.filter(pl.col("station_id") == 102),
        history,
        trained_station_ids=None,
        gap_days=GAP_DAYS,
    )
    assert enriched_no_filter["_tier1b_eligible"].all()

    # 3) 최근 7일 인코더 창 또는 전년 동기(YoY) 7일 인코더 창 중 하루가 23시간(1시간 누락)이면 해당 역만 비적격
    broken_day = target_day - timedelta(days=GAP_DAYS + 3)
    broken_history = history.filter(
        ~(
            (pl.col("station_id") == 101)
            & (pl.col("date") == broken_day)
            & (pl.col("hour") == 12)
        )
    )
    broken_out, _ = attach_inference_gap_safe_features(
        inf_grid, broken_history, trained_station_ids={101, 102}, gap_days=GAP_DAYS
    )
    assert not any(
        broken_out.filter(pl.col("station_id") == 101)["_tier1b_eligible"].to_list()
    )
    assert all(
        broken_out.filter(pl.col("station_id") == 102)["_tier1b_eligible"].to_list()
    )

    broken_yoy_day = target_day - timedelta(days=YOY_LAG_DAYS + 3)
    broken_yoy_history = history.filter(
        ~(
            (pl.col("station_id") == 101)
            & (pl.col("date") == broken_yoy_day)
            & (pl.col("hour") == 12)
        )
    )
    broken_yoy_out, _ = attach_inference_gap_safe_features(
        inf_grid, broken_yoy_history, trained_station_ids={101, 102}, gap_days=GAP_DAYS
    )
    assert not any(
        broken_yoy_out.filter(pl.col("station_id") == 101)["_tier1b_eligible"].to_list()
    )
    assert all(
        broken_yoy_out.filter(pl.col("station_id") == 102)["_tier1b_eligible"].to_list()
    )

    # 3-b) 비표준 gap_days=84 경계 검증 (max_actual + 84d 적격, +85d 비적격)
    custom_gap = 84
    g84_ok = make_synthetic_operational_df(
        max_actual + timedelta(days=custom_gap), days=1, stations=(101,)
    )
    g84_over = make_synthetic_operational_df(
        max_actual + timedelta(days=custom_gap + 1), days=1, stations=(101,)
    )
    grid_84 = (
        pl.concat([g84_ok, g84_over])
        .rename({"date": "target_date", "hour": "target_hour"})
        .drop(TARGET_COL)
    )
    out_84, _ = attach_inference_gap_safe_features(
        grid_84, history, trained_station_ids={101}, gap_days=custom_gap
    )
    assert all(
        out_84.filter(pl.col("target_date") == max_actual + timedelta(days=custom_gap))[
            "_tier1b_eligible"
        ].to_list()
    )
    assert not any(
        out_84.filter(
            pl.col("target_date") == max_actual + timedelta(days=custom_gap + 1)
        )["_tier1b_eligible"].to_list()
    )

    # 4) gap <= 77일이어도 전년 동기(lag_364d/371d)가 부족하면 _tier1b_eligible=False
    short_history = history.filter(pl.col("date") >= date(2024, 1, 1))
    short_out, _ = attach_inference_gap_safe_features(
        inf_grid, short_history, trained_station_ids={101, 102}, gap_days=GAP_DAYS
    )
    assert not any(short_out["_tier1b_eligible"].to_list())

    # 5) 빈 history_df 및 잘못된 date 컬럼 타입 실패 경로
    with pytest.raises(ValueError, match="비어 있습니다"):
        attach_inference_gap_safe_features(inf_grid, history.head(0))

    bad_date_hist = history.with_columns(pl.col("date").cast(pl.String))
    with pytest.raises(ValueError, match="Date 타입"):
        attach_inference_gap_safe_features(inf_grid, bad_date_hist)


def test_promotion_gate_diagnostics_ranking_and_all_gate_branches():
    """진단 리포트의 공휴일 분해·Top-K 내림차순 랭킹과 승격 게이트 모든 분기·경계값을 검증합니다."""
    # 날짜별·역별·평일/공휴일별로 명확히 다른 오차를 구성해 정렬/마스크 반전 버그를 탐지
    # - 2025-08-01(평일): 역101 오차 2, 역102 오차 4  -> 일 RMSE = sqrt(10) ≈ 3.16
    # - 2025-08-02(평일): 역101 오차 6, 역102 오차 8  -> 일 RMSE = sqrt(50) ≈ 7.07
    # - 2025-08-03(공휴일): 역101 오차 20, 역102 오차 40 -> 일 RMSE = sqrt(1000) ≈ 31.62
    y_true = np.array([100.0, 200.0, 100.0, 200.0, 100.0, 200.0])
    errors = np.array([2.0, -4.0, 6.0, -8.0, 20.0, -40.0])
    y_pred = y_true + errors
    dates = np.array(
        [
            "2025-08-01",
            "2025-08-01",
            "2025-08-02",
            "2025-08-02",
            "2025-08-03",
            "2025-08-03",
        ]
    )
    hours = np.array([8, 12, 8, 18, 9, 18])
    stns = np.array([101, 102, 101, 102, 101, 102])
    is_hol = np.array([False, False, False, False, True, True])

    diag = compute_eval_diagnostics(y_true, y_pred, dates, hours, stns, is_hol, top_k=2)
    assert set(diag["metrics"]) == {
        "mae",
        "rmse",
        "r2",
        "pearson_r",
        "wape",
        "peak_mae",
    }
    # 평일 RMSE = sqrt((4+16+36+64)/4) = sqrt(30), 공휴일 RMSE = sqrt((400+1600)/2) = sqrt(1000)
    assert diag["holiday_breakdown"]["normal_rmse"] == pytest.approx(
        math.sqrt(30.0), abs=1e-3
    )
    assert diag["holiday_breakdown"]["normal_mae"] == pytest.approx(5.0, abs=1e-3)
    assert diag["holiday_breakdown"]["holiday_rmse"] == pytest.approx(
        math.sqrt(1000.0), abs=1e-3
    )
    assert diag["holiday_breakdown"]["holiday_mae"] == pytest.approx(30.0, abs=1e-3)

    # Top-2 오차 날짜: 2025-08-03(공휴일) > 2025-08-02(평일) 내림차순
    assert [d["date"] for d in diag["top_error_dates"]] == ["2025-08-03", "2025-08-02"]
    assert diag["top_error_dates"][0]["is_holiday"] is True
    assert diag["top_error_dates"][1]["is_holiday"] is False
    assert diag["top_error_dates"][0]["rmse"] > diag["top_error_dates"][1]["rmse"]

    # Top-2 오차 역: 역 102 > 역 101 내림차순
    assert [s["station_id"] for s in diag["top_error_stations"]] == [102, 101]
    assert diag["top_error_stations"][0]["rmse"] > diag["top_error_stations"][1]["rmse"]

    # 공휴일 0건 / 전부 공휴일 엣지 케이스
    diag_no_hol = compute_eval_diagnostics(
        y_true, y_pred, dates, hours, stns, np.zeros(len(y_true), dtype=bool), top_k=2
    )
    assert diag_no_hol["holiday_breakdown"]["holiday_rmse"] is None
    assert diag_no_hol["holiday_breakdown"]["holiday_mae"] is None
    assert diag_no_hol["holiday_breakdown"]["normal_rmse"] is not None

    diag_all_hol = compute_eval_diagnostics(
        y_true, y_pred, dates, hours, stns, np.ones(len(y_true), dtype=bool), top_k=2
    )
    assert diag_all_hol["holiday_breakdown"]["normal_rmse"] is None
    assert diag_all_hol["holiday_breakdown"]["normal_mae"] is None
    assert diag_all_hol["holiday_breakdown"]["holiday_rmse"] is not None

    # 승격 게이트 3구간 + 경계값 + 실패 경로
    base = {
        "rmse": 120.0,
        "mae": 50.0,
        "peak_mae": 60.0,
        "wape": 7.5,
        "r2": 0.98,
        "pearson_r": 0.99,
    }

    # 1. 초기 Champion 부재 또는 rmse 누락 -> auto_promote
    assert evaluate_promotion_gate(base, None)["decision"] == "auto_promote"
    assert evaluate_promotion_gate(base, {})["decision"] == "auto_promote"

    # 2. RMSE & Peak MAE 개선 / 완전 동일 -> auto_promote + deltas 정합성
    better = {**base, "rmse": 116.5, "peak_mae": 58.0}
    res_better = evaluate_promotion_gate(better, base)
    assert res_better["decision"] == "auto_promote"
    assert res_better["deltas"]["rmse"] == pytest.approx(-3.5)
    assert res_better["deltas"]["peak_mae"] == pytest.approx(-2.0)
    assert evaluate_promotion_gate(base, base)["decision"] == "auto_promote"

    # 3. 정확히 +2.0% 경계(122.4) -> gray_zone, 초과(122.41) -> hard_reject
    at_limit = {**base, "rmse": 120.0 * 1.02, "peak_mae": 55.0}
    res_limit = evaluate_promotion_gate(at_limit, base)
    assert res_limit["decision"] == "gray_zone" and res_limit["hard_guardrail_passed"]

    over_limit = {**base, "rmse": 122.5}
    res_over = evaluate_promotion_gate(over_limit, base)
    assert (
        res_over["decision"] == "hard_reject" and not res_over["hard_guardrail_passed"]
    )
    # 커스텀 상한(+5%) 적용 시 gray_zone으로 통과
    assert (
        evaluate_promotion_gate(over_limit, base, max_rmse_degradation_ratio=1.05)[
            "decision"
        ]
        == "gray_zone"
    )

    # 4. 양방향 gray_zone 트레이드오프 (RMSE 개선 + Peak MAE 악화)
    peak_worse = {**base, "rmse": 115.0, "peak_mae": 62.0}
    res_pw = evaluate_promotion_gate(peak_worse, base)
    assert res_pw["decision"] == "gray_zone" and res_pw["hard_guardrail_passed"]

    # 5. 스키마 실패 / 필수 키 누락 / NaN / Inf / 음수 오차 -> hard_reject
    assert (
        evaluate_promotion_gate(better, base, schema_valid=False)["decision"]
        == "hard_reject"
    )
    missing_key = {k: v for k, v in base.items() if k != "wape"}
    assert evaluate_promotion_gate(missing_key, base)["decision"] == "hard_reject"
    assert (
        evaluate_promotion_gate({**base, "rmse": float("nan")}, base)["decision"]
        == "hard_reject"
    )
    assert (
        evaluate_promotion_gate({**base, "mae": float("inf")}, base)["decision"]
        == "hard_reject"
    )
    assert (
        evaluate_promotion_gate({**base, "rmse": -1.0}, base)["decision"]
        == "hard_reject"
    )
    assert (
        evaluate_promotion_gate({**base, "mae": -0.5}, base)["decision"]
        == "hard_reject"
    )
