"""
scripts/run_optuna_2track_ablation.py 단위 테스트 (과거 실적 Feature, Seq2Seq LSTM, 비교 평가)

합성 데이터만 사용합니다.
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch

from busan_metro_congestion.modeling.metrics import calculate_rmse
from scripts import run_optuna_2track_ablation as ablation
from scripts.run_optuna_2track_ablation import (
    HISTORY_FEATURES,
    HISTORY_OPERATIONAL_FEATURES,
    RESULTS_FILENAME,
    TABLES_FILENAME,
    SequenceBatcher,
    add_history_features,
    blend_with_seq2seq,
    bootstrap_rmse_difference,
    build_sequence_panel,
    fit_predict_seq2seq,
    prepare_frame,
    run_comparison,
    split_period,
    summarize,
)

TARGET = "accumulated_passengers"
CPU = torch.device("cpu")
LSTM_PARAMS = {"hidden_dim": 16, "epochs": 2, "lr": 1e-3, "batch_size": 64}
CALENDAR = {
    "season",
    "is_weekend",
    "is_holiday_eve",
    "hour_cos",
    "month_sin",
    "month_cos",
    "weekday_cos",
}


def make_panel(
    start: date, days: int, stations: tuple[int, ...] = (1, 2)
) -> pl.DataFrame:
    """역×일×시간 완전 격자의 합성 운영 피처 테이블을 생성합니다."""
    rows = []
    rng = np.random.default_rng(0)
    for station in stations:
        for offset in range(days):
            current = start + timedelta(days=offset)
            for hour in range(1, 25):
                level = 100.0 * station + 20.0 * hour + 30.0 * current.weekday()
                rows.append(
                    {
                        "station_id": station,
                        "line_num": 1,
                        "datetime": datetime(current.year, current.month, current.day)
                        + timedelta(hours=hour - 1),
                        "date": current,
                        "hour": hour,
                        TARGET: level + float(rng.normal(0, 5)),
                        "station_target_encoded": 0.0,
                        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
                        "weekday_sin": float(np.sin(current.weekday())),
                        "is_holiday": current.day == 1,
                    }
                )
    return (
        pl.DataFrame(rows)
        .with_columns(pl.col("hour").cast(pl.Int8))
        .with_columns(*[pl.lit(0.0, dtype=pl.Float32).alias(c) for c in CALENDAR])
    )


def _actual(panel: pl.DataFrame, day: date, hour: int = 9, station: int = 1) -> float:
    return float(
        panel.filter(
            (pl.col("station_id") == station)
            & (pl.col("date") == day)
            & (pl.col("hour") == hour)
        )[TARGET][0]
    )


def test_history_values_match_definition_and_isolate_stations():
    panel = make_panel(date(2024, 1, 1), 60, stations=(1, 2))
    target = date(2024, 2, 20)
    enriched = add_history_features(panel)
    row = enriched.filter(
        (pl.col("station_id") == 1) & (pl.col("date") == target) & (pl.col("hour") == 9)
    )
    assert row["lag_2d"][0] == pytest.approx(_actual(panel, target - timedelta(days=2)))
    weekly = [_actual(panel, target - timedelta(days=7 * w)) for w in (1, 2, 3, 4)]
    assert row["lag_7d"][0] == pytest.approx(weekly[0])
    assert row["lag_14d"][0] == pytest.approx(weekly[1])
    assert row["lag_21d"][0] == pytest.approx(weekly[2])
    assert row["lag_28d"][0] == pytest.approx(weekly[3])
    assert row["mean_4w_same_hour"][0] == pytest.approx(np.mean(weekly))
    last_week = [_actual(panel, target - timedelta(days=d)) for d in range(2, 9)]
    assert row["mean_7d_same_hour"][0] == pytest.approx(np.mean(last_week))

    def _daily_total(day: date) -> float:
        return float(
            panel.filter((pl.col("station_id") == 1) & (pl.col("date") == day))[
                TARGET
            ].sum()
        )

    tot_7d = sum(_daily_total(target - timedelta(days=d)) for d in range(2, 9))
    prev_7d = sum(_daily_total(target - timedelta(days=d)) for d in range(9, 16))
    assert row["total_7d"][0] == pytest.approx(tot_7d, rel=1e-4)
    assert row["trend_7d"][0] == pytest.approx(tot_7d / prev_7d, rel=1e-4)

    # 공휴일 래그 검증 (make_panel에서 매월 1일이 공휴일)
    hol_2d = enriched.filter(
        (pl.col("station_id") == 1)
        & (pl.col("date") == date(2024, 2, 3))
        & (pl.col("hour") == 9)
    )
    hol_7d = enriched.filter(
        (pl.col("station_id") == 1)
        & (pl.col("date") == date(2024, 2, 8))
        & (pl.col("hour") == 9)
    )
    assert hol_2d["lag_2d_is_holiday"][0] == pytest.approx(1.0)
    assert hol_7d["lag_7d_is_holiday"][0] == pytest.approx(1.0)

    # 다중 역 격리: 역 2를 극단 변조해도 역 1의 11개 피처는 완전 불변
    mutated_stn2 = panel.with_columns(
        pl.when(pl.col("station_id") == 2)
        .then(pl.col(TARGET) * 100.0 + 50000.0)
        .otherwise(pl.col(TARGET))
        .alias(TARGET)
    )
    before_s1 = enriched.filter(
        (pl.col("station_id") == 1) & (pl.col("date") == target)
    ).select(HISTORY_FEATURES)
    after_s1 = (
        add_history_features(mutated_stn2)
        .filter((pl.col("station_id") == 1) & (pl.col("date") == target))
        .select(HISTORY_FEATURES)
    )
    assert before_s1.equals(after_s1)


def test_history_features_ignore_issue_day_and_later_actuals():
    panel = make_panel(date(2024, 1, 1), 60)
    target = date(2024, 2, 20)
    changed = panel.with_columns(
        pl.when(pl.col("date") >= target - timedelta(days=1))
        .then(pl.col(TARGET) * 1000.0)
        .otherwise(pl.col(TARGET))
        .alias(TARGET),
        pl.when(pl.col("date") >= target - timedelta(days=1))
        .then(~pl.col("is_holiday"))
        .otherwise(pl.col("is_holiday"))
        .alias("is_holiday"),
    )
    select = pl.col("date") == target
    before = add_history_features(panel).filter(select).select(HISTORY_FEATURES)
    after = add_history_features(changed).filter(select).select(HISTORY_FEATURES)
    assert len(before) == 2 * 24
    assert before.null_count().sum_horizontal().item() == 0
    assert before.equals(after)

    # 양성 경계: 정확히 D-2 실적을 변조하면 lag_2d가 실제로 변경됨
    changed_d2 = panel.with_columns(
        pl.when(pl.col("date") == target - timedelta(days=2))
        .then(pl.col(TARGET) + 5000.0)
        .otherwise(pl.col(TARGET))
        .alias(TARGET)
    )
    after_d2 = add_history_features(changed_d2).filter(select).select(HISTORY_FEATURES)
    assert not before.equals(after_d2)


def test_prepare_frame_keeps_only_operational_features_without_missing_history():
    raw = make_panel(date(2024, 1, 1), 40).with_columns(
        pl.lit(1.0).alias("temperature"), pl.lit(1.0).alias("event_impact_score")
    )
    frame = prepare_frame(raw)
    assert "temperature" not in frame.columns
    assert "event_impact_score" not in frame.columns
    assert set(HISTORY_OPERATIONAL_FEATURES) <= set(frame.columns)
    assert frame.select(HISTORY_FEATURES).null_count().sum_horizontal().item() == 0
    assert frame["date"].min() == date(2024, 1, 30)


def test_split_period_encodes_with_train_targets_only():
    frame = prepare_frame(make_panel(date(2024, 1, 1), 70))
    period = (date(2024, 1, 30), date(2024, 2, 29), date(2024, 3, 1), date(2024, 3, 10))
    _, test = split_period(frame, *period)
    shifted = frame.with_columns(
        pl.when(pl.col("date") >= period[2])
        .then(pl.col(TARGET) * 100.0)
        .otherwise(pl.col(TARGET))
        .alias(TARGET)
    )
    _, shifted_test = split_period(shifted, *period)
    assert test["station_target_encoded"].to_list() == (
        shifted_test["station_target_encoded"].to_list()
    )
    assert test["date"].min() == period[2] and test["date"].max() == period[3]
    with pytest.raises(ValueError):
        split_period(frame, period[0], period[2], period[2], period[3])
    with pytest.raises(ValueError, match="데이터가 없습니다"):
        split_period(frame, date(2020, 1, 1), date(2020, 1, 31), period[2], period[3])


def test_sequence_panel_rejects_incomplete_grid_and_null_lags():
    frame = prepare_frame(make_panel(date(2024, 1, 1), 40))
    with pytest.raises(ValueError):
        build_sequence_panel(frame.filter(pl.col("date") != date(2024, 2, 3)))
    with pytest.raises(ValueError):
        build_sequence_panel(frame.filter(pl.col("hour") != 5))
    with pytest.raises(ValueError, match="결측"):
        build_sequence_panel(
            frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("lag_7d"))
        )


def test_seq2seq_inputs_exclude_issue_day_and_target_day():
    frame = prepare_frame(make_panel(date(2024, 1, 1), 90))
    target = date(2024, 3, 20)
    changed = frame.with_columns(
        pl.when(pl.col("date") >= target - timedelta(days=1))
        .then(pl.col(TARGET) * 1000.0)
        .otherwise(pl.col(TARGET))
        .alias(TARGET)
    )
    outputs = []
    for data in (frame, changed):
        panel = build_sequence_panel(data)
        batcher = SequenceBatcher(panel, date(2024, 1, 30), date(2024, 3, 1), CPU)
        day = torch.tensor([panel.dates.index(target)])
        outputs.append(batcher.assemble(torch.tensor([0]), day))
    for original, modified in zip(*outputs):
        assert torch.equal(original, modified)
    assert outputs[0][0].shape[1] == 168
    assert outputs[0][1].shape[1] == 24


def test_seq2seq_returns_full_grid_and_beats_constant():
    frame = prepare_frame(make_panel(date(2024, 1, 1), 120))
    panel = build_sequence_panel(frame)
    result = fit_predict_seq2seq(
        panel,
        date(2024, 1, 30),
        date(2024, 3, 31),
        date(2024, 4, 1),
        date(2024, 4, 15),
        {**LSTM_PARAMS, "epochs": 5},
        seeds=(1, 2),
        device=CPU,
    )
    assert len(result) == 2 * 15 * 24
    assert result["prediction"].min() >= 0.0
    assert result["hour"].min() == 1 and result["hour"].max() == 24
    joined = result.join(
        frame.select(["station_id", "date", "hour", TARGET]),
        on=["station_id", "date", "hour"],
    )
    y_true = joined[TARGET].to_numpy()
    assert len(joined) == len(result)
    assert calculate_rmse(y_true, joined["prediction"].to_numpy()) < np.std(y_true)


def test_blend_with_seq2seq_rejects_invalid_weights():
    fast, seq = np.array([10.0, 20.0]), np.array([30.0, 40.0])
    assert blend_with_seq2seq(fast, seq, 0.25, 0.75).tolist() == [15.0, 25.0]
    with pytest.raises(ValueError):
        blend_with_seq2seq(fast, seq, 0.5, 0.6)
    with pytest.raises(ValueError):
        blend_with_seq2seq(fast, seq, -0.1, 1.1)


def test_bootstrap_detects_clear_improvement():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 10, 2400)
    dates = np.repeat(np.arange(100), 24)
    good = y + rng.normal(0, 1, len(y))
    bad = y + rng.normal(0, 10, len(y))
    diff = bootstrap_rmse_difference(y, good, bad, dates, n_boot=300)
    assert diff["diff"] < 0 and diff["ci_high"] < 0


def test_summarize_reports_six_metrics_and_improvement_against_reference():
    y = np.array([100.0, 200.0, 300.0, 400.0] * 6)
    hours = np.tile(np.array([7, 8, 12, 18]), 6)
    dates = np.repeat(np.arange(6), 4)
    preds = {"v1_fast": y + 20.0, "v2_blend": y + 10.0}
    summary = summarize(y, preds, hours, dates)
    assert set(summary["metrics"]["v2_blend"]) == {
        "mae",
        "rmse",
        "r2",
        "pearson_r",
        "wape",
        "peak_mae",
    }
    versus = summary["versus_reference"]
    assert list(versus) == ["v2_blend"]
    assert versus["v2_blend"]["diff"] == pytest.approx(-10.0)
    assert versus["v2_blend"]["improvement_pct"] == pytest.approx(50.0)


def test_run_comparison_end_to_end_cache_reuse_and_tables_only_cli(
    tmp_path, monkeypatch
):
    small = {
        "lgb": {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 15},
        "rf": {"n_estimators": 10, "max_depth": 6, "max_samples": 0.5},
    }
    monkeypatch.setattr(ablation, "V2_TREE_PARAMS", small)
    output = tmp_path / "ablation"
    panel = make_panel(date(2024, 1, 1), 110)
    period = (
        date(2024, 1, 30),
        date(2024, 3, 31),
        date(2024, 4, 1),
        date(2024, 4, 19),
    )
    results = run_comparison(
        panel,
        output_dir=output,
        v1={"params": small, "weights": {"w_rf": 0.5, "w_lgb": 0.5}},
        seq2seq_params=LSTM_PARAMS,
        seq2seq_seeds=(1,),
        period=period,
        device=CPU,
    )

    assert set(results["metrics"]) == {
        "v1_fast",
        "v2_fast",
        "v2_history_fast",
        "v2_seq2seq",
        "v2_blend",
    }
    assert results["n_test_rows"] == 2 * 19 * 24

    _, test_df = split_period(prepare_frame(panel), *period)
    y_true = test_df[TARGET].to_numpy().astype(np.float64)
    w = ablation.V2_WEIGHTS["v2_blend"]
    hist_pred = np.load(output / "checkpoints" / "v2_history_fast.npy")
    fast_pred = np.load(output / "checkpoints" / "v2_fast.npy")
    seq_pred = np.load(output / "checkpoints" / "v2_seq2seq.npy")
    expected_blend = blend_with_seq2seq(
        hist_pred, seq_pred, w["w_seq2seq"], w["w_fast"]
    )
    wrong_blend = blend_with_seq2seq(fast_pred, seq_pred, w["w_seq2seq"], w["w_fast"])
    assert results["metrics"]["v2_blend"]["rmse"] == pytest.approx(
        calculate_rmse(y_true, expected_blend), abs=1e-4
    )
    assert not np.allclose(hist_pred, fast_pred)
    assert results["metrics"]["v2_blend"]["rmse"] != pytest.approx(
        calculate_rmse(y_true, wrong_blend), abs=1e-4
    )

    saved = json.loads((output / RESULTS_FILENAME).read_text("utf-8"))
    assert saved["metrics"] == results["metrics"]
    markdown = (output / TABLES_FILENAME).read_text("utf-8")
    assert "## 6개 지표" in markdown and "Peak MAE" in markdown
    assert "v1.0-baseline" in markdown and "신뢰구간" in markdown
    assert "## 학습·예측 시간 (초)" in markdown
    assert sorted(p.name for p in (output / "checkpoints").glob("*.npy")) == [
        "v1_fast.npy",
        "v2_fast.npy",
        "v2_history_fast.npy",
        "v2_seq2seq.npy",
    ]

    # 2회차 실행 시 캐시(.npy) 재사용(재학습 생략) 검증
    def _fail_if_retrained(*_args, **_kwargs):
        raise AssertionError("캐시 히트 시 모델 재학습이 호출되면 안 됩니다.")

    monkeypatch.setattr(ablation, "fit_predict_fast", _fail_if_retrained)
    monkeypatch.setattr(ablation, "predict_seq2seq", _fail_if_retrained)
    cached_results = run_comparison(
        panel,
        output_dir=output,
        v1={"params": small, "weights": {"w_rf": 0.5, "w_lgb": 0.5}},
        seq2seq_params=LSTM_PARAMS,
        seq2seq_seeds=(1,),
        period=period,
        device=CPU,
    )
    assert cached_results["metrics"] == results["metrics"]
    cached_markdown = (output / TABLES_FILENAME).read_text("utf-8")

    # --tables-only CLI 재생성 및 결과 JSON 부재 시 FileNotFoundError 검증
    (output / TABLES_FILENAME).unlink()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_2track_ablation.py",
            "--output-dir",
            str(output),
            "--tables-only",
        ],
    )
    ablation.main()
    assert (output / TABLES_FILENAME).read_text("utf-8") == cached_markdown

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_2track_ablation.py",
            "--output-dir",
            str(tmp_path / "empty_ablation"),
            "--tables-only",
        ],
    )
    with pytest.raises(FileNotFoundError, match="비교 결과 JSON"):
        ablation.main()


def test_main_raises_on_missing_feature_file(tmp_path, monkeypatch):
    missing = tmp_path / "missing.parquet"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_optuna_2track_ablation.py", "--feature-path", str(missing)],
    )
    with pytest.raises(FileNotFoundError):
        ablation.main()
