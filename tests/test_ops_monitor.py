"""데이터 건강검진·이상 진단, 실현 오차 드리프트 및 추론 건전성 단위 테스트.

Git 추적 참조 데이터(`data/reference/`)와 합성 Polars 프레임만 사용하며
외부 네트워크/API 호출 없이 100% 오프라인으로 검증한다.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from busan_metro_congestion.config import REFERENCE_DATA_DIR
from busan_metro_congestion.ops.monitor import (
    evaluate_inference_health,
    evaluate_prediction_drift,
    inspect_operational_data_health,
)
from busan_metro_congestion.preprocess.gap_safe import TARGET_COL


def _build_clean_actuals(
    start: date,
    days: int,
    station_ids: list[int],
    *,
    base_val: float = 200.0,
) -> pl.DataFrame:
    rows: list[dict] = []
    for stn in station_ids:
        for d_off in range(days):
            cur = start + timedelta(days=d_off)
            for hr in range(1, 25):
                rows.append(
                    {
                        "station_id": stn,
                        "date": cur,
                        "hour": hr,
                        TARGET_COL: base_val + float(hr * 5),
                        "is_holiday": False,
                    }
                )
    return pl.DataFrame(rows).with_columns(
        pl.col("station_id").cast(pl.Int64),
        pl.col("date").cast(pl.Date),
        pl.col("hour").cast(pl.Int8),
        pl.col(TARGET_COL).cast(pl.Float32),
    )


def _write_mini_station_master(path: Path, station_ids: list[int]) -> Path:
    df = pl.DataFrame(
        {
            "station_id": pl.Series(station_ids, dtype=pl.Int64),
            "station_name": [f"역{s}" for s in station_ids],
            "line_num": pl.Series([1] * len(station_ids), dtype=pl.Int8),
        }
    )
    df.write_parquet(path)
    return path


def _write_mini_calendar_master(path: Path, start: date, end: date) -> Path:
    dates: list[date] = []
    cur = start
    while cur <= end:
        dates.append(cur)
        cur += timedelta(days=1)
    df = pl.DataFrame({"date": pl.Series(dates, dtype=pl.Date)})
    df.write_parquet(path)
    return path


def test_data_health_clean_and_all_anomaly_branches(tmp_path: Path) -> None:
    stn_ids = [101, 102, 103]
    stn_master = _write_mini_station_master(
        tmp_path / "station_master.parquet", stn_ids
    )
    cal_master = _write_mini_calendar_master(
        tmp_path / "calendar_master.parquet", date(2026, 1, 1), date(2026, 12, 31)
    )
    df_clean = _build_clean_actuals(date(2026, 10, 1), days=10, station_ids=stn_ids)

    # 1) 정상 데이터 -> ok
    res_ok = inspect_operational_data_health(
        actuals_df=df_clean,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
        gap_days_limit=77,
        horizon_days=14,
    )
    assert res_ok["status"] == "ok"
    assert res_ok["anomalies"] == []
    assert res_ok["metrics"]["gap_days"] == 10
    assert res_ok["metrics"]["is_long_gap"] is False

    # 2) 장기 공백 (> 77일) -> warning + LONG_DATA_GAP
    res_gap = inspect_operational_data_health(
        actuals_df=df_clean,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2027, 1, 5),
        gap_days_limit=77,
        horizon_days=14,
    )
    codes_gap = {a["code"] for a in res_gap["anomalies"]}
    assert "LONG_DATA_GAP" in codes_gap
    assert "CALENDAR_COVERAGE_SHORT" in codes_gap
    assert res_gap["status"] == "critical"

    # 3) 역사 누락 + 24시간 불완전 + 주간 0값 폭증 -> warning
    df_degraded = df_clean.filter(
        (pl.col("station_id") != 103)
        & ~(
            (pl.col("station_id") == 102)
            & (pl.col("date") == date(2026, 10, 10))
            & (pl.col("hour") == 24)
        )
    ).with_columns(
        pl.when(
            (pl.col("station_id") == 101)
            & (pl.col("hour") >= 6)
            & (pl.col("hour") <= 22)
        )
        .then(pl.lit(0.0, dtype=pl.Float32))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    res_warn = inspect_operational_data_health(
        actuals_df=df_degraded,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
    )
    warn_codes = {a["code"] for a in res_warn["anomalies"]}
    assert res_warn["status"] == "warning"
    assert {
        "MISSING_STATIONS",
        "INCOMPLETE_STATION_HOURS",
        "ZERO_PASSENGER_SPIKE",
    }.issubset(warn_codes)

    # 4) 음수 타깃·필수 컬럼 누락·파일 부재 -> critical
    df_neg = df_clean.with_columns(
        pl.when((pl.col("station_id") == 101) & (pl.col("hour") == 1))
        .then(pl.lit(-5.0, dtype=pl.Float32))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    res_neg = inspect_operational_data_health(
        actuals_df=df_neg,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
    )
    assert res_neg["status"] == "critical"
    assert any(a["code"] == "INVALID_TARGET_VALUES" for a in res_neg["anomalies"])

    res_schema = inspect_operational_data_health(
        actuals_df=df_clean.drop(TARGET_COL),
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
    )
    assert res_schema["status"] == "critical"
    assert res_schema["anomalies"][0]["code"] == "SCHEMA_MISSING_COLUMNS"

    res_missing = inspect_operational_data_health(
        actuals_path=tmp_path / "does_not_exist.parquet",
        reference_date=date(2026, 10, 20),
    )
    assert res_missing["status"] == "critical"
    assert res_missing["anomalies"][0]["code"] == "ACTUALS_FILE_NOT_FOUND"


def test_prediction_drift_detection_and_snapshot_dedup(tmp_path: Path) -> None:
    archive_dir = tmp_path / "history"
    archive_dir.mkdir(parents=True)
    actuals = _build_clean_actuals(date(2026, 10, 1), days=3, station_ids=[101, 102])

    # 1) 아카이브 없음 -> insufficient_overlap
    empty_res = evaluate_prediction_drift(
        actuals_df=actuals,
        archive_dir=archive_dir,
        baseline_rmse=20.0,
    )
    assert empty_res["status"] == "insufficient_overlap"
    assert empty_res["drift_detected"] is False

    # 2) 구 스냅샷(큰 오차)과 신 스냅샷(작은 오차) 공존 -> 최신 generated_at 우선 적용 -> 드리프트 없음
    old_snap = actuals.select(
        pl.col("station_id"),
        pl.col("date").alias("target_date"),
        pl.col("hour").alias("target_hour"),
        (pl.col(TARGET_COL) + 200.0).cast(pl.Float32).alias("predicted_passengers"),
        pl.lit(datetime(2026, 9, 25, 0, 0, 0)).alias("generated_at"),
    )
    new_snap = actuals.select(
        pl.col("station_id"),
        pl.col("date").alias("target_date"),
        pl.col("hour").alias("target_hour"),
        (pl.col(TARGET_COL) + 5.0).cast(pl.Float32).alias("predicted_passengers"),
        pl.lit(datetime(2026, 9, 30, 0, 0, 0)).alias("generated_at"),
    )
    old_snap.write_parquet(archive_dir / "predictions_2026-09-25.parquet")
    new_snap.write_parquet(archive_dir / "predictions_2026-09-30.parquet")

    ok_res = evaluate_prediction_drift(
        actuals_df=actuals,
        archive_dir=archive_dir,
        baseline_rmse=20.0,
        drift_rmse_ratio_warn=1.20,
    )
    assert ok_res["status"] == "ok"
    assert ok_res["drift_detected"] is False
    assert ok_res["overlap_rows"] == len(actuals)
    assert ok_res["diagnostics"]["metrics"]["rmse"] == 5.0

    # 3) 최신 스냅샷의 오차가 기준선 1.20배 초과 -> drift_detected=True
    drifted_snap = actuals.select(
        pl.col("station_id"),
        pl.col("date").alias("target_date"),
        pl.col("hour").alias("target_hour"),
        (pl.col(TARGET_COL) + 50.0).cast(pl.Float32).alias("predicted_passengers"),
        pl.lit(datetime(2026, 10, 1, 0, 0, 0)).alias("generated_at"),
    )
    drifted_snap.write_parquet(archive_dir / "predictions_2026-10-01.parquet")

    drift_res = evaluate_prediction_drift(
        actuals_df=actuals,
        archive_dir=archive_dir,
        baseline_rmse=20.0,
        drift_rmse_ratio_warn=1.20,
    )
    assert drift_res["status"] == "drift_detected"
    assert drift_res["drift_detected"] is True
    assert drift_res["rmse_ratio"] == 2.5


def test_evaluate_inference_health_boundaries() -> None:
    ok = evaluate_inference_health(
        {
            "status": "ok",
            "row_count": 37632,
            "fallback_ratio": 0.05,
            "max_gap_days": 50,
            "gap_days_limit": 77,
        },
        fallback_ratio_warn=0.25,
    )
    assert ok["status"] == "ok"
    assert ok["anomalies"] == []

    warn = evaluate_inference_health(
        {
            "status": "ok",
            "row_count": 37632,
            "fallback_ratio": 0.80,
            "max_gap_days": 90,
            "gap_days_limit": 77,
        },
        fallback_ratio_warn=0.25,
    )
    assert warn["status"] == "warning"
    assert {a["code"] for a in warn["anomalies"]} == {
        "HIGH_TIER0_FALLBACK_RATIO",
        "INFERENCE_GAP_EXCEEDED",
    }

    crit = evaluate_inference_health({"status": "error", "row_count": 0})
    assert crit["status"] == "critical"
    assert {a["code"] for a in crit["anomalies"]} == {
        "INFERENCE_FAILED",
        "EMPTY_PREDICTIONS",
    }


def test_reference_master_compatibility_with_health_monitor() -> None:
    """Git 추적 data/reference/{station_master,calendar_master}.parquet 기반 호환성 확인."""
    from busan_metro_congestion.ops.monitor import KNOWN_UNIFIED_TRANSFER_STATIONS

    stn_df = pl.read_parquet(REFERENCE_DATA_DIR / "station_master.parquet")
    stn_ids = [
        int(s)
        for s in stn_df["station_id"].unique().to_list()
        if int(s) not in KNOWN_UNIFIED_TRANSFER_STATIONS
    ]
    actuals = _build_clean_actuals(date(2026, 10, 1), days=2, station_ids=stn_ids)
    res = inspect_operational_data_health(
        actuals_df=actuals,
        reference_date=date(2026, 10, 15),
    )
    assert res["status"] == "ok"
    assert res["metrics"]["observed_stations"] == 112
    assert res["metrics"]["expected_stations"] == 112
    assert res["metrics"]["missing_station_count"] == 0
