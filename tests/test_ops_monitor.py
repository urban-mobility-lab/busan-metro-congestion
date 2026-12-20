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


def test_data_health_clean_gap_boundaries_and_isolated_warnings(tmp_path: Path) -> None:
    stn_ids = [101, 102, 103]
    stn_master = _write_mini_station_master(
        tmp_path / "station_master.parquet", stn_ids
    )
    # 마지막 실적일 + 728일(2028-10-07)까지 달력을 확보해 LONG_DATA_GAP 등 단독 검증이 오염되지 않도록 분리
    cal_master = _write_mini_calendar_master(
        tmp_path / "calendar_master.parquet", date(2026, 1, 1), date(2028, 12, 31)
    )
    df_clean = _build_clean_actuals(date(2026, 10, 1), days=10, station_ids=stn_ids)
    # max_actual_date = 2026-10-10

    # 1) 정상 데이터 (DataFrame 직접 전달 및 actuals_path 파일 로드 모두 ok)
    actuals_file = tmp_path / "actuals.parquet"
    df_clean.write_parquet(actuals_file)
    for call_kwargs in ({"actuals_df": df_clean}, {"actuals_path": actuals_file}):
        res_ok = inspect_operational_data_health(
            **call_kwargs,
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

    # 2) gap_days 정확히 77일(허용 한도 이내 -> ok) vs 78일(한도 초과 -> LONG_DATA_GAP 단독 warning)
    res_exact_77 = inspect_operational_data_health(
        actuals_df=df_clean,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 10) + timedelta(days=77),
        gap_days_limit=77,
        horizon_days=14,
    )
    assert res_exact_77["status"] == "ok"
    assert res_exact_77["metrics"]["gap_days"] == 77
    assert res_exact_77["metrics"]["is_long_gap"] is False

    res_gap_78 = inspect_operational_data_health(
        actuals_df=df_clean,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 10) + timedelta(days=78),
        gap_days_limit=77,
        horizon_days=14,
    )
    assert res_gap_78["status"] == "warning"
    assert res_gap_78["metrics"]["gap_days"] == 78
    assert res_gap_78["metrics"]["is_long_gap"] is True
    assert [a["code"] for a in res_gap_78["anomalies"]] == ["LONG_DATA_GAP"]

    # 3) 각 warning 조건을 단독으로 검증(하나가 누락돼도 다른 조건에 가려지지 않음)
    # 3-a) 역사 누락 단독 -> warning
    res_miss_stn = inspect_operational_data_health(
        actuals_df=df_clean.filter(pl.col("station_id") != 103),
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
    )
    assert res_miss_stn["status"] == "warning"
    assert [a["code"] for a in res_miss_stn["anomalies"]] == ["MISSING_STATIONS"]
    assert res_miss_stn["metrics"]["missing_station_count"] == 1

    # 3-b) 24시간 불완전 단독 -> warning
    df_incomplete = df_clean.filter(
        ~(
            (pl.col("station_id") == 102)
            & (pl.col("date") == date(2026, 10, 10))
            & (pl.col("hour") == 24)
        )
    )
    res_inc = inspect_operational_data_health(
        actuals_df=df_incomplete,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
    )
    assert res_inc["status"] == "warning"
    assert [a["code"] for a in res_inc["anomalies"]] == ["INCOMPLETE_STATION_HOURS"]

    # 3-c) 주간 0값 폭증 단독 -> warning (10개 초과 시에도 전체 카운트가 잘리지 않고 정확히 집계)
    many_stns = list(range(101, 113))  # 12개 역사
    many_stn_master = _write_mini_station_master(
        tmp_path / "station_master_many.parquet", many_stns
    )
    df_many_zero = _build_clean_actuals(
        date(2026, 10, 1), days=2, station_ids=many_stns
    ).with_columns(
        pl.when((pl.col("hour") >= 6) & (pl.col("hour") <= 22))
        .then(pl.lit(0.0, dtype=pl.Float32))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    res_zero = inspect_operational_data_health(
        actuals_df=df_many_zero,
        station_master_path=many_stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
    )
    assert res_zero["status"] == "warning"
    assert [a["code"] for a in res_zero["anomalies"]] == ["ZERO_PASSENGER_SPIKE"]
    assert res_zero["metrics"]["anomalous_zero_station_count"] == 12
    assert res_zero["anomalies"][0]["station_count"] == 12
    assert len(res_zero["anomalies"][0]["stations"]) == 10


def test_data_health_critical_failures_and_calendar_checks(tmp_path: Path) -> None:
    stn_ids = [101, 102]
    stn_master = _write_mini_station_master(
        tmp_path / "station_master.parquet", stn_ids
    )
    cal_master = _write_mini_calendar_master(
        tmp_path / "calendar_master.parquet", date(2026, 1, 1), date(2026, 10, 25)
    )
    df_clean = _build_clean_actuals(date(2026, 10, 1), days=10, station_ids=stn_ids)

    # 1) 달력 커버리지 부족 단독 (gap_days=10 정상이지만 horizon 종료일 2026-11-02 > 2026-10-25) -> critical
    res_cal_short = inspect_operational_data_health(
        actuals_df=df_clean,
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        reference_date=date(2026, 10, 20),
        horizon_days=14,
    )
    assert res_cal_short["status"] == "critical"
    assert [a["code"] for a in res_cal_short["anomalies"]] == [
        "CALENDAR_COVERAGE_SHORT"
    ]

    # 1-b) horizon_days 미지정(운영 기본): 기본 예측 종료일(마지막 실적일 2026-10-10 + 728일 = 2028-10-07) 기준
    #      말일이 오늘 이후면 warning(예측이 달력 말일까지만 생성), 오늘 이전이면 critical
    for cal_end, today, expected in (
        (date(2028, 10, 7), date(2026, 10, 20), "ok"),
        (date(2028, 10, 6), date(2026, 10, 20), "warning"),
        (date(2026, 10, 25), date(2026, 10, 20), "warning"),
        (date(2026, 10, 25), date(2026, 10, 26), "critical"),
    ):
        cal_path = _write_mini_calendar_master(
            tmp_path / f"cal_{cal_end}_{today}.parquet", date(2026, 1, 1), cal_end
        )
        res_default = inspect_operational_data_health(
            actuals_df=df_clean,
            station_master_path=stn_master,
            calendar_master_path=cal_path,
            reference_date=today,
        )
        assert res_default["status"] == expected, (cal_end, today)
        codes = [a["code"] for a in res_default["anomalies"]]
        assert codes == ([] if expected == "ok" else ["CALENDAR_COVERAGE_SHORT"])
        if expected != "ok":
            assert res_default["anomalies"][0]["severity"] == expected
            assert "2028-10-07" in res_default["anomalies"][0]["message"]

    # 2) 달력 마스터 파일 부재 -> critical / 빈 달력 마스터 -> CALENDAR_MASTER_INVALID critical
    res_cal_missing = inspect_operational_data_health(
        actuals_df=df_clean,
        station_master_path=stn_master,
        calendar_master_path=tmp_path / "missing_calendar.parquet",
        reference_date=date(2026, 10, 20),
    )
    assert res_cal_missing["status"] == "critical"
    assert [a["code"] for a in res_cal_missing["anomalies"]] == [
        "CALENDAR_MASTER_MISSING"
    ]

    empty_cal = tmp_path / "empty_calendar.parquet"
    pl.DataFrame({"date": pl.Series([], dtype=pl.Date)}).write_parquet(empty_cal)
    res_cal_empty = inspect_operational_data_health(
        actuals_df=df_clean,
        station_master_path=stn_master,
        calendar_master_path=empty_cal,
        reference_date=date(2026, 10, 20),
    )
    assert res_cal_empty["status"] == "critical"
    assert res_cal_empty["metrics"]["calendar_horizon_ok"] is False
    assert [a["code"] for a in res_cal_empty["anomalies"]] == [
        "CALENDAR_MASTER_INVALID"
    ]

    full_cal = _write_mini_calendar_master(
        tmp_path / "calendar_full.parquet", date(2026, 1, 1), date(2028, 12, 31)
    )

    # 3) 타깃 비정상 값: 음수 / null / NaN / inf 각각 critical
    invalid_frames = [
        df_clean.with_columns(
            pl.when((pl.col("station_id") == 101) & (pl.col("hour") == 1))
            .then(pl.lit(-5.0, dtype=pl.Float32))
            .otherwise(pl.col(TARGET_COL))
            .alias(TARGET_COL)
        ),
        df_clean.with_columns(
            pl.when((pl.col("station_id") == 101) & (pl.col("hour") == 2))
            .then(pl.lit(None, dtype=pl.Float32))
            .otherwise(pl.col(TARGET_COL))
            .alias(TARGET_COL)
        ),
        df_clean.with_columns(
            pl.when((pl.col("station_id") == 101) & (pl.col("hour") == 3))
            .then(pl.lit(float("nan"), dtype=pl.Float32))
            .otherwise(pl.col(TARGET_COL))
            .alias(TARGET_COL)
        ),
        df_clean.with_columns(
            pl.when((pl.col("station_id") == 101) & (pl.col("hour") == 4))
            .then(pl.lit(float("inf"), dtype=pl.Float32))
            .otherwise(pl.col(TARGET_COL))
            .alias(TARGET_COL)
        ),
    ]
    for bad_df in invalid_frames:
        res_bad = inspect_operational_data_health(
            actuals_df=bad_df,
            station_master_path=stn_master,
            calendar_master_path=full_cal,
            reference_date=date(2026, 10, 20),
        )
        assert res_bad["status"] == "critical"
        assert [a["code"] for a in res_bad["anomalies"]] == ["INVALID_TARGET_VALUES"]

    # 4) 입력/스키마/빈 테이블/비Date 컬럼/파일 부재 -> critical
    res_no_src = inspect_operational_data_health(reference_date=date(2026, 10, 20))
    assert res_no_src["status"] == "critical"
    assert res_no_src["anomalies"][0]["code"] == "MISSING_ACTUALS_SOURCE"

    res_missing = inspect_operational_data_health(
        actuals_path=tmp_path / "does_not_exist.parquet",
        reference_date=date(2026, 10, 20),
    )
    assert res_missing["status"] == "critical"
    assert res_missing["anomalies"][0]["code"] == "ACTUALS_FILE_NOT_FOUND"

    res_schema = inspect_operational_data_health(
        actuals_df=df_clean.drop(TARGET_COL),
        station_master_path=stn_master,
        calendar_master_path=full_cal,
        reference_date=date(2026, 10, 20),
    )
    assert res_schema["status"] == "critical"
    assert res_schema["anomalies"][0]["code"] == "SCHEMA_MISSING_COLUMNS"

    res_empty = inspect_operational_data_health(
        actuals_df=df_clean.head(0),
        station_master_path=stn_master,
        calendar_master_path=full_cal,
        reference_date=date(2026, 10, 20),
    )
    assert res_empty["status"] == "critical"
    assert res_empty["anomalies"][0]["code"] == "EMPTY_ACTUALS"

    res_bad_date = inspect_operational_data_health(
        actuals_df=df_clean.with_columns(pl.col("date").cast(pl.Utf8)),
        station_master_path=stn_master,
        calendar_master_path=full_cal,
        reference_date=date(2026, 10, 20),
    )
    assert res_bad_date["status"] == "critical"
    assert res_bad_date["anomalies"][0]["code"] == "INVALID_DATE_COLUMN"


def test_prediction_drift_detection_dedup_and_edge_cases(tmp_path: Path) -> None:
    actuals = _build_clean_actuals(date(2026, 10, 1), days=3, station_ids=[101, 102])

    # 1) archive_dir=None -> archive_disabled / 미존재 디렉터리 -> insufficient_overlap
    disabled_res = evaluate_prediction_drift(
        actuals_df=actuals, archive_dir=None, baseline_rmse=20.0
    )
    assert disabled_res["status"] == "archive_disabled"
    assert disabled_res["drift_detected"] is False

    no_dir_res = evaluate_prediction_drift(
        actuals_df=actuals,
        archive_dir=tmp_path / "nonexistent_history",
        baseline_rmse=20.0,
    )
    assert no_dir_res["status"] == "insufficient_overlap"

    archive_dir = tmp_path / "history"
    archive_dir.mkdir(parents=True)
    empty_res = evaluate_prediction_drift(
        actuals_df=actuals,
        archive_dir=archive_dir,
        baseline_rmse=20.0,
    )
    assert empty_res["status"] == "insufficient_overlap"
    assert empty_res["drift_detected"] is False

    # 2) 손상 스냅샷 공존 + 구/신 스냅샷 중복 -> 손상 파일 스킵 및 최신 generated_at 우선 적용
    (archive_dir / "predictions_2026-09-20.parquet").write_bytes(b"corrupted-parquet")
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
        (pl.col(TARGET_COL) + 24.0).cast(pl.Float32).alias("predicted_passengers"),
        pl.lit(datetime(2026, 9, 30, 0, 0, 0)).alias("generated_at"),
    )
    old_snap.write_parquet(archive_dir / "predictions_2026-09-25.parquet")
    new_snap.write_parquet(archive_dir / "predictions_2026-09-30.parquet")

    # 경계값: rmse=24.0, baseline_rmse=20.0 -> rmse_ratio == 1.20 (초과 아님 -> ok)
    # is_holiday 컬럼이 없는 actuals_df도 기본 False로 보완해 정상 평가
    ok_res = evaluate_prediction_drift(
        actuals_df=actuals.drop("is_holiday"),
        archive_dir=archive_dir,
        baseline_rmse=20.0,
        drift_rmse_ratio_warn=1.20,
    )
    assert ok_res["status"] == "ok"
    assert ok_res["drift_detected"] is False
    assert ok_res["overlap_rows"] == len(actuals)
    assert ok_res["rmse_ratio"] == 1.2
    assert ok_res["diagnostics"]["metrics"]["rmse"] == 24.0

    # 3) baseline_rmse=None 또는 0.0 -> 드리프트 판정 없이 ok + rmse_ratio=None
    for base_val in (None, 0.0):
        no_base = evaluate_prediction_drift(
            actuals_df=actuals,
            archive_dir=archive_dir,
            baseline_rmse=base_val,
        )
        assert no_base["status"] == "ok"
        assert no_base["drift_detected"] is False
        assert no_base["rmse_ratio"] is None

    # 4) min_overlap_rows 미달 (0 < overlap < min_overlap_rows) -> insufficient_overlap
    small_overlap = evaluate_prediction_drift(
        actuals_df=actuals.head(10),
        archive_dir=archive_dir,
        baseline_rmse=20.0,
        min_overlap_rows=24,
    )
    assert small_overlap["status"] == "insufficient_overlap"
    assert small_overlap["overlap_rows"] == 10

    # 5) 날짜·시행 폴더(YYYY-MM-DD/run_NNN/predictions_*.parquet) 중첩 아카이브 재귀 탐색 및 드리프트 감지
    nested_run_dir = archive_dir / "2026-10-01" / "run_001"
    nested_run_dir.mkdir(parents=True, exist_ok=True)
    drifted_snap = actuals.select(
        pl.col("station_id"),
        pl.col("date").alias("target_date"),
        pl.col("hour").alias("target_hour"),
        (pl.col(TARGET_COL) + 50.0).cast(pl.Float32).alias("predicted_passengers"),
        pl.lit(datetime(2026, 10, 1, 0, 0, 0)).alias("generated_at"),
    )
    drifted_snap.write_parquet(nested_run_dir / "predictions_2026-10-01.parquet")

    drift_res = evaluate_prediction_drift(
        actuals_df=actuals,
        archive_dir=archive_dir,
        baseline_rmse=20.0,
        drift_rmse_ratio_warn=1.20,
    )
    assert drift_res["status"] == "drift_detected"
    assert drift_res["drift_detected"] is True
    assert drift_res["rmse_ratio"] == 2.5

    # max_archive_files=1 지정 시 가장 최신 정렬 파일 1개만 스캔
    capped_res = evaluate_prediction_drift(
        actuals_df=actuals,
        archive_dir=archive_dir,
        baseline_rmse=20.0,
        drift_rmse_ratio_warn=1.20,
        max_archive_files=1,
    )
    assert capped_res["archive_files_scanned"] == 1


def test_evaluate_inference_health_boundaries() -> None:
    # 정확히 임계치와 같은 경계값(0.25, 77일) -> 초과가 아니므로 ok
    boundary_ok = evaluate_inference_health(
        {
            "status": "ok",
            "row_count": 37632,
            "fallback_ratio": 0.25,
            "max_gap_days": 77,
            "gap_days_limit": 77,
        },
        fallback_ratio_warn=0.25,
    )
    assert boundary_ok["status"] == "ok"
    assert boundary_ok["anomalies"] == []

    warn = evaluate_inference_health(
        {
            "status": "ok",
            "row_count": 37632,
            "fallback_ratio": 0.26,
            "max_gap_days": 78,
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
    # 구현 상수를 import하지 않고 부산교통공사 통합 개찰구 환승역(수영 3호선=301, 미남 4호선=401)을 명시
    expected_unified_transfers = {301, 401}

    stn_df = pl.read_parquet(REFERENCE_DATA_DIR / "station_master.parquet")
    stn_ids = [
        int(s)
        for s in stn_df["station_id"].unique().to_list()
        if int(s) not in expected_unified_transfers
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
