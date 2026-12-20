"""결정론적 데이터 건강검진·이상 진단 및 예측 오차 드리프트 모니터링 모듈.

운영 피처 테이블, 참조 마스터, 예측 아카이브를 기반으로:
1. 데이터 결측·역사 누락·시간대 불완전성·0값 폭증·달력 커버리지·공백기(`gap_days`)를 진단한다.
2. 과거 예측 스냅샷과 신규 도착 실측을 조인해 실현 오차(MAE/RMSE/WAPE/Peak MAE) 및 드리프트를 판별한다.
3. 배치 추론 매니페스트의 Tier 0 폴백 비율·공백 한도 초과 여부를 검증한다.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from busan_metro_congestion.config import REFERENCE_DATA_DIR
from busan_metro_congestion.modeling.promotion_gate import compute_eval_diagnostics
from busan_metro_congestion.preprocess.gap_safe import TARGET_COL
from busan_metro_congestion.preprocess.same_week import MAX_HISTORY_GAP_DAYS

DEFAULT_ZERO_RATIO_WARN = 0.05
DEFAULT_MISSING_HOUR_RATIO_WARN = 0.01
DEFAULT_DRIFT_RMSE_RATIO_WARN = 1.20
DEFAULT_FALLBACK_RATIO_WARN = 0.25
DEFAULT_RECENT_WINDOW_DAYS = 30
REQUIRED_ACTUAL_COLUMNS = ("station_id", "date", "hour", TARGET_COL)
# 부산교통공사 통합 개찰구 환승역(수영 3호선=301, 미남 4호선=401)은
# 승하차 원천 API에서 2호선(208)·3호선(309)에 합산 보고되어 항상 112개 역이 관측된다.
KNOWN_UNIFIED_TRANSFER_STATIONS: frozenset[int] = frozenset({301, 401})


def inspect_operational_data_health(
    *,
    actuals_df: pl.DataFrame | None = None,
    actuals_path: Path | str | None = None,
    station_master_path: Path | str | None = None,
    calendar_master_path: Path | str | None = None,
    reference_date: date | None = None,
    gap_days_limit: int = MAX_HISTORY_GAP_DAYS,
    horizon_days: int | None = None,
    recent_window_days: int = DEFAULT_RECENT_WINDOW_DAYS,
    zero_ratio_warn: float = DEFAULT_ZERO_RATIO_WARN,
    missing_hour_ratio_warn: float = DEFAULT_MISSING_HOUR_RATIO_WARN,
    excluded_station_ids: frozenset[int] | set[int] = KNOWN_UNIFIED_TRANSFER_STATIONS,
) -> dict[str, Any]:
    """
    운영 실적·참조 테이블의 스키마·결측·신선도·0값 이상을 결정론적으로 진단한다.

    달력 커버리지: `horizon_days`를 지정하면 오늘부터 그 일수를 덮지 못할 때 critical로 본다.
    지정하지 않으면(운영 기본) 기본 예측 종료일(마지막 실적일 + `gap_days_limit`)을 덮지 못할 때
    warning, 오늘조차 덮지 못할 때 critical로 본다.
    """
    today = reference_date or date.today()
    anomalies: list[dict[str, Any]] = []
    status = "ok"

    def _raise_status(level: str) -> None:
        nonlocal status
        rank = {"ok": 0, "warning": 1, "critical": 2}
        if rank[level] > rank[status]:
            status = level

    if actuals_df is None:
        if actuals_path is None:
            return {
                "status": "critical",
                "reference_date": today.isoformat(),
                "anomalies": [
                    {
                        "code": "MISSING_ACTUALS_SOURCE",
                        "severity": "critical",
                        "message": "진단할 실적 데이터(actuals_df 또는 actuals_path)가 제공되지 않았습니다.",
                    }
                ],
                "metrics": {},
            }
        ap = Path(actuals_path)
        if not ap.exists():
            return {
                "status": "critical",
                "reference_date": today.isoformat(),
                "anomalies": [
                    {
                        "code": "ACTUALS_FILE_NOT_FOUND",
                        "severity": "critical",
                        "message": f"실적 피처 파일이 존재하지 않습니다: {ap}",
                    }
                ],
                "metrics": {},
            }
        df = pl.read_parquet(ap)
    else:
        df = actuals_df

    missing_cols = [c for c in REQUIRED_ACTUAL_COLUMNS if c not in df.columns]
    if missing_cols:
        return {
            "status": "critical",
            "reference_date": today.isoformat(),
            "anomalies": [
                {
                    "code": "SCHEMA_MISSING_COLUMNS",
                    "severity": "critical",
                    "message": f"필수 컬럼이 누락되었습니다: {missing_cols}",
                    "missing_columns": missing_cols,
                }
            ],
            "metrics": {"row_count": int(len(df))},
        }

    if len(df) == 0:
        return {
            "status": "critical",
            "reference_date": today.isoformat(),
            "anomalies": [
                {
                    "code": "EMPTY_ACTUALS",
                    "severity": "critical",
                    "message": "실적 데이터 테이블이 비어 있습니다(0행).",
                }
            ],
            "metrics": {"row_count": 0},
        }

    min_date_raw = df["date"].min()
    max_date_raw = df["date"].max()
    if not isinstance(min_date_raw, date) or not isinstance(max_date_raw, date):
        return {
            "status": "critical",
            "reference_date": today.isoformat(),
            "anomalies": [
                {
                    "code": "INVALID_DATE_COLUMN",
                    "severity": "critical",
                    "message": "'date' 컬럼이 유효한 Date 타입이 아닙니다.",
                }
            ],
            "metrics": {"row_count": int(len(df))},
        }

    gap_days = (today - max_date_raw).days
    is_long_gap = gap_days > gap_days_limit
    if is_long_gap:
        _raise_status("warning")
        anomalies.append(
            {
                "code": "LONG_DATA_GAP",
                "severity": "warning",
                "message": (
                    f"최신 실적일({max_date_raw.isoformat()}) 기준 공백기({gap_days}일)가 "
                    f"주 모델 실적 공백 한도({gap_days_limit}일)를 초과했습니다."
                ),
                "gap_days": gap_days,
                "gap_days_limit": gap_days_limit,
            }
        )

    # 수치 무결성: 음수·NaN·결측 타깃 검사
    target_series = df[TARGET_COL].cast(pl.Float64)
    null_target = int(target_series.null_count())
    non_finite_target = int(
        df.filter(
            pl.col(TARGET_COL).is_not_null()
            & (~pl.col(TARGET_COL).cast(pl.Float64).is_finite())
        ).height
    )
    negative_target = int(
        df.filter(
            pl.col(TARGET_COL).is_not_null() & (pl.col(TARGET_COL).cast(pl.Float64) < 0)
        ).height
    )
    invalid_target_rows = null_target + non_finite_target + negative_target
    if invalid_target_rows > 0:
        _raise_status("critical")
        anomalies.append(
            {
                "code": "INVALID_TARGET_VALUES",
                "severity": "critical",
                "message": (
                    f"타깃 컬럼({TARGET_COL})에 비정상 값 {invalid_target_rows}건이 발견되었습니다 "
                    f"(null={null_target}, non_finite={non_finite_target}, negative={negative_target})."
                ),
                "invalid_target_rows": invalid_target_rows,
            }
        )

    # 최근 윈도우(기본 30일) 기준 역사 완전성·24시간 완전성·0값 폭증 검사
    recent_start = max_date_raw - timedelta(days=max(recent_window_days - 1, 0))
    recent_df = df.filter(pl.col("date") >= recent_start)

    observed_stations = set(int(s) for s in recent_df["station_id"].unique().to_list())
    expected_stations: int | None = None
    missing_station_ids: list[int] = []
    stn_path = (
        Path(station_master_path)
        if station_master_path is not None
        else REFERENCE_DATA_DIR / "station_master.parquet"
    )
    if stn_path.exists():
        stn_df = pl.read_parquet(stn_path)
        if "station_id" in stn_df.columns:
            master_ids = {
                int(s) for s in stn_df["station_id"].unique().to_list()
            } - set(excluded_station_ids)
            expected_stations = len(master_ids)
            missing_station_ids = sorted(master_ids - observed_stations)
            if missing_station_ids:
                _raise_status("warning")
                anomalies.append(
                    {
                        "code": "MISSING_STATIONS",
                        "severity": "warning",
                        "message": (
                            f"최근 {recent_window_days}일 실적에서 마스터 역사 {len(missing_station_ids)}개가 누락되었습니다."
                        ),
                        "missing_station_ids": missing_station_ids[:20],
                        "missing_station_count": len(missing_station_ids),
                    }
                )

    day_hours = recent_df.group_by(["station_id", "date"]).agg(pl.len().alias("_hcnt"))
    total_stn_days = int(len(day_hours))
    incomplete_stn_days = int(day_hours.filter(pl.col("_hcnt") != 24).height)
    missing_hour_ratio = (
        float(incomplete_stn_days / total_stn_days) if total_stn_days > 0 else 0.0
    )
    if missing_hour_ratio > missing_hour_ratio_warn:
        _raise_status("warning")
        anomalies.append(
            {
                "code": "INCOMPLETE_STATION_HOURS",
                "severity": "warning",
                "message": (
                    f"최근 {recent_window_days}일 역×일 조합 중 {incomplete_stn_days}/{total_stn_days}건"
                    f"({missing_hour_ratio:.2%})이 24시간 완전 격자가 아닙니다."
                ),
                "incomplete_station_days": incomplete_stn_days,
                "missing_hour_ratio": round(missing_hour_ratio, 6),
            }
        )

    # 주간 운행 시간대(06~22시) 기준 역별 0값 폭증 탐지
    daytime = recent_df.filter((pl.col("hour") >= 6) & (pl.col("hour") <= 22))
    anomalous_zero_stations: list[dict[str, Any]] = []
    anomalous_zero_station_count = 0
    if len(daytime) > 0:
        zero_by_stn = (
            daytime.group_by("station_id")
            .agg(
                (pl.col(TARGET_COL).cast(pl.Float64) == 0.0).mean().alias("zero_ratio"),
                pl.len().alias("rows"),
            )
            .filter(pl.col("zero_ratio") > zero_ratio_warn)
            .sort("zero_ratio", descending=True)
        )
        anomalous_zero_station_count = int(len(zero_by_stn))
        for row in zero_by_stn.head(10).iter_rows(named=True):
            anomalous_zero_stations.append(
                {
                    "station_id": int(row["station_id"]),
                    "zero_ratio": round(float(row["zero_ratio"]), 4),
                    "rows": int(row["rows"]),
                }
            )
        if anomalous_zero_station_count > 0:
            _raise_status("warning")
            anomalies.append(
                {
                    "code": "ZERO_PASSENGER_SPIKE",
                    "severity": "warning",
                    "message": (
                        f"최근 {recent_window_days}일 주간(06~22시) 0값 비율이 임계치({zero_ratio_warn:.1%})를 "
                        f"초과한 역이 {anomalous_zero_station_count}개 감지되었습니다."
                    ),
                    "station_count": anomalous_zero_station_count,
                    "stations": anomalous_zero_stations,
                }
            )

    # 달력 마스터 향후 예측 구간 커버리지 확인
    cal_path = (
        Path(calendar_master_path)
        if calendar_master_path is not None
        else REFERENCE_DATA_DIR / "calendar_master.parquet"
    )
    calendar_horizon_ok = True
    calendar_max_date: str | None = None
    if cal_path.exists():
        cal_df = pl.read_parquet(cal_path)
        cal_max_raw = (
            cal_df["date"].max()
            if "date" in cal_df.columns and len(cal_df) > 0
            else None
        )
        if isinstance(cal_max_raw, date):
            calendar_max_date = cal_max_raw.isoformat()
            if horizon_days is not None:
                req_end = today + timedelta(days=max(horizon_days - 1, 0))
                short_level = "critical"
                req_label = f"향후 {horizon_days}일 예측 종료일"
            else:
                req_end = max_date_raw + timedelta(days=gap_days_limit)
                short_level = "critical" if cal_max_raw < today else "warning"
                req_label = f"마지막 실적일 + 실적 공백 한도({gap_days_limit}일)로 정한 기본 예측 종료일"
            if cal_max_raw < req_end:
                calendar_horizon_ok = False
                _raise_status(short_level)
                anomalies.append(
                    {
                        "code": "CALENDAR_COVERAGE_SHORT",
                        "severity": short_level,
                        "message": (
                            f"달력 마스터 말일({calendar_max_date})이 {req_label}"
                            f"({req_end.isoformat()})을 커버하지 못합니다. 예측은 달력 말일까지만 "
                            "생성되므로 다음 해 공휴일을 반영해 달력 마스터를 갱신하세요."
                        ),
                    }
                )
        else:
            calendar_horizon_ok = False
            _raise_status("critical")
            anomalies.append(
                {
                    "code": "CALENDAR_MASTER_INVALID",
                    "severity": "critical",
                    "message": f"달력 마스터 파일이 비어 있거나 유효한 'date' 컬럼이 없습니다: {cal_path}",
                }
            )
    else:
        calendar_horizon_ok = False
        _raise_status("critical")
        anomalies.append(
            {
                "code": "CALENDAR_MASTER_MISSING",
                "severity": "critical",
                "message": f"달력 마스터 파일이 존재하지 않습니다: {cal_path}",
            }
        )

    return {
        "status": status,
        "reference_date": today.isoformat(),
        "anomalies": anomalies,
        "metrics": {
            "row_count": int(len(df)),
            "min_actual_date": min_date_raw.isoformat(),
            "max_actual_date": max_date_raw.isoformat(),
            "gap_days": gap_days,
            "gap_days_limit": gap_days_limit,
            "is_long_gap": is_long_gap,
            "invalid_target_rows": invalid_target_rows,
            "observed_stations": len(observed_stations),
            "expected_stations": expected_stations,
            "missing_station_count": len(missing_station_ids),
            "incomplete_station_days": incomplete_stn_days,
            "missing_hour_ratio": round(missing_hour_ratio, 6),
            "anomalous_zero_station_count": anomalous_zero_station_count,
            "calendar_max_date": calendar_max_date,
            "calendar_horizon_ok": calendar_horizon_ok,
        },
    }


def evaluate_prediction_drift(
    *,
    actuals_df: pl.DataFrame,
    archive_dir: Path | str | None,
    baseline_rmse: float | None = None,
    drift_rmse_ratio_warn: float = DEFAULT_DRIFT_RMSE_RATIO_WARN,
    min_overlap_rows: int = 24,
    max_archive_files: int | None = 90,
) -> dict[str, Any]:
    """과거 배치 예측 스냅샷과 신규 도착 실측을 대조해 실현 예측 오차 및 드리프트를 판정한다."""
    if archive_dir is None:
        return {
            "status": "archive_disabled",
            "drift_detected": False,
            "overlap_rows": 0,
            "archive_files_scanned": 0,
            "baseline_rmse": baseline_rmse,
            "rmse_ratio": None,
            "diagnostics": None,
        }

    arch_path = Path(archive_dir)
    if not arch_path.exists():
        return {
            "status": "insufficient_overlap",
            "drift_detected": False,
            "overlap_rows": 0,
            "archive_files_scanned": 0,
            "baseline_rmse": baseline_rmse,
            "rmse_ratio": None,
            "diagnostics": None,
        }

    # 플랫 경로(predictions_*.parquet)와 날짜·시행 폴더(YYYY-MM-DD/run_NNN/predictions_*.parquet) 모두 지원
    parquet_files = sorted(arch_path.rglob("predictions_*.parquet"))
    if max_archive_files is not None and max_archive_files > 0:
        parquet_files = parquet_files[-int(max_archive_files) :]
    if not parquet_files:
        return {
            "status": "insufficient_overlap",
            "drift_detected": False,
            "overlap_rows": 0,
            "archive_files_scanned": 0,
            "baseline_rmse": baseline_rmse,
            "rmse_ratio": None,
            "diagnostics": None,
        }

    frames: list[pl.DataFrame] = []
    for pf in parquet_files:
        try:
            part = pl.read_parquet(pf).select(
                [
                    pl.col("station_id").cast(pl.Int64),
                    pl.col("target_date").cast(pl.Date),
                    pl.col("target_hour").cast(pl.Int8),
                    pl.col("predicted_passengers").cast(pl.Float64),
                    pl.col("generated_at"),
                ]
            )
            frames.append(part)
        except Exception:
            continue

    if not frames:
        return {
            "status": "insufficient_overlap",
            "drift_detected": False,
            "overlap_rows": 0,
            "archive_files_scanned": len(parquet_files),
            "baseline_rmse": baseline_rmse,
            "rmse_ratio": None,
            "diagnostics": None,
        }

    # 동일 (역, 날짜, 시간대)에 여러 스냅샷이 있으면 가장 최근 generated_at 예측을 채택
    preds = (
        pl.concat(frames)
        .sort("generated_at", descending=True)
        .unique(subset=["station_id", "target_date", "target_hour"], keep="first")
    )

    actual_cols = [
        pl.col("station_id").cast(pl.Int64),
        pl.col("date").cast(pl.Date).alias("target_date"),
        pl.col("hour").cast(pl.Int8).alias("target_hour"),
        pl.col(TARGET_COL).cast(pl.Float64).alias("actual_passengers"),
    ]
    if "is_holiday" in actuals_df.columns:
        actual_cols.append(pl.col("is_holiday").cast(pl.Boolean))
    else:
        actual_cols.append(pl.lit(False).alias("is_holiday"))

    actuals_norm = actuals_df.select(actual_cols)
    joined = preds.join(
        actuals_norm,
        on=["station_id", "target_date", "target_hour"],
        how="inner",
    )

    if len(joined) < min_overlap_rows:
        return {
            "status": "insufficient_overlap",
            "drift_detected": False,
            "overlap_rows": int(len(joined)),
            "archive_files_scanned": len(parquet_files),
            "baseline_rmse": baseline_rmse,
            "rmse_ratio": None,
            "diagnostics": None,
        }

    diagnostics = compute_eval_diagnostics(
        y_true=joined["actual_passengers"].to_numpy().astype(np.float64),
        y_pred=joined["predicted_passengers"].to_numpy().astype(np.float64),
        dates=joined["target_date"].to_numpy(),
        hours=joined["target_hour"].to_numpy(),
        station_ids=joined["station_id"].to_numpy(),
        is_holiday=joined["is_holiday"].to_numpy(),
    )
    realized_rmse = float(diagnostics["metrics"]["rmse"])
    rmse_ratio: float | None = None
    drift_detected = False
    if baseline_rmse is not None and baseline_rmse > 0.0:
        rmse_ratio = round(realized_rmse / float(baseline_rmse), 4)
        drift_detected = rmse_ratio > drift_rmse_ratio_warn

    overlap_min = joined["target_date"].min()
    overlap_max = joined["target_date"].max()
    return {
        "status": "drift_detected" if drift_detected else "ok",
        "drift_detected": drift_detected,
        "overlap_rows": int(len(joined)),
        "overlap_date_range": {
            "min_date": overlap_min.isoformat()
            if isinstance(overlap_min, date)
            else str(overlap_min),
            "max_date": overlap_max.isoformat()
            if isinstance(overlap_max, date)
            else str(overlap_max),
        },
        "archive_files_scanned": len(parquet_files),
        "baseline_rmse": baseline_rmse,
        "drift_rmse_ratio_warn": drift_rmse_ratio_warn,
        "rmse_ratio": rmse_ratio,
        "diagnostics": diagnostics,
    }


def evaluate_inference_health(
    inference_manifest: dict[str, Any],
    *,
    fallback_ratio_warn: float = DEFAULT_FALLBACK_RATIO_WARN,
) -> dict[str, Any]:
    """배치 추론 매니페스트(`inference_manifest.json`)의 폴백 비율·건전성을 판정한다."""
    anomalies: list[dict[str, Any]] = []
    status = "ok"

    if inference_manifest.get("status") != "ok":
        status = "critical"
        anomalies.append(
            {
                "code": "INFERENCE_FAILED",
                "severity": "critical",
                "message": f"배치 추론 상태가 비정상입니다: {inference_manifest.get('status')}",
            }
        )

    row_count = int(inference_manifest.get("row_count") or 0)
    if row_count <= 0:
        status = "critical"
        anomalies.append(
            {
                "code": "EMPTY_PREDICTIONS",
                "severity": "critical",
                "message": "배치 추론 결과 행 수가 0입니다.",
            }
        )

    fallback_ratio = float(inference_manifest.get("fallback_ratio") or 0.0)
    if fallback_ratio > fallback_ratio_warn:
        if status == "ok":
            status = "warning"
        anomalies.append(
            {
                "code": "HIGH_TIER0_FALLBACK_RATIO",
                "severity": "warning",
                "message": (
                    f"Tier 0 폴백 비율({fallback_ratio:.2%})이 경고 임계치"
                    f"({fallback_ratio_warn:.1%})를 초과했습니다."
                ),
                "fallback_ratio": fallback_ratio,
                "fallback_ratio_warn": fallback_ratio_warn,
            }
        )

    max_gap = inference_manifest.get("max_gap_days")
    gap_limit = inference_manifest.get("gap_days_limit")
    if (
        isinstance(max_gap, (int, float))
        and isinstance(gap_limit, (int, float))
        and max_gap > gap_limit
    ):
        if status == "ok":
            status = "warning"
        anomalies.append(
            {
                "code": "INFERENCE_GAP_EXCEEDED",
                "severity": "warning",
                "message": (
                    f"배치 추론 최대 공백일({max_gap}일)이 주 모델 실적 공백 한도({gap_limit}일)를 초과했습니다."
                ),
                "max_gap_days": int(max_gap),
                "gap_days_limit": int(gap_limit),
            }
        )

    return {
        "status": status,
        "fallback_ratio": fallback_ratio,
        "fallback_ratio_warn": fallback_ratio_warn,
        "anomalies": anomalies,
    }
