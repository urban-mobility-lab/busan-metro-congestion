"""
공백기 내성 2-Tier 운영 배치 추론 및 산출물 스키마 모듈 (Tier 1b Gap-Safe 77d+YoY / Tier 0 Zero-Lag)

주요 책임:
1. 예측 산출물 스키마 계약(PREDICTION_SCHEMA, 9컬럼) 정의 및 무결성 검증(validate_predictions_df)
2. 동일 디렉터리 임시 파일 + os.replace() 기반 원자적 Parquet/JSON 교체
3. data/reference/{station_master,calendar_master}.parquet + StationTargetEncoder + StationProfileEncoder 기반
   미래 피처 생성 (target_hour 1~24, 심야 24시 -> 익일 00:00:00 경계 보존)
4. 2-Tier 체크포인트 엄격 로드 (부재 시 FileNotFoundError)
5. 행별 자동 라우팅(Tier 1b 우선 -> 공백 > 77일/결측/신규역 행만 Tier 0 폴백) 및 추론 매니페스트 기록
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl

from busan_metro_congestion.config import (
    ARTIFACTS_DIR,
    DEVICE,
    FEATURES_DATA_DIR,
    REFERENCE_DATA_DIR,
    set_seed,
)
from busan_metro_congestion.modeling.day_ahead_net import (
    DayAheadBundle,
    predict_day_ahead_bundle,
)
from busan_metro_congestion.modeling.ensemble import blend_fast_track
from busan_metro_congestion.preprocess.gap_safe import (
    GAP_DAYS,
    TIER0_FEATURES,
    TIER1B_FEATURES,
    StationProfileEncoder,
    add_day_type,
    attach_inference_gap_safe_features,
)
from busan_metro_congestion.preprocess.subway import (
    StationTargetEncoder,
    add_cyclical_time_features,
)

logger = logging.getLogger("modeling_predict")

KST = timezone(timedelta(hours=9))

OPERATIONAL_FEATURE_SET = "operational_gap_safe_2tier"
SUPPORTED_TRACKS = ("accurate", "fast")
SUPPORTED_TIERS = ("auto", "tier1b", "tier0")
VALID_LINE_NUMS = frozenset({1, 2, 3, 4})

DEFAULT_CHECKPOINT_DIR = ARTIFACTS_DIR / "baseline" / "checkpoints"
DEFAULT_PREDICTIONS_PATH = ARTIFACTS_DIR / "predictions" / "predictions.parquet"
DEFAULT_HISTORY_PATH = FEATURES_DATA_DIR / "metro_features_operational.parquet"
ACTIVE_CHECKPOINT_POINTER = "active_checkpoint.json"
RUN_DIR_PREFIX = "run_"

PREDICTION_SCHEMA: dict[str, pl.DataType] = {
    "station_id": pl.Int64,
    "station_name": pl.String,
    "line_num": pl.Int8,
    "target_date": pl.Date,
    "target_hour": pl.Int8,
    "target_datetime": pl.Datetime("us"),
    "predicted_passengers": pl.Float32,
    "model_version": pl.String,
    "generated_at": pl.Datetime("us"),
}
PREDICTION_COLUMNS: list[str] = list(PREDICTION_SCHEMA.keys())


def allocate_run_dir(
    root_dir: Path | str,
    *,
    run_date: date | None = None,
) -> tuple[Path, str, int]:
    """
    날짜별·시행횟수별 디렉터리(`<root_dir>/YYYY-MM-DD/run_NNN`)를 원자적으로 생성한다.
    동일 날짜에 여러 번 실행되거나 동시 진입해도 기존 폴더를 덮어쓰지 않고 순번을 증가시킨다.
    """
    eff_date = run_date or datetime.now(KST).date()
    date_str = eff_date.isoformat()
    date_dir = Path(root_dir) / date_str
    date_dir.mkdir(parents=True, exist_ok=True)

    max_idx = 0
    for child in date_dir.iterdir():
        if child.is_dir() and child.name.startswith(RUN_DIR_PREFIX):
            suffix = child.name[len(RUN_DIR_PREFIX) :]
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))

    idx = max_idx + 1
    while True:
        candidate = date_dir / f"{RUN_DIR_PREFIX}{idx:03d}"
        try:
            os.makedirs(candidate, exist_ok=False)
            return candidate, date_str, idx
        except FileExistsError:
            idx += 1


def resolve_checkpoint_dir(checkpoint_dir: Path | str) -> Path:
    """
    체크포인트 루트의 `active_checkpoint.json` 포인터가 있으면 활성 날짜·시행 폴더를 반환하고,
    직접 시행 폴더나 레거시 플랫 체크포인트 디렉터리이면 그대로 반환한다.
    """
    base = Path(checkpoint_dir)
    pointer_path = base / ACTIVE_CHECKPOINT_POINTER
    if not pointer_path.exists():
        return base

    try:
        payload = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"활성 체크포인트 포인터({pointer_path})가 손상되었습니다: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"활성 체크포인트 포인터({pointer_path}) 형식이 올바르지 않습니다."
        )
    active_rel = str(payload.get("active_dir") or "").strip()
    if not active_rel:
        raise ValueError(
            f"활성 체크포인트 포인터({pointer_path})에 'active_dir'가 비어 있습니다."
        )

    base_resolved = base.resolve()
    target = base / active_rel
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(
            f"활성 체크포인트 경로가 루트 디렉터리 외부를 가리킵니다: '{active_rel}'"
        ) from exc
    return target


def write_active_checkpoint_pointer(
    checkpoint_root: Path | str,
    active_run_dir: Path | str,
    *,
    model_version: str,
    primary_tier: str | None = None,
    run_date: str | None = None,
    run_index: int | None = None,
    updated_at: str | None = None,
) -> Path:
    """체크포인트 루트에 활성 날짜·시행 폴더를 가리키는 포인터 JSON을 원자적으로 기록한다."""
    root = Path(checkpoint_root)
    run_path = Path(active_run_dir)
    rel_dir = run_path.resolve().relative_to(root.resolve()).as_posix()
    payload: dict[str, Any] = {
        "active_dir": rel_dir,
        "model_version": model_version,
        "primary_tier": primary_tier,
        "run_date": run_date,
        "run_index": run_index,
        "updated_at": updated_at
        or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    return atomic_write_json(payload, root / ACTIVE_CHECKPOINT_POINTER)


def get_checkpoint_paths(
    checkpoint_dir: Path | str,
    *,
    resolve_active: bool = True,
) -> dict[str, Path]:
    """2-Tier 운영 체크포인트·인코더·매니페스트 표준 파일 경로를 반환합니다."""
    ckpt_dir = (
        resolve_checkpoint_dir(checkpoint_dir)
        if resolve_active
        else Path(checkpoint_dir)
    )
    return {
        "target_encoder": ckpt_dir / "station_target_encoder.parquet",
        "profile_encoder": ckpt_dir / "station_profiles.parquet",
        "tier0_lgbm": ckpt_dir / "tier0_lgbm.txt",
        "tier0_rf": ckpt_dir / "tier0_rf.joblib",
        "tier0_day_ahead": ckpt_dir / "tier0_day_ahead.pt",
        "tier1b_lgbm": ckpt_dir / "tier1b_lgbm.txt",
        "tier1b_rf": ckpt_dir / "tier1b_rf.joblib",
        "tier1b_day_ahead": ckpt_dir / "tier1b_day_ahead.pt",
        "manifest": ckpt_dir / "model_manifest.json",
    }


def atomic_write_parquet(df: pl.DataFrame, output_path: Path | str) -> Path:
    """동일 디렉터리 임시 파일을 경유해 os.replace()로 Parquet를 원자적 교체합니다."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.stem}_",
        suffix=".tmp.parquet",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(payload: dict[str, Any], output_path: Path | str) -> Path:
    """동일 디렉터리 임시 파일을 경유해 os.replace()로 JSON을 원자적 교체합니다."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.stem}_",
        suffix=".tmp.json",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def build_target_datetime_expr(
    date_col: str = "target_date",
    hour_col: str = "target_hour",
) -> pl.Expr:
    """
    부산 지하철 시간대 규약(1~23시 -> 당일 HH:00:00, 24시 -> 익일 00:00:00)에 따른
    물리적 target_datetime(Datetime("us")) Polars 표현식을 반환합니다.
    """
    return (
        pl.when(pl.col(hour_col) == 24)
        .then(pl.col(date_col).dt.offset_by("1d").cast(pl.Datetime("us")))
        .otherwise(
            pl.col(date_col).cast(pl.Datetime("us"))
            + pl.duration(hours=pl.col(hour_col).cast(pl.Int64))
        )
    )


def validate_predictions_df(df: pl.DataFrame) -> None:
    """배치 추론 산출물 DataFrame이 PREDICTION_SCHEMA 및 도메인 불변식을 만족하는지 검증합니다."""
    if len(df) == 0:
        raise ValueError("예측 산출물 DataFrame이 비어 있습니다(0행).")

    if df.columns != PREDICTION_COLUMNS:
        raise ValueError(
            f"예측 산출물 컬럼이 스키마 계약과 일치하지 않습니다. "
            f"기대={PREDICTION_COLUMNS}, 실제={df.columns}"
        )

    for col_name, expected_dtype in PREDICTION_SCHEMA.items():
        actual_dtype = df.schema[col_name]
        if actual_dtype != expected_dtype:
            raise ValueError(
                f"컬럼 '{col_name}'의 타입이 일치하지 않습니다: "
                f"기대={expected_dtype}, 실제={actual_dtype}"
            )

    null_counts = {
        col: int(df[col].null_count())
        for col in PREDICTION_COLUMNS
        if df[col].null_count() > 0
    }
    if null_counts:
        raise ValueError(f"예측 산출물에 결측치가 존재합니다: {null_counts}")

    unique_keys = df.select(["station_id", "target_date", "target_hour"]).n_unique()
    if unique_keys != len(df):
        raise ValueError(
            f"(station_id, target_date, target_hour) 중복 키가 발견되었습니다: "
            f"전체={len(df):,}행, 고유={unique_keys:,}행"
        )

    lines = set(df["line_num"].unique().to_list())
    if not lines.issubset(VALID_LINE_NUMS):
        raise ValueError(
            f"허용되지 않는 line_num이 포함되었습니다: {sorted(lines)} (허용: 1~4)"
        )

    min_h = df["target_hour"].min()
    max_h = df["target_hour"].max()
    if min_h is None or max_h is None or int(min_h) < 1 or int(max_h) > 24:
        raise ValueError(
            f"target_hour는 1~24 범위여야 합니다: min={min_h}, max={max_h}"
        )

    dt_mismatch = df.filter(
        pl.col("target_datetime")
        != build_target_datetime_expr("target_date", "target_hour")
    )
    if len(dt_mismatch) > 0:
        sample_row = (
            dt_mismatch.select(
                ["station_id", "target_date", "target_hour", "target_datetime"]
            )
            .head(1)
            .to_dicts()[0]
        )
        raise ValueError(
            f"target_datetime이 (target_date, target_hour) 규약과 불일치합니다 "
            f"({len(dt_mismatch):,}건, 예: {sample_row})"
        )

    pred_series = df["predicted_passengers"]
    if not bool(pred_series.is_finite().all()):
        raise ValueError("predicted_passengers에 NaN 또는 무한대(Inf) 값이 존재합니다.")
    min_pred = pred_series.min()
    if min_pred is not None and float(min_pred) < 0.0:
        raise ValueError(
            f"predicted_passengers는 음수일 수 없습니다: min={float(min_pred):.4f}"
        )

    empty_ver = df.filter(
        pl.col("model_version").str.strip_chars().str.len_chars() == 0
    )
    if len(empty_ver) > 0:
        raise ValueError("model_version은 비어 있거나 공백 문자열일 수 없습니다.")


def save_predictions_atomic(
    df: pl.DataFrame,
    output_path: Path | str = DEFAULT_PREDICTIONS_PATH,
) -> Path:
    """예측 산출물 스키마 검증을 통과한 뒤 임시 파일 + os.replace()로 원자적 저장합니다."""
    validate_predictions_df(df)
    saved = atomic_write_parquet(df, output_path)
    logger.info(f"예측 산출물 원자적 저장 완료: {saved} ({len(df):,}행)")
    return saved


def _parse_date_arg(value: date | str | None, label: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValueError(
                f"{label} 날짜 형식이 올바르지 않습니다(YYYY-MM-DD 필요): '{value}'"
            ) from exc
    raise ValueError(f"지원하지 않는 {label} 타입입니다: {type(value).__name__}")


def resolve_prediction_date_range(
    calendar_df: pl.DataFrame,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    days: int | None = None,
    reference_today: date | None = None,
) -> tuple[date, date]:
    """calendar_master.parquet 범위와 CLI 날짜 옵션으로 최종 예측 구간([start_date, end_date])을 결정합니다."""
    if len(calendar_df) == 0 or "date" not in calendar_df.columns:
        raise ValueError(
            "calendar_master.parquet가 비어 있거나 'date' 컬럼이 없습니다."
        )

    if end_date is not None and days is not None:
        raise ValueError("end_date와 days는 동시에 지정할 수 없습니다.")
    if days is not None and days < 1:
        raise ValueError(f"days는 1 이상의 정수여야 합니다: {days}")

    cal_min_raw = calendar_df["date"].min()
    cal_max_raw = calendar_df["date"].max()
    if not isinstance(cal_min_raw, date) or not isinstance(cal_max_raw, date):
        raise ValueError(
            "calendar_master.parquet의 'date' 컬럼이 유효한 Date 타입이 아닙니다."
        )

    eff_start = _parse_date_arg(start_date, "start_date")
    if eff_start is None:
        eff_start = (
            reference_today if reference_today is not None else datetime.now(KST).date()
        )

    eff_end = _parse_date_arg(end_date, "end_date")
    if eff_end is None:
        if days is not None:
            eff_end = eff_start + timedelta(days=days - 1)
        else:
            eff_end = cal_max_raw

    if eff_start > eff_end:
        if end_date is None and days is None and eff_start > cal_max_raw:
            raise ValueError(
                f"시작일({eff_start.isoformat()})이 calendar_master 말일({cal_max_raw.isoformat()})을 "
                "초과했습니다. 'uv run python scripts/sync_operational_data.py --target calendar'로 "
                "달력 마스터를 최신화하세요."
            )
        raise ValueError(
            f"종료일({eff_end.isoformat()})은 시작일({eff_start.isoformat()})보다 앞설 수 없습니다."
        )

    expected_days = (eff_end - eff_start).days + 1
    matched_days = (
        calendar_df.filter((pl.col("date") >= eff_start) & (pl.col("date") <= eff_end))
        .select("date")
        .n_unique()
    )
    if matched_days != expected_days:
        raise ValueError(
            f"요청 기간({eff_start.isoformat()} ~ {eff_end.isoformat()}, {expected_days}일) 중 "
            f"달력 마스터에 수록되지 않은 날짜가 {expected_days - matched_days}일 존재합니다 "
            f"(수록 범위: {cal_min_raw.isoformat()} ~ {cal_max_raw.isoformat()}). "
            "결측 날짜에 대한 임의 대치는 금지됩니다."
        )

    return eff_start, eff_end


def _load_reference_tables(
    station_master_path: Path | str | None = None,
    calendar_master_path: Path | str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    stn_path = (
        Path(station_master_path)
        if station_master_path is not None
        else REFERENCE_DATA_DIR / "station_master.parquet"
    )
    cal_path = (
        Path(calendar_master_path)
        if calendar_master_path is not None
        else REFERENCE_DATA_DIR / "calendar_master.parquet"
    )

    if not stn_path.exists():
        raise FileNotFoundError(f"역사 마스터 참조 파일을 찾을 수 없습니다: {stn_path}")
    if not cal_path.exists():
        raise FileNotFoundError(f"달력 마스터 참조 파일을 찾을 수 없습니다: {cal_path}")

    df_stn = (
        pl.read_parquet(stn_path)
        .select(
            [
                pl.col("station_id").cast(pl.Int64),
                pl.col("station_name").cast(pl.String),
                pl.col("line_num").cast(pl.Int8),
            ]
        )
        .unique(subset=["station_id"], keep="first")
        .sort("station_id")
    )
    if len(df_stn) == 0:
        raise ValueError(f"역사 마스터 파일이 비어 있습니다: {stn_path}")

    df_cal = (
        pl.read_parquet(cal_path)
        .select(
            [
                pl.col("date").cast(pl.Date),
                pl.col("is_weekend").cast(pl.Boolean),
                pl.col("is_holiday").cast(pl.Boolean),
                pl.col("is_holiday_eve").cast(pl.Boolean),
                pl.col("season").cast(pl.Int8),
                pl.col("month_sin").cast(pl.Float32),
                pl.col("month_cos").cast(pl.Float32),
                pl.col("weekday_sin").cast(pl.Float32),
                pl.col("weekday_cos").cast(pl.Float32),
            ]
        )
        .unique(subset=["date"], keep="first")
        .sort("date")
    )
    if len(df_cal) == 0:
        raise ValueError(f"달력 마스터 파일이 비어 있습니다: {cal_path}")

    return df_stn, df_cal


def _build_future_grid(
    df_stations: pl.DataFrame,
    df_calendar: pl.DataFrame,
    start_date: date,
    end_date: date,
    target_encoder: StationTargetEncoder,
    profile_encoder: StationProfileEncoder,
) -> pl.DataFrame:
    """Tier 0(15종) 미래 시공간 피처 그리드를 생성합니다."""
    cal_slice = df_calendar.filter(
        (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
    )
    hours_df = pl.DataFrame(
        {"target_hour": pl.Series(list(range(1, 25)), dtype=pl.Int8)}
    )
    time_grid = (
        cal_slice.join(hours_df, how="cross")
        .with_columns(
            pl.col("date").alias("target_date"),
            build_target_datetime_expr("date", "target_hour").alias("target_datetime"),
        )
        .sort("target_datetime")
    )
    time_grid = add_cyclical_time_features(
        time_grid, hour_col="target_hour", include_weekday=False
    )
    time_grid = add_day_type(time_grid, date_col="target_date")

    stations_encoded = target_encoder.transform(df_stations, station_col="station_id")
    full_df = stations_encoded.join(time_grid, how="cross").sort(
        ["station_id", "target_date", "target_hour"]
    )
    return profile_encoder.transform(
        full_df, date_col="target_date", hour_col="target_hour"
    ).sort(["station_id", "target_date", "target_hour"])


def build_future_features(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    target_encoder: StationTargetEncoder | None = None,
    profile_encoder: StationProfileEncoder | None = None,
    days: int | None = None,
    station_master_path: Path | str | None = None,
    calendar_master_path: Path | str | None = None,
    target_encoder_path: Path | str | None = None,
    profile_encoder_path: Path | str | None = None,
    reference_today: date | None = None,
) -> pl.DataFrame:
    """운영 배치 추론용 미래 피처(Tier 0 15종) DataFrame을 생성합니다."""
    if target_encoder is None:
        if target_encoder_path is None:
            raise ValueError(
                "target_encoder 또는 target_encoder_path 중 하나를 제공해야 합니다."
            )
        target_encoder = StationTargetEncoder.load_mapping(target_encoder_path)

    if profile_encoder is None:
        if profile_encoder_path is None:
            raise ValueError(
                "profile_encoder 또는 profile_encoder_path 중 하나를 제공해야 합니다."
            )
        profile_encoder = StationProfileEncoder.load_mapping(profile_encoder_path)

    df_stn, df_cal = _load_reference_tables(
        station_master_path=station_master_path,
        calendar_master_path=calendar_master_path,
    )
    eff_start, eff_end = resolve_prediction_date_range(
        df_cal,
        start_date=start_date,
        end_date=end_date,
        days=days,
        reference_today=reference_today,
    )
    return _build_future_grid(
        df_stations=df_stn,
        df_calendar=df_cal,
        start_date=eff_start,
        end_date=eff_end,
        target_encoder=target_encoder,
        profile_encoder=profile_encoder,
    )


@dataclass(frozen=True)
class LoadedTierModels:
    """단일 티어(tier0 또는 tier1b)의 로드된 모델·가중치 번들."""

    tier_name: str
    selected_features: list[str]
    lgbm_booster: lgb.Booster
    rf_model: Any
    fast_weights: dict[str, float]
    accurate_weights: dict[str, float]
    day_ahead_bundle: DayAheadBundle | None = None


@dataclass(frozen=True)
class LoadedInferenceArtifacts:
    """2-Tier 운영 배치 추론에 필요한 체크포인트·인코더·매니페스트 번들."""

    feature_set: str
    track: str
    model_version: str
    gap_days: int
    manifest: dict[str, Any]
    target_encoder: StationTargetEncoder
    profile_encoder: StationProfileEncoder
    tier0: LoadedTierModels
    tier1b: LoadedTierModels | None = None


def _validate_two_weights(
    weights_dict: dict[str, Any],
    keys: tuple[str, str],
    label: str,
) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for k in keys:
        if k not in weights_dict:
            raise ValueError(f"매니페스트 '{label}'에 가중치 '{k}'가 누락되었습니다.")
        w_val = float(weights_dict[k])
        if not math.isfinite(w_val) or w_val < 0.0:
            raise ValueError(f"유효하지 않은 앙상블 가중치입니다: {label}.{k}={w_val}")
        parsed[k] = w_val
    w_sum = sum(parsed.values())
    if abs(w_sum - 1.0) > 1e-4:
        raise ValueError(
            f"'{label}' 앙상블 가중치 합은 1.0이어야 합니다 (현재={w_sum:.4f})."
        )
    return parsed


def _load_tier_models(
    tier_name: str,
    tier_meta: dict[str, Any],
    expected_features: list[str],
    paths: dict[str, Path],
    track: str,
) -> LoadedTierModels:
    selected_features = tier_meta.get("selected_features")
    if selected_features != expected_features:
        raise ValueError(
            f"'{tier_name}' 피처 구성이 계약과 일치하지 않습니다. "
            f"기대={expected_features}, 실제={selected_features}"
        )

    weights_root = tier_meta.get("weights", {})
    fast_w = _validate_two_weights(
        weights_root.get("fast_track", {}), ("w_rf", "w_lgb"), f"{tier_name}.fast_track"
    )
    acc_w = _validate_two_weights(
        weights_root.get("accurate_track", {}),
        ("w_fast", "w_nn"),
        f"{tier_name}.accurate_track",
    )

    lgbm_path = paths[f"{tier_name}_lgbm"]
    rf_path = paths[f"{tier_name}_rf"]
    da_path = paths[f"{tier_name}_day_ahead"]

    req_files = [lgbm_path, rf_path]
    if track == "accurate":
        req_files.append(da_path)
    missing = [str(p) for p in req_files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"'{tier_name}' 추론에 필요한 체크포인트 파일이 없습니다: {', '.join(missing)}"
        )

    lgbm_booster = lgb.Booster(model_file=str(lgbm_path))
    if lgbm_booster.num_feature() != len(expected_features):
        raise ValueError(
            f"'{tier_name}' LightGBM 피처 수({lgbm_booster.num_feature()})가 "
            f"기대({len(expected_features)})와 일치하지 않습니다."
        )

    rf_model = joblib.load(rf_path)
    rf_n_feat = getattr(rf_model, "n_features_in_", None)
    if rf_n_feat is not None and int(rf_n_feat) != len(expected_features):
        raise ValueError(
            f"'{tier_name}' Random Forest 피처 수({rf_n_feat})가 "
            f"기대({len(expected_features)})와 일치하지 않습니다."
        )

    da_bundle: DayAheadBundle | None = None
    if track == "accurate":
        da_bundle = DayAheadBundle.load(da_path, device=DEVICE)

    return LoadedTierModels(
        tier_name=tier_name,
        selected_features=list(expected_features),
        lgbm_booster=lgbm_booster,
        rf_model=rf_model,
        fast_weights=fast_w,
        accurate_weights=acc_w,
        day_ahead_bundle=da_bundle,
    )


def load_inference_artifacts(
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
    track: str = "accurate",
) -> LoadedInferenceArtifacts:
    """2-Tier 배치 추론 체크포인트·인코더·매니페스트를 엄격 검증 후 로드합니다."""
    if track not in SUPPORTED_TRACKS:
        raise ValueError(
            f"지원하지 않는 추론 트랙입니다: '{track}'. ({', '.join(SUPPORTED_TRACKS)} 중 선택)"
        )

    resolved_dir = resolve_checkpoint_dir(checkpoint_dir)
    paths = get_checkpoint_paths(resolved_dir, resolve_active=False)
    base_required = ["manifest", "target_encoder", "profile_encoder"]
    missing = [f"{k}: {paths[k]}" for k in base_required if not paths[k].exists()]
    if missing:
        raise FileNotFoundError(
            "배치 추론에 필요한 체크포인트 아티팩트가 존재하지 않습니다. "
            "먼저 'uv run busan-metro train'으로 모델을 학습하세요. "
            f"누락 파일: {', '.join(missing)}"
        )

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    if manifest.get("feature_set") != OPERATIONAL_FEATURE_SET:
        raise ValueError(
            f"체크포인트 매니페스트 피처셋이 '{OPERATIONAL_FEATURE_SET}'이 아닙니다: "
            f"'{manifest.get('feature_set')}'"
        )

    model_version = str(manifest.get("model_version", "")).strip()
    if not model_version:
        raise ValueError("매니페스트에 유효한 'model_version'이 없습니다.")

    gap_days = int(manifest.get("gap_days", GAP_DAYS))
    tiers_meta = manifest.get("tiers", {})
    if "tier0" not in tiers_meta or not tiers_meta["tier0"].get("available", False):
        raise ValueError("매니페스트에 필수 폴백 모델 'tier0' 정보가 없습니다.")

    target_encoder = StationTargetEncoder.load_mapping(paths["target_encoder"])
    profile_encoder = StationProfileEncoder.load_mapping(paths["profile_encoder"])

    tier0 = _load_tier_models(
        "tier0", tiers_meta["tier0"], TIER0_FEATURES, paths, track
    )
    tier1b: LoadedTierModels | None = None
    if tiers_meta.get("tier1b", {}).get("available", False):
        tier1b = _load_tier_models(
            "tier1b", tiers_meta["tier1b"], TIER1B_FEATURES, paths, track
        )

    return LoadedInferenceArtifacts(
        feature_set=OPERATIONAL_FEATURE_SET,
        track=track,
        model_version=model_version,
        gap_days=gap_days,
        manifest=manifest,
        target_encoder=target_encoder,
        profile_encoder=profile_encoder,
        tier0=tier0,
        tier1b=tier1b,
    )


def _predict_with_tier(
    tier_models: LoadedTierModels,
    df: pl.DataFrame,
    track: str,
    history_df: pl.DataFrame | None = None,
    date_col: str = "target_date",
    hour_col: str = "target_hour",
) -> np.ndarray:
    """단일 티어 모델(Fast-Track 또는 Accurate-Track)로 비음수 예측 배열을 산출합니다."""
    if len(df) == 0:
        return np.array([], dtype=np.float32)

    X = np.ascontiguousarray(
        df.select(tier_models.selected_features).to_numpy(), dtype=np.float32
    )
    pred_lgb = np.clip(
        np.asarray(tier_models.lgbm_booster.predict(X), dtype=np.float64), 0.0, None
    )
    pred_rf = np.clip(
        np.asarray(tier_models.rf_model.predict(X), dtype=np.float64), 0.0, None
    )
    pred_fast = np.clip(
        blend_fast_track(
            pred_rf,
            pred_lgb,
            w_rf=tier_models.fast_weights["w_rf"],
            w_lgb=tier_models.fast_weights["w_lgb"],
        ),
        0.0,
        None,
    )
    if track == "fast":
        return pred_fast.astype(np.float32)

    assert tier_models.day_ahead_bundle is not None
    pred_nn = predict_day_ahead_bundle(
        tier_models.day_ahead_bundle,
        df,
        history_df=history_df,
        date_col=date_col,
        hour_col=hour_col,
        device=DEVICE,
    )
    pred_acc = (
        tier_models.accurate_weights["w_fast"] * pred_fast
        + tier_models.accurate_weights["w_nn"] * pred_nn
    )
    return np.clip(pred_acc, 0.0, None).astype(np.float32)


def run_batch_inference(
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    days: int | None = None,
    track: str = "accurate",
    tier: str = "auto",
    checkpoint_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    manifest_out: Path | str | None = None,
    archive_dir: Path | str | None = None,
    history_path: Path | str | None = None,
    station_master_path: Path | str | None = None,
    calendar_master_path: Path | str | None = None,
    reference_today: date | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """
    2-Tier Gap-Safe 운영 배치 추론 파이프라인을 단독·멱등 실행합니다.

    - tier='auto' (기본): 기본 경로에 실적 파일이 있고 Tier 1b가 가용하면
      행별 자동 라우팅(gap <= 77일 & 실적 완전 행 -> Tier 1b, 공백/결측/신규역 행 -> Tier 0 폴백).
    - tier='tier1b': Tier 1b 강제 (실적 파일·체크포인트 부재 시 FileNotFoundError,
      비적격 행 존재 시 ValueError).
    - tier='tier0': 과거 실적 파일 없이 Zero-Lag Tier 0 단독 추론.
    - history_path를 명시 지정했는데 파일이 없으면 모드와 무관하게 FileNotFoundError.
    """
    if tier not in SUPPORTED_TIERS:
        raise ValueError(
            f"지원하지 않는 추론 티어 모드입니다: '{tier}'. ({', '.join(SUPPORTED_TIERS)} 중 선택)"
        )

    set_seed(seed)

    eff_ckpt_dir = (
        Path(checkpoint_dir) if checkpoint_dir is not None else DEFAULT_CHECKPOINT_DIR
    )
    eff_output_path = (
        Path(output_path) if output_path is not None else DEFAULT_PREDICTIONS_PATH
    )

    # 명시적 history_path 부재 시 암묵적 폴백 금지 -> 즉시 FileNotFoundError
    resolved_history_path: Path | None = None
    if history_path is not None:
        hp = Path(history_path)
        if not hp.exists():
            raise FileNotFoundError(
                f"지정된 과거 실적 피처 파일을 찾을 수 없습니다: {hp}"
            )
        resolved_history_path = hp
    elif tier != "tier0":
        if DEFAULT_HISTORY_PATH.exists():
            resolved_history_path = DEFAULT_HISTORY_PATH
        elif tier == "tier1b":
            raise FileNotFoundError(
                f"tier='tier1b' 추론에 필요한 과거 실적 파일이 존재하지 않습니다: {DEFAULT_HISTORY_PATH}"
            )

    resolved_ckpt_dir = resolve_checkpoint_dir(eff_ckpt_dir)
    artifacts = load_inference_artifacts(checkpoint_dir=resolved_ckpt_dir, track=track)

    if tier == "tier1b" and artifacts.tier1b is None:
        raise FileNotFoundError(
            f"체크포인트 디렉터리에 'tier1b' 모델이 존재하지 않습니다: {resolved_ckpt_dir}"
        )

    df_stn, df_cal = _load_reference_tables(
        station_master_path=station_master_path,
        calendar_master_path=calendar_master_path,
    )
    eff_start, eff_end = resolve_prediction_date_range(
        df_cal,
        start_date=start_date,
        end_date=end_date,
        days=days,
        reference_today=reference_today,
    )

    logger.info("=" * 60)
    logger.info("부산 지하철 혼잡도 2-Tier Gap-Safe 배치 추론 시작")
    logger.info(f"   - 디바이스: {DEVICE}")
    logger.info(
        f"   - 추론 트랙/티어: track={track}, tier={tier}, gap_limit={artifacts.gap_days}일"
    )
    logger.info(f"   - 모델 버전: {artifacts.model_version}")
    logger.info(
        f"   - 예측 기간: {eff_start.isoformat()} ~ {eff_end.isoformat()} ({len(df_stn)}개 역사 × 24시간)"
    )
    logger.info("=" * 60)

    target_df = _build_future_grid(
        df_stations=df_stn,
        df_calendar=df_cal,
        start_date=eff_start,
        end_date=eff_end,
        target_encoder=artifacts.target_encoder,
        profile_encoder=artifacts.profile_encoder,
    )

    n_rows = len(target_df)
    pred_final = np.zeros(n_rows, dtype=np.float32)
    tier1b_rows = 0
    tier0_fallback_rows = n_rows
    max_actual_date: date | None = None
    max_gap_days: int | None = None

    use_tier1b = (
        tier != "tier0"
        and artifacts.tier1b is not None
        and resolved_history_path is not None
    )

    result_source_df = target_df
    if use_tier1b:
        assert artifacts.tier1b is not None and resolved_history_path is not None
        history_df = pl.read_parquet(resolved_history_path)
        if artifacts.tier1b.day_ahead_bundle is not None:
            trained_stns: set[int] | None = set(
                artifacts.tier1b.day_ahead_bundle.station_ids
            )
        elif artifacts.profile_encoder.station_means is not None:
            trained_stns = {
                int(s)
                for s in artifacts.profile_encoder.station_means["station_id"].to_list()
            }
        else:
            trained_stns = None
        enriched_df, max_actual_date = attach_inference_gap_safe_features(
            target_grid_df=target_df,
            history_df=history_df,
            trained_station_ids=trained_stns,
            gap_days=artifacts.gap_days,
            date_col="target_date",
            hour_col="target_hour",
        )
        result_source_df = enriched_df
        max_gap_raw = enriched_df["_gap_days"].max()
        max_gap_days = int(max_gap_raw) if max_gap_raw is not None else None
        eligible_mask = enriched_df["_tier1b_eligible"].to_numpy()
        tier1b_rows = int(eligible_mask.sum())
        tier0_fallback_rows = n_rows - tier1b_rows

        if tier == "tier1b" and tier0_fallback_rows > 0:
            raise ValueError(
                f"tier='tier1b' 강제 추론 불가: 전체 {n_rows:,}행 중 {tier0_fallback_rows:,}행이 "
                f"공백 한도({artifacts.gap_days}일, max_gap={max_gap_days}일) 또는 전년 동기 실적 결측으로 "
                "비적격합니다."
            )

        if tier1b_rows > 0:
            t1_df = enriched_df.filter(pl.col("_tier1b_eligible"))
            pred_final[eligible_mask] = _predict_with_tier(
                artifacts.tier1b, t1_df, track=track, history_df=history_df
            )
        if tier0_fallback_rows > 0:
            t0_df = enriched_df.filter(~pl.col("_tier1b_eligible"))
            pred_final[~eligible_mask] = _predict_with_tier(
                artifacts.tier0, t0_df, track=track, history_df=None
            )
    else:
        pred_final = _predict_with_tier(
            artifacts.tier0, target_df, track=track, history_df=None
        )

    fallback_ratio = float(tier0_fallback_rows / n_rows) if n_rows > 0 else 0.0
    logger.info(
        f"티어 라우팅 결과: Tier 1b={tier1b_rows:,}행, Tier 0 폴백={tier0_fallback_rows:,}행 "
        f"(fallback_ratio={fallback_ratio:.2%})"
    )

    generated_at_utc = datetime.now(timezone.utc).replace(microsecond=0)
    generated_at_naive_utc = generated_at_utc.replace(tzinfo=None)

    df_predictions = (
        result_source_df.select(
            [
                pl.col("station_id").cast(pl.Int64),
                pl.col("station_name").cast(pl.String),
                pl.col("line_num").cast(pl.Int8),
                pl.col("target_date").cast(pl.Date),
                pl.col("target_hour").cast(pl.Int8),
                pl.col("target_datetime").cast(pl.Datetime("us")),
            ]
        )
        .with_columns(
            pl.Series("predicted_passengers", pred_final, dtype=pl.Float32),
            pl.lit(artifacts.model_version, dtype=pl.String).alias("model_version"),
            pl.lit(generated_at_naive_utc, dtype=pl.Datetime("us")).alias(
                "generated_at"
            ),
        )
        .select(PREDICTION_COLUMNS)
        .sort(["station_id", "target_date", "target_hour"])
    )

    saved_path = save_predictions_atomic(df_predictions, eff_output_path)
    archived_path: Path | None = None
    archive_run_dir: Path | None = None
    if archive_dir is not None:
        archive_run_dir, _, _ = allocate_run_dir(
            Path(archive_dir),
            run_date=reference_today or eff_start,
        )
        snapshot_target = (
            archive_run_dir / f"predictions_{eff_start.isoformat()}.parquet"
        )
        archived_path = atomic_write_parquet(df_predictions, snapshot_target)
        logger.info(f"예측 스냅샷 아카이브 저장 완료: {archived_path}")

    run_summary: dict[str, Any] = {
        "mode": "predict",
        "status": "ok",
        "feature_set": OPERATIONAL_FEATURE_SET,
        "track": track,
        "tier": tier,
        "model_version": artifacts.model_version,
        "start_date": eff_start.isoformat(),
        "end_date": eff_end.isoformat(),
        "station_count": int(len(df_stn)),
        "row_count": int(len(df_predictions)),
        "tier1b_rows": tier1b_rows,
        "tier0_fallback_rows": tier0_fallback_rows,
        "fallback_ratio": round(fallback_ratio, 6),
        "gap_days_limit": artifacts.gap_days,
        "max_actual_date": max_actual_date.isoformat() if max_actual_date else None,
        "max_gap_days": max_gap_days,
        "output_path": str(saved_path),
        "archive_path": str(archived_path) if archived_path is not None else None,
        "archive_run_dir": (
            str(archive_run_dir) if archive_run_dir is not None else None
        ),
        "checkpoint_dir": str(resolved_ckpt_dir),
        "checkpoint_root": str(eff_ckpt_dir),
        "generated_at": generated_at_utc.isoformat(),
    }

    if manifest_out is not None:
        manifest_path = atomic_write_json(run_summary, manifest_out)
        run_summary["manifest_out"] = str(manifest_path)
        logger.info(f"배치 추론 실행 매니페스트 저장 완료: {manifest_path}")

    return {
        **run_summary,
        "predictions": df_predictions,
    }
