"""
2-Tier 운영 E2E 배치 학습 및 추론 파이프라인 실행 진입점

- Tier 1b (Main): 달력 13종 + 역별 평균 프로파일 2종 + 같은 요일 1년 전 실적 3종(18종),
  Random Forest + LightGBM 결합. 예측 시 1년 전 실적이 공개되지 않은 날은 2년 전 실적을 같은 자리에 사용
- Tier 0 (Fallback): 과거 실적 없이 달력 + 학습셋 OOF 역별 평균 프로파일(15종), Random Forest + LightGBM 결합
- Champion vs Challenger 결정론적 3구간 승격 게이트(eval_comparison.json) 및 원자적 체크포인트 교체
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import yaml
from scipy.optimize import minimize

from busan_metro_congestion.config import (
    ARTIFACTS_DIR,
    CONFIGS_DIR,
    FEATURES_DATA_DIR,
    set_seed,
)
from busan_metro_congestion.modeling.baseline import (
    SafeRandomForestRegressor,
    calculate_end_date,
    split_by_date_range,
    split_time_series,
    validate_date_interval_yearly,
)
from busan_metro_congestion.modeling.ensemble import blend_fast_track
from busan_metro_congestion.modeling.metrics import evaluate_predictions
from busan_metro_congestion.modeling.predict import (
    KST,
    OPERATIONAL_FEATURE_SET,
    _predict_with_tier,
    allocate_run_dir,
    atomic_write_json,
    get_checkpoint_paths,
    load_inference_artifacts,
    resolve_checkpoint_dir,
    run_batch_inference,
    write_active_checkpoint_pointer,
)
from busan_metro_congestion.modeling.promotion_gate import (
    DEFAULT_MAX_RMSE_DEGRADATION_RATIO,
    compute_eval_diagnostics,
    evaluate_promotion_gate,
)
from busan_metro_congestion.preprocess.features import run_feature_pipeline
from busan_metro_congestion.preprocess.gap_safe import (
    KEYS,
    PROFILE_FEATURES,
    TARGET_COL,
    TIER0_FEATURES,
    StationProfileEncoder,
    add_day_type,
)
from busan_metro_congestion.preprocess.same_week import (
    MAIN_TIER_FEATURES,
    MAX_HISTORY_GAP_DAYS,
    MIN_MAIN_TIER_HISTORY_DAYS,
    SAME_WEEK_FEATURES,
    add_same_week_features,
)
from busan_metro_congestion.preprocess.subway import StationTargetEncoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
)
logger = logging.getLogger("pipeline_runner")

DEFAULT_CONFIG_PATH = CONFIGS_DIR / "config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """YAML 설정 파일 로드 (미존재 시 명시적 FileNotFoundError 발생)"""
    target = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if not target.exists():
        raise FileNotFoundError(f"설정 파일이 존재하지 않습니다: {target}")
    with open(target, encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"설정 파일 형식이 올바르지 않습니다(매핑 필요): {target}")
    return loaded


def _require_key(cfg: dict[str, Any], key: str, section: str) -> Any:
    if key not in cfg or cfg[key] is None:
        raise ValueError(
            f"설정 파일(config.yaml)의 '{section}.{key}' 값이 누락되었습니다."
        )
    return cfg[key]


def _resolve_tier_configs(
    model_cfg: dict[str, Any], tier_name: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """model.<tier_name> 아래의 lightgbm, random_forest 설정을 엄격 추출합니다."""
    tier_cfg = model_cfg.get(tier_name)
    if not isinstance(tier_cfg, dict):
        raise ValueError(
            f"설정 파일(config.yaml)에 'model.{tier_name}' 섹션이 누락되었습니다."
        )
    lgb_cfg = tier_cfg.get("lightgbm")
    rf_cfg = tier_cfg.get("random_forest")
    if not isinstance(lgb_cfg, dict):
        raise ValueError(f"'model.{tier_name}.lightgbm' 섹션이 누락되었습니다.")
    if not isinstance(rf_cfg, dict):
        raise ValueError(f"'model.{tier_name}.random_forest' 섹션이 누락되었습니다.")
    return lgb_cfg, rf_cfg


def _resolve_max_gap_days(model_cfg: dict[str, Any]) -> int:
    """주 모델이 같은 요일 실적을 쓸 수 있는 최대 실적 공백(model.max_gap_days)을 검증합니다."""
    raw = _require_key(model_cfg, "max_gap_days", "model")
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"'model.max_gap_days'는 정수여야 합니다: {raw!r}")
    if not 1 <= raw <= MAX_HISTORY_GAP_DAYS:
        raise ValueError(
            f"'model.max_gap_days'는 1 이상 {MAX_HISTORY_GAP_DAYS} 이하여야 합니다: {raw}"
        )
    return raw


def _make_temp_sibling(target_path: Path) -> Path:
    """원자적 교체를 위해 대상 파일과 같은 디렉터리에 임시 파일 경로를 생성합니다."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent,
        prefix=f".{target_path.stem}_",
        suffix=f".tmp{target_path.suffix}",
    )
    os.close(fd)
    return Path(tmp_name)


def _save_checkpoints_atomic(
    ckpt_dir: Path,
    target_encoder: StationTargetEncoder,
    profile_encoder: StationProfileEncoder,
    tier0_lgb: Any,
    tier0_rf: Any,
    manifest_payload: dict[str, Any],
    tier1b_lgb: Any | None = None,
    tier1b_rf: Any | None = None,
) -> dict[str, Path]:
    """
    2-Tier 체크포인트·인코더·매니페스트를 임시 파일에 먼저 기록한 뒤
    os.replace()로 원자적 완전 교체합니다 (model_manifest.json을 최후 커밋).
    """
    paths = get_checkpoint_paths(ckpt_dir, resolve_active=False)
    staged: list[tuple[Path, Path]] = []
    committed_keys: list[str] = []

    try:
        tmp_enc = _make_temp_sibling(paths["target_encoder"])
        staged.append((tmp_enc, paths["target_encoder"]))
        target_encoder.save_mapping(tmp_enc)
        committed_keys.append("target_encoder")

        tmp_prof = _make_temp_sibling(paths["profile_encoder"])
        staged.append((tmp_prof, paths["profile_encoder"]))
        profile_encoder.save_mapping(tmp_prof)
        committed_keys.append("profile_encoder")

        tmp_t0_lgb = _make_temp_sibling(paths["tier0_lgbm"])
        staged.append((tmp_t0_lgb, paths["tier0_lgbm"]))
        tier0_lgb.booster_.save_model(str(tmp_t0_lgb))
        committed_keys.append("tier0_lgbm")

        tmp_t0_rf = _make_temp_sibling(paths["tier0_rf"])
        staged.append((tmp_t0_rf, paths["tier0_rf"]))
        joblib.dump(tier0_rf, tmp_t0_rf)
        committed_keys.append("tier0_rf")

        if tier1b_lgb is not None and tier1b_rf is not None:
            tmp_t1_lgb = _make_temp_sibling(paths["tier1b_lgbm"])
            staged.append((tmp_t1_lgb, paths["tier1b_lgbm"]))
            tier1b_lgb.booster_.save_model(str(tmp_t1_lgb))
            committed_keys.append("tier1b_lgbm")

            tmp_t1_rf = _make_temp_sibling(paths["tier1b_rf"])
            staged.append((tmp_t1_rf, paths["tier1b_rf"]))
            joblib.dump(tier1b_rf, tmp_t1_rf)
            committed_keys.append("tier1b_rf")

        tmp_manifest = _make_temp_sibling(paths["manifest"])
        staged.append((tmp_manifest, paths["manifest"]))
        tmp_manifest.write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        committed_keys.append("manifest")

        for tmp_path, final_path in staged:
            os.replace(tmp_path, final_path)
    except Exception:
        for tmp_path, _ in staged:
            tmp_path.unlink(missing_ok=True)
        raise

    return {k: paths[k] for k in committed_keys}


def _apply_split_encoders(
    train_df: pl.DataFrame,
    eval_df: pl.DataFrame | None = None,
    seed: int = 42,
) -> tuple[
    pl.DataFrame, pl.DataFrame | None, StationTargetEncoder, StationProfileEncoder
]:
    """학습 분할에만 StationTargetEncoder와 StationProfileEncoder를 적합해 시계열 누출을 차단합니다."""
    stn_enc = StationTargetEncoder(m=10.0, n_splits=5, seed=seed)
    tr_base = train_df.drop("station_target_encoded", strict=False)
    tr_enc = stn_enc.fit_transform(
        tr_base, station_col="station_id", target_col=TARGET_COL
    )
    prof_enc = StationProfileEncoder(smoothing=5.0, n_splits=5, seed=seed)
    tr_enc = prof_enc.fit_transform(tr_enc, target_col=TARGET_COL).sort(
        ["station_id", "date", "hour"]
    )

    ev_enc: pl.DataFrame | None = None
    if eval_df is not None:
        ev_base = eval_df.drop("station_target_encoded", strict=False)
        ev_enc = stn_enc.transform(ev_base, station_col="station_id")
        ev_enc = prof_enc.transform(ev_enc).sort(["station_id", "date", "hour"])

    return tr_enc, ev_enc, stn_enc, prof_enc


def _optimize_two_weights_rmse(
    y_true: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
) -> tuple[float, float]:
    """검증셋 RMSE를 최소화하는 비음수 볼록 결합 가중치(w1 + w2 = 1.0)를 탐색합니다."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    a = np.asarray(p1, dtype=np.float64).reshape(-1)
    b = np.asarray(p2, dtype=np.float64).reshape(-1)

    def loss(w: np.ndarray) -> float:
        w1 = float(w[0])
        pred = w1 * a + (1.0 - w1) * b
        return float(np.sqrt(np.mean((yt - pred) ** 2)))

    res = minimize(loss, x0=np.array([0.5]), bounds=[(0.0, 1.0)], method="L-BFGS-B")
    w1 = float(np.clip(res.x[0], 0.0, 1.0)) if res.success else 0.5
    return w1, 1.0 - w1


def _build_lgb_model(
    lgb_cfg: dict[str, Any], seed: int, section: str = "lightgbm"
) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=int(_require_key(lgb_cfg, "n_estimators", section)),
        learning_rate=float(_require_key(lgb_cfg, "learning_rate", section)),
        num_leaves=int(_require_key(lgb_cfg, "num_leaves", section)),
        max_depth=int(_require_key(lgb_cfg, "max_depth", section)),
        min_child_samples=int(_require_key(lgb_cfg, "min_child_samples", section)),
        subsample=float(_require_key(lgb_cfg, "subsample", section)),
        subsample_freq=1,
        colsample_bytree=float(_require_key(lgb_cfg, "colsample_bytree", section)),
        reg_alpha=float(_require_key(lgb_cfg, "reg_alpha", section)),
        reg_lambda=float(_require_key(lgb_cfg, "reg_lambda", section)),
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=int(_require_key(lgb_cfg, "n_jobs", section)),
        verbose=-1,
    )


def _build_rf_model(
    rf_cfg: dict[str, Any], seed: int, section: str = "random_forest"
) -> SafeRandomForestRegressor:
    if "max_depth" not in rf_cfg:
        raise ValueError(
            f"설정 파일(config.yaml)의 '{section}.max_depth' 값이 누락되었습니다."
        )
    return SafeRandomForestRegressor(
        n_estimators=int(_require_key(rf_cfg, "n_estimators", section)),
        max_depth=rf_cfg["max_depth"],
        min_samples_split=int(_require_key(rf_cfg, "min_samples_split", section)),
        min_samples_leaf=int(_require_key(rf_cfg, "min_samples_leaf", section)),
        max_samples=float(_require_key(rf_cfg, "max_samples", section)),
        random_state=seed,
        n_jobs=int(_require_key(rf_cfg, "n_jobs", section)),
    )


def _fit_predict_tier_trees(
    train_df: pl.DataFrame,
    eval_df: pl.DataFrame | None,
    feature_cols: list[str],
    lgb_cfg: dict[str, Any],
    rf_cfg: dict[str, Any],
    seed: int,
    tier_name: str = "model",
) -> tuple[Any, Any, np.ndarray | None, np.ndarray | None]:
    X_tr = np.ascontiguousarray(
        train_df.select(feature_cols).to_numpy(), dtype=np.float32
    )
    y_tr = np.ascontiguousarray(train_df[TARGET_COL].to_numpy(), dtype=np.float32)
    lgb_model = _build_lgb_model(
        lgb_cfg, seed=seed, section=f"model.{tier_name}.lightgbm"
    )
    rf_model = _build_rf_model(
        rf_cfg, seed=seed, section=f"model.{tier_name}.random_forest"
    )
    lgb_model.fit(X_tr, y_tr)
    rf_model.fit(X_tr, y_tr)

    if eval_df is None:
        return lgb_model, rf_model, None, None

    X_ev = np.ascontiguousarray(
        eval_df.select(feature_cols).to_numpy(), dtype=np.float32
    )
    pred_lgb = np.clip(np.asarray(lgb_model.predict(X_ev), dtype=np.float64), 0.0, None)
    pred_rf = np.clip(
        np.asarray(rf_model.predict(X_ev, chunk_size=100_000), dtype=np.float64),
        0.0,
        None,
    )
    return lgb_model, rf_model, pred_lgb, pred_rf


def _filter_tier1b_valid_rows(df: pl.DataFrame) -> pl.DataFrame:
    """Tier 1b 같은 요일 1년 전 실적 입력 3종이 모두 비결측인 행만 필터링합니다."""
    return df.filter(
        pl.all_horizontal([pl.col(c).is_not_null() for c in SAME_WEEK_FEATURES])
    )


def _two_year_lookup(df_features: pl.DataFrame) -> pl.DataFrame:
    """평가 행마다 2년 전 같은 요일 실적 입력 3종(주 모델 입력 이름 + '__y2')을 조회 테이블로 만듭니다."""
    return add_same_week_features(df_features, years=2).select(
        *KEYS, *[pl.col(c).alias(f"{c}__y2") for c in SAME_WEEK_FEATURES]
    )


def _blend_trees(
    lgb_model: Any, rf_model: Any, X: np.ndarray, weights: dict[str, float]
) -> np.ndarray:
    pred_lgb = np.clip(np.asarray(lgb_model.predict(X), dtype=np.float64), 0.0, None)
    pred_rf = np.clip(
        np.asarray(rf_model.predict(X, chunk_size=100_000), dtype=np.float64),
        0.0,
        None,
    )
    return np.clip(
        blend_fast_track(
            pred_rf, pred_lgb, w_rf=weights["w_rf"], w_lgb=weights["w_lgb"]
        ),
        0.0,
        None,
    )


def _evaluate_two_year_inputs(
    ho_test: pl.DataFrame,
    two_year_lookup: pl.DataFrame,
    lgb_model: Any,
    rf_model: Any,
    weights: dict[str, float],
) -> dict[str, Any] | None:
    """
    홀드아웃 행의 1년 전 실적 자리에 2년 전 실적을 넣어, 1년 넘게 앞선 예측에서
    주 모델이 받는 입력 조건의 정확도를 평가합니다(2년 전 실적이 있는 행만 사용).
    """
    swapped = (
        ho_test.drop(SAME_WEEK_FEATURES)
        .join(two_year_lookup, on=KEYS, how="inner")
        .rename({f"{c}__y2": c for c in SAME_WEEK_FEATURES})
        .pipe(_filter_tier1b_valid_rows)
    )
    if len(swapped) < 24:
        return None
    X = np.ascontiguousarray(
        swapped.select(MAIN_TIER_FEATURES).to_numpy(), dtype=np.float32
    )
    pred = _blend_trees(lgb_model, rf_model, X, weights)
    metrics = evaluate_predictions(
        swapped[TARGET_COL].to_numpy().astype(np.float64),
        pred,
        hours=swapped["hour"].to_numpy(),
    )
    return {**metrics, "row_count": int(len(swapped))}


def _train_and_eval_tier(
    tier_name: str,
    feature_cols: list[str],
    tr_df: pl.DataFrame,
    val_df: pl.DataFrame,
    ho_train: pl.DataFrame,
    ho_test: pl.DataFrame,
    lgb_cfg: dict[str, Any],
    rf_cfg: dict[str, Any],
    seed: int,
    two_year_lookup: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """단일 티어(tier0 또는 tier1b)에 대해 검증 가중치 탐색 + 홀드아웃 학습/평가를 수행합니다."""
    # 1) 검증 분할에서 Random Forest·LightGBM 결합 가중치 탐색
    y_val = val_df[TARGET_COL].to_numpy().astype(np.float64)
    _, _, val_lgb, val_rf = _fit_predict_tier_trees(
        tr_df, val_df, feature_cols, lgb_cfg, rf_cfg, seed=seed, tier_name=tier_name
    )
    assert val_lgb is not None and val_rf is not None
    w_rf, w_lgb = _optimize_two_weights_rmse(y_val, val_rf, val_lgb)
    weights = {"w_rf": w_rf, "w_lgb": w_lgb}

    # 2) 홀드아웃 학습 및 평가
    y_test = ho_test[TARGET_COL].to_numpy().astype(np.float64)
    hours_test = ho_test["hour"].to_numpy()

    ho_lgb, ho_rf, pred_lgb, pred_rf = _fit_predict_tier_trees(
        ho_train, ho_test, feature_cols, lgb_cfg, rf_cfg, seed=seed, tier_name=tier_name
    )
    assert pred_lgb is not None and pred_rf is not None
    pred_ens = np.clip(
        blend_fast_track(pred_rf, pred_lgb, w_rf=w_rf, w_lgb=w_lgb), 0.0, None
    )

    metrics: dict[str, Any] = {
        "lightgbm": evaluate_predictions(y_test, pred_lgb, hours=hours_test),
        "random_forest": evaluate_predictions(y_test, pred_rf, hours=hours_test),
        "ensemble": evaluate_predictions(y_test, pred_ens, hours=hours_test),
    }
    if two_year_lookup is not None:
        metrics["ensemble_two_years_ago"] = _evaluate_two_year_inputs(
            ho_test, two_year_lookup, ho_lgb, ho_rf, weights
        )
    diagnostics = compute_eval_diagnostics(
        y_true=y_test,
        y_pred=pred_ens,
        dates=ho_test["date"].to_numpy(),
        hours=hours_test,
        station_ids=ho_test["station_id"].to_numpy(),
        is_holiday=ho_test["is_holiday"].to_numpy(),
    )
    far = metrics.get("ensemble_two_years_ago")
    logger.info(
        f"[{tier_name}] Hold-out RMSE | RF={metrics['random_forest']['rmse']:.2f}, "
        f"LGB={metrics['lightgbm']['rmse']:.2f}, Ensemble={metrics['ensemble']['rmse']:.2f}"
        + (f", 2년 전 실적 입력={far['rmse']:.2f}" if far else "")
    )
    return {
        "weights": weights,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "ho_pred": pred_ens,
        "ho_models": {"lgbm": ho_lgb, "rf": ho_rf},
    }


def _sha256_file(path: Path) -> str:
    """파일의 SHA-256 해시를 16진수 문자열로 산출합니다."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_existing_champion_metrics(metrics_file: Path) -> dict[str, float] | None:
    """기존 Champion metrics.json에서 primary tier 결합 모델(ensemble) 지표를 로드합니다."""
    if not metrics_file.exists():
        return None
    try:
        payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        primary = payload.get("primary_tier")
        if primary and primary in payload.get("tiers", {}):
            acc = payload["tiers"][primary].get("ensemble")
            if isinstance(acc, dict) and "rmse" in acc:
                return acc
        models = payload.get("models", {})
        acc = models.get("ensemble")
        if isinstance(acc, dict) and "rmse" in acc:
            return acc
    except Exception:
        return None
    return None


def _clear_staging_pointer(staging_root: Path) -> None:
    """이전 gray_zone 스테이징 포인터/레거시 매니페스트를 정리해 구 후보 오승격을 방지합니다."""
    (staging_root / "latest_staging.json").unlink(missing_ok=True)
    (staging_root / "staging_manifest.json").unlink(missing_ok=True)


def _evaluate_existing_champion(
    ckpt_dir: Path,
    metrics_file: Path,
    primary_tier: str,
    eval_raw_df: pl.DataFrame,
    challenger_pred: np.ndarray,
    history_df: pl.DataFrame,
    *,
    primary_weights: dict[str, float] | None = None,
    primary_lgb_cfg: dict[str, Any] | None = None,
    primary_rf_cfg: dict[str, Any] | None = None,
    seed: int = 42,
    custom_range_used: bool = False,
    min_unseen_rows: int = 24,
) -> dict[str, Any]:
    """
    기존 Champion 체크포인트의 학습 말일(train_date_range.max_date) 이후 미관측 구간이
    충분히 존재하면, 동일 학습 컷오프(`date <= champ_train_max`)와 동일 미관측 평가 구간
    (`date > champ_train_max`)에서 Champion과 Challenger를 1:1 공정 재평가한다.
    미관측 구간이 부족하거나 Champion 체크포인트를 현재 계약으로 읽을 수 없으면
    metrics.json 기준선으로 폴백한다.
    """
    try:
        resolved_ckpt_dir = resolve_checkpoint_dir(ckpt_dir)
        manifest_path = get_checkpoint_paths(resolved_ckpt_dir, resolve_active=False)[
            "manifest"
        ]
    except Exception as exc:
        logger.warning(f"Champion 체크포인트 경로 해석 실패(metrics.json 폴백): {exc}")
        resolved_ckpt_dir = ckpt_dir
        manifest_path = ckpt_dir / "model_manifest.json"

    if manifest_path.exists() and len(eval_raw_df) > 0:
        try:
            champ = load_inference_artifacts(checkpoint_dir=resolved_ckpt_dir)
            champ_max_raw = (champ.manifest.get("train_date_range") or {}).get(
                "max_date"
            )
            champ_train_max = (
                date.fromisoformat(str(champ_max_raw))
                if champ_max_raw is not None
                else None
            )

            champ_tier = (
                champ.tier1b
                if primary_tier == "tier1b" and champ.tier1b is not None
                else champ.tier0
            )
            feat_cols = (
                MAIN_TIER_FEATURES if primary_tier == "tier1b" else TIER0_FEATURES
            )
            need_t1_rows = primary_tier == "tier1b" or champ_tier.tier_name == "tier1b"
            unseen_with_chal: pl.DataFrame = pl.DataFrame()
            reval_train_cutoff: str | None = None

            if (
                champ_train_max is not None
                and not custom_range_used
                and primary_weights is not None
                and primary_lgb_cfg is not None
                and primary_rf_cfg is not None
            ):
                reval_tr_raw = history_df.filter(pl.col("date") <= champ_train_max)
                reval_te_raw = history_df.filter(pl.col("date") > champ_train_max)
                if len(reval_tr_raw) >= 24 and len(reval_te_raw) >= min_unseen_rows:
                    rv_tr_enc, rv_te_enc, _, _ = _apply_split_encoders(
                        reval_tr_raw, reval_te_raw, seed=seed
                    )
                    assert rv_te_enc is not None
                    rv_tr_fit = (
                        _filter_tier1b_valid_rows(rv_tr_enc)
                        if primary_tier == "tier1b"
                        else rv_tr_enc
                    )
                    rv_te_fit = (
                        _filter_tier1b_valid_rows(rv_te_enc)
                        if need_t1_rows
                        else rv_te_enc
                    )
                    if len(rv_tr_fit) >= 24 and len(rv_te_fit) >= min_unseen_rows:
                        _, _, rv_lgb, rv_rf = _fit_predict_tier_trees(
                            rv_tr_fit,
                            rv_te_fit,
                            feat_cols,
                            primary_lgb_cfg,
                            primary_rf_cfg,
                            seed=seed,
                            tier_name=primary_tier,
                        )
                        assert rv_lgb is not None and rv_rf is not None
                        rv_pred = np.clip(
                            blend_fast_track(
                                rv_rf,
                                rv_lgb,
                                w_rf=float(primary_weights["w_rf"]),
                                w_lgb=float(primary_weights["w_lgb"]),
                            ),
                            0.0,
                            None,
                        )
                        unseen_with_chal = rv_te_fit.with_columns(
                            pl.Series(
                                "_challenger_pred",
                                np.asarray(rv_pred, dtype=np.float64),
                            )
                        )
                        reval_train_cutoff = champ_train_max.isoformat()
            elif champ_train_max is not None:
                eval_with_chal = eval_raw_df.with_columns(
                    pl.Series(
                        "_challenger_pred",
                        np.asarray(challenger_pred, dtype=np.float64),
                    )
                )
                unseen_with_chal = eval_with_chal.filter(
                    pl.col("date") > champ_train_max
                )
                reval_train_cutoff = None

            if len(unseen_with_chal) >= min_unseen_rows:
                base_df = unseen_with_chal.drop(
                    ["station_target_encoded", *PROFILE_FEATURES], strict=False
                )
                champ_eval_df = champ.target_encoder.transform(
                    base_df, station_col="station_id"
                )
                champ_eval_df = champ.profile_encoder.transform(
                    champ_eval_df, date_col="date", hour_col="hour"
                ).sort(["station_id", "date", "hour"])

                y_true = champ_eval_df[TARGET_COL].to_numpy().astype(np.float64)
                y_chal = champ_eval_df["_challenger_pred"].to_numpy().astype(np.float64)
                hours_arr = champ_eval_df["hour"].to_numpy()
                dates_arr = champ_eval_df["date"].to_numpy()
                stns_arr = champ_eval_df["station_id"].to_numpy()
                hol_arr = champ_eval_df["is_holiday"].to_numpy()

                y_champ = _predict_with_tier(champ_tier, champ_eval_df)
                champ_diag = compute_eval_diagnostics(
                    y_true=y_true,
                    y_pred=y_champ,
                    dates=dates_arr,
                    hours=hours_arr,
                    station_ids=stns_arr,
                    is_holiday=hol_arr,
                )
                chal_diag = compute_eval_diagnostics(
                    y_true=y_true,
                    y_pred=y_chal,
                    dates=dates_arr,
                    hours=hours_arr,
                    station_ids=stns_arr,
                    is_holiday=hol_arr,
                )
                unseen_min = champ_eval_df["date"].min()
                unseen_max = champ_eval_df["date"].max()
                logger.info(
                    f"[Champion 동일 미관측 구간 1:1 재평가] version={champ.model_version}, "
                    f"tier={champ_tier.tier_name}, cutoff={reval_train_cutoff or 'custom'}, "
                    f"rows={len(champ_eval_df):,}, "
                    f"Champion RMSE={champ_diag['metrics']['rmse']:.2f} vs "
                    f"Challenger RMSE={chal_diag['metrics']['rmse']:.2f}"
                )
                return {
                    "metrics": champ_diag["metrics"],
                    "diagnostics": champ_diag,
                    "challenger_comparison_metrics": chal_diag["metrics"],
                    "challenger_comparison_diagnostics": chal_diag,
                    "comparison_mode": "same_window_reval",
                    "champion_model_version": champ.model_version,
                    "champion_evaluated_tier": champ_tier.tier_name,
                    "matched_train_cutoff": reval_train_cutoff,
                    "comparison_date_range": {
                        "min_date": unseen_min.isoformat()
                        if isinstance(unseen_min, date)
                        else str(unseen_min),
                        "max_date": unseen_max.isoformat()
                        if isinstance(unseen_max, date)
                        else str(unseen_max),
                        "row_count": int(len(champ_eval_df)),
                    },
                }
            logger.info(
                f"Champion 학습 말일({champ_train_max}) 이후 미관측 홀드아웃 행({len(unseen_with_chal)}행)이 "
                f"최소 요건({min_unseen_rows}행) 미만이라 인샘플 누출 방지를 위해 metrics.json 기준으로 비교합니다."
            )
        except Exception as exc:
            logger.warning(
                f"Champion 체크포인트 동일 구간 재평가 실패(metrics.json 폴백): {exc}"
            )

    stored = _load_existing_champion_metrics(metrics_file)
    if stored is not None:
        return {
            "metrics": stored,
            "diagnostics": None,
            "challenger_comparison_metrics": None,
            "challenger_comparison_diagnostics": None,
            "comparison_mode": "stored_metrics_fallback",
            "champion_model_version": None,
            "champion_evaluated_tier": None,
            "matched_train_cutoff": None,
            "comparison_date_range": None,
        }
    return {
        "metrics": None,
        "diagnostics": None,
        "challenger_comparison_metrics": None,
        "challenger_comparison_diagnostics": None,
        "comparison_mode": "initial_model",
        "champion_model_version": None,
        "champion_evaluated_tier": None,
        "matched_train_cutoff": None,
        "comparison_date_range": None,
    }


def run_predict_pipeline(
    config_dict: dict[str, Any] | None = None,
    output_dir: Path | None = None,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    days: int | None = None,
    tier: str = "auto",
    checkpoint_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    manifest_out: Path | str | None = None,
    archive_dir: Path | str | None = None,
    history_path: Path | str | None = None,
    station_master_path: Path | str | None = None,
    calendar_master_path: Path | str | None = None,
    reference_today: date | None = None,
) -> dict[str, Any]:
    """2-Tier 학습 체크포인트 기반 운영 배치 추론 파이프라인 실행 함수."""
    cfg = config_dict or {}
    seed = int(cfg.get("project", {}).get("seed", 42))
    eff_output_path = output_path
    if eff_output_path is None and output_dir is not None:
        eff_output_path = Path(output_dir) / "predictions.parquet"

    return run_batch_inference(
        start_date=start_date,
        end_date=end_date,
        days=days,
        tier=tier,
        checkpoint_dir=checkpoint_dir,
        output_path=eff_output_path,
        manifest_out=manifest_out,
        archive_dir=archive_dir,
        history_path=history_path,
        station_master_path=station_master_path,
        calendar_master_path=calendar_master_path,
        reference_today=reference_today,
        seed=seed,
    )


def run_pipeline(
    mode: str = "train",
    step: str = "all",
    config_dict: dict[str, Any] | None = None,
    output_dir: Path | None = None,
    staging_dir: Path | str | None = None,
    features_path: Path | str | None = None,
    train_start: str | None = None,
    train_end: str | None = None,
    val_start: str | None = None,
    val_end: str | None = None,
    test_start: str | None = None,
    test_end: str | None = None,
    enforce_promotion_gate: bool = False,
    **predict_kwargs: Any,
) -> dict[str, Any]:
    """
    부산 지하철 혼잡도 예측 2-Tier 운영 E2E 파이프라인 실행 함수.

    모드:
    - 'train': 운영 피처 전처리, Tier 0(달력+프로파일) + Tier 1b(+같은 요일 1년 전 실적) 동시 학습·평가,
               승격 게이트 진단(eval_comparison.json) 및 체크포인트 원자적 교체
    - 'predict': 2-Tier 행별 자동 라우팅 배치 추론 및 Parquet 산출물 원자적 교체
    """
    if mode == "predict":
        return run_predict_pipeline(
            config_dict=config_dict,
            output_dir=output_dir,
            **predict_kwargs,
        )
    if mode != "train":
        raise ValueError(
            f"지원하지 않는 파이프라인 모드입니다: '{mode}'. ('train', 'predict' 중 선택)"
        )

    if step not in ("all", "preprocess", "train_eval"):
        raise ValueError(
            f"지원하지 않는 파이프라인 단계입니다: '{step}'. ('all', 'preprocess', 'train_eval' 중 선택)"
        )

    if train_end and not train_start:
        raise ValueError("train_end를 지정하려면 train_start가 필요합니다.")
    if val_end and not val_start:
        raise ValueError("val_end를 지정하려면 val_start가 필요합니다.")
    if test_end and not test_start:
        raise ValueError("test_end를 지정하려면 test_start가 필요합니다.")

    if train_start:
        if not train_end:
            train_end = calculate_end_date(train_start, years=1)
        else:
            validate_date_interval_yearly(train_start, train_end, label="train")

    if val_start:
        if not val_end:
            val_end = calculate_end_date(val_start, years=1)
        else:
            validate_date_interval_yearly(val_start, val_end, label="val")

    if test_start:
        if not test_end:
            test_end = calculate_end_date(test_start, years=1)
        else:
            validate_date_interval_yearly(test_start, test_end, label="test")

    if (train_start and not val_start) or (val_start and not train_start):
        raise ValueError(
            "사용자 지정 날짜 범위를 사용하려면 train_start와 val_start가 모두 지정되어야 합니다."
        )

    cfg = load_config() if config_dict is None else config_dict
    project_cfg = cfg.get("project", {})
    seed = int(_require_key(project_cfg, "seed", "project"))
    set_seed(seed)

    max_gap_days: int = 0
    t0_lgb_cfg: dict[str, Any] = {}
    t0_rf_cfg: dict[str, Any] = {}
    t1_lgb_cfg: dict[str, Any] = {}
    t1_rf_cfg: dict[str, Any] = {}
    max_degr_ratio = DEFAULT_MAX_RMSE_DEGRADATION_RATIO

    if step != "preprocess":
        model_cfg = cfg.get("model")
        if not isinstance(model_cfg, dict):
            raise ValueError("설정 파일(config.yaml)에 'model' 섹션이 누락되었습니다.")
        max_gap_days = _resolve_max_gap_days(model_cfg)
        t0_lgb_cfg, t0_rf_cfg = _resolve_tier_configs(model_cfg, "tier0")
        t1_lgb_cfg, t1_rf_cfg = _resolve_tier_configs(model_cfg, "tier1b")
        max_degr_ratio = float(
            cfg.get("promotion_gate", {}).get(
                "max_rmse_degradation_ratio", DEFAULT_MAX_RMSE_DEGRADATION_RATIO
            )
        )

    logger.info("=" * 60)
    logger.info("부산 지하철 혼잡도 2-Tier 운영 파이프라인 시작")
    if step != "preprocess":
        logger.info(
            f"   - 주 모델 실적 공백 한도: {max_gap_days}일 (Tier 1b + Tier 0 폴백)"
        )
    logger.info(f"   - 실행 단계: {step}")
    logger.info("=" * 60)

    # [1/4] 운영 피처 전처리
    cached_feature_path = (
        Path(features_path)
        if features_path is not None
        else FEATURES_DATA_DIR / "metro_features_operational.parquet"
    )
    if step == "train_eval" and cached_feature_path.exists():
        logger.info(f"[1/4] 기존 운영 피처 데이터셋 로드: {cached_feature_path}")
        df_features = pl.read_parquet(cached_feature_path)
    else:
        logger.info("[1/4] 운영 피처 전처리 파이프라인 가동...")
        df_features = run_feature_pipeline(
            output_path=cached_feature_path,
            seed=seed,
            force_reload=(step != "train_eval"),
            include_external=False,
        )

    if step == "preprocess":
        logger.info("전처리 단계가 완료되었습니다. (--step preprocess)")
        return {"df_features": df_features}

    # [2/4] 시계열 분할 및 같은 요일 1년 전 실적 입력 준비
    df_enriched = add_same_week_features(add_day_type(df_features), years=1)
    two_year_lookup = _two_year_lookup(df_enriched)
    custom_range_used = bool(train_start and train_end and val_start and val_end)

    if custom_range_used:
        assert train_start and train_end and val_start and val_end
        date_col = "date" if "date" in df_enriched.columns else "datetime"
        tr_raw, val_raw = split_by_date_range(
            df_enriched,
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            date_col=date_col,
        )
        if len(tr_raw) == 0 or len(val_raw) == 0:
            raise ValueError(
                f"사용자 지정 날짜 범위에 데이터가 없습니다: "
                f"Train({train_start}~{train_end}: {len(tr_raw)}행), "
                f"Val({val_start}~{val_end}: {len(val_raw)}행)"
            )
        if test_start and test_end:
            ho_tr_raw, ho_te_raw = split_by_date_range(
                df_enriched,
                train_start=train_start,
                train_end=val_end,
                val_start=test_start,
                val_end=test_end,
                date_col=date_col,
            )
            if len(ho_te_raw) == 0:
                raise ValueError(
                    f"사용자 지정 Test 날짜 범위({test_start}~{test_end})에 데이터가 없습니다."
                )
        else:
            ho_tr_raw, ho_te_raw = tr_raw, val_raw
    else:
        train_full, ho_te_raw = split_time_series(df_enriched, test_ratio=0.2)
        tr_raw, val_raw = split_time_series(train_full, test_ratio=0.2)
        ho_tr_raw = train_full

    tr_df, val_enc, _, _ = _apply_split_encoders(tr_raw, val_raw, seed=seed)
    assert val_enc is not None
    ho_train, ho_test, ho_stn_enc, ho_prof_enc = _apply_split_encoders(
        ho_tr_raw, ho_te_raw, seed=seed
    )
    assert ho_test is not None

    # [3/4] Tier 0 (달력+프로파일, 상시 학습) + Tier 1b (+같은 요일 1년 전 실적, 충분한 이력 존재 시 학습)
    tier0_eval = _train_and_eval_tier(
        tier_name="tier0",
        feature_cols=TIER0_FEATURES,
        tr_df=tr_df,
        val_df=val_enc,
        ho_train=ho_train,
        ho_test=ho_test,
        lgb_cfg=t0_lgb_cfg,
        rf_cfg=t0_rf_cfg,
        seed=seed,
    )

    t1_tr = _filter_tier1b_valid_rows(tr_df)
    t1_val = _filter_tier1b_valid_rows(val_enc)
    t1_ho_tr = _filter_tier1b_valid_rows(ho_train)
    t1_ho_te = _filter_tier1b_valid_rows(ho_test)

    date_span_days = 0
    min_raw_d, max_raw_d = df_enriched["date"].min(), df_enriched["date"].max()
    if isinstance(min_raw_d, date) and isinstance(max_raw_d, date):
        date_span_days = (max_raw_d - min_raw_d).days + 1

    tier1b_available = (
        date_span_days >= MIN_MAIN_TIER_HISTORY_DAYS
        and len(t1_tr) >= 24
        and len(t1_val) >= 24
        and len(t1_ho_tr) >= 24
        and len(t1_ho_te) >= 24
    )

    tier1b_eval: dict[str, Any] | None = None
    if tier1b_available:
        try:
            tier1b_eval = _train_and_eval_tier(
                tier_name="tier1b",
                feature_cols=MAIN_TIER_FEATURES,
                tr_df=t1_tr,
                val_df=t1_val,
                ho_train=t1_ho_tr,
                ho_test=t1_ho_te,
                lgb_cfg=t1_lgb_cfg,
                rf_cfg=t1_rf_cfg,
                seed=seed,
                two_year_lookup=two_year_lookup,
            )
        except ValueError as exc:
            logger.warning(f"Tier 1b 학습 스킵 (Tier 0 폴백 전용으로 진행): {exc}")
            tier1b_available = False
    else:
        logger.info(
            f"데이터 기간({date_span_days}일)이 Tier 1b 최소 요건({MIN_MAIN_TIER_HISTORY_DAYS}일) 미만이라 "
            "Tier 0 모델만 학습합니다."
        )

    # [4/4] 운영 배포용 전체 기간 재학습 (날짜 미지정 시)
    deploy_df = ho_train
    deploy_stn_enc = ho_stn_enc
    deploy_prof_enc = ho_prof_enc
    deploy_t0_lgb = tier0_eval["ho_models"]["lgbm"]
    deploy_t0_rf = tier0_eval["ho_models"]["rf"]
    deploy_t1_lgb = tier1b_eval["ho_models"]["lgbm"] if tier1b_eval else None
    deploy_t1_rf = tier1b_eval["ho_models"]["rf"] if tier1b_eval else None

    if not custom_range_used:
        logger.info(
            "운영 배포용 2-Tier 최종 모델을 전체 수집 기간 데이터로 재학습합니다..."
        )
        deploy_df, _, deploy_stn_enc, deploy_prof_enc = _apply_split_encoders(
            df_enriched, None, seed=seed
        )
        deploy_t0_lgb, deploy_t0_rf, _, _ = _fit_predict_tier_trees(
            deploy_df,
            None,
            TIER0_FEATURES,
            t0_lgb_cfg,
            t0_rf_cfg,
            seed=seed,
            tier_name="tier0",
        )
        if tier1b_available and tier1b_eval is not None:
            deploy_t1_lgb, deploy_t1_rf, _, _ = _fit_predict_tier_trees(
                _filter_tier1b_valid_rows(deploy_df),
                None,
                MAIN_TIER_FEATURES,
                t1_lgb_cfg,
                t1_rf_cfg,
                seed=seed,
                tier_name="tier1b",
            )

    # 승격 게이트 평가 및 영속화
    base_out_dir = output_dir or (ARTIFACTS_DIR / "baseline")
    ckpt_dir = base_out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = base_out_dir / "metrics.json"
    eval_comparison_file = base_out_dir / "eval_comparison.json"

    primary_tier = "tier1b" if tier1b_available and tier1b_eval is not None else "tier0"
    primary_eval = tier1b_eval if primary_tier == "tier1b" else tier0_eval
    assert primary_eval is not None

    primary_eval_df = t1_ho_te if primary_tier == "tier1b" else ho_test
    primary_lgb_cfg = t1_lgb_cfg if primary_tier == "tier1b" else t0_lgb_cfg
    primary_rf_cfg = t1_rf_cfg if primary_tier == "tier1b" else t0_rf_cfg
    champion_eval = _evaluate_existing_champion(
        ckpt_dir=ckpt_dir,
        metrics_file=metrics_file,
        primary_tier=primary_tier,
        eval_raw_df=primary_eval_df,
        challenger_pred=primary_eval["ho_pred"],
        history_df=df_enriched,
        primary_weights=primary_eval["weights"],
        primary_lgb_cfg=primary_lgb_cfg,
        primary_rf_cfg=primary_rf_cfg,
        seed=seed,
        custom_range_used=custom_range_used,
    )
    champion_metrics = champion_eval["metrics"]
    challenger_gate_metrics = (
        champion_eval["challenger_comparison_metrics"]
        or primary_eval["metrics"]["ensemble"]
    )
    gate_result = evaluate_promotion_gate(
        challenger_metrics=challenger_gate_metrics,
        champion_metrics=champion_metrics,
        schema_valid=True,
        max_rmse_degradation_ratio=max_degr_ratio,
    )

    trained_at = datetime.now(timezone.utc).replace(microsecond=0)
    run_date_kst = trained_at.astimezone(KST).date()
    train_run_dir, run_date_str, train_run_idx = allocate_run_dir(
        base_out_dir / "runs", run_date=run_date_kst
    )
    project_version = str(cfg.get("project", {}).get("version", "0.2.0"))
    model_version = f"{project_version}-sameweek{max_gap_days}-{trained_at.strftime('%Y%m%dT%H%M%SZ')}"

    min_d = deploy_df["date"].min() if "date" in deploy_df.columns else None
    max_d = deploy_df["date"].max() if "date" in deploy_df.columns else None
    eval_min_d = (
        primary_eval_df["date"].min() if "date" in primary_eval_df.columns else None
    )
    eval_max_d = (
        primary_eval_df["date"].max() if "date" in primary_eval_df.columns else None
    )

    tiers_manifest: dict[str, Any] = {
        "tier0": {
            "available": True,
            "selected_features": TIER0_FEATURES,
            "weights": tier0_eval["weights"],
            "hyperparameters": {
                "lightgbm": t0_lgb_cfg,
                "random_forest": t0_rf_cfg,
            },
        },
        "tier1b": {
            "available": bool(tier1b_available and tier1b_eval is not None),
            "selected_features": MAIN_TIER_FEATURES,
            "weights": tier1b_eval["weights"] if tier1b_eval is not None else None,
            "hyperparameters": {
                "lightgbm": t1_lgb_cfg,
                "random_forest": t1_rf_cfg,
            },
        },
    }

    manifest_payload: dict[str, Any] = {
        "model_version": model_version,
        "feature_set": OPERATIONAL_FEATURE_SET,
        "max_gap_days": max_gap_days,
        "primary_tier": primary_tier,
        "trained_at": trained_at.isoformat(),
        "run_date": run_date_str,
        "run_index": train_run_idx,
        "train_row_count": int(len(deploy_df)),
        "train_date_range": {
            "min_date": min_d.isoformat()
            if isinstance(min_d, date)
            else (str(min_d) if min_d is not None else None),
            "max_date": max_d.isoformat()
            if isinstance(max_d, date)
            else (str(max_d) if max_d is not None else None),
        },
        "tiers": tiers_manifest,
    }

    eval_comparison_payload: dict[str, Any] = {
        "model_version": model_version,
        "evaluated_at": trained_at.isoformat(),
        "run_date": run_date_str,
        "run_index": train_run_idx,
        "run_dir": str(train_run_dir),
        "primary_tier": primary_tier,
        "max_gap_days": max_gap_days,
        "comparison_mode": champion_eval["comparison_mode"],
        "champion_model_version": champion_eval["champion_model_version"],
        "champion_evaluated_tier": champion_eval["champion_evaluated_tier"],
        "matched_train_cutoff": champion_eval.get("matched_train_cutoff"),
        "eval_date_range": {
            "min_date": eval_min_d.isoformat()
            if isinstance(eval_min_d, date)
            else (str(eval_min_d) if eval_min_d is not None else None),
            "max_date": eval_max_d.isoformat()
            if isinstance(eval_max_d, date)
            else (str(eval_max_d) if eval_max_d is not None else None),
            "row_count": int(len(primary_eval_df)),
        },
        "comparison_date_range": champion_eval["comparison_date_range"],
        "promotion_gate": gate_result,
        "champion_metrics": champion_metrics,
        "champion_diagnostics": champion_eval["diagnostics"],
        "challenger_comparison_diagnostics": champion_eval[
            "challenger_comparison_diagnostics"
        ],
        "challenger_diagnostics": {
            "tier0": tier0_eval["diagnostics"],
            "tier1b": tier1b_eval["diagnostics"] if tier1b_eval is not None else None,
        },
    }
    atomic_write_json(eval_comparison_payload, train_run_dir / "eval_comparison.json")
    atomic_write_json(eval_comparison_payload, eval_comparison_file)

    promoted = (not enforce_promotion_gate) or (
        gate_result["decision"] == "auto_promote"
    )
    saved_ckpt_paths: dict[str, Path] = {}
    saved_ckpt_dir: Path | None = None
    active_pointer_path: Path | None = None
    staged = False
    eff_staging_root = (
        Path(staging_dir)
        if staging_dir is not None
        else (base_out_dir / "checkpoints_staging")
    )
    eff_staging_dir: Path | None = None
    staging_manifest_path: Path | None = None

    all_metrics: dict[str, Any] = {
        "model_version": model_version,
        "feature_set": OPERATIONAL_FEATURE_SET,
        "max_gap_days": max_gap_days,
        "primary_tier": primary_tier,
        "run_date": run_date_str,
        "run_index": train_run_idx,
        "run_dir": str(train_run_dir),
        "promotion_gate": gate_result,
        "tiers": {
            "tier0": tier0_eval["metrics"],
            **({"tier1b": tier1b_eval["metrics"]} if tier1b_eval is not None else {}),
        },
        "models": primary_eval["metrics"],
    }
    atomic_write_json(all_metrics, train_run_dir / "metrics.json")

    if promoted:
        saved_ckpt_dir, ckpt_date_str, ckpt_run_idx = allocate_run_dir(
            ckpt_dir, run_date=run_date_kst
        )
        saved_ckpt_paths = _save_checkpoints_atomic(
            ckpt_dir=saved_ckpt_dir,
            target_encoder=deploy_stn_enc,
            profile_encoder=deploy_prof_enc,
            tier0_lgb=deploy_t0_lgb,
            tier0_rf=deploy_t0_rf,
            manifest_payload=manifest_payload,
            tier1b_lgb=deploy_t1_lgb if tier1b_available else None,
            tier1b_rf=deploy_t1_rf if tier1b_available else None,
        )
        active_pointer_path = write_active_checkpoint_pointer(
            ckpt_dir,
            saved_ckpt_dir,
            model_version=model_version,
            primary_tier=primary_tier,
            run_date=ckpt_date_str,
            run_index=ckpt_run_idx,
            updated_at=trained_at.isoformat(),
        )
        atomic_write_json(all_metrics, metrics_file)
        _clear_staging_pointer(eff_staging_root)
        logger.info(
            f"체크포인트 원자적 저장 완료: {saved_ckpt_dir} (active={active_pointer_path}, version={model_version})"
        )
    elif (
        enforce_promotion_gate
        and gate_result["decision"] == "gray_zone"
        and bool(gate_result.get("hard_guardrail_passed"))
    ):
        eff_staging_dir, stg_date_str, stg_run_idx = allocate_run_dir(
            eff_staging_root, run_date=run_date_kst
        )
        staged_paths = _save_checkpoints_atomic(
            ckpt_dir=eff_staging_dir,
            target_encoder=deploy_stn_enc,
            profile_encoder=deploy_prof_enc,
            tier0_lgb=deploy_t0_lgb,
            tier0_rf=deploy_t0_rf,
            manifest_payload=manifest_payload,
            tier1b_lgb=deploy_t1_lgb if tier1b_available else None,
            tier1b_rf=deploy_t1_rf if tier1b_available else None,
        )
        staging_manifest_payload: dict[str, Any] = {
            "model_version": model_version,
            "staged_at": trained_at.isoformat(),
            "run_date": stg_date_str,
            "run_index": stg_run_idx,
            "primary_tier": primary_tier,
            "max_gap_days": max_gap_days,
            "gate_decision": gate_result["decision"],
            "hard_guardrail_passed": bool(gate_result["hard_guardrail_passed"]),
            "eval_comparison_path": str(eval_comparison_file),
            "files": {
                k: {"filename": p.name, "sha256": _sha256_file(p)}
                for k, p in staged_paths.items()
            },
            "metrics": all_metrics,
        }
        staging_manifest_path = atomic_write_json(
            staging_manifest_payload, eff_staging_dir / "staging_manifest.json"
        )
        stg_rel = (
            eff_staging_dir.resolve().relative_to(eff_staging_root.resolve()).as_posix()
        )
        atomic_write_json(
            {
                "active_dir": stg_rel,
                "model_version": model_version,
                "run_date": stg_date_str,
                "run_index": stg_run_idx,
                "staged_at": trained_at.isoformat(),
            },
            eff_staging_root / "latest_staging.json",
        )
        staged = True
        logger.warning(
            f"승격 게이트 결과(gray_zone): 현행 Champion을 유지하고 Challenger를 스테이징에 보관했습니다: {eff_staging_dir}"
        )
    else:
        _clear_staging_pointer(eff_staging_root)
        logger.warning(
            f"승격 게이트 결과({gate_result['decision']})에 따라 현행 Champion 체크포인트를 유지합니다."
        )

    atomic_write_json(
        {
            "model_version": model_version,
            "trained_at": trained_at.isoformat(),
            "run_date": run_date_str,
            "run_index": train_run_idx,
            "run_dir": str(train_run_dir),
            "primary_tier": primary_tier,
            "promoted": promoted,
            "staged": staged,
            "checkpoint_dir": str(saved_ckpt_dir)
            if saved_ckpt_dir is not None
            else None,
            "active_checkpoint_path": (
                str(active_pointer_path) if active_pointer_path is not None else None
            ),
            "staging_dir": str(eff_staging_dir)
            if eff_staging_dir is not None
            else None,
            "comparison_mode": champion_eval["comparison_mode"],
            "gate_decision": gate_result["decision"],
        },
        train_run_dir / "run_summary.json",
    )

    return {
        "model_version": model_version,
        "feature_set": OPERATIONAL_FEATURE_SET,
        "max_gap_days": max_gap_days,
        "primary_tier": primary_tier,
        "tier1b_available": bool(tier1b_available and tier1b_eval is not None),
        "run_date": run_date_str,
        "run_index": train_run_idx,
        "run_dir": str(train_run_dir),
        "promoted": promoted,
        "staged": staged,
        "checkpoint_dir": str(saved_ckpt_dir) if saved_ckpt_dir is not None else None,
        "active_checkpoint_path": (
            str(active_pointer_path) if active_pointer_path is not None else None
        ),
        "staging_dir": str(eff_staging_dir) if eff_staging_dir is not None else None,
        "staging_manifest_path": (
            str(staging_manifest_path) if staging_manifest_path is not None else None
        ),
        "comparison_mode": champion_eval["comparison_mode"],
        "matched_train_cutoff": champion_eval.get("matched_train_cutoff"),
        "promotion_gate": gate_result,
        "checkpoint_paths": {k: str(v) for k, v in saved_ckpt_paths.items()},
        "eval_comparison_path": str(eval_comparison_file),
        "metrics": all_metrics,
        "tier0_weights": tier0_eval["weights"],
        "tier1b_weights": tier1b_eval["weights"] if tier1b_eval is not None else None,
        "models": {
            "tier0": {
                "lgbm": deploy_t0_lgb,
                "rf": deploy_t0_rf,
            },
            "tier1b": (
                {
                    "lgbm": deploy_t1_lgb,
                    "rf": deploy_t1_rf,
                }
                if tier1b_available and deploy_t1_lgb is not None
                else None
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """CLI 파서 정의 (2-Tier 운영 train 및 predict 모드 분리)"""
    parser = argparse.ArgumentParser(
        description="부산 지하철 혼잡도 예측 2-Tier 운영 E2E 파이프라인"
    )
    subparsers = parser.add_subparsers(
        dest="mode",
        help="실행 모드 ('train': 2-Tier 모델 학습, 'predict': 2-Tier 배치 추론)",
    )

    train_parser = subparsers.add_parser(
        "train", help="2-Tier 운영 모델 학습·평가 및 승격 게이트 파이프라인"
    )
    train_parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="설정 YAML 파일 경로",
    )
    train_parser.add_argument(
        "--step",
        type=str,
        default=None,
        choices=["all", "preprocess", "train_eval"],
        help="실행할 파이프라인 단계 ('all', 'preprocess', 'train_eval')",
    )
    train_parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="산출물 아티팩트 저장 디렉터리 경로",
    )
    train_parser.add_argument("--train-start", type=str, default=None)
    train_parser.add_argument("--train-end", type=str, default=None)
    train_parser.add_argument("--val-start", type=str, default=None)
    train_parser.add_argument("--val-end", type=str, default=None)
    train_parser.add_argument("--test-start", type=str, default=None)
    train_parser.add_argument("--test-end", type=str, default=None)
    train_parser.add_argument(
        "--enforce-promotion-gate",
        action="store_true",
        help="승격 게이트(auto_promote) 통과 시에만 체크포인트 교체",
    )
    train_parser.add_argument(
        "--staging-dir",
        type=str,
        default=None,
        help="gray_zone 판정 시 후보 체크포인트를 보관할 스테이징 디렉터리 경로",
    )

    predict_parser = subparsers.add_parser(
        "predict",
        help="2-Tier 운영 배치 추론 및 Parquet 산출물 생성",
    )
    predict_parser.add_argument("--start-date", type=str, default=None)
    predict_end_group = predict_parser.add_mutually_exclusive_group()
    predict_end_group.add_argument("--end-date", type=str, default=None)
    predict_end_group.add_argument("--days", type=int, default=None)
    predict_parser.add_argument(
        "--tier",
        type=str,
        default="auto",
        choices=["auto", "tier1b", "tier0"],
        help="추론 티어 선택 ('auto': 행별 자동 라우팅, 'tier1b': 강제 메인, 'tier0': 달력+프로파일 단독)",
    )
    predict_parser.add_argument("--checkpoint-dir", type=str, default=None)
    predict_parser.add_argument("--history-path", type=str, default=None)
    predict_parser.add_argument("--output-path", type=str, default=None)
    predict_parser.add_argument("--manifest-out", type=str, default=None)
    predict_parser.add_argument("--archive-dir", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI 콘솔 스크립트 엔트리포인트 (uv run busan-metro)"""
    if argv is None:
        argv = sys.argv[1:]

    parser = build_parser()
    if argv and argv[0] not in ("train", "predict", "-h", "--help"):
        effective_argv = ["train"] + list(argv)
    elif not argv:
        effective_argv = ["train"]
    else:
        effective_argv = list(argv)

    args = parser.parse_args(effective_argv)

    if args.mode == "predict":
        return run_pipeline(
            mode="predict",
            start_date=args.start_date,
            end_date=args.end_date,
            days=args.days,
            tier=args.tier,
            checkpoint_dir=args.checkpoint_dir,
            history_path=args.history_path,
            output_path=args.output_path,
            manifest_out=args.manifest_out,
            archive_dir=args.archive_dir,
        )

    config = load_config(Path(args.config))
    pipeline_cfg = config.get("pipeline", {})
    effective_step = args.step or pipeline_cfg.get("step", "all")
    out_dir = Path(args.output_dir) if args.output_dir else None

    return run_pipeline(
        mode="train",
        step=effective_step,
        config_dict=config,
        output_dir=out_dir,
        staging_dir=args.staging_dir,
        train_start=args.train_start,
        train_end=args.train_end,
        val_start=args.val_start,
        val_end=args.val_end,
        test_start=args.test_start,
        test_end=args.test_end,
        enforce_promotion_gate=args.enforce_promotion_gate,
    )


def cli_main() -> None:
    """CLI 콘솔 스크립트 실행 진입점 (정상 종료 0 보장)"""
    main()


if __name__ == "__main__":
    cli_main()
