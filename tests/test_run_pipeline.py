"""
2-Tier Gap-Safe 운영 E2E 파이프라인(run_pipeline.py) 통합 실행, 승격 게이트,
커스텀 날짜 격리, 아티팩트 영속화 및 CLI 디스패치 단위 테스트
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

import busan_metro_congestion.run_pipeline as pipeline_mod
from busan_metro_congestion.config import SAMPLES_DIR
from busan_metro_congestion.modeling.baseline import (
    FESTIVAL_FEATURES,
    WEATHER_SHORT_FEATURES,
)
from busan_metro_congestion.modeling.predict import (
    OPERATIONAL_FEATURE_SET,
    get_checkpoint_paths,
    resolve_checkpoint_dir,
)
from busan_metro_congestion.preprocess.features import (
    OPERATIONAL_MASTER_COLUMNS,
)
from busan_metro_congestion.preprocess.features import (
    run_feature_pipeline as real_run_feature_pipeline,
)
from busan_metro_congestion.preprocess.gap_safe import (
    GAP_DAYS,
    TIER0_FEATURES,
    TIER1B_FEATURES,
    StationProfileEncoder,
)
from busan_metro_congestion.preprocess.subway import StationTargetEncoder
from busan_metro_congestion.run_pipeline import (
    _apply_split_encoders,
    _build_lgb_model,
    _build_rf_model,
    _load_existing_champion_metrics,
    _optimize_two_weights_rmse,
    _parse_da_cfg,
    _resolve_tier_configs,
    _save_checkpoints_atomic,
    load_config,
    main,
    run_pipeline,
)
from tests.test_gap_safe_models import make_synthetic_operational_df

FAST_TEST_CONFIG: dict[str, Any] = {
    "project": {"seed": 42, "version": "0.2.0"},
    "model": {
        "gap_days": GAP_DAYS,
        "tier0": {
            "lightgbm": {
                "n_estimators": 12,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "max_depth": 6,
                "min_child_samples": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 0.2,
                "n_jobs": 2,
            },
            "random_forest": {
                "n_estimators": 8,
                "max_depth": 5,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "max_samples": 0.5,
                "n_jobs": 2,
            },
            "day_ahead": {
                "hidden_dim": 12,
                "embedding_dim": 6,
                "num_layers": 1,
                "dropout": 0.0,
                "lr": 0.003,
                "weight_decay": 0.0001,
                "epochs": 2,
                "tune_epochs": 1,
                "final_epochs": 2,
                "batch_size": 32,
                "seeds": [42],
            },
        },
        "tier1b": {
            "lightgbm": {
                "n_estimators": 17,
                "learning_rate": 0.08,
                "num_leaves": 19,
                "max_depth": 7,
                "min_child_samples": 12,
                "subsample": 0.75,
                "colsample_bytree": 0.75,
                "reg_alpha": 0.5,
                "reg_lambda": 0.05,
                "n_jobs": 2,
            },
            "random_forest": {
                "n_estimators": 11,
                "max_depth": 8,
                "min_samples_split": 6,
                "min_samples_leaf": 3,
                "max_samples": 0.4,
                "n_jobs": 2,
            },
            "day_ahead": {
                "hidden_dim": 16,
                "embedding_dim": 8,
                "num_layers": 2,
                "dropout": 0.1,
                "lr": 0.002,
                "weight_decay": 0.0002,
                "epochs": 2,
                "tune_epochs": 1,
                "final_epochs": 2,
                "batch_size": 32,
                "seeds": [42, 43],
            },
        },
    },
}


@pytest.fixture
def isolated_sample_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Path:
    """run_pipeline이 data/raw/ 없이 지하철 샘플과 tmp_path만 사용하도록 격리."""
    features_out = tmp_path / "metro_features_operational_test.parquet"

    def _run_sample_features(**kwargs: Any):
        kwargs.setdefault(
            "subway_path", SAMPLES_DIR / "subway" / "subway_2023_sample.csv"
        )
        kwargs["output_path"] = features_out
        return real_run_feature_pipeline(**kwargs)

    monkeypatch.setattr(pipeline_mod, "run_feature_pipeline", _run_sample_features)
    return features_out


def test_load_config_and_helper_utilities(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """설정 로드(실제 config.yaml·누락 실패), _optimize_two_weights_rmse 수렴, 티어별 엄격 파싱, Champion 로더 방어를 검증합니다."""
    # 1) load_config: 미존재 파일 -> FileNotFoundError, 비매핑 YAML -> ValueError
    non_existent = tmp_path / "not_found.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(non_existent)

    bad_yaml = tmp_path / "list.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="매핑"):
        load_config(bad_yaml)

    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text("project:\n  seed: 2026\n", encoding="utf-8")
    assert load_config(custom_yaml).get("project", {}).get("seed") == 2026

    # 실제 운영 configs/config.yaml 로드 및 tier0 / tier1b 전체 모델 빌더 전파 검증
    prod_cfg = load_config()
    for tier_name in ("tier0", "tier1b"):
        lgb_cfg, rf_cfg, da_cfg_tier = _resolve_tier_configs(
            prod_cfg["model"], tier_name
        )
        lgb_model = _build_lgb_model(
            lgb_cfg, seed=42, section=f"model.{tier_name}.lightgbm"
        )
        rf_model = _build_rf_model(
            rf_cfg, seed=42, section=f"model.{tier_name}.random_forest"
        )
        da_parsed = _parse_da_cfg(da_cfg_tier, seed=42, is_tune=False)

        lgb_params = lgb_model.get_params()
        for key in (
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "max_depth",
            "min_child_samples",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "n_jobs",
        ):
            assert lgb_params[key] == pytest.approx(lgb_cfg[key])

        rf_params = rf_model.get_params()
        for key in (
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_samples",
            "n_jobs",
        ):
            assert rf_params[key] == pytest.approx(rf_cfg[key])

        for key in (
            "hidden_dim",
            "embedding_dim",
            "num_layers",
            "dropout",
            "lr",
            "weight_decay",
            "epochs",
            "batch_size",
        ):
            assert da_parsed[key] == pytest.approx(da_cfg_tier[key])
        assert da_parsed["seeds"] == tuple(int(s) for s in da_cfg_tier["seeds"])

    # RF max_depth=None(무제한 깊이) 허용 계약 검증
    t0_lgb_cfg, t0_rf_cfg, t0_da_cfg = _resolve_tier_configs(prod_cfg["model"], "tier0")
    rf_unlimited = _build_rf_model({**t0_rf_cfg, "max_depth": None}, seed=42)
    assert rf_unlimited.max_depth is None

    # 필수 섹션/하위 섹션/키 누락 시 하드코딩 폴백 없이 ValueError 발생 검증
    with pytest.raises(ValueError, match="model.tier0"):
        _resolve_tier_configs({}, "tier0")
    for sub_key in ("lightgbm", "random_forest", "day_ahead"):
        incomplete_tier = {
            k: v for k, v in prod_cfg["model"]["tier0"].items() if k != sub_key
        }
        with pytest.raises(ValueError, match=sub_key):
            _resolve_tier_configs({"tier0": incomplete_tier}, "tier0")
    with pytest.raises(ValueError, match="n_estimators"):
        _build_lgb_model(
            {k: v for k, v in t0_lgb_cfg.items() if k != "n_estimators"}, seed=42
        )
    with pytest.raises(ValueError, match="max_depth"):
        _build_rf_model(
            {k: v for k, v in t0_rf_cfg.items() if k != "max_depth"}, seed=42
        )
    with pytest.raises(ValueError, match="hidden_dim"):
        _parse_da_cfg(
            {k: v for k, v in t0_da_cfg.items() if k != "hidden_dim"},
            seed=42,
            is_tune=False,
        )

    # run_pipeline 수준의 엄격 설정 실패 경로 (project.seed, model, gap_days, DEFAULT_CONFIG_PATH 부재)
    with pytest.raises(ValueError, match="project.seed"):
        run_pipeline(step="train_eval", config_dict={})
    with pytest.raises(ValueError, match="'model'"):
        run_pipeline(step="train_eval", config_dict={"project": {"seed": 42}})
    with pytest.raises(ValueError, match="gap_days"):
        run_pipeline(
            step="train_eval", config_dict={"project": {"seed": 42}, "model": {}}
        )
    monkeypatch.setattr(
        pipeline_mod, "DEFAULT_CONFIG_PATH", tmp_path / "missing_default.yaml"
    )
    with pytest.raises(FileNotFoundError):
        run_pipeline(step="train_eval", config_dict=None)
    monkeypatch.undo()

    # 2) _optimize_two_weights_rmse 실제 최적 수렴 검증
    y = np.array([100.0, 200.0, 300.0, 400.0])
    w1, w2 = _optimize_two_weights_rmse(y, y + 80.0, y.copy())
    assert w1 + w2 == pytest.approx(1.0, abs=1e-6)
    assert w1 < 0.01 and w2 > 0.99

    w1_rev, w2_rev = _optimize_two_weights_rmse(y, y.copy(), y - 60.0)
    assert w1_rev > 0.99 and w2_rev < 0.01

    # 3) _parse_da_cfg tune vs final 분기 (tune_epochs / final_epochs 오버라이드 및 epochs 기본값)
    da_cfg = {
        **FAST_TEST_CONFIG["model"]["tier0"]["day_ahead"],
        "tune_epochs": 5,
        "final_epochs": 25,
        "seeds": [11, 22, 33],
    }
    tune_parsed = _parse_da_cfg(da_cfg, seed=7, is_tune=True)
    final_parsed = _parse_da_cfg(da_cfg, seed=7, is_tune=False)
    assert tune_parsed["epochs"] == 5 and tune_parsed["seeds"] == (7,)
    assert final_parsed["epochs"] == 25 and final_parsed["seeds"] == (11, 22, 33)

    da_cfg_epochs_only = {
        k: v for k, v in da_cfg.items() if k not in ("tune_epochs", "final_epochs")
    }
    da_cfg_epochs_only["epochs"] = 18
    assert _parse_da_cfg(da_cfg_epochs_only, seed=7, is_tune=True)["epochs"] == 18
    assert _parse_da_cfg(da_cfg_epochs_only, seed=7, is_tune=False)["epochs"] == 18

    # 4) _load_existing_champion_metrics: 미존재 / 손상 JSON / 레거시 포맷 / 2-Tier 포맷
    assert _load_existing_champion_metrics(tmp_path / "missing.json") is None
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not-valid-json", encoding="utf-8")
    assert _load_existing_champion_metrics(corrupt) is None

    legacy = tmp_path / "legacy_metrics.json"
    legacy.write_text(
        json.dumps({"models": {"accurate_track_ensemble": {"rmse": 88.5}}}),
        encoding="utf-8",
    )
    assert _load_existing_champion_metrics(legacy) == {"rmse": 88.5}

    v2_metrics = tmp_path / "v2_metrics.json"
    v2_metrics.write_text(
        json.dumps(
            {
                "primary_tier": "tier1b",
                "tiers": {"tier1b": {"accurate_track_ensemble": {"rmse": 42.0}}},
            }
        ),
        encoding="utf-8",
    )
    assert _load_existing_champion_metrics(v2_metrics) == {"rmse": 42.0}


def test_run_pipeline_preprocess_step(isolated_sample_pipeline: Path):
    """--step preprocess 실행 시 model 섹션 없는 최소 설정으로도 운영 피처(17컬럼, 기상·축제 배제)를 반환함을 검증."""
    res = run_pipeline(
        step="preprocess",
        config_dict={"project": {"seed": 42}},
        features_path=isolated_sample_pipeline,
    )
    df = res["df_features"]
    assert len(df) > 0
    assert df.columns == OPERATIONAL_MASTER_COLUMNS
    assert set(WEATHER_SHORT_FEATURES).isdisjoint(df.columns)
    assert set(FESTIVAL_FEATURES).isdisjoint(df.columns)


def test_run_pipeline_short_sample_trains_tier0_and_propagates_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_sample_pipeline: Path
):
    """단기 샘플 데이터에서 config.yaml 자동 로드, Tier 0 학습·영속화 및 config 파라미터 전파를 검증합니다."""
    custom_cfg: dict[str, Any] = {
        "project": {"seed": 42, "version": "0.2.1"},
        "model": {
            "gap_days": 84,
            "tier0": {
                "lightgbm": {
                    **FAST_TEST_CONFIG["model"]["tier0"]["lightgbm"],
                    "n_estimators": 11,
                    "num_leaves": 12,
                },
                "random_forest": {
                    **FAST_TEST_CONFIG["model"]["tier0"]["random_forest"],
                    "n_estimators": 7,
                    "max_depth": 5,
                },
                "day_ahead": {
                    **FAST_TEST_CONFIG["model"]["tier0"]["day_ahead"],
                    "hidden_dim": 12,
                    "embedding_dim": 6,
                    "num_layers": 1,
                    "dropout": 0.0,
                    "tune_epochs": 1,
                    "final_epochs": 2,
                    "seeds": [42, 43],
                },
            },
            "tier1b": FAST_TEST_CONFIG["model"]["tier1b"],
        },
    }
    yaml_cfg_path = tmp_path / "test_config.yaml"
    yaml_cfg_path.write_text(yaml.safe_dump(custom_cfg), encoding="utf-8")
    monkeypatch.setattr(pipeline_mod, "DEFAULT_CONFIG_PATH", yaml_cfg_path)

    out_dir = tmp_path / "artifacts_tier0_only"
    res = run_pipeline(
        step="all",
        config_dict=None,
        output_dir=out_dir,
        features_path=isolated_sample_pipeline,
    )

    assert res["feature_set"] == OPERATIONAL_FEATURE_SET
    assert res["primary_tier"] == "tier0"
    assert res["tier1b_available"] is False
    assert res["gap_days"] == 84
    assert res["promoted"] is True
    assert res["promotion_gate"]["decision"] == "auto_promote"

    # config.yaml 파라미터가 실제 모델·매니페스트에 전파되었는지 검증
    assert res["models"]["tier0"]["lgbm"].n_estimators == 11
    assert res["models"]["tier0"]["rf"].n_estimators == 7
    assert res["models"]["tier0"]["day_ahead"].arch_config["hidden_dim"] == 12
    assert len(res["models"]["tier0"]["day_ahead"].models) == 2

    ckpt_dir = out_dir / "checkpoints"
    paths = get_checkpoint_paths(ckpt_dir)
    for k in (
        "target_encoder",
        "profile_encoder",
        "tier0_lgbm",
        "tier0_rf",
        "tier0_day_ahead",
        "manifest",
    ):
        assert paths[k].exists() and paths[k].stat().st_size > 0
    assert not paths["tier1b_lgbm"].exists()

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["gap_days"] == 84
    assert manifest["model_version"].startswith("0.2.1-gapsafe84-")
    assert manifest["tiers"]["tier0"]["available"] is True
    assert manifest["tiers"]["tier0"]["selected_features"] == TIER0_FEATURES
    assert (
        manifest["tiers"]["tier0"]["hyperparameters"]["lightgbm"]["n_estimators"] == 11
    )
    assert manifest["tiers"]["tier1b"]["available"] is False

    eval_comp = json.loads(
        (out_dir / "eval_comparison.json").read_text(encoding="utf-8")
    )
    assert eval_comp["promotion_gate"]["decision"] == "auto_promote"
    assert eval_comp["challenger_diagnostics"]["tier0"] is not None
    assert eval_comp["challenger_diagnostics"]["tier1b"] is None
    assert (out_dir / "metrics.json").exists()


def test_run_pipeline_multiyear_trains_2tier_full_retrain_and_atomic_9files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """다개년 데이터(640일)에서 Tier 1b+Tier 0 동시 학습, 전체 기간 재학습 및 9파일 원자적 교체를 검증합니다."""
    df_multi = make_synthetic_operational_df(
        date(2023, 1, 1), days=640, stations=(101, 102)
    )
    feat_path = tmp_path / "metro_features_operational.parquet"
    df_multi.write_parquet(feat_path)

    out_dir = tmp_path / "artifacts_2tier"
    res = run_pipeline(
        step="train_eval",
        config_dict=FAST_TEST_CONFIG,
        output_dir=out_dir,
        features_path=feat_path,
    )

    assert res["primary_tier"] == "tier1b"
    assert res["tier1b_available"] is True
    assert res["promoted"] is True

    # Tier 0 vs Tier 1b 별도 하이퍼파라미터 격리 전파 검증 (트리 + 신경망 구조·시드)
    assert res["models"]["tier0"]["lgbm"].n_estimators == 12
    assert res["models"]["tier1b"]["lgbm"].n_estimators == 17
    assert res["models"]["tier0"]["lgbm"].learning_rate == pytest.approx(0.1)
    assert res["models"]["tier1b"]["lgbm"].learning_rate == pytest.approx(0.08)
    assert res["models"]["tier0"]["rf"].n_estimators == 8
    assert res["models"]["tier1b"]["rf"].n_estimators == 11
    assert res["models"]["tier0"]["rf"].max_depth == 5
    assert res["models"]["tier1b"]["rf"].max_depth == 8
    assert res["models"]["tier0"]["day_ahead"].arch_config["hidden_dim"] == 12
    assert res["models"]["tier1b"]["day_ahead"].arch_config["hidden_dim"] == 16
    assert res["models"]["tier0"]["day_ahead"].arch_config["embedding_dim"] == 6
    assert res["models"]["tier1b"]["day_ahead"].arch_config["embedding_dim"] == 8
    assert res["models"]["tier0"]["day_ahead"].arch_config["num_layers"] == 1
    assert res["models"]["tier1b"]["day_ahead"].arch_config["num_layers"] == 2
    assert res["models"]["tier0"]["day_ahead"].arch_config["dropout"] == pytest.approx(
        0.0
    )
    assert res["models"]["tier1b"]["day_ahead"].arch_config["dropout"] == pytest.approx(
        0.1
    )
    assert len(res["models"]["tier0"]["day_ahead"].models) == 1
    assert len(res["models"]["tier1b"]["day_ahead"].models) == 2

    ckpt_dir = out_dir / "checkpoints"
    paths = get_checkpoint_paths(ckpt_dir)
    for k in paths:
        assert paths[k].exists() and paths[k].stat().st_size > 0, f"누락: {k}"

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["gap_days"] == GAP_DAYS
    assert manifest["primary_tier"] == "tier1b"
    # 날짜 미지정 시 전체 수집 기간 재학습 검증
    assert manifest["train_row_count"] == len(df_multi)
    assert (
        manifest["train_date_range"]["min_date"] == df_multi["date"].min().isoformat()
    )
    assert (
        manifest["train_date_range"]["max_date"] == df_multi["date"].max().isoformat()
    )
    assert manifest["tiers"]["tier1b"]["available"] is True
    assert manifest["tiers"]["tier1b"]["selected_features"] == TIER1B_FEATURES
    assert (
        manifest["tiers"]["tier1b"]["hyperparameters"]
        == FAST_TEST_CONFIG["model"]["tier1b"]
    )
    assert manifest["tiers"]["tier0"]["available"] is True
    assert (
        manifest["tiers"]["tier0"]["hyperparameters"]
        == FAST_TEST_CONFIG["model"]["tier0"]
    )

    eval_comp = json.loads(
        (out_dir / "eval_comparison.json").read_text(encoding="utf-8")
    )
    assert eval_comp["challenger_diagnostics"]["tier0"] is not None
    assert eval_comp["challenger_diagnostics"]["tier1b"] is not None

    metrics_saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "tier0" in metrics_saved["tiers"] and "tier1b" in metrics_saved["tiers"]
    assert metrics_saved["models"] == metrics_saved["tiers"]["tier1b"]

    # 2-Tier 9개 파일 원자적 교체 순서(model_manifest.json 최후 커밋) 및 Tier 1b 저장 실패 롤백 검증
    active_ckpt_dir = resolve_checkpoint_dir(ckpt_dir)
    stn_enc = StationTargetEncoder.load_mapping(paths["target_encoder"])
    prof_enc = StationProfileEncoder.load_mapping(paths["profile_encoder"])
    replaced_targets: list[str] = []
    real_replace = pipeline_mod.os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replaced_targets.append(Path(dst).name)
        real_replace(src, dst)

    monkeypatch.setattr(pipeline_mod.os, "replace", _spy_replace)
    _save_checkpoints_atomic(
        ckpt_dir=active_ckpt_dir,
        target_encoder=stn_enc,
        profile_encoder=prof_enc,
        tier0_lgb=res["models"]["tier0"]["lgbm"],
        tier0_rf=res["models"]["tier0"]["rf"],
        tier0_da=res["models"]["tier0"]["day_ahead"],
        manifest_payload=manifest,
        tier1b_lgb=res["models"]["tier1b"]["lgbm"],
        tier1b_rf=res["models"]["tier1b"]["rf"],
        tier1b_da=res["models"]["tier1b"]["day_ahead"],
    )
    assert len(replaced_targets) == 9
    assert replaced_targets[-1] == "model_manifest.json"
    monkeypatch.undo()

    orig_bytes = {k: paths[k].read_bytes() for k in paths}

    class _FailingTier1bDA:
        def save(self, path: Path | str) -> None:
            raise OSError("simulated tier1b save failure")

    with pytest.raises(OSError, match="simulated tier1b save failure"):
        _save_checkpoints_atomic(
            ckpt_dir=active_ckpt_dir,
            target_encoder=stn_enc,
            profile_encoder=prof_enc,
            tier0_lgb=res["models"]["tier0"]["lgbm"],
            tier0_rf=res["models"]["tier0"]["rf"],
            tier0_da=res["models"]["tier0"]["day_ahead"],
            manifest_payload=manifest,
            tier1b_lgb=res["models"]["tier1b"]["lgbm"],
            tier1b_rf=res["models"]["tier1b"]["rf"],
            tier1b_da=_FailingTier1bDA(),  # type: ignore[arg-type]
        )
    for k, b in orig_bytes.items():
        assert paths[k].read_bytes() == b
    assert list(active_ckpt_dir.glob("*.tmp*")) == []


def test_run_pipeline_promotion_gate_all_enforcement_branches(
    tmp_path: Path, isolated_sample_pipeline: Path
):
    """승격 게이트의 hard_reject/gray_zone 보존, 커스텀 악화 상한 전파, auto_promote 교체 및 enforce=False 동작을 검증합니다."""
    gate_cfg = {
        **FAST_TEST_CONFIG,
        "model": {
            **FAST_TEST_CONFIG["model"],
            "tier0": {
                **FAST_TEST_CONFIG["model"]["tier0"],
                "day_ahead": {
                    **FAST_TEST_CONFIG["model"]["tier0"]["day_ahead"],
                    "tune_epochs": 1,
                    "final_epochs": 1,
                },
            },
        },
    }
    out_dir = tmp_path / "gate_test"
    run_pipeline(
        step="all",
        config_dict=gate_cfg,
        output_dir=out_dir,
        features_path=isolated_sample_pipeline,
    )
    ckpt_dir = out_dir / "checkpoints"
    manifest_path = get_checkpoint_paths(ckpt_dir)["manifest"]
    metrics_path = out_dir / "metrics.json"
    eval_comp_path = out_dir / "eval_comparison.json"

    base_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    actual_rmse = float(base_metrics["models"]["accurate_track_ensemble"]["rmse"])
    actual_peak = float(base_metrics["models"]["accurate_track_ensemble"]["peak_mae"])

    def _set_champion_metrics(rmse_val: float, peak_val: float) -> bytes:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        data["tiers"]["tier0"]["accurate_track_ensemble"]["rmse"] = rmse_val
        data["tiers"]["tier0"]["accurate_track_ensemble"]["peak_mae"] = peak_val
        data["models"]["accurate_track_ensemble"]["rmse"] = rmse_val
        data["models"]["accurate_track_ensemble"]["peak_mae"] = peak_val
        metrics_path.write_text(json.dumps(data), encoding="utf-8")
        return metrics_path.read_bytes()

    # 1) enforce=True + hard_reject (기본 상한 1.02 초과) -> 체크포인트·metrics.json 보존, eval_comparison.json 갱신
    orig_manifest = manifest_path.read_bytes()
    orig_metrics = _set_champion_metrics(actual_rmse / 1.05, actual_peak + 50.0)
    res_rej = run_pipeline(
        step="train_eval",
        config_dict=gate_cfg,
        output_dir=out_dir,
        features_path=isolated_sample_pipeline,
        enforce_promotion_gate=True,
    )
    assert res_rej["promotion_gate"]["decision"] == "hard_reject"
    assert res_rej["promoted"] is False
    assert res_rej["checkpoint_paths"] == {}
    assert manifest_path.read_bytes() == orig_manifest
    assert metrics_path.read_bytes() == orig_metrics
    assert (
        json.loads(eval_comp_path.read_text(encoding="utf-8"))["promotion_gate"][
            "decision"
        ]
        == "hard_reject"
    )

    # 2) 커스텀 promotion_gate.max_rmse_degradation_ratio=1.10 전파 -> 동일 지표가 gray_zone으로 판정·보존
    relaxed_cfg = {
        **gate_cfg,
        "promotion_gate": {"max_rmse_degradation_ratio": 1.10},
    }
    res_gz = run_pipeline(
        step="train_eval",
        config_dict=relaxed_cfg,
        output_dir=out_dir,
        features_path=isolated_sample_pipeline,
        enforce_promotion_gate=True,
    )
    assert res_gz["promotion_gate"]["decision"] == "gray_zone"
    assert res_gz["promoted"] is False
    assert res_gz["checkpoint_paths"] == {}
    assert manifest_path.read_bytes() == orig_manifest
    assert metrics_path.read_bytes() == orig_metrics

    # 3) enforce=True + auto_promote (RMSE·Peak MAE 모두 개선) -> 체크포인트·metrics.json 교체
    _set_champion_metrics(actual_rmse + 500.0, actual_peak + 500.0)
    res_auto = run_pipeline(
        step="train_eval",
        config_dict=gate_cfg,
        output_dir=out_dir,
        features_path=isolated_sample_pipeline,
        enforce_promotion_gate=True,
    )
    assert res_auto["promotion_gate"]["decision"] == "auto_promote"
    assert res_auto["promoted"] is True
    assert "manifest" in res_auto["checkpoint_paths"]
    assert (
        json.loads(metrics_path.read_text(encoding="utf-8"))["model_version"]
        == res_auto["model_version"]
    )

    # 4) enforce=False(기본값) + hard_reject -> 게이트 경고만 기록하고 체크포인트 교체
    _set_champion_metrics(0.01, 0.01)
    res_force = run_pipeline(
        step="train_eval",
        config_dict=gate_cfg,
        output_dir=out_dir,
        features_path=isolated_sample_pipeline,
        enforce_promotion_gate=False,
    )
    assert res_force["promotion_gate"]["decision"] == "hard_reject"
    assert res_force["promoted"] is True
    assert "manifest" in res_force["checkpoint_paths"]


def test_run_pipeline_custom_date_range_and_holdout_isolation(tmp_path: Path):
    """사용자 지정 날짜 범위 학습 시 1년 종료일 계산, 실제 홀드아웃 타깃 오염 격리 및 실패 경로를 검증합니다."""
    # 2023-06-01 ~ 2026-06-05 (1101일, 1개 역)
    df_3y = make_synthetic_operational_df(date(2023, 6, 1), days=1101, stations=(101,))
    feat_path = tmp_path / "features_3y.parquet"
    df_3y.write_parquet(feat_path)

    # 홀드아웃 테스트 구간(2025-06-01~) 타깃을 극단 오염시킨 동일 데이터
    df_3y_polluted = df_3y.with_columns(
        pl.when(pl.col("date") >= date(2025, 6, 1))
        .then(pl.col("accumulated_passengers") + 1_000_000.0)
        .otherwise(pl.col("accumulated_passengers"))
        .cast(pl.Float32)
        .alias("accumulated_passengers")
    )
    polluted_feat_path = tmp_path / "features_3y_polluted.parquet"
    df_3y_polluted.write_parquet(polluted_feat_path)

    fast_1ep = {
        **FAST_TEST_CONFIG,
        "model": {
            **FAST_TEST_CONFIG["model"],
            "tier0": {
                **FAST_TEST_CONFIG["model"]["tier0"],
                "day_ahead": {
                    **FAST_TEST_CONFIG["model"]["tier0"]["day_ahead"],
                    "tune_epochs": 1,
                    "final_epochs": 1,
                },
            },
            "tier1b": {
                **FAST_TEST_CONFIG["model"]["tier1b"],
                "day_ahead": {
                    **FAST_TEST_CONFIG["model"]["tier1b"]["day_ahead"],
                    "tune_epochs": 1,
                    "final_epochs": 1,
                    "seeds": [42],
                },
            },
        },
    }
    out_clean = tmp_path / "custom_range_clean"
    res_clean = run_pipeline(
        step="train_eval",
        config_dict=fast_1ep,
        output_dir=out_clean,
        features_path=feat_path,
        train_start="2023-06-01",  # 자동 종료일: 2024-05-31
        val_start="2024-06-01",  # 자동 종료일: 2025-05-31
        test_start="2025-06-01",  # 자동 종료일: 2026-05-31
    )
    out_polluted = tmp_path / "custom_range_polluted"
    res_polluted = run_pipeline(
        step="train_eval",
        config_dict=fast_1ep,
        output_dir=out_polluted,
        features_path=polluted_feat_path,
        train_start="2023-06-01",
        val_start="2024-06-01",
        test_start="2025-06-01",
    )
    manifest = json.loads(
        get_checkpoint_paths(out_clean / "checkpoints")["manifest"].read_text(
            encoding="utf-8"
        )
    )
    expected_ho_train_rows = len(
        df_3y.filter(
            (pl.col("date") >= date(2023, 6, 1)) & (pl.col("date") <= date(2025, 5, 31))
        )
    )
    # custom_range_used=True이므로 전체 기간 재학습이 생략되고 ho_train(<= 2025-05-31)만 배포에 사용됨
    assert manifest["train_row_count"] == expected_ho_train_rows
    assert manifest["train_date_range"]["min_date"] == "2023-06-01"
    assert manifest["train_date_range"]["max_date"] == "2025-05-31"
    assert res_clean["promoted"] is True

    # 실제 홀드아웃 격리 검증: 테스트 타깃 +100만 오염에도 배포 인코더·가중치·LGB 예측이 완전 불변
    clean_paths = get_checkpoint_paths(out_clean / "checkpoints")
    polluted_paths = get_checkpoint_paths(out_polluted / "checkpoints")
    assert StationTargetEncoder.load_mapping(
        clean_paths["target_encoder"]
    ).global_mean == pytest.approx(
        StationTargetEncoder.load_mapping(polluted_paths["target_encoder"]).global_mean,
        rel=1e-6,
    )
    assert StationProfileEncoder.load_mapping(
        clean_paths["profile_encoder"]
    ).global_mean == pytest.approx(
        StationProfileEncoder.load_mapping(
            polluted_paths["profile_encoder"]
        ).global_mean,
        rel=1e-6,
    )
    assert res_clean["tier0_weights"] == res_polluted["tier0_weights"]

    # test_start=None 분기: ho_train == tr_raw(<= 2024-05-31)로 배포 학습
    out_no_test = tmp_path / "custom_no_test"
    run_pipeline(
        step="train_eval",
        config_dict=fast_1ep,
        output_dir=out_no_test,
        features_path=feat_path,
        train_start="2023-06-01",
        val_start="2024-06-01",
    )
    manifest_no_test = json.loads(
        get_checkpoint_paths(out_no_test / "checkpoints")["manifest"].read_text(
            encoding="utf-8"
        )
    )
    assert manifest_no_test["train_date_range"]["max_date"] == "2024-05-31"

    # 실패 경로: 빈 Train/Val 구간, 빈 Test 구간, 비-1년 명시 종료일
    with pytest.raises(ValueError, match="데이터가 없습니다"):
        run_pipeline(
            step="train_eval",
            config_dict=fast_1ep,
            output_dir=tmp_path / "empty_range",
            features_path=feat_path,
            train_start="2020-06-01",
            val_start="2021-06-01",
        )
    with pytest.raises(ValueError, match="사용자 지정 Test 날짜 범위"):
        run_pipeline(
            step="train_eval",
            config_dict=fast_1ep,
            output_dir=tmp_path / "empty_test_range",
            features_path=feat_path,
            train_start="2023-06-01",
            val_start="2024-06-01",
            test_start="2027-06-01",
        )
    with pytest.raises(ValueError):
        run_pipeline(
            step="train_eval",
            config_dict=fast_1ep,
            output_dir=tmp_path / "bad_interval",
            features_path=feat_path,
            train_start="2023-06-01",
            train_end="2023-08-31",
            val_start="2024-06-01",
        )


def test_run_pipeline_tier1b_value_error_falls_back_to_tier0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Tier 1b 학습 중 ValueError 발생 시 파이프라인이 중단되지 않고 Tier 0 폴백 전용으로 전환되는지 검증합니다."""
    df_multi = make_synthetic_operational_df(
        date(2023, 1, 1), days=500, stations=(101,)
    )
    feat_path = tmp_path / "multi_fallback.parquet"
    df_multi.write_parquet(feat_path)

    real_fit_da = pipeline_mod.fit_day_ahead_bundle

    def _fail_tier1b_only(*args: Any, **kwargs: Any):
        if kwargs.get("mode") == "gap77_yoy":
            raise ValueError("simulated insufficient tier1b encoder window")
        return real_fit_da(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "fit_day_ahead_bundle", _fail_tier1b_only)
    out_dir = tmp_path / "fallback_out"
    res = run_pipeline(
        step="train_eval",
        config_dict=FAST_TEST_CONFIG,
        output_dir=out_dir,
        features_path=feat_path,
    )
    assert res["tier1b_available"] is False
    assert res["primary_tier"] == "tier0"
    assert not get_checkpoint_paths(out_dir / "checkpoints")["tier1b_lgbm"].exists()


def test_apply_split_encoders_prevents_eval_leakage():
    """학습/평가 분할 시 타깃·프로파일 인코더가 평가셋 이상치에 오염되지 않고 eval_df=None도 지원함을 검증합니다."""
    train_rows = [
        {
            "station_id": 119,
            "date": date(2023, 6, 1 + d),
            "datetime": datetime(2023, 6, 1 + d, h),
            "hour": h,
            "is_holiday": False,
            "accumulated_passengers": 100.0 + 10.0 * d + (5.0 if h == 18 else 0.0),
            "station_target_encoded": 99999.0,
        }
        for d in range(6)
        for h in (8, 18)
    ]
    eval_rows = [
        {
            "station_id": 119,
            "date": date(2023, 6, 10),
            "datetime": datetime(2023, 6, 10, h),
            "hour": h,
            "is_holiday": False,
            "accumulated_passengers": 500_000.0,
            "station_target_encoded": 99999.0,
        }
        for h in (8, 18)
    ]
    train_df = pl.DataFrame(train_rows)
    eval_df = pl.DataFrame(eval_rows)
    expected_mean = float(train_df["accumulated_passengers"].mean())

    tr_enc, ev_enc, stn_enc, prof_enc = _apply_split_encoders(
        train_df, eval_df, seed=42
    )
    assert ev_enc is not None
    assert stn_enc.global_mean == pytest.approx(expected_mean, rel=1e-4)
    assert prof_enc.global_mean == pytest.approx(expected_mean, rel=1e-4)
    assert (tr_enc["station_target_encoded"] < 200.0).all()
    assert (ev_enc["station_target_encoded"] < 200.0).all()
    assert (ev_enc["profile_stn_daytype_hour"] < 200.0).all()
    assert (ev_enc["profile_stn_weekday_hour"] < 200.0).all()

    # eval_df=None 전체 재학습 경로 (기존 오염값 99999.0 덮어쓰기 및 프로파일 생성 확인)
    tr_only, ev_none, _, _ = _apply_split_encoders(train_df, None, seed=42)
    assert ev_none is None and len(tr_only) == len(train_df)
    assert (tr_only["station_target_encoded"] < 200.0).all()
    assert (tr_only["profile_stn_daytype_hour"] < 200.0).all()
    assert (tr_only["profile_stn_weekday_hour"] < 200.0).all()


def test_save_checkpoints_atomic_commits_manifest_last_and_cleans_up_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Tier 0 체크포인트(6파일) 원자적 교체 시 model_manifest.json 최후 커밋, 스테이징 및 os.replace 실패 롤백을 검증합니다."""

    class _DummyEncoder:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save_mapping(self, path: Path | str) -> None:
            Path(path).write_text(f"enc:{self.tag}", encoding="utf-8")

    class _DummyBooster:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save_model(self, path: str) -> None:
            Path(path).write_text(f"lgb:{self.tag}", encoding="utf-8")

    class _DummyLGB:
        def __init__(self, tag: str) -> None:
            self.booster_ = _DummyBooster(tag)

    class _DummyDA:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save(self, path: Path | str) -> None:
            Path(path).write_text(f"da:{self.tag}", encoding="utf-8")

    ckpt_dir = tmp_path / "atomic_out" / "checkpoints"
    paths = get_checkpoint_paths(ckpt_dir)
    manifest_payload = {"model_version": "0.2.0-atomic-test", "tiers": {}}

    replaced_targets: list[str] = []
    real_replace = pipeline_mod.os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replaced_targets.append(Path(dst).name)
        real_replace(src, dst)

    monkeypatch.setattr(pipeline_mod.os, "replace", _spy_replace)
    _save_checkpoints_atomic(
        ckpt_dir=ckpt_dir,
        target_encoder=_DummyEncoder("t1"),  # type: ignore[arg-type]
        profile_encoder=_DummyEncoder("p1"),  # type: ignore[arg-type]
        tier0_lgb=_DummyLGB("v1"),
        tier0_rf={"rf": "v1"},
        tier0_da=_DummyDA("v1"),  # type: ignore[arg-type]
        manifest_payload=manifest_payload,
    )
    assert len(replaced_targets) == 6
    assert replaced_targets[-1] == "model_manifest.json"
    monkeypatch.undo()

    existing_keys = [
        "target_encoder",
        "profile_encoder",
        "tier0_lgbm",
        "tier0_rf",
        "tier0_day_ahead",
        "manifest",
    ]
    orig_bytes = {k: paths[k].read_bytes() for k in existing_keys}

    # 1) 스테이징 단계 실패 시 기존 6개 파일 불변 및 임시 파일 정리
    class _FailingProfEncoder:
        def save_mapping(self, path: Path | str) -> None:
            raise OSError("simulated staging failure")

    with pytest.raises(OSError, match="simulated staging failure"):
        _save_checkpoints_atomic(
            ckpt_dir=ckpt_dir,
            target_encoder=_DummyEncoder("t2"),  # type: ignore[arg-type]
            profile_encoder=_FailingProfEncoder(),  # type: ignore[arg-type]
            tier0_lgb=_DummyLGB("v2"),
            tier0_rf={"rf": "v2"},
            tier0_da=_DummyDA("v2"),  # type: ignore[arg-type]
            manifest_payload={"model_version": "broken"},
        )
    for k, b in orig_bytes.items():
        assert paths[k].read_bytes() == b
    assert list(ckpt_dir.glob("*.tmp*")) == []

    # 2) os.replace 커밋 중 실패 시 미커밋 임시 파일 전량 정리 및 manifest 미교체 검증
    def _fail_on_manifest_replace(src: Any, dst: Any) -> None:
        if Path(dst).name == "model_manifest.json":
            raise OSError("simulated replace failure")
        real_replace(src, dst)

    monkeypatch.setattr(pipeline_mod.os, "replace", _fail_on_manifest_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        _save_checkpoints_atomic(
            ckpt_dir=ckpt_dir,
            target_encoder=_DummyEncoder("t3"),  # type: ignore[arg-type]
            profile_encoder=_DummyEncoder("p3"),  # type: ignore[arg-type]
            tier0_lgb=_DummyLGB("v3"),
            tier0_rf={"rf": "v3"},
            tier0_da=_DummyDA("v3"),  # type: ignore[arg-type]
            manifest_payload={"model_version": "uncommitted"},
        )
    assert paths["manifest"].read_bytes() == orig_bytes["manifest"]
    assert list(ckpt_dir.glob("*.tmp*")) == []


def test_run_pipeline_invalid_arguments():
    """잘못된 모드·단계·날짜 인자에 대한 즉시 ValueError 실패 경로를 검증합니다."""
    with pytest.raises(ValueError, match="지원하지 않는 파이프라인 모드"):
        run_pipeline(mode="invalid")
    with pytest.raises(ValueError, match="지원하지 않는 파이프라인 단계"):
        run_pipeline(step="invalid")
    with pytest.raises(ValueError, match="train_start"):
        run_pipeline(train_end="2024-05-31")
    with pytest.raises(ValueError, match="val_start"):
        run_pipeline(val_end="2025-05-31")
    with pytest.raises(ValueError, match="test_start"):
        run_pipeline(test_end="2026-05-31")
    with pytest.raises(ValueError, match="train_start와 val_start가 모두"):
        run_pipeline(train_start="2023-06-01")


def test_run_pipeline_predict_mode_and_cli_subcommand_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """mode='predict' 위임과 CLI main의 train/predict/암묵적 train 디스패치를 검증합니다."""
    # 1) run_pipeline(mode="predict") -> run_batch_inference 위임 (output_dir -> predictions.parquet 변환)
    predict_captured: dict[str, Any] = {}

    def fake_batch_inference(**kwargs: Any) -> dict[str, Any]:
        predict_captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(pipeline_mod, "run_batch_inference", fake_batch_inference)
    pred_res = run_pipeline(
        mode="predict",
        config_dict={"project": {"seed": 77}},
        output_dir=tmp_path / "pred_out",
        days=5,
        track="fast",
        tier="tier0",
    )
    assert pred_res["status"] == "ok"
    assert (
        predict_captured["output_path"] == tmp_path / "pred_out" / "predictions.parquet"
    )
    assert predict_captured["seed"] == 77
    assert predict_captured["days"] == 5
    assert predict_captured["tier"] == "tier0"

    # 2) CLI main 디스패치 (predict / 명시 train / 빈 argv / 플래그만 지정)
    captured: list[dict[str, Any]] = []

    def fake_run_pipeline(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(pipeline_mod, "run_pipeline", fake_run_pipeline)
    cfg_path = tmp_path / "cli.yaml"
    cfg_path.write_text(
        "project:\n  seed: 99\npipeline:\n  step: train_eval\n", encoding="utf-8"
    )

    main(
        [
            "predict",
            "--days",
            "7",
            "--track",
            "fast",
            "--tier",
            "tier0",
            "--history-path",
            str(tmp_path / "hist.parquet"),
        ]
    )
    assert captured[-1]["mode"] == "predict"
    assert captured[-1]["days"] == 7
    assert captured[-1]["tier"] == "tier0"
    assert captured[-1]["history_path"] == str(tmp_path / "hist.parquet")

    main(["train", "--config", str(cfg_path), "--enforce-promotion-gate"])
    assert captured[-1]["mode"] == "train"
    assert captured[-1]["step"] == "train_eval"
    assert captured[-1]["enforce_promotion_gate"] is True
    assert captured[-1]["config_dict"]["project"]["seed"] == 99

    main(["--config", str(cfg_path), "--step", "preprocess"])
    assert captured[-1]["mode"] == "train"
    assert captured[-1]["step"] == "preprocess"

    main([])
    assert captured[-1]["mode"] == "train"
    assert captured[-1]["step"] == "all"
    assert captured[-1]["config_dict"]["project"]["seed"] == 42

    with pytest.raises(FileNotFoundError):
        main(["train", "--config", str(tmp_path / "missing_cli.yaml")])

    with pytest.raises(SystemExit):
        main(["predict", "--end-date", "2025-01-05", "--days", "3"])
