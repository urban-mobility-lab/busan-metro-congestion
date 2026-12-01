"""MLOps 오케스트레이션 DAG, 3단계 상태 머신, Champion 동일 구간 재평가,
Staging 원자적 승격, CLI 및 GitHub Actions 워크플로우 계약 단위 테스트.

모든 테스트는 외부 OpenAPI·Ollama·GitHub 실호출 없이 오프라인 모킹과
합성 데이터·Git 추적 참조 데이터(`data/reference/`)만 사용한다.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import polars as pl
import pytest
import requests
import yaml

import scripts.run_ops_pipeline as ops_cli
from busan_metro_congestion.config import PROJECT_ROOT
from busan_metro_congestion.modeling.predict import (
    ACTIVE_CHECKPOINT_POINTER,
    allocate_run_dir,
    atomic_write_json,
    get_checkpoint_paths,
    load_inference_artifacts,
    resolve_checkpoint_dir,
    run_batch_inference,
)
from busan_metro_congestion.ops.agent import OpsAgentSupervisor
from busan_metro_congestion.ops.orchestrator import (
    OPS_STATE_BLOCKED,
    OPS_STATE_DEGRADED,
    OPS_STATE_NORMAL,
    OpsConfig,
    OpsOrchestrator,
    OpsStateStore,
    _is_transient_error,
    promote_staged_checkpoints,
)
from busan_metro_congestion.ops.reporter import OpsReporter
from busan_metro_congestion.preprocess.gap_safe import TARGET_COL
from busan_metro_congestion.run_pipeline import run_pipeline
from tests.test_gap_safe_models import make_synthetic_operational_df
from tests.test_ops_agent import ScriptedAgentBackend, _tool_msg
from tests.test_run_pipeline import FAST_TEST_CONFIG


class _DummyLock:
    """GPU 락 획득·해제 순서를 기록하는 오프라인 테스트 더블."""

    def __init__(self, events: list[str]) -> None:
        self._events = events

    def __enter__(self) -> _DummyLock:
        self._events.append("lock_enter")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._events.append("lock_exit")


def _make_ops_config(tmp_path: Path, *, with_features: bool = False) -> OpsConfig:
    ops_dir = tmp_path / "ops"
    ckpt_dir = tmp_path / "baseline" / "checkpoints"
    stg_dir = tmp_path / "baseline" / "checkpoints_staging"
    features_path = tmp_path / "features" / "metro_features_operational.parquet"
    stn_master = tmp_path / "ref" / "station_master.parquet"
    cal_master = tmp_path / "ref" / "calendar_master.parquet"
    stn_master.parent.mkdir(parents=True, exist_ok=True)

    pl.DataFrame(
        {
            "station_id": pl.Series([101, 102], dtype=pl.Int64),
            "station_name": ["서면", "해운대"],
            "line_num": pl.Series([1, 2], dtype=pl.Int8),
        }
    ).write_parquet(stn_master)

    dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(400)]
    pl.DataFrame({"date": pl.Series(dates, dtype=pl.Date)}).write_parquet(cal_master)

    if with_features:
        features_path.parent.mkdir(parents=True, exist_ok=True)
        df = make_synthetic_operational_df(
            date(2026, 10, 1), days=10, stations=(101, 102)
        )
        df.write_parquet(features_path)

    return OpsConfig(
        ops_dir=ops_dir,
        checkpoint_dir=ckpt_dir,
        staging_dir=stg_dir,
        metrics_path=tmp_path / "baseline" / "metrics.json",
        eval_comparison_path=tmp_path / "baseline" / "eval_comparison.json",
        features_path=features_path,
        predictions_path=tmp_path / "predictions" / "predictions.parquet",
        predict_manifest_path=tmp_path / "predictions" / "inference_manifest.json",
        predict_archive_dir=tmp_path / "predictions" / "history",
        station_master_path=stn_master,
        calendar_master_path=cal_master,
        gpu_lock_path=tmp_path / ".gpu.lock",
    )


def _create_fake_staging(
    staging_dir: Path,
    *,
    model_version: str = "0.2.0-challenger",
    hard_guardrail_passed: bool = True,
    gate_decision: str = "gray_zone",
) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    paths = get_checkpoint_paths(staging_dir)
    files_meta: dict[str, Any] = {}
    for key in (
        "target_encoder",
        "profile_encoder",
        "tier0_lgbm",
        "tier0_rf",
        "tier0_day_ahead",
        "manifest",
    ):
        p = paths[key]
        content = (
            json.dumps({"model_version": model_version}).encode("utf-8")
            if key == "manifest"
            else f"payload-{key}-{model_version}".encode("utf-8")
        )
        p.write_bytes(content)
        files_meta[key] = {
            "filename": p.name,
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    return atomic_write_json(
        {
            "model_version": model_version,
            "hard_guardrail_passed": hard_guardrail_passed,
            "gate_decision": gate_decision,
            "files": files_meta,
            "metrics": {
                "model_version": model_version,
                "models": {"accurate_track_ensemble": {"rmse": 95.0}},
            },
        },
        staging_dir / "staging_manifest.json",
    )


def test_promote_staged_checkpoints_integrity_and_guardrails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    metrics_path = tmp_path / "metrics.json"
    stg_dir = tmp_path / "staging"

    # 1) 정상 gray_zone + SHA-256 일치 -> 원자적 승격(model_manifest.json 최후 커밋) 및 staging_manifest 제거
    _create_fake_staging(stg_dir, model_version="0.2.0-gz-pass")
    replaced_order: list[str] = []
    real_replace = os.replace

    def _tracking_replace(src: Any, dst: Any) -> None:
        replaced_order.append(Path(dst).name)
        real_replace(src, dst)

    with patch("os.replace", side_effect=_tracking_replace):
        res = promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
            run_date=date(2026, 12, 2),
        )
    assert res["promoted"] is True
    assert res["run_date"] == "2026-12-02"
    assert res["run_index"] == 1
    assert Path(res["checkpoint_dir"]) == ckpt_dir / "2026-12-02" / "run_001"
    # 체크포인트 파일 중 model_manifest.json이 마지막에 커밋된 뒤 active_checkpoint.json 포인터가 원자 교체됨을 검증
    ckpt_replaces = [
        n
        for n in replaced_order
        if n not in ("metrics.json", ACTIVE_CHECKPOINT_POINTER)
    ]
    assert ckpt_replaces[-1] == "model_manifest.json"
    assert replaced_order.index("model_manifest.json") < replaced_order.index(
        ACTIVE_CHECKPOINT_POINTER
    )
    assert (
        json.loads(
            get_checkpoint_paths(ckpt_dir)["manifest"].read_text(encoding="utf-8")
        )["model_version"]
        == "0.2.0-gz-pass"
    )
    assert (
        json.loads(metrics_path.read_text(encoding="utf-8"))["model_version"]
        == "0.2.0-gz-pass"
    )
    assert not (stg_dir / "staging_manifest.json").exists()

    # 1-b) 승격 완료 후 재승격 시도 -> staging_manifest 부재로 FileNotFoundError
    with pytest.raises(FileNotFoundError, match="스테이징 매니페스트"):
        promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
        )

    # 2) hard_guardrail_passed=False -> PermissionError, 기존 Champion 100% 보존
    _create_fake_staging(
        stg_dir, model_version="0.2.0-bad", hard_guardrail_passed=False
    )
    with pytest.raises(PermissionError, match="하드 가드레일"):
        promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
        )
    assert (
        json.loads(
            get_checkpoint_paths(ckpt_dir)["manifest"].read_text(encoding="utf-8")
        )["model_version"]
        == "0.2.0-gz-pass"
    )

    # 2-b) gate_decision != "gray_zone" -> PermissionError
    _create_fake_staging(
        stg_dir,
        model_version="0.2.0-hard-rej",
        hard_guardrail_passed=True,
        gate_decision="hard_reject",
    )
    with pytest.raises(PermissionError, match="gray_zone"):
        promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
        )

    # 3) 스테이징 파일 변조(SHA-256 불일치) -> ValueError, 기존 Champion 보존
    _create_fake_staging(stg_dir, model_version="0.2.0-tampered")
    (stg_dir / "tier0_lgbm.txt").write_bytes(b"corrupted-bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
        )
    assert (
        json.loads(
            get_checkpoint_paths(ckpt_dir)["manifest"].read_text(encoding="utf-8")
        )["model_version"]
        == "0.2.0-gz-pass"
    )

    # 4) 스테이징 실제 파일 누락 -> FileNotFoundError
    _create_fake_staging(stg_dir, model_version="0.2.0-missing-file")
    (stg_dir / "tier0_rf.joblib").unlink()
    with pytest.raises(FileNotFoundError, match="누락"):
        promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
        )

    # 5) 매니페스트 files 스키마 오류(manifest 키 누락 / 알 수 없는 키) -> ValueError
    atomic_write_json(
        {
            "model_version": "0.2.0-no-manifest",
            "hard_guardrail_passed": True,
            "gate_decision": "gray_zone",
            "files": {"tier0_lgbm": {"filename": "tier0_lgbm.txt", "sha256": "abc"}},
        },
        stg_dir / "staging_manifest.json",
    )
    with pytest.raises(ValueError, match="files"):
        promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
        )

    _create_fake_staging(stg_dir, model_version="0.2.0-unknown-key")
    bad_manifest = json.loads(
        (stg_dir / "staging_manifest.json").read_text(encoding="utf-8")
    )
    bad_manifest["files"]["unknown_artifact"] = {"filename": "x.bin", "sha256": "0"}
    atomic_write_json(bad_manifest, stg_dir / "staging_manifest.json")
    with pytest.raises(ValueError, match="알 수 없는 체크포인트 키"):
        promote_staged_checkpoints(
            staging_dir=stg_dir,
            checkpoint_dir=ckpt_dir,
            metrics_path=metrics_path,
        )

    # 6) 복사 중 예외 발생 시 .tmp 임시 파일·부분 시행 폴더 정리 및 기존 Champion 보존
    _create_fake_staging(stg_dir, model_version="0.2.0-io-fail")
    copy_calls = {"n": 0}
    real_copyfile = shutil.copyfile

    def _flaky_copy(src: Any, dst: Any) -> Any:
        copy_calls["n"] += 1
        if copy_calls["n"] == 3:
            raise OSError("disk full")
        return real_copyfile(src, dst)

    with patch("shutil.copyfile", side_effect=_flaky_copy):
        with pytest.raises(OSError, match="disk full"):
            promote_staged_checkpoints(
                staging_dir=stg_dir,
                checkpoint_dir=ckpt_dir,
                metrics_path=metrics_path,
                run_date=date(2026, 12, 2),
            )
    leftover_tmps = list(ckpt_dir.rglob("*.tmp*"))
    assert leftover_tmps == []
    assert not (ckpt_dir / "2026-12-02" / "run_002").exists()
    assert (
        json.loads(
            get_checkpoint_paths(ckpt_dir)["manifest"].read_text(encoding="utf-8")
        )["model_version"]
        == "0.2.0-gz-pass"
    )


def test_champion_same_window_reval_in_sample_guard_hard_reject_and_archive(
    tmp_path: Path,
) -> None:
    """실제 run_pipeline 연속 실행으로 미관측 1:1 재평가, 인샘플 누출 방지 폴백,
    gray_zone 스테이징, hard_reject 보존, 그리고 배치 추론 archive_dir 스냅샷 저장을 검증한다.
    """
    fast_cfg = {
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
    out_dir = tmp_path / "baseline"
    stg_dir = tmp_path / "baseline" / "checkpoints_staging"

    # 1차 학습 (Champion): 2025-01-01 ~ 30일간
    f1 = tmp_path / "f1.parquet"
    make_synthetic_operational_df(
        date(2025, 1, 1), days=30, stations=(101, 102)
    ).write_parquet(f1)
    res1 = run_pipeline(
        step="train_eval",
        config_dict=fast_cfg,
        output_dir=out_dir,
        features_path=f1,
        enforce_promotion_gate=True,
    )
    assert res1["promoted"] is True
    assert res1["comparison_mode"] == "initial_model"

    # 2차 학습 (Challenger): 2025-01-01 ~ 60일간 -> 신규 미관측 구간(> 2025-01-30)에서 Champion 1:1 재평가 + 승격
    f2 = tmp_path / "f2.parquet"
    make_synthetic_operational_df(
        date(2025, 1, 1), days=60, stations=(101, 102)
    ).write_parquet(f2)
    with patch(
        "busan_metro_congestion.run_pipeline.evaluate_promotion_gate",
        return_value={
            "decision": "auto_promote",
            "hard_guardrail_passed": True,
            "reasons": ["테스트용 승격 확정"],
            "deltas": {"rmse": -1.0},
        },
    ):
        res2 = run_pipeline(
            step="train_eval",
            config_dict=fast_cfg,
            output_dir=out_dir,
            staging_dir=stg_dir,
            features_path=f2,
            enforce_promotion_gate=True,
        )
    assert res2["promoted"] is True
    assert res2["comparison_mode"] == "same_window_reval"
    assert res2["matched_train_cutoff"] == "2025-01-30"
    assert Path(res2["checkpoint_dir"]) != Path(res1["checkpoint_dir"])
    assert Path(res1["checkpoint_dir"]).exists()
    assert Path(res2["checkpoint_dir"]).exists()
    eval_comp = json.loads(
        (out_dir / "eval_comparison.json").read_text(encoding="utf-8")
    )
    assert eval_comp["comparison_mode"] == "same_window_reval"
    assert eval_comp["matched_train_cutoff"] == "2025-01-30"
    assert eval_comp["champion_model_version"] == res1["model_version"]
    assert eval_comp["champion_diagnostics"] is not None
    assert eval_comp["challenger_comparison_diagnostics"] is not None
    assert eval_comp["comparison_date_range"]["row_count"] >= 24

    # 3차 실행: 동일 기간(f2) 재학습 -> Champion 학습 말일 이후 미관측 행 0건
    # -> 인샘플 누출 방지를 위해 반드시 stored_metrics_fallback으로 전환되어야 함
    # + 강제 gray_zone 판정 시 production 보존 + checkpoints_staging/YYYY-MM-DD/run_NNN에 SHA-256 매니페스트 저장
    orig_active_dir = resolve_checkpoint_dir(out_dir / "checkpoints")
    orig_manifest = get_checkpoint_paths(out_dir / "checkpoints")[
        "manifest"
    ].read_bytes()
    with patch(
        "busan_metro_congestion.run_pipeline.evaluate_promotion_gate",
        return_value={
            "decision": "gray_zone",
            "hard_guardrail_passed": True,
            "reasons": ["테스트용 트레이드오프"],
            "deltas": {"rmse": 0.5, "peak_mae": -1.2},
        },
    ):
        res3 = run_pipeline(
            step="train_eval",
            config_dict=fast_cfg,
            output_dir=out_dir,
            staging_dir=stg_dir,
            features_path=f2,
            enforce_promotion_gate=True,
        )
    assert res3["comparison_mode"] == "stored_metrics_fallback"
    assert res3["promoted"] is False
    assert res3["staged"] is True
    assert resolve_checkpoint_dir(out_dir / "checkpoints") == orig_active_dir
    assert (
        get_checkpoint_paths(out_dir / "checkpoints")["manifest"].read_bytes()
        == orig_manifest
    )
    assert res3["staging_manifest_path"] is not None
    assert Path(res3["staging_manifest_path"]).exists()
    assert (stg_dir / "latest_staging.json").exists()

    # 스테이징 루트(latest_staging.json 경유)에서 운영 체크포인트로 원자적 승격
    promo = promote_staged_checkpoints(
        staging_dir=stg_dir,
        checkpoint_dir=out_dir / "checkpoints",
        metrics_path=out_dir / "metrics.json",
    )
    assert promo["promoted"] is True
    assert promo["model_version"] == res3["model_version"]
    assert not (stg_dir / "latest_staging.json").exists()

    # 4차 실행: 실제 run_pipeline에서 hard_reject 판정 -> Champion 체크포인트 보존 + 스테이징 미생성
    champ_before_reject = get_checkpoint_paths(out_dir / "checkpoints")[
        "manifest"
    ].read_bytes()
    with patch(
        "busan_metro_congestion.run_pipeline.evaluate_promotion_gate",
        return_value={
            "decision": "hard_reject",
            "hard_guardrail_passed": False,
            "reasons": ["RMSE 2% 초과 악화"],
            "deltas": {"rmse": 15.0},
        },
    ):
        res4 = run_pipeline(
            step="train_eval",
            config_dict=fast_cfg,
            output_dir=out_dir,
            staging_dir=stg_dir,
            features_path=f2,
            enforce_promotion_gate=True,
        )
    assert res4["promoted"] is False
    assert res4["staged"] is False
    assert not (stg_dir / "latest_staging.json").exists()
    assert (
        get_checkpoint_paths(out_dir / "checkpoints")["manifest"].read_bytes()
        == champ_before_reject
    )

    # 5) 배치 추론 archive_dir 날짜·시행별 스냅샷 원자 저장(run_001 -> run_002) 및 archive_dir=None 계약 검증
    pred_out = tmp_path / "predictions" / "predictions.parquet"
    archive_dir = tmp_path / "predictions" / "history"
    stn_master = tmp_path / "ref" / "station_master.parquet"
    stn_master.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "station_id": pl.Series([101, 102], dtype=pl.Int64),
            "station_name": ["서면", "해운대"],
            "line_num": pl.Series([1, 2], dtype=pl.Int8),
        }
    ).write_parquet(stn_master)

    pred_with_archive = run_batch_inference(
        start_date=date(2025, 3, 2),
        days=2,
        track="accurate",
        tier="tier0",
        checkpoint_dir=out_dir / "checkpoints",
        output_path=pred_out,
        archive_dir=archive_dir,
        history_path=f2,
        station_master_path=stn_master,
        seed=42,
    )
    expected_snap = (
        archive_dir / "2025-03-02" / "run_001" / "predictions_2025-03-02.parquet"
    )
    assert pred_with_archive["archive_path"] == str(expected_snap)
    assert expected_snap.exists()
    assert len(pl.read_parquet(expected_snap)) == pred_with_archive["row_count"]

    pred_with_archive_2 = run_batch_inference(
        start_date=date(2025, 3, 2),
        days=2,
        track="fast",
        tier="tier0",
        checkpoint_dir=out_dir / "checkpoints",
        output_path=pred_out,
        archive_dir=archive_dir,
        history_path=f2,
        station_master_path=stn_master,
        seed=42,
    )
    expected_snap_2 = (
        archive_dir / "2025-03-02" / "run_002" / "predictions_2025-03-02.parquet"
    )
    assert pred_with_archive_2["archive_path"] == str(expected_snap_2)
    assert expected_snap.exists() and expected_snap_2.exists()

    pred_no_archive = run_batch_inference(
        start_date=date(2025, 3, 2),
        days=2,
        track="fast",
        tier="tier0",
        checkpoint_dir=out_dir / "checkpoints",
        output_path=pred_out,
        archive_dir=None,
        history_path=f2,
        station_master_path=stn_master,
        seed=42,
    )
    assert pred_no_archive["archive_path"] is None

    # 6) Champion 체크포인트 손상 시 예외 전파 없이 stored_metrics_fallback으로 복구
    get_checkpoint_paths(out_dir / "checkpoints")["manifest"].write_text(
        "{corrupted-json", encoding="utf-8"
    )
    res_corrupt_champ = run_pipeline(
        step="train_eval",
        config_dict=fast_cfg,
        output_dir=out_dir,
        features_path=f2,
        enforce_promotion_gate=False,
    )
    assert res_corrupt_champ["comparison_mode"] == "stored_metrics_fallback"


def test_orchestrator_skip_no_new_data_dry_run_and_auto_promote_dag_order(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    events: list[str] = []
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")

    # 1) 신규 데이터·드리프트 없음 -> 즉시 skip (학습·GPU락·Agent 모두 미호출)
    orch_skip = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {
            "status": "ok",
            "subway_changed": False,
            "any_data_changed": False,
            "max_actual_date": "2026-10-10",
            "gap_days": 10,
        },
        train_fn=lambda **kw: events.append("train") or {},
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_skip = orch_skip.run_sync_and_train()
    assert res_skip["ops_state"] == OPS_STATE_NORMAL
    assert res_skip["action"] == "skipped_no_new_data"
    assert res_skip["promoted"] is False
    assert events == []

    # 1-b) dry_run=True이면 subway_changed=True여도 학습 미진입 및 ops_state.json 미저장
    dry_cfg = _make_ops_config(tmp_path / "dry_case", with_features=True)
    dry_events: list[str] = []
    orch_dry = OpsOrchestrator(
        config=dry_cfg,
        sync_fn=lambda **kw: {
            "status": "ok",
            "subway_changed": True,
            "any_data_changed": True,
            "max_actual_date": "2026-10-10",
            "gap_days": 10,
        },
        train_fn=lambda **kw: dry_events.append("train") or {},
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(dry_events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_dry = orch_dry.run_sync_and_train(dry_run=True)
    assert res_dry["ops_state"] == OPS_STATE_NORMAL
    assert res_dry["action"] == "dry_run_no_train"
    assert dry_events == []
    assert not (dry_cfg.ops_dir / "ops_state.json").exists()

    # 2) 신규 월 데이터 적재 + auto_promote -> sync -> lock_enter -> train -> agent -> lock_exit 순서 실검증
    agent_recorded = {"done": False}

    def _record_agent_once() -> None:
        if not agent_recorded["done"]:
            events.append("agent")
            agent_recorded["done"] = True

    auto_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "publish_ops_report",
                {"title": "월간 갱신 완료", "markdown_body": "RMSE 개선"},
            ),
            {"role": "assistant", "content": "월간 리포트 발행 완료"},
        ],
        on_call=_record_agent_once,
    )

    def fake_train(**kw: Any) -> dict[str, Any]:
        events.append("train")
        atomic_write_json(
            {
                "model_version": "0.2.0-new",
                "promotion_gate": {"decision": "auto_promote"},
            },
            cfg.eval_comparison_path,
        )
        return {
            "model_version": "0.2.0-new",
            "promoted": True,
            "staged": False,
            "comparison_mode": "same_window_reval",
            "promotion_gate": {
                "decision": "auto_promote",
                "hard_guardrail_passed": True,
            },
            "eval_comparison_path": str(cfg.eval_comparison_path),
        }

    orch_auto = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: (
            events.append("sync")
            or {
                "status": "ok",
                "subway_changed": True,
                "any_data_changed": True,
                "max_actual_date": "2026-10-10",
                "gap_days": 10,
            }
        ),
        train_fn=fake_train,
        supervisor=OpsAgentSupervisor(backend=auto_backend, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_auto = orch_auto.run_sync_and_train()
    assert res_auto["ops_state"] == OPS_STATE_NORMAL
    assert res_auto["action"] == "auto_promoted"
    assert res_auto["promoted"] is True
    assert res_auto["promoted_version"] == "0.2.0-new"
    assert res_auto["agent"] is not None
    assert len(auto_backend.calls) == 2
    assert events == ["sync", "lock_enter", "train", "agent", "lock_exit"]


def test_orchestrator_gray_zone_agent_promote_hold_and_human_review(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    events: list[str] = []

    def _make_train_gray_zone(version: str):
        def _train(**kw: Any) -> dict[str, Any]:
            _create_fake_staging(cfg.staging_dir, model_version=version)
            atomic_write_json(
                {
                    "model_version": version,
                    "promotion_gate": {"decision": "gray_zone"},
                },
                cfg.eval_comparison_path,
            )
            return {
                "model_version": version,
                "promoted": False,
                "staged": True,
                "staging_dir": str(cfg.staging_dir),
                "promotion_gate": {
                    "decision": "gray_zone",
                    "hard_guardrail_passed": True,
                },
                "eval_comparison_path": str(cfg.eval_comparison_path),
            }

        return _train

    # Case A: AI Agent가 promote 판정 -> 스테이징 원자적 승격
    promote_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "emit_promotion_decision",
                {"decision": "promote", "rationale": "평일 오차 개선"},
            ),
            {"role": "assistant", "content": "승격 완료"},
        ]
    )
    orch_p = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": True, "gap_days": 5},
        train_fn=_make_train_gray_zone("0.2.0-gz-ai"),
        supervisor=OpsAgentSupervisor(backend=promote_backend, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_p = orch_p.run_sync_and_train()
    assert res_p["promoted"] is True
    assert res_p["action"] == "gray_zone_agent_promoted"
    assert (
        json.loads(
            get_checkpoint_paths(cfg.checkpoint_dir)["manifest"].read_text(
                encoding="utf-8"
            )
        )["model_version"]
        == "0.2.0-gz-ai"
    )

    # Case B: AI Agent가 hold 판정 -> 기존 Champion 유지 + 최신 eval_comparison 전달 확인
    hold_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "emit_promotion_decision",
                {"decision": "hold", "rationale": "공휴일 오차 악화"},
            ),
            {"role": "assistant", "content": "보류"},
        ]
    )
    orch_h = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": True, "gap_days": 5},
        train_fn=_make_train_gray_zone("0.2.0-gz-hold"),
        supervisor=OpsAgentSupervisor(backend=hold_backend, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_h = orch_h.run_sync_and_train()
    assert res_h["promoted"] is False
    assert res_h["action"] == "gray_zone_hold"
    assert "0.2.0-gz-hold" in hold_backend.calls[0]["messages"][1]["content"]
    assert (
        json.loads(
            get_checkpoint_paths(cfg.checkpoint_dir)["manifest"].read_text(
                encoding="utf-8"
            )
        )["model_version"]
        == "0.2.0-gz-ai"
    )

    # Case C: backend=None 폴백(needs_human_review) -> 기존 Champion 유지 + 수동 검토 액션
    orch_fb = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": True, "gap_days": 5},
        train_fn=_make_train_gray_zone("0.2.0-gz-review"),
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_fb = orch_fb.run_sync_and_train()
    assert res_fb["promoted"] is False
    assert res_fb["action"] == "gray_zone_needs_human_review"
    assert (
        json.loads(
            get_checkpoint_paths(cfg.checkpoint_dir)["manifest"].read_text(
                encoding="utf-8"
            )
        )["model_version"]
        == "0.2.0-gz-ai"
    )


def test_orchestrator_sync_transient_retry_exhaustion_and_failure_isolation(
    tmp_path: Path,
) -> None:
    # _is_transient_error 판별 경계: 5xx/타임아웃/문자열 vs 401/ValueError
    resp_503 = MagicMock(status_code=503)
    resp_401 = MagicMock(status_code=401)
    assert _is_transient_error(requests.HTTPError("503", response=resp_503)) is True
    assert _is_transient_error(requests.HTTPError("401", response=resp_401)) is False
    assert _is_transient_error(RuntimeError("connection reset by peer")) is True
    assert _is_transient_error(ValueError("401 unauthorized")) is False

    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    sync_attempts = {"n": 0}
    train_called = {"n": 0}
    unload_calls = {"n": 0}

    def _track_unload(**kw: Any) -> dict[str, Any]:
        unload_calls["n"] += 1
        return {"ok": True}

    # 1) 일시적 TimeoutError -> Agent가 1회 재시도 요청 -> 재시도 성공 + Ollama VRAM 언로드 호출 검증
    def flaky_sync(**kw: Any) -> dict[str, Any]:
        sync_attempts["n"] += 1
        if sync_attempts["n"] == 1:
            raise TimeoutError("odcloud timeout 504")
        return {"status": "ok", "subway_changed": False, "gap_days": 10}

    retry_backend = ScriptedAgentBackend(
        [
            _tool_msg("request_retry_sync", {"reason": "504 일시 오류"}),
            {"role": "assistant", "content": "1회 재시도 요청"},
        ]
    )
    orch = OpsOrchestrator(
        config=cfg,
        sync_fn=flaky_sync,
        train_fn=lambda **kw: (
            train_called.__setitem__("n", train_called["n"] + 1) or {}
        ),
        supervisor=OpsAgentSupervisor(backend=retry_backend, reporter=reporter),
        unload_ollama_fn=_track_unload,
        today_provider=lambda: date(2026, 10, 20),
    )
    res = orch.run_sync_and_train()
    assert sync_attempts["n"] == 2
    assert res["ops_state"] == OPS_STATE_NORMAL
    assert train_called["n"] == 0
    assert unload_calls["n"] == 1

    # 1-b) 같은 날(2026-10-20) 재시도 예산 소진 -> 동일 일자 2번째 실행에서는 재시도 권한(retry_eligible=False) 차단
    second_day_attempts = {"n": 0}
    second_backend = ScriptedAgentBackend(
        [
            _tool_msg("request_retry_sync", {"reason": "당일 2회차 재시도 시도"}),
            {"role": "assistant", "content": "재시도 예산 소진"},
        ]
    )
    orch_same_day = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: (
            second_day_attempts.__setitem__("n", second_day_attempts["n"] + 1)
            or (_ for _ in ()).throw(TimeoutError("504 again"))
        ),
        train_fn=lambda **kw: {},
        supervisor=OpsAgentSupervisor(backend=second_backend, reporter=reporter),
        unload_ollama_fn=_track_unload,
        today_provider=lambda: date(2026, 10, 20),
    )
    res_budget = orch_same_day.run_sync_and_train()
    assert second_day_attempts["n"] == 1
    assert res_budget["ops_state"] == OPS_STATE_BLOCKED
    assert res_budget["retry_attempted"] is False
    assert res_budget["agent"]["tool_traces"][0]["status_code"] == 409

    # 2) 재시도 2차도 실패 -> retry_attempted=True, stage=sync_retry 에스컬레이션 후 BLOCKED
    cfg_retry_fail = _make_ops_config(tmp_path / "retry_fail", with_features=True)
    rf_reporter = OpsReporter(reports_dir=cfg_retry_fail.ops_dir / "reports")
    rf_attempts = {"n": 0}
    rf_backend = ScriptedAgentBackend(
        [
            _tool_msg("request_retry_sync", {"reason": "1회 재시도"}),
            {"role": "assistant", "content": "재시도 요청"},
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "critical",
                    "diagnosis": "재시도 후에도 503 지속",
                    "suggested_actions": ["공공데이터포털 장애 확인"],
                },
            ),
            {"role": "assistant", "content": "재시도 실패 에스컬레이션 완료"},
        ]
    )
    orch_rf = OpsOrchestrator(
        config=cfg_retry_fail,
        sync_fn=lambda **kw: (
            rf_attempts.__setitem__("n", rf_attempts["n"] + 1)
            or (_ for _ in ()).throw(ConnectionError("503 service unavailable"))
        ),
        train_fn=lambda **kw: {},
        supervisor=OpsAgentSupervisor(backend=rf_backend, reporter=rf_reporter),
        unload_ollama_fn=_track_unload,
        today_provider=lambda: date(2026, 10, 21),
    )
    res_rf = orch_rf.run_sync_and_train()
    assert rf_attempts["n"] == 2
    assert res_rf["ops_state"] == OPS_STATE_BLOCKED
    assert res_rf["retry_attempted"] is True
    assert res_rf["agent"]["escalated"] is True
    assert (
        json.loads(
            (cfg_retry_fail.ops_dir / "ops_state.json").read_text(encoding="utf-8")
        )["last_retry_date"]
        == "2026-10-21"
    )

    # 3) 영구 실패 -> train_fn 절대 미호출 + BLOCKED 격리
    perm_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "critical",
                    "diagnosis": "인증키 만료",
                    "suggested_actions": ["키 갱신"],
                },
            ),
            {"role": "assistant", "content": "이슈 발행"},
        ]
    )
    orch_fail = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: (_ for _ in ()).throw(ValueError("401 unauthorized")),
        train_fn=lambda **kw: (
            train_called.__setitem__("n", train_called["n"] + 1) or {}
        ),
        supervisor=OpsAgentSupervisor(backend=perm_backend, reporter=reporter),
        unload_ollama_fn=_track_unload,
        today_provider=lambda: date(2026, 10, 22),
    )
    res_fail = orch_fail.run_sync_and_train()
    assert res_fail["ops_state"] == OPS_STATE_BLOCKED
    assert res_fail["promoted"] is False
    assert train_called["n"] == 0


def test_orchestrator_degraded_long_gap_cooldown_recovery_and_state_store(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    day1 = datetime(2027, 1, 10, 1, 0, tzinfo=timezone.utc)

    def _make_degraded_orch(now_dt: datetime) -> OpsOrchestrator:
        backend = ScriptedAgentBackend(
            [
                _tool_msg(
                    "escalate_human_issue",
                    {
                        "severity": "warning",
                        "diagnosis": "공백 92일",
                        "suggested_actions": ["포털 점검"],
                    },
                ),
                {"role": "assistant", "content": "완료"},
            ]
        )
        return OpsOrchestrator(
            config=cfg,
            sync_fn=lambda **kw: {
                "status": "ok",
                "subway_changed": False,
                "gap_days": 92,
            },
            train_fn=lambda **kw: (_ for _ in ()).throw(
                AssertionError("장기 공백 시 학습 금지")
            ),
            supervisor=OpsAgentSupervisor(backend=backend, reporter=reporter),
            unload_ollama_fn=lambda **kw: {"ok": True},
            now_provider=lambda: now_dt,
            today_provider=lambda: now_dt.date(),
        )

    # Day 1: 장기 공백 최초 진입 -> 에스컬레이션 허용 + degraded_since 기록
    r1 = _make_degraded_orch(day1).run_sync_and_train()
    assert r1["ops_state"] == OPS_STATE_DEGRADED
    assert r1["agent"]["escalated"] is True
    state_after_d1 = OpsStateStore(cfg.ops_dir / "ops_state.json").load()
    assert state_after_d1["degraded_since"] is not None

    # Day 3: 7일 쿨다운 내 -> 중복 이슈 억제
    r2 = _make_degraded_orch(day1 + timedelta(days=2)).run_sync_and_train()
    assert r2["ops_state"] == OPS_STATE_DEGRADED
    assert r2["agent"]["escalated"] is False
    assert r2["agent"]["escalation_suppressed"] is True

    # Day 9: 7일 쿨다운 경과 -> 주간 경고 재발행 허용
    r3 = _make_degraded_orch(day1 + timedelta(days=8)).run_sync_and_train()
    assert r3["ops_state"] == OPS_STATE_DEGRADED
    assert r3["agent"]["escalated"] is True

    # 장기 공백이라도 신규 데이터 도착(subway_changed=True) 또는 force_train=True이면 학습 진입 + NORMAL 복구 시 degraded_since 초기화
    trained = {"flag": False}
    events: list[str] = []
    orch_recover = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {
            "status": "ok",
            "subway_changed": True,
            "gap_days": 92,
        },
        train_fn=lambda **kw: (
            trained.__setitem__("flag", True)
            or {
                "model_version": "0.2.0-recovered",
                "promoted": True,
                "staged": False,
                "promotion_gate": {
                    "decision": "auto_promote",
                    "hard_guardrail_passed": True,
                },
            }
        ),
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        now_provider=lambda: day1 + timedelta(days=9),
        today_provider=lambda: (day1 + timedelta(days=9)).date(),
    )
    r_rec = orch_recover.run_sync_and_train()
    assert trained["flag"] is True
    assert r_rec["ops_state"] == OPS_STATE_NORMAL
    state_after_rec = OpsStateStore(cfg.ops_dir / "ops_state.json").load()
    assert state_after_rec["degraded_since"] is None

    # OpsStateStore BLOCKED 12시간 쿨다운 & 사유(reason) 변경 시 즉시 재발행 허용 & 손상 JSON 복구
    t0 = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    blocked_state = {
        "last_escalation_at": t0.isoformat(),
        "last_escalation_state": OPS_STATE_BLOCKED,
        "last_escalation_reason": "sync_failure",
    }
    assert (
        OpsStateStore.can_escalate(
            blocked_state,
            current_state=OPS_STATE_BLOCKED,
            reason="sync_failure",
            now_utc=t0 + timedelta(hours=6),
        )
        is False
    )
    assert (
        OpsStateStore.can_escalate(
            blocked_state,
            current_state=OPS_STATE_BLOCKED,
            reason="sync_failure",
            now_utc=t0 + timedelta(hours=12),
        )
        is True
    )
    assert (
        OpsStateStore.can_escalate(
            blocked_state,
            current_state=OPS_STATE_BLOCKED,
            reason="train_failure",
            now_utc=t0 + timedelta(minutes=5),
        )
        is True
    )
    broken_state_path = tmp_path / "broken_state.json"
    broken_state_path.write_text("{not-json", encoding="utf-8")
    assert OpsStateStore(broken_state_path).load()["last_state"] == OPS_STATE_NORMAL


def test_orchestrator_data_health_critical_and_train_failure_isolation(
    tmp_path: Path,
) -> None:
    # 1) Step 3-A: data_health == critical (음수 타깃) -> BLOCKED, train_fn 절대 미호출
    cfg_bad = _make_ops_config(tmp_path / "bad_data", with_features=True)
    bad_df = pl.read_parquet(cfg_bad.features_path).with_columns(
        pl.when((pl.col("station_id") == 101) & (pl.col("hour") == 1))
        .then(pl.lit(-10.0, dtype=pl.Float32))
        .otherwise(pl.col(TARGET_COL))
        .alias(TARGET_COL)
    )
    bad_df.write_parquet(cfg_bad.features_path)
    reporter_bad = OpsReporter(reports_dir=cfg_bad.ops_dir / "reports")
    train_calls = {"n": 0}
    orch_bad = OpsOrchestrator(
        config=cfg_bad,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": True, "gap_days": 5},
        train_fn=lambda **kw: train_calls.__setitem__("n", train_calls["n"] + 1) or {},
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter_bad),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_bad = orch_bad.run_sync_and_train()
    assert res_bad["ops_state"] == OPS_STATE_BLOCKED
    assert res_bad["action"] == "data_validation_blocked_champion_preserved"
    assert res_bad["promoted"] is False
    assert train_calls["n"] == 0
    assert res_bad["incident_log_path"] is not None

    # 2) Step 4: train_fn 예외 발생 -> BLOCKED 격리 + GPU 락 반드시 해제
    cfg_tr = _make_ops_config(tmp_path / "train_err", with_features=True)
    reporter_tr = OpsReporter(reports_dir=cfg_tr.ops_dir / "reports")
    lock_events: list[str] = []
    orch_tr = OpsOrchestrator(
        config=cfg_tr,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": True, "gap_days": 5},
        train_fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter_tr),
        gpu_lock_factory=lambda: _DummyLock(lock_events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_tr = orch_tr.run_sync_and_train()
    assert res_tr["ops_state"] == OPS_STATE_BLOCKED
    assert res_tr["action"] == "train_failed_champion_preserved"
    assert res_tr["stage"] == "train"
    assert res_tr["error_type"] == "RuntimeError"
    assert res_tr["promoted"] is False
    assert lock_events == ["lock_enter", "lock_exit"]
    assert res_tr["incident_log_path"] is not None


def test_orchestrator_drift_triggers_retrain_without_new_subway(tmp_path: Path) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    atomic_write_json(
        {
            "primary_tier": "tier0",
            "tiers": {"tier0": {"accurate_track_ensemble": {"rmse": 10.0}}},
        },
        cfg.metrics_path,
    )
    # 과거 예측 스냅샷에 큰 오차(+80명) 주입 -> drift_detected=True
    actuals = pl.read_parquet(cfg.features_path)
    cfg.predict_archive_dir.mkdir(parents=True, exist_ok=True)
    actuals.select(
        pl.col("station_id"),
        pl.col("date").alias("target_date"),
        pl.col("hour").alias("target_hour"),
        (pl.col(TARGET_COL) + 80.0).cast(pl.Float32).alias("predicted_passengers"),
        pl.lit(datetime(2026, 9, 28, 0, 0, 0)).alias("generated_at"),
    ).write_parquet(cfg.predict_archive_dir / "predictions_2026-09-28.parquet")

    train_called = {"flag": False}
    events: list[str] = []

    def fake_train(**kw: Any) -> dict[str, Any]:
        train_called["flag"] = True
        return {
            "model_version": "0.2.0-drift-retrained",
            "promoted": True,
            "staged": False,
            "promotion_gate": {
                "decision": "auto_promote",
                "hard_guardrail_passed": True,
            },
        }

    orch = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": False, "gap_days": 10},
        train_fn=fake_train,
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res = orch.run_sync_and_train()
    assert train_called["flag"] is True
    assert res["trigger_reasons"]["subway_changed"] is False
    assert res["trigger_reasons"]["drift_detected"] is True
    assert res["promoted"] is True


def test_orchestrator_batch_predict_healthy_warning_critical_and_failure(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")

    # 1) 정상 추론 -> NORMAL, Agent 미호출, ops_predict_manifest.json 저장
    ok_orch = OpsOrchestrator(
        config=cfg,
        predict_fn=lambda **kw: {
            "status": "ok",
            "row_count": 37632,
            "fallback_ratio": 0.05,
            "max_gap_days": 30,
            "gap_days_limit": 77,
        },
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_ok = ok_orch.run_batch_predict(days=14)
    assert res_ok["ops_state"] == OPS_STATE_NORMAL
    assert res_ok["action"] == "predictions_updated"
    assert res_ok["agent"] is None
    assert (cfg.ops_dir / "ops_predict_manifest.json").exists()

    # 2) dry_run=True -> predict_fn 미호출, dry_run_skipped
    dry_called = {"n": 0}
    dry_orch = OpsOrchestrator(
        config=cfg,
        predict_fn=lambda **kw: dry_called.__setitem__("n", dry_called["n"] + 1) or {},
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_dry = dry_orch.run_batch_predict(days=14, dry_run=True)
    assert res_dry["ops_state"] == OPS_STATE_NORMAL
    assert res_dry["action"] == "dry_run_skipped"
    assert dry_called["n"] == 0

    # 3) 높은 Tier 0 폴백 비율 -> DEGRADED 경고 + Agent 호출
    warn_orch = OpsOrchestrator(
        config=cfg,
        predict_fn=lambda **kw: {
            "status": "ok",
            "row_count": 37632,
            "fallback_ratio": 0.65,
            "max_gap_days": 85,
            "gap_days_limit": 77,
        },
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_w = warn_orch.run_batch_predict(days=14)
    assert res_w["ops_state"] == OPS_STATE_DEGRADED
    assert res_w["agent"] is not None

    # 4) 추론 결과 critical (row_count=0) -> BLOCKED
    crit_orch = OpsOrchestrator(
        config=cfg,
        predict_fn=lambda **kw: {
            "status": "ok",
            "row_count": 0,
            "fallback_ratio": 0.0,
        },
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_c = crit_orch.run_batch_predict(days=14)
    assert res_c["ops_state"] == OPS_STATE_BLOCKED
    assert res_c["agent"] is not None

    # 5) 추론 예외 발생 -> BLOCKED 격리 + 장애 로그 기록 + Ollama VRAM 언로드 호출
    unload_calls = {"n": 0}
    err_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "critical",
                    "diagnosis": "체크포인트 손상",
                    "suggested_actions": ["체크포인트 복구"],
                },
            ),
            {"role": "assistant", "content": "추론 장애 분석 완료"},
        ]
    )
    fail_orch = OpsOrchestrator(
        config=cfg,
        predict_fn=lambda **kw: (_ for _ in ()).throw(
            RuntimeError("checkpoint corrupt")
        ),
        supervisor=OpsAgentSupervisor(backend=err_backend, reporter=reporter),
        unload_ollama_fn=lambda **kw: (
            unload_calls.__setitem__("n", unload_calls["n"] + 1) or {"ok": True}
        ),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_f = fail_orch.run_batch_predict(days=14)
    assert res_f["ops_state"] == OPS_STATE_BLOCKED
    assert res_f["action"] == "predict_failed_previous_parquet_preserved"
    assert res_f["incident_log_path"] is not None
    assert unload_calls["n"] == 1


def test_ops_cli_contracts_fail_on_blocked_and_workflow_parser_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1) unlock-gpu + --unload-ollama + --json-summary 계약
    lock_file = tmp_path / ".gpu.lock"
    lock_file.write_text('{"run_id": "stale"}', encoding="utf-8")
    with patch(
        "scripts.run_ops_pipeline.unload_ollama_model",
        return_value={"ok": True, "model": "gemma4:12b"},
    ) as mock_unload:
        res = ops_cli.main(
            [
                "--gpu-lock-path",
                str(lock_file),
                "--json-summary",
                "unlock-gpu",
                "--unload-ollama",
            ]
        )
    assert res["lock_removed"] is True
    assert not lock_file.exists()
    assert mock_unload.call_count == 1
    assert json.loads(capsys.readouterr().out)["command"] == "unlock-gpu"

    # 2) _build_ops_config: 실제 configs/config.yaml 매핑 및 빈 설정 기본값 폴백
    real_cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
    )
    mapped = ops_cli._build_ops_config(real_cfg, ops_dir=tmp_path / "ops")
    assert mapped.gap_days_limit == int(real_cfg["model"]["gap_days"])
    assert mapped.horizon_days == int(real_cfg["ops"]["horizon_days"])
    assert mapped.fallback_ratio_warn == float(real_cfg["ops"]["fallback_ratio_warn"])
    assert mapped.drift_rmse_ratio_warn == float(
        real_cfg["ops"]["drift_rmse_ratio_warn"]
    )
    default_mapped = ops_cli._build_ops_config({})
    assert default_mapped.horizon_days == OpsConfig.horizon_days

    # 3) --fail-on-blocked 종료 코드 계약 (blocked -> SystemExit(1), degraded -> 정상 반환) + GITHUB_OUTPUT
    gh_out = tmp_path / "cli_gh_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    with patch.object(
        OpsOrchestrator,
        "run_sync_and_train",
        return_value={
            "ops_state": OPS_STATE_BLOCKED,
            "action": "sync_failed_champion_preserved",
            "promoted": False,
        },
    ):
        with pytest.raises(SystemExit) as exc_info:
            ops_cli.main(
                [
                    "--ops-dir",
                    str(tmp_path / "ops"),
                    "--agent-backend",
                    "disabled",
                    "sync-and-train",
                    "--fail-on-blocked",
                ]
            )
        assert exc_info.value.code == 1
    assert "ops_state=blocked\n" in gh_out.read_text(encoding="utf-8")
    assert "promoted=false\n" in gh_out.read_text(encoding="utf-8")

    with patch.object(
        OpsOrchestrator,
        "run_batch_predict",
        return_value={
            "ops_state": OPS_STATE_DEGRADED,
            "action": "predictions_updated_with_warning",
        },
    ):
        pred_res = ops_cli.main(
            [
                "--ops-dir",
                str(tmp_path / "ops"),
                "--agent-backend",
                "disabled",
                "batch-predict",
                "--days",
                "14",
                "--fail-on-blocked",
            ]
        )
    assert pred_res["ops_state"] == OPS_STATE_DEGRADED

    # 4) GitHub Actions 워크플로우가 호출하는 실제 CLI 플래그가 build_parser()와 호환되는지 + 중첩 데드락 방지 계약
    sync_wf = yaml.safe_load(
        (PROJECT_ROOT / ".github" / "workflows" / "sync-and-train.yml").read_text(
            encoding="utf-8"
        )
    )
    pred_wf = yaml.safe_load(
        (PROJECT_ROOT / ".github" / "workflows" / "batch-predict.yml").read_text(
            encoding="utf-8"
        )
    )
    parser = ops_cli.build_parser()

    def _workflow_cli_invocations(wf: dict[str, Any]) -> list[list[str]]:
        """워크플로우 run 스크립트에서 run_ops_pipeline.py 실제 인자 조합을 추출한다.

        ARGS 변수는 기본값에 모든 조건부(`ARGS="$ARGS ..."`) 플래그를 누적한 최대 조합으로,
        `${{ a || b }}` 표현식은 기본값 b로 치환한다.
        """
        invocations: list[list[str]] = []
        for job in wf["jobs"].values():
            for step in job.get("steps", []):
                script = step.get("run") or ""
                if "run_ops_pipeline.py" not in script:
                    continue
                script = re.sub(r"\$\{\{[^}]*\|\|\s*([^\s}]+)\s*\}\}", r"\1", script)
                script = re.sub(r"\$\{\{[^}]*\}\}", "0", script)
                args_tokens: list[str] = []
                for line in script.splitlines():
                    line = line.strip()
                    m_base = re.fullmatch(r'ARGS="([^"$]*)"', line)
                    m_add = re.fullmatch(r'ARGS="\$ARGS ([^"]*)"', line)
                    if m_base:
                        args_tokens = shlex.split(m_base.group(1))
                    elif m_add:
                        args_tokens += shlex.split(m_add.group(1))
                    elif "run_ops_pipeline.py" in line:
                        tail = line.split("run_ops_pipeline.py", 1)[1].strip()
                        argv = args_tokens if tail == "$ARGS" else shlex.split(tail)
                        assert not any("${{" in tok for tok in argv), argv
                        invocations.append(argv)
        return invocations

    sync_invocations = _workflow_cli_invocations(sync_wf)
    pred_invocations = _workflow_cli_invocations(pred_wf)
    # 추출 누락으로 검증이 공회전하지 않도록 기대 호출 수를 고정
    assert len(sync_invocations) == 2
    assert len(pred_invocations) == 1
    parsed_by_command: dict[str, Any] = {}
    for argv in sync_invocations + pred_invocations:
        # 미지원 플래그가 있으면 argparse가 SystemExit(2)를 발생시킴
        parsed = parser.parse_args(argv)
        parsed_by_command[parsed.command] = parsed
    assert set(parsed_by_command) == {"sync-and-train", "batch-predict", "unlock-gpu"}
    assert parsed_by_command["sync-and-train"].fail_on_blocked is True
    assert parsed_by_command["batch-predict"].fail_on_blocked is True
    assert parsed_by_command["batch-predict"].days == 14
    assert parsed_by_command["unlock-gpu"].unload_ollama is True
    assert parsed_by_command["unlock-gpu"].expected_owner == "gha-run-0"

    # refresh-predictions(workflow_call) 재귀 데드락 방지 + self-hosted clean: false 데이터 보존 계약
    pred_on = pred_wf.get("on", pred_wf.get(True))
    assert "workflow_call" in pred_on
    assert sync_wf["jobs"]["refresh-predictions"]["uses"].endswith("batch-predict.yml")
    # 재사용 호출 시 github.event_name은 호출자 이벤트이므로 이를 분기 조건으로 쓰면 중첩 분기가 동작하지 않는다
    pred_group = pred_wf["concurrency"]["group"]
    sync_group = sync_wf["concurrency"]["group"]
    assert "github.event_name" not in pred_group
    assert f"github.workflow == '{pred_wf['name']}'" in pred_group
    assert f"'{sync_group}'" in pred_group
    assert "busan-metro-ops-nested-" in pred_group
    assert sync_wf["jobs"]["sync-and-train"]["steps"][0]["with"]["clean"] is False
    assert pred_wf["jobs"]["batch-predict"]["steps"][0]["with"]["clean"] is False


def test_orchestrator_hard_reject_blocks_promotion_and_preserves_champion(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")

    # LLM이 hard_reject에서도 promote를 시도하더라도 코드 가드레일이 차단하고 BLOCKED 처리
    malicious_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "emit_promotion_decision",
                {"decision": "promote", "rationale": "무단 승격 시도"},
            ),
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "critical",
                    "diagnosis": "하드 게이트 RMSE 악화 초과",
                    "suggested_actions": ["데이터 이상 확인"],
                },
            ),
            {"role": "assistant", "content": "하드 게이트 탈락 에스컬레이션 완료"},
        ]
    )
    events: list[str] = []
    orch = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": True, "gap_days": 10},
        train_fn=lambda **kw: {
            "model_version": "0.2.0-bad-challenger",
            "promoted": False,
            "staged": False,
            "promotion_gate": {
                "decision": "hard_reject",
                "hard_guardrail_passed": False,
            },
        },
        supervisor=OpsAgentSupervisor(backend=malicious_backend, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res = orch.run_sync_and_train()
    assert res["ops_state"] == OPS_STATE_BLOCKED
    assert res["promoted"] is False
    assert res["action"] == "hard_rejected_champion_preserved"
    assert res["agent"]["promotion_decision"] is None
    assert res["agent"]["tool_traces"][0]["status_code"] == 403
    assert events == ["lock_enter", "lock_exit"]


def test_sync_manifest_freshness_fields_and_cli_github_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.fetch_subway_ridership_api import ODCLOUD_OAS_URL
    from scripts.sync_operational_data import sync_operational_data
    from tests.test_sync_operational_data import (
        _make_mock_response,
        _make_oas_spec,
        _make_subway_row,
    )

    # 1) target="calendar" (저장된 subway 상태 폴백 경로) -> max_actual_date / gap_days / subway_changed=False
    state_file = tmp_path / "ingestion_state.json"
    state_file.write_text(
        json.dumps(
            {
                "version": 1,
                "subway": {
                    "years": {
                        "2026": {
                            "uddi": "uddi:2026-oct",
                            "max_date": "2026-10-31",
                            "snapshot_date": "2026-10-31",
                            "total_count": 100,
                        }
                    }
                },
                "calendar": {"years": {}},
            }
        ),
        encoding="utf-8",
    )
    cal_dir = tmp_path / "calendar"
    cal_dir.mkdir()
    (cal_dir / "holidays_2026.json").write_text(
        json.dumps({"response": {"body": {"items": "", "totalCount": 0}}}),
        encoding="utf-8",
    )
    cal_master = tmp_path / "calendar_master.parquet"
    pl.DataFrame({"date": [date(2026, 1, 1)]}).write_parquet(cal_master)

    manifest = sync_operational_data(
        api_key="dummy-key",
        target="calendar",
        mode="backfill",
        calendar_start_year=2026,
        calendar_end_year=2026,
        reference_today=date(2026, 12, 2),
        calendar_output_dir=cal_dir,
        calendar_master_path=cal_master,
        state_path=state_file,
        dry_run=True,
    )
    assert manifest["max_actual_date"] == "2026-10-31"
    assert manifest["gap_days"] == 32
    assert manifest["subway_changed"] is False

    # 2) target="subway" 신규 월 데이터 다운로드 성공 경로 -> subway_changed=True, max_actual_date/gap_days 갱신
    subway_dir = tmp_path / "subway_out"
    subway_state = tmp_path / "subway_state.json"
    stn_master = tmp_path / "station_master.parquet"
    pl.DataFrame(
        {"station_id": pl.Series([119], dtype=pl.Int64), "station_name": ["서면"]}
    ).write_parquet(stn_master)

    oas_spec = _make_oas_spec(
        [("uddi:2026-nov", "부산교통공사_시간대별 승하차인원_20261130")]
    )
    rows = [
        _make_subway_row(119, "2026-11-30", "승차", 10),
        _make_subway_row(119, "2026-11-30", "하차", 12),
    ]

    def fake_http_get(url: str, **kwargs: Any) -> MagicMock:
        if url == ODCLOUD_OAS_URL:
            return _make_mock_response(oas_spec)
        return _make_mock_response(
            {"data": rows, "totalCount": len(rows), "currentCount": len(rows)}
        )

    subway_manifest = sync_operational_data(
        api_key="dummy-key",
        target="subway",
        mode="backfill",
        subway_start_year=2026,
        subway_end_year=2026,
        reference_today=date(2026, 12, 2),
        subway_output_dir=subway_dir,
        station_master_path=stn_master,
        state_path=subway_state,
        dry_run=False,
        delay=0.0,
        http_get=fake_http_get,
    )
    assert subway_manifest["subway_changed"] is True
    assert subway_manifest["any_data_changed"] is True
    assert subway_manifest["max_actual_date"] == "2026-11-30"
    assert subway_manifest["gap_days"] == 2

    # 3) CLI _write_github_outputs 동작 검증 (True/False/None/개행 치환)
    gh_out = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    ops_cli._write_github_outputs(
        {
            "ops_state": "normal",
            "promoted": True,
            "skipped": False,
            "empty_val": None,
            "note": "line1\nline2",
        }
    )
    text = gh_out.read_text(encoding="utf-8")
    assert "ops_state=normal\n" in text
    assert "promoted=true\n" in text
    assert "skipped=false\n" in text
    assert "empty_val=\n" in text
    assert "note=line1 line2\n" in text


def test_orchestrator_and_cli_catch_out_of_spec_errors_with_incident_log(
    tmp_path: Path,
) -> None:
    from busan_metro_congestion.ops.gpu_lock import GpuLockError

    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")

    # 1) health_and_drift 단계 규격 외 오류(손상된 Parquet 바이트) -> 안전 격리 + 자연어 로그 기록
    cfg.features_path.write_bytes(b"not-a-valid-parquet-file")
    health_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "critical",
                    "diagnosis": "피처 Parquet 파일이 손상되어 파싱에 실패했습니다.",
                    "suggested_actions": ["전처리 재실행"],
                },
            ),
            {
                "role": "assistant",
                "content": "피처 Parquet 손상으로 규격 외 오류가 발생해 Champion을 유지하고 중단했습니다.",
            },
        ]
    )
    orch_corrupt = OpsOrchestrator(
        config=cfg,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": False, "gap_days": 10},
        supervisor=OpsAgentSupervisor(backend=health_backend, reporter=reporter),
        unload_ollama_fn=lambda **kw: {"ok": True},
        today_provider=lambda: date(2026, 10, 20),
    )
    res_corrupt = orch_corrupt.run_sync_and_train()
    assert res_corrupt["ops_state"] == OPS_STATE_BLOCKED
    assert res_corrupt["action"] == "unexpected_error_logged"
    assert res_corrupt["stage"] == "health_and_drift"
    assert res_corrupt["incident_log_path"] is not None
    log_path = Path(res_corrupt["incident_log_path"])
    assert "stage=health_and_drift" in log_path.read_text(encoding="utf-8")

    # 2) gpu_lock 단계 규격 외 충돌(GpuLockError) -> 자연어 로그 기록
    cfg2 = _make_ops_config(tmp_path / "case2", with_features=True)
    reporter2 = OpsReporter(reports_dir=cfg2.ops_dir / "reports")

    class _FailingLock:
        def __enter__(self) -> None:
            raise GpuLockError("활성 학습 락 점유 중")

        def __exit__(self, *args: Any) -> None:
            return None

    orch_lock = OpsOrchestrator(
        config=cfg2,
        sync_fn=lambda **kw: {"status": "ok", "subway_changed": True, "gap_days": 5},
        train_fn=lambda **kw: {},
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter2),
        gpu_lock_factory=lambda: _FailingLock(),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_lock = orch_lock.run_sync_and_train()
    assert res_lock["ops_state"] == OPS_STATE_BLOCKED
    assert res_lock["stage"] == "gpu_lock"
    assert res_lock["error_type"] == "GpuLockError"
    assert "stage=gpu_lock" in Path(res_lock["incident_log_path"]).read_text(
        encoding="utf-8"
    )

    # 3) CLI 초기화 단계 규격 외 오류(깨진 config.yaml) -> cli_bootstrap 자연어 로그 기록
    bad_cfg = tmp_path / "broken_config.yaml"
    bad_cfg.write_text("project: [unclosed", encoding="utf-8")
    cli_ops_dir = tmp_path / "cli_ops"
    cli_res = ops_cli.main(
        [
            "--config",
            str(bad_cfg),
            "--ops-dir",
            str(cli_ops_dir),
            "--agent-backend",
            "disabled",
            "sync-and-train",
            "--dry-run",
        ]
    )
    assert cli_res["ops_state"] == OPS_STATE_BLOCKED
    assert cli_res["stage"] == "cli_bootstrap"
    assert Path(cli_res["incident_log_path"]).exists()
    assert "stage=cli_bootstrap" in Path(cli_res["incident_log_path"]).read_text(
        encoding="utf-8"
    )


def test_tier1b_champion_same_window_reval_and_run_pipeline_cli_flags(
    tmp_path: Path,
) -> None:
    """Tier 1b Champion 동일 미관측 구간 1:1 재평가(history_df + date_col='date') 및
    run_pipeline CLI 신규 플래그(--staging-dir, --archive-dir) 파싱을 검증한다.
    """
    from busan_metro_congestion.run_pipeline import build_parser as rp_build_parser

    parser = rp_build_parser()
    stg_arg = str(tmp_path / "stg")
    arch_arg = str(tmp_path / "arch")
    parsed_train = parser.parse_args(
        ["train", "--enforce-promotion-gate", "--staging-dir", stg_arg]
    )
    assert parsed_train.enforce_promotion_gate is True
    assert parsed_train.staging_dir == stg_arg

    parsed_pred = parser.parse_args(
        ["predict", "--days", "14", "--archive-dir", arch_arg]
    )
    assert parsed_pred.archive_dir == arch_arg

    fast_cfg = {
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
                },
            },
        },
    }
    out_dir = tmp_path / "t1b_baseline"

    # 1차 학습: 620일 (64% train 구간에도 YoY 364d 이후 유효 행 확보) -> Tier 1b Champion 생성
    f1 = tmp_path / "t1b_f1.parquet"
    make_synthetic_operational_df(
        date(2024, 1, 1), days=620, stations=(101,)
    ).write_parquet(f1)
    res1 = run_pipeline(
        step="train_eval",
        config_dict=fast_cfg,
        output_dir=out_dir,
        features_path=f1,
        enforce_promotion_gate=True,
    )
    assert res1["tier1b_available"] is True
    assert res1["primary_tier"] == "tier1b"
    assert res1["promoted"] is True

    # 2차 학습: 660일 (신규 40일 추가) -> Tier 1b Champion을 동일 미관측 구간에서 1:1 재평가
    f2 = tmp_path / "t1b_f2.parquet"
    make_synthetic_operational_df(
        date(2024, 1, 1), days=660, stations=(101,)
    ).write_parquet(f2)
    res2 = run_pipeline(
        step="train_eval",
        config_dict=fast_cfg,
        output_dir=out_dir,
        features_path=f2,
        enforce_promotion_gate=True,
    )
    assert res2["tier1b_available"] is True
    assert res2["comparison_mode"] == "same_window_reval"
    eval_comp = json.loads(
        (out_dir / "eval_comparison.json").read_text(encoding="utf-8")
    )
    assert eval_comp["champion_evaluated_tier"] == "tier1b"
    assert eval_comp["comparison_date_range"]["row_count"] >= 24


def test_date_run_dir_structure_preprocess_ordering_dry_run_and_cross_workflow_cooldown(
    tmp_path: Path,
) -> None:
    """날짜·시행별 폴더 구조, 경로 해석 보안, 전처리 선행 DAG, dry-run 비오염,
    워크플로우 간 쿨다운 격리 및 결정론적 일시 오류 1회 재시도를 통합 검증한다.
    """
    # 1) allocate_run_dir 순번 증가 + resolve_checkpoint_dir 경로 이탈 차단
    root = tmp_path / "alloc"
    d1, ds1, idx1 = allocate_run_dir(root, run_date=date(2026, 12, 2))
    d2, ds2, idx2 = allocate_run_dir(root, run_date=date(2026, 12, 2))
    d3, ds3, idx3 = allocate_run_dir(root, run_date=date(2026, 12, 3))
    assert (d1, ds1, idx1) == (root / "2026-12-02" / "run_001", "2026-12-02", 1)
    assert (d2, ds2, idx2) == (root / "2026-12-02" / "run_002", "2026-12-02", 2)
    assert (d3, ds3, idx3) == (root / "2026-12-03" / "run_001", "2026-12-03", 1)

    bad_ptr_root = tmp_path / "bad_ckpt_root"
    bad_ptr_root.mkdir()
    atomic_write_json(
        {"active_dir": "../../etc"}, bad_ptr_root / ACTIVE_CHECKPOINT_POINTER
    )
    with pytest.raises(ValueError, match="루트 디렉터리 외부"):
        resolve_checkpoint_dir(bad_ptr_root)

    # 2) Step 1.5 전처리가 Step 2 건강검진보다 선행되어 신규 오염 데이터가 학습 전에 BLOCKED 격리됨
    cfg_pre = _make_ops_config(tmp_path / "pre_order", with_features=True)
    reporter_pre = OpsReporter(reports_dir=cfg_pre.ops_dir / "reports")
    order: list[str] = []

    def _corrupting_preprocess() -> None:
        order.append("preprocess")
        corrupted = pl.read_parquet(cfg_pre.features_path).with_columns(
            pl.when((pl.col("station_id") == 101) & (pl.col("hour") == 1))
            .then(pl.lit(-99.0, dtype=pl.Float32))
            .otherwise(pl.col(TARGET_COL))
            .alias(TARGET_COL)
        )
        corrupted.write_parquet(cfg_pre.features_path)

    orch_pre = OpsOrchestrator(
        config=cfg_pre,
        sync_fn=lambda **kw: (
            order.append("sync")
            or {"status": "ok", "subway_changed": True, "gap_days": 3}
        ),
        preprocess_fn=_corrupting_preprocess,
        train_fn=lambda **kw: order.append("train") or {},
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter_pre),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_pre = orch_pre.run_sync_and_train()
    assert order == ["sync", "preprocess"]
    assert res_pre["ops_state"] == OPS_STATE_BLOCKED
    assert res_pre["action"] == "data_validation_blocked_champion_preserved"
    assert (
        Path(res_pre["run_dir"]) == cfg_pre.ops_dir / "runs" / "2026-10-20" / "run_001"
    )
    assert (Path(res_pre["run_dir"]) / "ops_run_manifest.json").exists()

    # 3) dry_run=True는 기존 운영 매니페스트(health_drift_report, ops_run_manifest, ops_state)를 덮어쓰지 않음
    orig_manifest_bytes = (cfg_pre.ops_dir / "ops_run_manifest.json").read_bytes()
    orig_health_bytes = (cfg_pre.ops_dir / "health_drift_report.json").read_bytes()
    orig_state_bytes = (cfg_pre.ops_dir / "ops_state.json").read_bytes()
    res_dry = orch_pre.run_sync_and_train(dry_run=True)
    assert res_dry["run_manifest_path"] is None
    assert (
        cfg_pre.ops_dir / "ops_run_manifest.json"
    ).read_bytes() == orig_manifest_bytes
    assert (
        cfg_pre.ops_dir / "health_drift_report.json"
    ).read_bytes() == orig_health_bytes
    assert (cfg_pre.ops_dir / "ops_state.json").read_bytes() == orig_state_bytes
    assert not (cfg_pre.ops_dir / "runs" / "2026-10-20" / "run_002").exists()

    # 4) 워크플로우 간 쿨다운·degraded_since 격리:
    # sync_and_train DEGRADED 진입 -> batch_predict NORMAL/BLOCKED 발생 -> 다음날 sync_and_train DEGRADED 7일 쿨다운 유지
    cfg_iso = _make_ops_config(tmp_path / "iso_wf", with_features=True)
    reporter_iso = OpsReporter(reports_dir=cfg_iso.ops_dir / "reports")
    t_day1 = datetime(2027, 1, 10, 1, 0, tzinfo=timezone.utc)

    def _run_degraded(ts: datetime) -> dict[str, Any]:
        orch = OpsOrchestrator(
            config=cfg_iso,
            sync_fn=lambda **kw: {
                "status": "ok",
                "subway_changed": False,
                "gap_days": 95,
            },
            supervisor=OpsAgentSupervisor(backend=None, reporter=reporter_iso),
            now_provider=lambda: ts,
            today_provider=lambda: ts.date(),
        )
        return orch.run_sync_and_train()

    r_deg1 = _run_degraded(t_day1)
    assert r_deg1["ops_state"] == OPS_STATE_DEGRADED
    assert r_deg1["agent"]["escalated"] is True
    degraded_since_d1 = OpsStateStore(cfg_iso.ops_dir / "ops_state.json").load()[
        "degraded_since"
    ]
    assert degraded_since_d1 is not None

    # 4시간 뒤 batch_predict 정상 실행 -> sync_and_train의 degraded_since가 초기화되지 않아야 함
    orch_pred_ok = OpsOrchestrator(
        config=cfg_iso,
        predict_fn=lambda **kw: {
            "status": "ok",
            "row_count": 37632,
            "fallback_ratio": 0.0,
            "max_gap_days": 10,
            "gap_days_limit": 77,
        },
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter_iso),
        now_provider=lambda: t_day1 + timedelta(hours=4),
        today_provider=lambda: t_day1.date(),
    )
    res_pok = orch_pred_ok.run_batch_predict(days=14)
    assert res_pok["ops_state"] == OPS_STATE_NORMAL
    assert (
        OpsStateStore(cfg_iso.ops_dir / "ops_state.json").load()["degraded_since"]
        == degraded_since_d1
    )

    # 같은 날 batch_predict 일시 실패(BLOCKED 에스컬레이션) 후에도 다음날 sync_and_train DEGRADED 7일 쿨다운이 깨지지 않아야 함
    orch_pred_fail = OpsOrchestrator(
        config=cfg_iso,
        predict_fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("io error")),
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter_iso),
        now_provider=lambda: t_day1 + timedelta(hours=6),
        today_provider=lambda: t_day1.date(),
    )
    res_pfail = orch_pred_fail.run_batch_predict(days=14)
    assert res_pfail["ops_state"] == OPS_STATE_BLOCKED
    assert res_pfail["agent"]["escalated"] is True

    r_deg2 = _run_degraded(t_day1 + timedelta(days=1))
    assert r_deg2["ops_state"] == OPS_STATE_DEGRADED
    assert r_deg2["agent"]["escalated"] is False
    assert r_deg2["agent"]["escalation_suppressed"] is True

    # 5) backend=None(결정론적 모드)에서도 일시 동기화 오류 1회 재시도 성공 시 장애 로그·Webhook 미발송
    cfg_det = _make_ops_config(tmp_path / "det_retry", with_features=True)
    wh_calls: list[dict[str, Any]] = []

    class _SpyChannel:
        channel_name = "spy"

        def notify(self, event: dict[str, Any]) -> dict[str, Any]:
            wh_calls.append(event)
            return {"channel": "spy", "sent": True, "skipped": False, "error": None}

    rep_det = OpsReporter(
        reports_dir=cfg_det.ops_dir / "reports",
        notification_channels=[_SpyChannel()],
    )
    attempts = {"n": 0}

    def _transient_once(**kw: Any) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("odcloud 504 transient")
        return {"status": "ok", "subway_changed": False, "gap_days": 5}

    orch_det = OpsOrchestrator(
        config=cfg_det,
        sync_fn=_transient_once,
        supervisor=OpsAgentSupervisor(backend=None, reporter=rep_det),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_det = orch_det.run_sync_and_train()
    assert attempts["n"] == 2
    assert res_det["ops_state"] == OPS_STATE_NORMAL
    assert wh_calls == []
    assert not rep_det.incident_log_path.exists()

    # 6) 직접 시행 폴더 경로와 체크포인트 루트 경로 모두 load_inference_artifacts가 정상 동작하는지 검증
    fast_cfg = {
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
    f_mini = tmp_path / "mini.parquet"
    make_synthetic_operational_df(
        date(2025, 1, 1), days=30, stations=(101,)
    ).write_parquet(f_mini)
    out_v = tmp_path / "versioned_ckpt"
    r_v1 = run_pipeline(
        step="train_eval",
        config_dict=fast_cfg,
        output_dir=out_v,
        features_path=f_mini,
    )
    r_v2 = run_pipeline(
        step="train_eval",
        config_dict=fast_cfg,
        output_dir=out_v,
        features_path=f_mini,
    )
    assert Path(r_v1["checkpoint_dir"]).name == "run_001"
    assert Path(r_v2["checkpoint_dir"]).name == "run_002"
    assert Path(r_v1["run_dir"]).name == "run_001"
    assert Path(r_v2["run_dir"]).name == "run_002"
    loaded_active = load_inference_artifacts(out_v / "checkpoints", track="fast")
    loaded_v1 = load_inference_artifacts(r_v1["checkpoint_dir"], track="fast")
    assert loaded_active.model_version == r_v2["model_version"]
    assert loaded_v1.model_version == r_v1["model_version"]
