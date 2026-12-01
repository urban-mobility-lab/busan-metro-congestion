"""MLOps 오케스트레이션 DAG, 3단계 상태 머신, Champion 동일 구간 재평가,
Staging 원자적 승격, CLI 및 GitHub Actions 워크플로우 계약 단위 테스트.

모든 테스트는 외부 OpenAPI·Ollama·GitHub 실호출 없이 오프라인 모킹과
합성 데이터·Git 추적 참조 데이터(`data/reference/`)만 사용한다.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
import yaml

import scripts.run_ops_pipeline as ops_cli
from busan_metro_congestion.config import PROJECT_ROOT
from busan_metro_congestion.modeling.predict import (
    atomic_write_json,
    get_checkpoint_paths,
)
from busan_metro_congestion.ops.agent import OpsAgentSupervisor
from busan_metro_congestion.ops.orchestrator import (
    OPS_STATE_BLOCKED,
    OPS_STATE_DEGRADED,
    OPS_STATE_NORMAL,
    OpsConfig,
    OpsOrchestrator,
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

    # 1) 정상 gray_zone + SHA-256 일치 -> 원자적 승격 및 staging_manifest 제거
    _create_fake_staging(stg_dir, model_version="0.2.0-gz-pass")
    res = promote_staged_checkpoints(
        staging_dir=stg_dir,
        checkpoint_dir=ckpt_dir,
        metrics_path=metrics_path,
    )
    assert res["promoted"] is True
    assert (
        json.loads((ckpt_dir / "model_manifest.json").read_text(encoding="utf-8"))[
            "model_version"
        ]
        == "0.2.0-gz-pass"
    )
    assert (
        json.loads(metrics_path.read_text(encoding="utf-8"))["model_version"]
        == "0.2.0-gz-pass"
    )
    assert not (stg_dir / "staging_manifest.json").exists()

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
        json.loads((ckpt_dir / "model_manifest.json").read_text(encoding="utf-8"))[
            "model_version"
        ]
        == "0.2.0-gz-pass"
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
        json.loads((ckpt_dir / "model_manifest.json").read_text(encoding="utf-8"))[
            "model_version"
        ]
        == "0.2.0-gz-pass"
    )


def test_champion_same_window_unseen_reval_and_gray_zone_staging(
    tmp_path: Path,
) -> None:
    """실제 run_pipeline 2회 연속 실행(기간 확장)으로 미관측 1:1 재평가와 gray_zone 스테이징을 검증한다."""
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

    # 2차 학습 (Challenger): 2025-01-01 ~ 60일간 -> 신규 미관측 구간(> 2025-01-30)에서 Champion 1:1 재평가
    f2 = tmp_path / "f2.parquet"
    make_synthetic_operational_df(
        date(2025, 1, 1), days=60, stations=(101, 102)
    ).write_parquet(f2)
    res2 = run_pipeline(
        step="train_eval",
        config_dict=fast_cfg,
        output_dir=out_dir,
        staging_dir=stg_dir,
        features_path=f2,
        enforce_promotion_gate=True,
    )
    assert res2["comparison_mode"] == "same_window_reval"
    eval_comp = json.loads(
        (out_dir / "eval_comparison.json").read_text(encoding="utf-8")
    )
    assert eval_comp["comparison_mode"] == "same_window_reval"
    assert eval_comp["champion_model_version"] == res1["model_version"]
    assert eval_comp["champion_diagnostics"] is not None
    assert eval_comp["challenger_comparison_diagnostics"] is not None
    assert eval_comp["comparison_date_range"]["row_count"] >= 24

    # 3차 실행: 강제 gray_zone 판정 시 production 보존 + checkpoints_staging에 SHA-256 매니페스트 저장
    orig_manifest = (out_dir / "checkpoints" / "model_manifest.json").read_bytes()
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
    assert res3["promoted"] is False
    assert res3["staged"] is True
    assert (
        out_dir / "checkpoints" / "model_manifest.json"
    ).read_bytes() == orig_manifest
    assert (stg_dir / "staging_manifest.json").exists()

    # 스테이징에서 운영 체크포인트로 원자적 승격
    promo = promote_staged_checkpoints(
        staging_dir=stg_dir,
        checkpoint_dir=out_dir / "checkpoints",
        metrics_path=out_dir / "metrics.json",
    )
    assert promo["promoted"] is True
    assert promo["model_version"] == res3["model_version"]


def test_orchestrator_skip_no_new_data_and_auto_promote_dag_order(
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

    # 2) 신규 월 데이터 적재 + auto_promote -> lock_enter -> train -> agent -> lock_exit 순서 검증
    auto_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "publish_ops_report",
                {"title": "월간 갱신 완료", "markdown_body": "RMSE 개선"},
            ),
            {"role": "assistant", "content": "월간 리포트 발행 완료"},
        ]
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
    assert events == ["sync", "lock_enter", "train", "lock_exit"]


def test_orchestrator_gray_zone_agent_promote_and_hold(tmp_path: Path) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    events: list[str] = []

    def train_gray_zone(**kw: Any) -> dict[str, Any]:
        _create_fake_staging(cfg.staging_dir, model_version="0.2.0-gz-ai")
        atomic_write_json(
            {
                "model_version": "0.2.0-gz-ai",
                "promotion_gate": {"decision": "gray_zone"},
            },
            cfg.eval_comparison_path,
        )
        return {
            "model_version": "0.2.0-gz-ai",
            "promoted": False,
            "staged": True,
            "staging_dir": str(cfg.staging_dir),
            "promotion_gate": {"decision": "gray_zone", "hard_guardrail_passed": True},
            "eval_comparison_path": str(cfg.eval_comparison_path),
        }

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
        train_fn=train_gray_zone,
        supervisor=OpsAgentSupervisor(backend=promote_backend, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_p = orch_p.run_sync_and_train()
    assert res_p["promoted"] is True
    assert res_p["action"] == "gray_zone_agent_promoted"
    assert (
        json.loads(
            (cfg.checkpoint_dir / "model_manifest.json").read_text(encoding="utf-8")
        )["model_version"]
        == "0.2.0-gz-ai"
    )

    # Case B: AI Agent가 hold 판정 -> 기존 Champion 유지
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
        train_fn=lambda **kw: (
            _create_fake_staging(cfg.staging_dir, model_version="0.2.0-gz-hold")
            and {
                "model_version": "0.2.0-gz-hold",
                "promoted": False,
                "staged": True,
                "staging_dir": str(cfg.staging_dir),
                "promotion_gate": {
                    "decision": "gray_zone",
                    "hard_guardrail_passed": True,
                },
                "eval_comparison_path": str(cfg.eval_comparison_path),
            }
        ),
        supervisor=OpsAgentSupervisor(backend=hold_backend, reporter=reporter),
        gpu_lock_factory=lambda: _DummyLock(events),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_h = orch_h.run_sync_and_train()
    assert res_h["promoted"] is False
    assert res_h["action"] == "gray_zone_hold"
    assert (
        json.loads(
            (cfg.checkpoint_dir / "model_manifest.json").read_text(encoding="utf-8")
        )["model_version"]
        == "0.2.0-gz-ai"
    )


def test_orchestrator_sync_transient_retry_and_failure_isolation(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    sync_attempts = {"n": 0}
    train_called = {"n": 0}

    # 1) 일시적 TimeoutError -> Agent가 1회 재시도 요청 -> 재시도 성공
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
        unload_ollama_fn=lambda **kw: {"ok": True},
        today_provider=lambda: date(2026, 10, 20),
    )
    res = orch.run_sync_and_train()
    assert sync_attempts["n"] == 2
    assert res["ops_state"] == OPS_STATE_NORMAL
    assert train_called["n"] == 0

    # 2) 영구 실패 -> train_fn 절대 미호출 + BLOCKED 격리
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
        unload_ollama_fn=lambda **kw: {"ok": True},
        today_provider=lambda: date(2026, 10, 20),
    )
    res_fail = orch_fail.run_sync_and_train()
    assert res_fail["ops_state"] == OPS_STATE_BLOCKED
    assert res_fail["promoted"] is False
    assert train_called["n"] == 0


def test_orchestrator_degraded_long_gap_cooldown_and_drift_trigger(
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

    # Day 1: 장기 공백 최초 진입 -> 에스컬레이션 허용
    r1 = _make_degraded_orch(day1).run_sync_and_train()
    assert r1["ops_state"] == OPS_STATE_DEGRADED
    assert r1["agent"]["escalated"] is True

    # Day 3: 7일 쿨다운 내 -> 중복 이슈 억제
    r2 = _make_degraded_orch(day1 + timedelta(days=2)).run_sync_and_train()
    assert r2["ops_state"] == OPS_STATE_DEGRADED
    assert r2["agent"]["escalated"] is False
    assert r2["agent"]["escalation_suppressed"] is True

    # Day 9: 7일 쿨다운 경과 -> 주간 경고 재발행 허용
    r3 = _make_degraded_orch(day1 + timedelta(days=8)).run_sync_and_train()
    assert r3["ops_state"] == OPS_STATE_DEGRADED
    assert r3["agent"]["escalated"] is True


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


def test_orchestrator_batch_predict_healthy_warning_and_failure_isolation(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    cfg.predictions_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.predictions_path.write_bytes(b"existing-champion-predictions")

    # 1) 높은 Tier 0 폴백 비율 -> DEGRADED 경고 + Agent 호출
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

    # 2) 추론 예외 발생 -> 기존 predictions.parquet 보존 + BLOCKED
    fail_orch = OpsOrchestrator(
        config=cfg,
        predict_fn=lambda **kw: (_ for _ in ()).throw(
            RuntimeError("checkpoint corrupt")
        ),
        supervisor=OpsAgentSupervisor(backend=None, reporter=reporter),
        today_provider=lambda: date(2026, 10, 20),
    )
    res_f = fail_orch.run_batch_predict(days=14)
    assert res_f["ops_state"] == OPS_STATE_BLOCKED
    assert cfg.predictions_path.read_bytes() == b"existing-champion-predictions"


def test_ops_cli_unlock_gpu_and_github_workflows_schema(tmp_path: Path) -> None:
    lock_file = tmp_path / ".gpu.lock"
    lock_file.write_text('{"run_id": "stale"}', encoding="utf-8")

    res = ops_cli.main(["--gpu-lock-path", str(lock_file), "unlock-gpu"])
    assert res["lock_removed"] is True
    assert not lock_file.exists()

    # 워크플로우 YAML 구문·스케줄·동시성·workflow_call 계약 검증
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
    # PyYAML은 'on' 키를 bool True로 파싱할 수 있으므로 양쪽 지원
    sync_on = sync_wf.get("on", sync_wf.get(True))
    pred_on = pred_wf.get("on", pred_wf.get(True))
    assert sync_on["schedule"][0]["cron"] == "0 16 * * *"
    assert pred_on["schedule"][0]["cron"] == "0 20 * * *"
    assert "workflow_call" in pred_on
    assert sync_wf["concurrency"]["group"] == "busan-metro-ops-pipeline"
    assert "workflow_call" in pred_wf["concurrency"]["group"]
    assert "refresh-predictions" in sync_wf["jobs"]


def test_orchestrator_hard_reject_blocks_promotion_and_preserves_champion(
    tmp_path: Path,
) -> None:
    cfg = _make_ops_config(tmp_path, with_features=True)
    reporter = OpsReporter(reports_dir=cfg.ops_dir / "reports")
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    orig_manifest = cfg.checkpoint_dir / "model_manifest.json"
    orig_manifest.write_text('{"model_version": "0.2.0-champion"}', encoding="utf-8")

    # LLM이 hard_reject에서도 promote를 시도하더라도 코드 가드레일이 차단하고 Champion 유지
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
    assert (
        json.loads(orig_manifest.read_text(encoding="utf-8"))["model_version"]
        == "0.2.0-champion"
    )


def test_sync_manifest_freshness_fields_and_cli_github_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.sync_operational_data import sync_operational_data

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

    # CLI _write_github_outputs 동작 검증
    gh_out = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    ops_cli._write_github_outputs(
        {"ops_state": "normal", "promoted": True, "action": "auto_promoted"}
    )
    text = gh_out.read_text(encoding="utf-8")
    assert "ops_state=normal\n" in text
    assert "promoted=true\n" in text
    assert "action=auto_promoted\n" in text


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
