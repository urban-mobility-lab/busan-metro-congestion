"""결정론적 MLOps 오케스트레이션, 3단계 상태 머신 및 Staging 원자적 승격 모듈.

책임 경계:
- 3단계 상태 머신(normal / degraded / blocked), DAG 실행 순서, 실패 격리,
  1회 지연 재시도, 알람 쿨다운(ops_state.json), GPU 락 획득·해제,
  Staging 체크포인트 SHA-256 검증 및 os.replace() 원자적 승격은 100% 코드로 강제한다.
- AI Supervisor는 회색 지대 판정, 비정형 예외 분류, 자연어 운영 리포트 작성만 수행한다.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import shutil
import tempfile
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from busan_metro_congestion.config import (
    ARTIFACTS_DIR,
    FEATURES_DATA_DIR,
    REFERENCE_DATA_DIR,
)
from busan_metro_congestion.modeling.predict import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_PREDICTIONS_PATH,
    KST,
    allocate_run_dir,
    atomic_write_json,
    get_checkpoint_paths,
    write_active_checkpoint_pointer,
)
from busan_metro_congestion.ops.agent import AgentContext, OpsAgentSupervisor
from busan_metro_congestion.ops.gpu_lock import (
    DEFAULT_GPU_LOCK_PATH,
    GpuTrainingLock,
    unload_ollama_model,
)
from busan_metro_congestion.ops.monitor import (
    DEFAULT_DRIFT_RMSE_RATIO_WARN,
    DEFAULT_FALLBACK_RATIO_WARN,
    DEFAULT_MISSING_HOUR_RATIO_WARN,
    DEFAULT_ZERO_RATIO_WARN,
    evaluate_inference_health,
    evaluate_prediction_drift,
    inspect_operational_data_health,
)
from busan_metro_congestion.ops.reporter import redact_secrets
from busan_metro_congestion.preprocess.gap_safe import GAP_DAYS

logger = logging.getLogger("ops_orchestrator")

OPS_STATE_NORMAL = "normal"
OPS_STATE_DEGRADED = "degraded"
OPS_STATE_BLOCKED = "blocked"

DEFAULT_OPS_DIR = ARTIFACTS_DIR / "ops"
DEFAULT_OPS_STATE_PATH = DEFAULT_OPS_DIR / "ops_state.json"
DEFAULT_SYNC_MANIFEST_PATH = DEFAULT_OPS_DIR / "sync_manifest.json"
DEFAULT_HEALTH_REPORT_PATH = DEFAULT_OPS_DIR / "health_drift_report.json"
DEFAULT_RUN_MANIFEST_PATH = DEFAULT_OPS_DIR / "ops_run_manifest.json"
DEFAULT_PREDICT_MANIFEST_PATH = (
    ARTIFACTS_DIR / "predictions" / "inference_manifest.json"
)
DEFAULT_PREDICT_ARCHIVE_DIR = ARTIFACTS_DIR / "predictions" / "history"
DEFAULT_STAGING_DIR = ARTIFACTS_DIR / "baseline" / "checkpoints_staging"
DEFAULT_METRICS_PATH = ARTIFACTS_DIR / "baseline" / "metrics.json"
DEFAULT_EVAL_COMPARISON_PATH = ARTIFACTS_DIR / "baseline" / "eval_comparison.json"

DEFAULT_ESCALATION_COOLDOWN_DAYS = 7


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_error_tail(exc: BaseException, max_lines: int = 100) -> str:
    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    joined = "".join(tb_lines).splitlines()
    return redact_secrets("\n".join(joined[-max_lines:]))


def _is_transient_error(exc: BaseException) -> bool:
    """일시적 네트워크/타임아웃/5xx 오류 여부를 판별한다."""
    import requests

    if isinstance(
        exc, (TimeoutError, ConnectionError, requests.Timeout, requests.ConnectionError)
    ):
        return True
    if isinstance(exc, requests.HTTPError):
        resp = getattr(exc, "response", None)
        if resp is not None and getattr(resp, "status_code", 0) >= 500:
            return True
    msg = str(exc).lower()
    transient_tokens = (
        "timeout",
        "temporarily unavailable",
        "502",
        "503",
        "504",
        "connection reset",
    )
    return any(tok in msg for tok in transient_tokens)


def _read_baseline_rmse(metrics_path: Path) -> float | None:
    if not metrics_path.exists():
        return None
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        primary = payload.get("primary_tier")
        if primary and primary in payload.get("tiers", {}):
            rmse = (
                payload["tiers"][primary].get("accurate_track_ensemble", {}).get("rmse")
            )
            if isinstance(rmse, (int, float)):
                return float(rmse)
        rmse = payload.get("models", {}).get("accurate_track_ensemble", {}).get("rmse")
        if isinstance(rmse, (int, float)):
            return float(rmse)
    except Exception:
        return None
    return None


def _release_gpu_memory(train_result: dict[str, Any] | None = None) -> None:
    """학습 직후 PyTorch 모델 참조와 CUDA 캐시를 해제해 후속 Ollama 로드 시 VRAM OOM을 방지한다."""
    if isinstance(train_result, dict):
        train_result.pop("models", None)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_staging_run_dir(staging_dir: Path) -> tuple[Path, Path | None]:
    """스테이징 디렉터리(직접 시행 폴더 또는 `latest_staging.json` 포인터 루트)를 해석한다."""
    direct_manifest = staging_dir / "staging_manifest.json"
    if direct_manifest.exists():
        return staging_dir, None

    pointer_path = staging_dir / "latest_staging.json"
    if pointer_path.exists():
        try:
            ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"스테이징 포인터({pointer_path})가 손상되었습니다: {exc}"
            ) from exc
        active_rel = str((ptr or {}).get("active_dir") or "").strip()
        if not active_rel:
            raise ValueError(
                f"스테이징 포인터({pointer_path})에 'active_dir'가 비어 있습니다."
            )
        target = staging_dir / active_rel
        try:
            target.resolve().relative_to(staging_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                f"스테이징 경로가 루트 외부를 가리킵니다: '{active_rel}'"
            ) from exc
        return target, pointer_path

    return staging_dir, None


def promote_staged_checkpoints(
    *,
    staging_dir: Path | str,
    checkpoint_dir: Path | str,
    metrics_path: Path | str,
    run_date: date | None = None,
) -> dict[str, Any]:
    """
    `gray_zone` 스테이징 체크포인트의 하드 가드레일 통과 토큰과 SHA-256 무결성을
    검증한 뒤 운영 `checkpoint_dir/YYYY-MM-DD/run_NNN/`에 원자적으로 커밋하고
    `active_checkpoint.json` 포인터를 `os.replace()`로 교체한다.
    """
    stg_input = Path(staging_dir)
    stg_dir, stg_pointer_path = _resolve_staging_run_dir(stg_input)
    ckpt_root = Path(checkpoint_dir)
    metrics_file = Path(metrics_path)
    stg_manifest_path = stg_dir / "staging_manifest.json"
    if not stg_manifest_path.exists():
        raise FileNotFoundError(
            f"스테이징 매니페스트가 존재하지 않습니다: {stg_manifest_path}"
        )

    stg_manifest = json.loads(stg_manifest_path.read_text(encoding="utf-8"))
    if stg_manifest.get("hard_guardrail_passed") is not True:
        raise PermissionError(
            "하드 가드레일 통과 토큰(hard_guardrail_passed=True)이 없어 승격이 거부되었습니다."
        )
    if stg_manifest.get("gate_decision") != "gray_zone":
        raise PermissionError(
            f"스테이징 승격은 gray_zone 판정 후보에만 허용됩니다: {stg_manifest.get('gate_decision')}"
        )

    files_meta = stg_manifest.get("files")
    if not isinstance(files_meta, dict) or "manifest" not in files_meta:
        raise ValueError("staging_manifest.json의 'files' 목록이 유효하지 않습니다.")

    valid_keys = set(get_checkpoint_paths(ckpt_root, resolve_active=False).keys())

    # 1단계: 모든 스테이징 파일 존재 및 SHA-256 검증 (대상 폴더 할당 전에 선검증)
    verified_entries: list[tuple[str, Path]] = []
    manifest_entry: tuple[str, Path] | None = None
    for key, meta in files_meta.items():
        if key not in valid_keys:
            raise ValueError(f"알 수 없는 체크포인트 키입니다: {key}")
        filename = str(meta.get("filename") or "")
        expected_sha = str(meta.get("sha256") or "")
        src = stg_dir / filename
        if not src.exists():
            raise FileNotFoundError(f"스테이징 체크포인트 파일이 누락되었습니다: {src}")
        actual_sha = _sha256_file(src)
        if actual_sha != expected_sha:
            raise ValueError(
                f"스테이징 파일 무결성(SHA-256) 불일치: {src.name} "
                f"(기대={expected_sha}, 실제={actual_sha})"
            )
        entry = (key, src)
        if key == "manifest":
            manifest_entry = entry
        else:
            verified_entries.append(entry)

    if manifest_entry is None:
        raise ValueError("스테이징 파일 목록에 'manifest'가 누락되었습니다.")

    # 2단계: 신규 날짜·시행 폴더 할당 후 임시 파일 경유 일괄 os.replace() (model_manifest.json 최후 커밋)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    target_run_dir, promo_date_str, promo_run_idx = allocate_run_dir(
        ckpt_root, run_date=run_date
    )
    target_paths = get_checkpoint_paths(target_run_dir, resolve_active=False)
    ordered_entries = [
        (k, src, target_paths[k]) for k, src in [*verified_entries, manifest_entry]
    ]

    staged_copies: list[tuple[str, Path, Path]] = []
    try:
        for key, src, dst in ordered_entries:
            fd, tmp_name = tempfile.mkstemp(
                dir=target_run_dir,
                prefix=f".{dst.stem}_",
                suffix=f".tmp{dst.suffix}",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            staged_copies.append((key, tmp_path, dst))
            shutil.copyfile(src, tmp_path)

        for _, tmp_path, dst in staged_copies:
            os.replace(tmp_path, dst)

        active_pointer_path = write_active_checkpoint_pointer(
            ckpt_root,
            target_run_dir,
            model_version=str(stg_manifest.get("model_version") or ""),
            primary_tier=stg_manifest.get("primary_tier"),
            run_date=promo_date_str,
            run_index=promo_run_idx,
        )
    except Exception:
        for _, tmp_path, _ in staged_copies:
            tmp_path.unlink(missing_ok=True)
        shutil.rmtree(target_run_dir, ignore_errors=True)
        raise

    if isinstance(stg_manifest.get("metrics"), dict):
        atomic_write_json(stg_manifest["metrics"], metrics_file)

    # 승격 완료된 스테이징 매니페스트 및 포인터 제거 (재승격 방지)
    stg_manifest_path.unlink(missing_ok=True)
    if stg_pointer_path is not None:
        stg_pointer_path.unlink(missing_ok=True)
    elif (stg_dir.parent.parent / "latest_staging.json").exists():
        (stg_dir.parent.parent / "latest_staging.json").unlink(missing_ok=True)

    logger.info(
        "gray_zone 스테이징 체크포인트 원자적 승격 완료: version=%s -> %s (active=%s)",
        stg_manifest.get("model_version"),
        target_run_dir,
        active_pointer_path,
    )
    return {
        "promoted": True,
        "model_version": stg_manifest.get("model_version"),
        "run_date": promo_date_str,
        "run_index": promo_run_idx,
        "checkpoint_dir": str(target_run_dir),
        "checkpoint_root": str(ckpt_root),
        "active_checkpoint_path": str(active_pointer_path),
        "promoted_files": {k: str(dst) for k, _, dst in staged_copies},
    }


class OpsStateStore:
    """운영 상태 전이·알람 쿨다운·1회 재시도 예산을 관리하는 JSON 상태 저장소."""

    def __init__(self, path: Path | str = DEFAULT_OPS_STATE_PATH) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "last_state": OPS_STATE_NORMAL,
                "degraded_since": None,
                "last_escalation_at": None,
                "last_escalation_state": None,
                "last_escalation_reason": None,
                "last_escalations": {},
                "last_retry_date": None,
                "last_promoted_version": None,
                "last_run_at": None,
            }
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                return {"last_state": OPS_STATE_NORMAL, "last_escalations": {}}
            if not isinstance(loaded.get("last_escalations"), dict):
                loaded["last_escalations"] = {}
            return loaded
        except (OSError, ValueError):
            return {"last_state": OPS_STATE_NORMAL, "last_escalations": {}}

    def save(self, state: dict[str, Any]) -> Path:
        return atomic_write_json(state, self.path)

    @staticmethod
    def _escalation_key(
        *,
        current_state: str,
        reason: str,
        workflow: str | None = None,
    ) -> str:
        prefix = f"{workflow}:" if workflow else ""
        return f"{prefix}{current_state}:{reason}"

    @staticmethod
    def can_escalate(
        state: dict[str, Any],
        *,
        current_state: str,
        reason: str,
        now_utc: datetime,
        cooldown_days: int = DEFAULT_ESCALATION_COOLDOWN_DAYS,
        workflow: str | None = None,
    ) -> bool:
        """워크플로우·상태·사유별 쿨다운을 독립 추적해 중복 이슈 폭주와 교차 상태 쿨다운 리셋을 방지한다."""
        cooldown = (
            timedelta(hours=12)
            if current_state == OPS_STATE_BLOCKED
            else timedelta(days=max(int(cooldown_days), 1))
        )

        # 1) 워크플로우·상태·사유별 개별 이력 우선 검사
        esc_map = state.get("last_escalations")
        if isinstance(esc_map, dict) and esc_map:
            key = OpsStateStore._escalation_key(
                current_state=current_state, reason=reason, workflow=workflow
            )
            ts_raw = esc_map.get(key)
            if not ts_raw and workflow is not None:
                ts_raw = esc_map.get(
                    OpsStateStore._escalation_key(
                        current_state=current_state, reason=reason, workflow=None
                    )
                )
            if not ts_raw:
                return True
            try:
                last_esc = datetime.fromisoformat(str(ts_raw))
                if last_esc.tzinfo is None:
                    last_esc = last_esc.replace(tzinfo=timezone.utc)
            except ValueError:
                return True
            return (now_utc - last_esc) >= cooldown

        # 2) 레거시 단일 필드 스키마 호환 폴백
        prev_state = state.get("last_escalation_state")
        prev_reason = state.get("last_escalation_reason")
        last_esc_raw = state.get("last_escalation_at")

        if not last_esc_raw or prev_state != current_state:
            return True
        if current_state == OPS_STATE_BLOCKED and prev_reason != reason:
            return True

        try:
            last_esc = datetime.fromisoformat(str(last_esc_raw))
            if last_esc.tzinfo is None:
                last_esc = last_esc.replace(tzinfo=timezone.utc)
        except ValueError:
            return True

        return (now_utc - last_esc) >= cooldown

    @staticmethod
    def is_retry_eligible(state: dict[str, Any], *, today: date) -> bool:
        return state.get("last_retry_date") != today.isoformat()


@dataclass
class OpsConfig:
    """운영 오케스트레이션 경로 및 임계치 설정."""

    ops_dir: Path = DEFAULT_OPS_DIR
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR
    staging_dir: Path = DEFAULT_STAGING_DIR
    metrics_path: Path = DEFAULT_METRICS_PATH
    eval_comparison_path: Path = DEFAULT_EVAL_COMPARISON_PATH
    features_path: Path = FEATURES_DATA_DIR / "metro_features_operational.parquet"
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH
    predict_manifest_path: Path = DEFAULT_PREDICT_MANIFEST_PATH
    predict_archive_dir: Path = DEFAULT_PREDICT_ARCHIVE_DIR
    station_master_path: Path = REFERENCE_DATA_DIR / "station_master.parquet"
    calendar_master_path: Path = REFERENCE_DATA_DIR / "calendar_master.parquet"
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH
    gap_days_limit: int = GAP_DAYS
    horizon_days: int = 14
    fallback_ratio_warn: float = DEFAULT_FALLBACK_RATIO_WARN
    drift_rmse_ratio_warn: float = DEFAULT_DRIFT_RMSE_RATIO_WARN
    zero_ratio_warn: float = DEFAULT_ZERO_RATIO_WARN
    missing_hour_ratio_warn: float = DEFAULT_MISSING_HOUR_RATIO_WARN
    escalation_cooldown_days: int = DEFAULT_ESCALATION_COOLDOWN_DAYS
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    gpu_lock_owner: str | None = None


class OpsOrchestrator:
    """결정론적 MLOps DAG 오케스트레이터 (3단계 상태 머신 + AI Supervisor 연동)."""

    def __init__(
        self,
        *,
        config: OpsConfig,
        sync_fn: Callable[..., dict[str, Any]] | None = None,
        preprocess_fn: Callable[..., Any] | None = None,
        train_fn: Callable[..., dict[str, Any]] | None = None,
        predict_fn: Callable[..., dict[str, Any]] | None = None,
        supervisor: OpsAgentSupervisor | None = None,
        gpu_lock_factory: Callable[..., Any] | None = None,
        unload_ollama_fn: Callable[..., dict[str, Any]] | None = None,
        now_provider: Callable[[], datetime] | None = None,
        today_provider: Callable[[], date] | None = None,
    ) -> None:
        self.cfg = config
        self._sync_fn = sync_fn
        self._preprocess_fn = preprocess_fn
        self._train_fn = train_fn
        self._predict_fn = predict_fn
        self._supervisor = supervisor
        self._gpu_lock_factory = gpu_lock_factory or self._default_gpu_lock
        self._unload_ollama_fn = unload_ollama_fn or unload_ollama_model
        self._now_provider = now_provider or (lambda: datetime.now(timezone.utc))
        self._today_provider = today_provider or (lambda: datetime.now(KST).date())
        self._state_store = OpsStateStore(self.cfg.ops_dir / "ops_state.json")

    def _default_gpu_lock(self) -> GpuTrainingLock:
        owner = (
            self.cfg.gpu_lock_owner
            or os.getenv("OPS_GPU_LOCK_OWNER", "").strip()
            or "ops_orchestrator"
        )
        return GpuTrainingLock(
            lock_path=self.cfg.gpu_lock_path,
            owner=owner,
            ollama_base_url=self.cfg.ollama_base_url,
            ollama_model=self.cfg.ollama_model,
            now_provider=self._now_provider,
        )

    def _maybe_unload_ollama(self) -> None:
        """로컬 Ollama 백엔드를 사용 중일 때 호출 완료 후 VRAM을 즉시 반환한다."""
        if (
            self._supervisor is not None
            and getattr(self._supervisor, "_backend", None) is not None
            and self._supervisor._backend.backend_name == "ollama"
        ):
            self._unload_ollama_fn(
                base_url=self.cfg.ollama_base_url,
                model_name=self.cfg.ollama_model,
            )

    def _invoke_agent(self, context: AgentContext) -> dict[str, Any] | None:
        if self._supervisor is None:
            return None
        outcome = self._supervisor.run(context)
        return outcome.to_dict()

    def _update_state_and_save_manifest(
        self,
        *,
        state: dict[str, Any],
        ops_state: str,
        run_manifest: dict[str, Any],
        workflow: str = "sync_and_train",
        escalation_reason: str | None = None,
        agent_result: dict[str, Any] | None = None,
        promoted_version: str | None = None,
        retry_used_today: bool = False,
        persist_state: bool = True,
        write_manifest: bool = True,
        ops_run_dir: Path | None = None,
        manifest_filename: str = "ops_run_manifest.json",
    ) -> dict[str, Any]:
        now = self._now_provider()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        today = self._today_provider()

        if ops_run_dir is not None:
            run_manifest["run_dir"] = str(ops_run_dir)

        if persist_state:
            state["last_state"] = ops_state
            state["last_run_at"] = now.isoformat()
            workflows_state = state.setdefault("workflows", {})
            if isinstance(workflows_state, dict):
                workflows_state[workflow] = {
                    "last_state": ops_state,
                    "last_run_at": now.isoformat(),
                    "run_dir": str(ops_run_dir) if ops_run_dir is not None else None,
                }
            # sync_and_train 장기 공백(degraded_since)이 batch_predict 정상 실행으로 덮어쓰이지 않도록 격리
            if workflow == "sync_and_train":
                if ops_state == OPS_STATE_DEGRADED:
                    if not state.get("degraded_since"):
                        state["degraded_since"] = now.isoformat()
                elif ops_state == OPS_STATE_NORMAL:
                    state["degraded_since"] = None

            if retry_used_today:
                state["last_retry_date"] = today.isoformat()
            if promoted_version:
                state["last_promoted_version"] = promoted_version
            if agent_result and agent_result.get("escalated"):
                state["last_escalation_at"] = now.isoformat()
                state["last_escalation_state"] = ops_state
                state["last_escalation_reason"] = escalation_reason
                if escalation_reason:
                    esc_map = state.setdefault("last_escalations", {})
                    if isinstance(esc_map, dict):
                        esc_key = OpsStateStore._escalation_key(
                            current_state=ops_state,
                            reason=escalation_reason,
                            workflow=workflow,
                        )
                        esc_map[esc_key] = now.isoformat()

            self._state_store.save(state)

        if write_manifest:
            if ops_run_dir is not None:
                atomic_write_json(run_manifest, ops_run_dir / manifest_filename)
            manifest_path = self.cfg.ops_dir / manifest_filename
            atomic_write_json(run_manifest, manifest_path)
            run_manifest["run_manifest_path"] = str(manifest_path)
        else:
            run_manifest["run_manifest_path"] = None
        return run_manifest

    def _handle_unexpected_error(
        self,
        *,
        workflow: str,
        stage: str,
        exc: BaseException,
        state: dict[str, Any],
        now: datetime,
        dry_run: bool,
        ops_run_dir: Path | None = None,
        sync_manifest: dict[str, Any] | None = None,
        health_drift_report: dict[str, Any] | None = None,
        inference_manifest: dict[str, Any] | None = None,
        retry_used: bool = False,
        manifest_filename: str = "ops_run_manifest.json",
    ) -> dict[str, Any]:
        """사전 분류되지 않은 규격 외 예외를 포착해 AI Agent 자연어 장애 로그를 남기고 안전 격리한다."""
        err_type = type(exc).__name__
        err_tail = _format_error_tail(exc)
        logger.exception(
            "규격 외 예외 발생 (workflow=%s, stage=%s): %s", workflow, stage, exc
        )
        reason = f"unexpected_{stage}_{err_type}"
        esc_allowed = self._state_store.can_escalate(
            state,
            current_state=OPS_STATE_BLOCKED,
            reason=reason,
            now_utc=now,
            cooldown_days=self.cfg.escalation_cooldown_days,
            workflow=workflow,
        )
        agent_result = self._invoke_agent(
            AgentContext(
                event_type="unexpected_error",
                ops_state=OPS_STATE_BLOCKED,
                stage=stage,
                error_type=err_type,
                hard_guardrail_passed=False,
                retry_eligible=False,
                escalation_allowed=esc_allowed,
                sync_manifest=sync_manifest,
                health_drift_report=health_drift_report,
                inference_manifest=inference_manifest,
                error_tail=err_tail,
            )
        )
        self._maybe_unload_ollama()
        run_manifest = {
            "workflow": workflow,
            "status": "blocked",
            "ops_state": OPS_STATE_BLOCKED,
            "action": "unexpected_error_logged",
            "stage": stage,
            "error_type": err_type,
            "error": redact_secrets(str(exc)),
            "promoted": False,
            "incident_log_path": (agent_result or {}).get("incident_log_path"),
            "sync_manifest": sync_manifest,
            "health_drift_report": health_drift_report,
            "inference_manifest": inference_manifest,
            "agent": agent_result,
            "executed_at": now.isoformat(),
        }
        return self._update_state_and_save_manifest(
            state=state,
            ops_state=OPS_STATE_BLOCKED,
            run_manifest=run_manifest,
            workflow=workflow,
            escalation_reason=reason,
            agent_result=agent_result,
            retry_used_today=retry_used,
            persist_state=not dry_run,
            write_manifest=not dry_run,
            ops_run_dir=ops_run_dir,
            manifest_filename=manifest_filename,
        )

    def run_sync_and_train(
        self,
        *,
        force_train: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Workflow 1: 동기화 → (필요 시) 전처리 → 데이터 건강·드리프트 진단 → 3단계 분기 → 2-Tier 학습 → 승격 게이트/AI 판정."""
        if self._sync_fn is None:
            raise RuntimeError("sync_fn이 주입되지 않았습니다.")

        now = self._now_provider()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        today = self._today_provider()
        state = self._state_store.load()
        ops_run_dir: Path | None = None
        if not dry_run:
            ops_run_dir, _, _ = allocate_run_dir(
                self.cfg.ops_dir / "runs", run_date=today
            )
        sync_manifest_path = self.cfg.ops_dir / "sync_manifest.json"
        health_report_path = self.cfg.ops_dir / "health_drift_report.json"

        # [Step 1] 운영 데이터 동기화 (+ 일시 오류 시 AI/결정론적 판정 기반 1회 재시도)
        sync_manifest: dict[str, Any] | None = None
        sync_error: Exception | None = None
        retry_used = False
        agent_result: dict[str, Any] | None = None
        combined_diag: dict[str, Any] | None = None
        current_stage = "sync"

        try:
            sync_manifest = self._sync_fn(
                dry_run=dry_run,
                manifest_path=sync_manifest_path,
                reference_today=today,
            )
        except Exception as exc:
            sync_error = exc
            err_tail = _format_error_tail(exc)
            transient = _is_transient_error(exc)
            retry_eligible = transient and self._state_store.is_retry_eligible(
                state, today=today
            )
            esc_allowed = self._state_store.can_escalate(
                state,
                current_state=OPS_STATE_BLOCKED,
                reason="sync_failure",
                now_utc=now,
                cooldown_days=self.cfg.escalation_cooldown_days,
                workflow="sync_and_train",
            )
            agent_result = self._invoke_agent(
                AgentContext(
                    event_type="blocked",
                    ops_state=OPS_STATE_BLOCKED,
                    stage="sync",
                    error_type=type(exc).__name__,
                    hard_guardrail_passed=False,
                    retry_eligible=retry_eligible,
                    escalation_allowed=esc_allowed,
                    error_tail=err_tail,
                )
            )
            self._maybe_unload_ollama()

            should_retry = (
                bool(agent_result and agent_result.get("retry_requested"))
                or (self._supervisor is None and retry_eligible)
            ) and retry_eligible
            if should_retry:
                retry_used = True
                logger.warning(
                    "일시적 동기화 오류 판별 -> 1회 지연 재시도를 실행합니다."
                )
                try:
                    sync_manifest = self._sync_fn(
                        dry_run=dry_run,
                        manifest_path=sync_manifest_path,
                        reference_today=today,
                    )
                    sync_error = None
                except Exception as retry_exc:
                    sync_error = retry_exc
                    agent_result = self._invoke_agent(
                        AgentContext(
                            event_type="blocked",
                            ops_state=OPS_STATE_BLOCKED,
                            stage="sync_retry",
                            error_type=type(retry_exc).__name__,
                            hard_guardrail_passed=False,
                            retry_eligible=False,
                            escalation_allowed=esc_allowed,
                            error_tail=_format_error_tail(retry_exc),
                        )
                    )
                    self._maybe_unload_ollama()

        if sync_error is not None or sync_manifest is None:
            run_manifest = {
                "workflow": "sync_and_train",
                "status": "blocked",
                "ops_state": OPS_STATE_BLOCKED,
                "action": "sync_failed_champion_preserved",
                "stage": "sync",
                "error_type": type(sync_error).__name__ if sync_error else None,
                "promoted": False,
                "retry_attempted": retry_used,
                "error": redact_secrets(str(sync_error)),
                "incident_log_path": (agent_result or {}).get("incident_log_path"),
                "agent": agent_result,
                "executed_at": now.isoformat(),
            }
            return self._update_state_and_save_manifest(
                state=state,
                ops_state=OPS_STATE_BLOCKED,
                run_manifest=run_manifest,
                workflow="sync_and_train",
                escalation_reason="sync_failure",
                agent_result=agent_result,
                retry_used_today=retry_used,
                persist_state=not dry_run,
                write_manifest=not dry_run,
                ops_run_dir=ops_run_dir,
            )

        try:
            if not dry_run:
                if ops_run_dir is not None:
                    atomic_write_json(sync_manifest, ops_run_dir / "sync_manifest.json")
                if not sync_manifest_path.exists():
                    atomic_write_json(sync_manifest, sync_manifest_path)

            subway_changed = bool(sync_manifest.get("subway_changed", False))
            any_data_changed = bool(
                sync_manifest.get("any_data_changed", subway_changed)
            )

            # [Step 1.5] 신규 동기화 데이터 반영을 위해 건강검진·드리프트 진단 전에 피처 전처리 선행
            if (
                not dry_run
                and self._preprocess_fn is not None
                and (
                    subway_changed
                    or any_data_changed
                    or not self.cfg.features_path.exists()
                )
            ):
                current_stage = "preprocess"
                self._preprocess_fn()

            # [Step 2] 데이터 건강검진 및 실현 오차 드리프트 모니터링
            current_stage = "health_and_drift"
            health_report: dict[str, Any] | None = None
            drift_report: dict[str, Any] | None = None
            if self.cfg.features_path.exists():
                actuals_df = pl.read_parquet(self.cfg.features_path)
                health_report = inspect_operational_data_health(
                    actuals_df=actuals_df,
                    station_master_path=self.cfg.station_master_path,
                    calendar_master_path=self.cfg.calendar_master_path,
                    reference_date=today,
                    gap_days_limit=self.cfg.gap_days_limit,
                    horizon_days=self.cfg.horizon_days,
                    zero_ratio_warn=self.cfg.zero_ratio_warn,
                    missing_hour_ratio_warn=self.cfg.missing_hour_ratio_warn,
                )
                drift_report = evaluate_prediction_drift(
                    actuals_df=actuals_df,
                    archive_dir=self.cfg.predict_archive_dir,
                    baseline_rmse=_read_baseline_rmse(self.cfg.metrics_path),
                    drift_rmse_ratio_warn=self.cfg.drift_rmse_ratio_warn,
                )
                combined_diag = {
                    "evaluated_at": now.isoformat(),
                    "data_health": health_report,
                    "prediction_drift": drift_report,
                }
                if not dry_run:
                    if ops_run_dir is not None:
                        atomic_write_json(
                            combined_diag, ops_run_dir / "health_drift_report.json"
                        )
                    atomic_write_json(combined_diag, health_report_path)
            else:
                combined_diag = {
                    "evaluated_at": now.isoformat(),
                    "data_health": None,
                    "prediction_drift": None,
                }

            # [Step 3] 3단계 상태 머신 분기
            current_stage = "state_routing"
            gap_days = sync_manifest.get("gap_days")
            if gap_days is None and health_report is not None:
                gap_days = (health_report.get("metrics") or {}).get("gap_days")

            drift_detected = bool((drift_report or {}).get("drift_detected", False))

            # 3-A. BLOCKED: 치명적 데이터 무결성/달력 커버리지 오류
            if health_report is not None and health_report.get("status") == "critical":
                esc_allowed = self._state_store.can_escalate(
                    state,
                    current_state=OPS_STATE_BLOCKED,
                    reason="data_health_critical",
                    now_utc=now,
                    cooldown_days=self.cfg.escalation_cooldown_days,
                    workflow="sync_and_train",
                )
                agent_result = self._invoke_agent(
                    AgentContext(
                        event_type="blocked",
                        ops_state=OPS_STATE_BLOCKED,
                        stage="health_and_drift",
                        error_type="DataHealthCritical",
                        hard_guardrail_passed=False,
                        retry_eligible=False,
                        escalation_allowed=esc_allowed,
                        sync_manifest=sync_manifest,
                        health_drift_report=combined_diag,
                    )
                )
                self._maybe_unload_ollama()
                run_manifest = {
                    "workflow": "sync_and_train",
                    "status": "blocked",
                    "ops_state": OPS_STATE_BLOCKED,
                    "action": "data_validation_blocked_champion_preserved",
                    "promoted": False,
                    "gap_days": gap_days,
                    "incident_log_path": (agent_result or {}).get("incident_log_path"),
                    "sync_manifest": sync_manifest,
                    "health_drift_report": combined_diag,
                    "agent": agent_result,
                    "executed_at": now.isoformat(),
                }
                return self._update_state_and_save_manifest(
                    state=state,
                    ops_state=OPS_STATE_BLOCKED,
                    run_manifest=run_manifest,
                    workflow="sync_and_train",
                    escalation_reason="data_health_critical",
                    agent_result=agent_result,
                    retry_used_today=retry_used,
                    persist_state=not dry_run,
                    write_manifest=not dry_run,
                    ops_run_dir=ops_run_dir,
                )

            # 3-B. DEGRADED: 장기 공백(gap_days > gap_days_limit) -> 재학습 스킵, Tier 0 폴백 유지
            if (
                isinstance(gap_days, (int, float))
                and gap_days > self.cfg.gap_days_limit
                and not subway_changed
                and not force_train
            ):
                esc_allowed = self._state_store.can_escalate(
                    state,
                    current_state=OPS_STATE_DEGRADED,
                    reason="long_data_gap",
                    now_utc=now,
                    cooldown_days=self.cfg.escalation_cooldown_days,
                    workflow="sync_and_train",
                )
                agent_result = self._invoke_agent(
                    AgentContext(
                        event_type="degraded",
                        ops_state=OPS_STATE_DEGRADED,
                        stage="state_routing",
                        error_type="LongDataGap",
                        hard_guardrail_passed=False,
                        retry_eligible=False,
                        escalation_allowed=esc_allowed,
                        sync_manifest=sync_manifest,
                        health_drift_report=combined_diag,
                    )
                )
                self._maybe_unload_ollama()
                run_manifest = {
                    "workflow": "sync_and_train",
                    "status": "degraded",
                    "ops_state": OPS_STATE_DEGRADED,
                    "action": "long_gap_skip_train_tier0_fallback",
                    "promoted": False,
                    "gap_days": int(gap_days),
                    "incident_log_path": (agent_result or {}).get("incident_log_path"),
                    "sync_manifest": sync_manifest,
                    "health_drift_report": combined_diag,
                    "agent": agent_result,
                    "executed_at": now.isoformat(),
                }
                return self._update_state_and_save_manifest(
                    state=state,
                    ops_state=OPS_STATE_DEGRADED,
                    run_manifest=run_manifest,
                    workflow="sync_and_train",
                    escalation_reason="long_data_gap",
                    agent_result=agent_result,
                    retry_used_today=retry_used,
                    persist_state=not dry_run,
                    write_manifest=not dry_run,
                    ops_run_dir=ops_run_dir,
                )

            # 3-C. NORMAL (트리거 미충족): 신규 월 데이터·드리프트·강제 학습 모두 없음 -> 즉시 스킵
            should_train = subway_changed or drift_detected or force_train
            if not should_train or dry_run:
                action = "dry_run_no_train" if dry_run else "skipped_no_new_data"
                run_manifest = {
                    "workflow": "sync_and_train",
                    "status": "ok",
                    "ops_state": OPS_STATE_NORMAL,
                    "action": action,
                    "promoted": False,
                    "trigger_reasons": {
                        "subway_changed": subway_changed,
                        "drift_detected": drift_detected,
                        "force_train": force_train,
                    },
                    "gap_days": gap_days,
                    "sync_manifest": sync_manifest,
                    "health_drift_report": combined_diag,
                    "agent": None,
                    "executed_at": now.isoformat(),
                }
                return self._update_state_and_save_manifest(
                    state=state,
                    ops_state=OPS_STATE_NORMAL,
                    run_manifest=run_manifest,
                    workflow="sync_and_train",
                    retry_used_today=retry_used,
                    persist_state=not dry_run,
                    write_manifest=not dry_run,
                    ops_run_dir=ops_run_dir,
                )

            # [Step 4] NORMAL (재학습 진입): GPU 락 획득 + Ollama 언로드 -> 학습 -> VRAM 해제 -> 게이트/AI 판정 -> 락 해제
            if self._train_fn is None:
                raise RuntimeError("train_fn이 주입되지 않았습니다.")

            promoted = False
            promoted_version: str | None = None
            promoted_checkpoint_dir: str | None = None
            train_result: dict[str, Any] | None = None
            eval_comparison: dict[str, Any] | None = None
            final_ops_state = OPS_STATE_NORMAL
            action = "trained"
            escalation_reason: str | None = None

            current_stage = "gpu_lock"
            with self._gpu_lock_factory():
                current_stage = "train"
                try:
                    train_result = self._train_fn(
                        enforce_promotion_gate=True,
                        staging_dir=self.cfg.staging_dir,
                    )
                except Exception as exc:
                    err_type_name = type(exc).__name__
                    err_msg_safe = redact_secrets(str(exc))
                    err_tail = _format_error_tail(exc)
                    _release_gpu_memory()
                    final_ops_state = OPS_STATE_BLOCKED
                    action = "train_failed_champion_preserved"
                    escalation_reason = "train_failure"
                    esc_allowed = self._state_store.can_escalate(
                        state,
                        current_state=OPS_STATE_BLOCKED,
                        reason="train_failure",
                        now_utc=now,
                        cooldown_days=self.cfg.escalation_cooldown_days,
                        workflow="sync_and_train",
                    )
                    agent_result = self._invoke_agent(
                        AgentContext(
                            event_type="blocked",
                            ops_state=OPS_STATE_BLOCKED,
                            stage="train",
                            error_type=err_type_name,
                            hard_guardrail_passed=False,
                            retry_eligible=False,
                            escalation_allowed=esc_allowed,
                            sync_manifest=sync_manifest,
                            health_drift_report=combined_diag,
                            error_tail=err_tail,
                        )
                    )
                    run_manifest = {
                        "workflow": "sync_and_train",
                        "status": "blocked",
                        "ops_state": final_ops_state,
                        "action": action,
                        "stage": "train",
                        "error_type": err_type_name,
                        "promoted": False,
                        "error": err_msg_safe,
                        "incident_log_path": (agent_result or {}).get(
                            "incident_log_path"
                        ),
                        "sync_manifest": sync_manifest,
                        "health_drift_report": combined_diag,
                        "agent": agent_result,
                        "executed_at": now.isoformat(),
                    }
                    return self._update_state_and_save_manifest(
                        state=state,
                        ops_state=final_ops_state,
                        run_manifest=run_manifest,
                        workflow="sync_and_train",
                        escalation_reason=escalation_reason,
                        agent_result=agent_result,
                        retry_used_today=retry_used,
                        ops_run_dir=ops_run_dir,
                    )

                # 학습 완료 직후 PyTorch 모델·CUDA 캐시를 해제한 뒤 AI Supervisor(Ollama) 호출
                _release_gpu_memory(train_result)

                current_stage = "promotion"
                eval_comp_path = Path(
                    train_result.get("eval_comparison_path")
                    or self.cfg.eval_comparison_path
                )
                if eval_comp_path.exists():
                    eval_comparison = json.loads(
                        eval_comp_path.read_text(encoding="utf-8")
                    )

                gate = train_result.get("promotion_gate") or {}
                gate_decision = str(gate.get("decision") or "hard_reject")
                hard_passed = bool(gate.get("hard_guardrail_passed", False))

                if gate_decision == "auto_promote" and train_result.get("promoted"):
                    promoted = True
                    promoted_version = train_result.get("model_version")
                    promoted_checkpoint_dir = train_result.get("checkpoint_dir")
                    action = "auto_promoted"
                    agent_result = self._invoke_agent(
                        AgentContext(
                            event_type="auto_promote",
                            ops_state=OPS_STATE_NORMAL,
                            stage="promotion",
                            hard_guardrail_passed=True,
                            retry_eligible=False,
                            escalation_allowed=True,
                            sync_manifest=sync_manifest,
                            health_drift_report=combined_diag,
                            eval_comparison=eval_comparison,
                        )
                    )
                elif gate_decision == "gray_zone" and hard_passed:
                    agent_result = self._invoke_agent(
                        AgentContext(
                            event_type="gray_zone",
                            ops_state=OPS_STATE_NORMAL,
                            stage="promotion",
                            hard_guardrail_passed=True,
                            retry_eligible=False,
                            escalation_allowed=True,
                            sync_manifest=sync_manifest,
                            health_drift_report=combined_diag,
                            eval_comparison=eval_comparison,
                        )
                    )
                    ai_decision = (agent_result or {}).get("promotion_decision")
                    if ai_decision == "promote" and train_result.get("staged"):
                        stg_dir = Path(
                            train_result.get("staging_dir") or self.cfg.staging_dir
                        )
                        promo_info = promote_staged_checkpoints(
                            staging_dir=stg_dir,
                            checkpoint_dir=self.cfg.checkpoint_dir,
                            metrics_path=self.cfg.metrics_path,
                            run_date=today,
                        )
                        promoted = bool(promo_info.get("promoted"))
                        promoted_version = promo_info.get("model_version")
                        promoted_checkpoint_dir = promo_info.get("checkpoint_dir")
                        action = "gray_zone_agent_promoted"
                    else:
                        promoted = False
                        action = f"gray_zone_{ai_decision or 'hold'}"
                else:
                    final_ops_state = OPS_STATE_BLOCKED
                    action = "hard_rejected_champion_preserved"
                    escalation_reason = "promotion_hard_reject"
                    esc_allowed = self._state_store.can_escalate(
                        state,
                        current_state=OPS_STATE_BLOCKED,
                        reason="promotion_hard_reject",
                        now_utc=now,
                        cooldown_days=self.cfg.escalation_cooldown_days,
                        workflow="sync_and_train",
                    )
                    agent_result = self._invoke_agent(
                        AgentContext(
                            event_type="hard_reject",
                            ops_state=OPS_STATE_BLOCKED,
                            stage="promotion",
                            error_type="PromotionHardReject",
                            hard_guardrail_passed=False,
                            retry_eligible=False,
                            escalation_allowed=esc_allowed,
                            sync_manifest=sync_manifest,
                            health_drift_report=combined_diag,
                            eval_comparison=eval_comparison,
                        )
                    )

            run_manifest = {
                "workflow": "sync_and_train",
                "status": "ok" if final_ops_state == OPS_STATE_NORMAL else "blocked",
                "ops_state": final_ops_state,
                "action": action,
                "promoted": promoted,
                "promoted_version": promoted_version,
                "promoted_checkpoint_dir": promoted_checkpoint_dir,
                "train_run_dir": (train_result or {}).get("run_dir"),
                "trigger_reasons": {
                    "subway_changed": subway_changed,
                    "drift_detected": drift_detected,
                    "force_train": force_train,
                },
                "gap_days": gap_days,
                "gate_decision": (train_result or {})
                .get("promotion_gate", {})
                .get("decision"),
                "comparison_mode": (train_result or {}).get("comparison_mode"),
                "incident_log_path": (agent_result or {}).get("incident_log_path"),
                "sync_manifest": sync_manifest,
                "health_drift_report": combined_diag,
                "agent": agent_result,
                "executed_at": now.isoformat(),
            }
            return self._update_state_and_save_manifest(
                state=state,
                ops_state=final_ops_state,
                run_manifest=run_manifest,
                workflow="sync_and_train",
                escalation_reason=escalation_reason,
                agent_result=agent_result,
                promoted_version=promoted_version,
                retry_used_today=retry_used,
                ops_run_dir=ops_run_dir,
            )
        except Exception as exc:
            return self._handle_unexpected_error(
                workflow="sync_and_train",
                stage=current_stage,
                exc=exc,
                state=state,
                now=now,
                dry_run=dry_run,
                ops_run_dir=ops_run_dir,
                sync_manifest=sync_manifest,
                health_drift_report=combined_diag,
                retry_used=retry_used,
            )

    def run_batch_predict(
        self,
        *,
        days: int | None = None,
        track: str = "accurate",
        tier: str = "auto",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Workflow 2: 2-Tier 배치 추론 실행, 날짜·시행별 아카이브 저장 및 폴백 비율/실패 진단."""
        if self._predict_fn is None:
            raise RuntimeError("predict_fn이 주입되지 않았습니다.")

        now = self._now_provider()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        today = self._today_provider()
        state = self._state_store.load()
        eff_days = days if days is not None else self.cfg.horizon_days

        if dry_run:
            return {
                "workflow": "batch_predict",
                "status": "ok",
                "ops_state": OPS_STATE_NORMAL,
                "action": "dry_run_skipped",
                "days": eff_days,
                "executed_at": now.isoformat(),
            }

        ops_run_dir, _, _ = allocate_run_dir(self.cfg.ops_dir / "runs", run_date=today)
        agent_result: dict[str, Any] | None = None
        try:
            pred_result = self._predict_fn(
                days=eff_days,
                track=track,
                tier=tier,
                checkpoint_dir=self.cfg.checkpoint_dir,
                output_path=self.cfg.predictions_path,
                manifest_out=self.cfg.predict_manifest_path,
                archive_dir=self.cfg.predict_archive_dir,
                history_path=self.cfg.features_path
                if self.cfg.features_path.exists()
                else None,
                station_master_path=self.cfg.station_master_path,
                calendar_master_path=self.cfg.calendar_master_path,
                reference_today=today,
            )
        except Exception as exc:
            esc_allowed = self._state_store.can_escalate(
                state,
                current_state=OPS_STATE_BLOCKED,
                reason="batch_predict_failure",
                now_utc=now,
                cooldown_days=self.cfg.escalation_cooldown_days,
                workflow="batch_predict",
            )
            agent_result = self._invoke_agent(
                AgentContext(
                    event_type="blocked",
                    ops_state=OPS_STATE_BLOCKED,
                    stage="predict",
                    error_type=type(exc).__name__,
                    hard_guardrail_passed=False,
                    retry_eligible=False,
                    escalation_allowed=esc_allowed,
                    error_tail=_format_error_tail(exc),
                )
            )
            self._maybe_unload_ollama()
            run_manifest = {
                "workflow": "batch_predict",
                "status": "blocked",
                "ops_state": OPS_STATE_BLOCKED,
                "action": "predict_failed_previous_parquet_preserved",
                "stage": "predict",
                "error_type": type(exc).__name__,
                "error": redact_secrets(str(exc)),
                "incident_log_path": (agent_result or {}).get("incident_log_path"),
                "agent": agent_result,
                "executed_at": now.isoformat(),
            }
            return self._update_state_and_save_manifest(
                state=state,
                ops_state=OPS_STATE_BLOCKED,
                run_manifest=run_manifest,
                workflow="batch_predict",
                escalation_reason="batch_predict_failure",
                agent_result=agent_result,
                ops_run_dir=ops_run_dir,
                manifest_filename="ops_predict_manifest.json",
            )

        manifest_summary: dict[str, Any] | None = None
        try:
            manifest_summary = {
                k: v for k, v in pred_result.items() if k != "predictions"
            }
            inf_health = evaluate_inference_health(
                manifest_summary,
                fallback_ratio_warn=self.cfg.fallback_ratio_warn,
            )

            ops_state = OPS_STATE_NORMAL
            escalation_reason: str | None = None
            action = "predictions_updated"

            if inf_health["status"] != "ok":
                ops_state = (
                    OPS_STATE_BLOCKED
                    if inf_health["status"] == "critical"
                    else OPS_STATE_DEGRADED
                )
                action = "predictions_updated_with_warning"
                escalation_reason = "high_fallback_or_inference_warning"
                esc_allowed = self._state_store.can_escalate(
                    state,
                    current_state=ops_state,
                    reason=escalation_reason,
                    now_utc=now,
                    cooldown_days=self.cfg.escalation_cooldown_days,
                    workflow="batch_predict",
                )
                agent_result = self._invoke_agent(
                    AgentContext(
                        event_type="predict_warning",
                        ops_state=ops_state,
                        stage="predict_health",
                        error_type="InferenceHealthWarning",
                        hard_guardrail_passed=False,
                        retry_eligible=False,
                        escalation_allowed=esc_allowed,
                        inference_manifest=manifest_summary,
                        health_drift_report={"inference_health": inf_health},
                    )
                )
                self._maybe_unload_ollama()

            run_manifest = {
                "workflow": "batch_predict",
                "status": "ok" if ops_state == OPS_STATE_NORMAL else ops_state,
                "ops_state": ops_state,
                "action": action,
                "incident_log_path": (agent_result or {}).get("incident_log_path"),
                "inference_manifest": manifest_summary,
                "inference_health": inf_health,
                "agent": agent_result,
                "executed_at": now.isoformat(),
            }
            return self._update_state_and_save_manifest(
                state=state,
                ops_state=ops_state,
                run_manifest=run_manifest,
                workflow="batch_predict",
                escalation_reason=escalation_reason,
                agent_result=agent_result,
                ops_run_dir=ops_run_dir,
                manifest_filename="ops_predict_manifest.json",
            )
        except Exception as exc:
            return self._handle_unexpected_error(
                workflow="batch_predict",
                stage="predict_postprocess",
                exc=exc,
                state=state,
                now=now,
                dry_run=dry_run,
                ops_run_dir=ops_run_dir,
                inference_manifest=manifest_summary,
                manifest_filename="ops_predict_manifest.json",
            )
