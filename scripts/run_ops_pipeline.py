"""운영 MLOps 오케스트레이션 통합 CLI 진입점 (`scripts/run_ops_pipeline.py`).

`scripts/sync_operational_data.py`, `busan_metro_congestion.run_pipeline`,
`busan_metro_congestion.ops`를 결합해 다음 3개 서브커맨드를 제공한다.
- `sync-and-train`: 데이터 동기화 → 건강·드리프트 진단 → 3단계 상태 머신 → 2-Tier GPU 학습 → 승격/AI Supervisor
- `batch-predict`: 2-Tier 배치 추론 → 예측 아카이브 저장 → 폴백 비율/장애 진단
- `unlock-gpu`: 비정상 종료 후 잔류한 `artifacts/.gpu.lock` 강제 해제
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from busan_metro_congestion.config import get_api_key, set_seed  # noqa: E402
from busan_metro_congestion.ops.agent import (  # noqa: E402
    AgentContext,
    OpsAgentSupervisor,
    create_agent_backend,
)
from busan_metro_congestion.ops.gpu_lock import (  # noqa: E402
    force_release_gpu_lock,
    unload_ollama_model,
)
from busan_metro_congestion.ops.orchestrator import (  # noqa: E402
    DEFAULT_OPS_DIR,
    OPS_STATE_BLOCKED,
    OpsConfig,
    OpsOrchestrator,
)
from busan_metro_congestion.ops.reporter import (  # noqa: E402
    OpsReporter,
    redact_secrets,
)
from busan_metro_congestion.run_pipeline import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_config,
    run_pipeline,
)
from scripts.sync_operational_data import sync_operational_data  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
)
logger = logging.getLogger("run_ops_pipeline")


def _build_ops_config(
    cfg: dict[str, Any],
    *,
    ops_dir: Path | None = None,
    gpu_lock_path: Path | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
) -> OpsConfig:
    ops_yaml = cfg.get("ops") if isinstance(cfg.get("ops"), dict) else {}
    model_yaml = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    kwargs: dict[str, Any] = {
        "gap_days_limit": int(model_yaml.get("gap_days", OpsConfig.gap_days_limit)),
        "horizon_days": int(ops_yaml.get("horizon_days", OpsConfig.horizon_days)),
        "fallback_ratio_warn": float(
            ops_yaml.get("fallback_ratio_warn", OpsConfig.fallback_ratio_warn)
        ),
        "drift_rmse_ratio_warn": float(
            ops_yaml.get("drift_rmse_ratio_warn", OpsConfig.drift_rmse_ratio_warn)
        ),
        "zero_ratio_warn": float(
            ops_yaml.get("zero_ratio_warn", OpsConfig.zero_ratio_warn)
        ),
        "missing_hour_ratio_warn": float(
            ops_yaml.get("missing_hour_ratio_warn", OpsConfig.missing_hour_ratio_warn)
        ),
        "escalation_cooldown_days": int(
            ops_yaml.get("escalation_cooldown_days", OpsConfig.escalation_cooldown_days)
        ),
        "ollama_base_url": ollama_base_url,
        "ollama_model": ollama_model,
    }
    if ops_dir is not None:
        kwargs["ops_dir"] = ops_dir
    if gpu_lock_path is not None:
        kwargs["gpu_lock_path"] = gpu_lock_path
    return OpsConfig(**kwargs)


def _write_github_outputs(values: dict[str, Any]) -> None:
    gh_out = os.getenv("GITHUB_OUTPUT", "").strip()
    if not gh_out:
        return
    out_path = Path(gh_out)
    with open(out_path, "a", encoding="utf-8") as fh:
        for key, val in values.items():
            if isinstance(val, bool):
                rendered = "true" if val else "false"
            elif val is None:
                rendered = ""
            else:
                rendered = str(val).replace("\n", " ")
            fh.write(f"{key}={rendered}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="부산 지하철 혼잡도 운영 MLOps 오케스트레이션 CLI"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="설정 YAML 파일 경로 (기본값: configs/config.yaml)",
    )
    parser.add_argument(
        "--ops-dir",
        type=str,
        default=None,
        help="운영 매니페스트·상태·리포트 저장 디렉터리 (기본값: artifacts/ops)",
    )
    parser.add_argument(
        "--gpu-lock-path",
        type=str,
        default=None,
        help="GPU 학습 락 파일 경로 (기본값: artifacts/.gpu.lock)",
    )
    parser.add_argument(
        "--agent-backend",
        type=str,
        default=None,
        choices=["ollama", "disabled"],
        help="AI Supervisor 백엔드 선택 (기본값: 환경변수 AGENT_BACKEND 또는 ollama)",
    )
    parser.add_argument(
        "--ollama-base-url",
        type=str,
        default=None,
        help="Ollama 서버 URL (기본값: OLLAMA_BASE_URL 또는 http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Ollama 모델명 (기본값: gemma4:12b)",
    )
    parser.add_argument(
        "--publish-github",
        action="store_true",
        help="GITHUB_TOKEN/GITHUB_REPOSITORY 설정 시 GitHub Issue 발행 활성화",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="실행 결과 매니페스트를 stdout으로 JSON 출력",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    sync_train = subparsers.add_parser(
        "sync-and-train",
        help="Workflow 1: 데이터 동기화 → 건강·드리프트 진단 → 조건부 2-Tier GPU 학습 → 승격",
    )
    sync_train.add_argument(
        "--force-train",
        action="store_true",
        help="신규 월 데이터·드리프트 여부와 무관하게 재학습 강제 진입",
    )
    sync_train.add_argument(
        "--dry-run",
        action="store_true",
        help="동기화 탐색만 수행하고 학습·파일 교체·GitHub 이슈 발행을 생략",
    )
    sync_train.add_argument(
        "--fail-on-blocked",
        action="store_true",
        help="상태가 blocked인 경우 비정상 종료 코드(1) 반환",
    )

    pred_cmd = subparsers.add_parser(
        "batch-predict",
        help="Workflow 2: 2-Tier 배치 추론 → 예측 아카이브 저장 → 폴백·장애 진단",
    )
    pred_cmd.add_argument(
        "--days", type=int, default=None, help="예측 일수 (기본값: 14)"
    )
    pred_cmd.add_argument(
        "--track",
        type=str,
        default="accurate",
        choices=["accurate", "fast"],
    )
    pred_cmd.add_argument(
        "--tier",
        type=str,
        default="auto",
        choices=["auto", "tier1b", "tier0"],
    )
    pred_cmd.add_argument("--dry-run", action="store_true")
    pred_cmd.add_argument("--fail-on-blocked", action="store_true")

    unlock_cmd = subparsers.add_parser(
        "unlock-gpu",
        help="잔류 artifacts/.gpu.lock 강제 해제 및 Ollama VRAM 언로드",
    )
    unlock_cmd.add_argument(
        "--unload-ollama",
        action="store_true",
        help="락 해제와 함께 Ollama keep_alive=0 언로드 실행",
    )
    unlock_cmd.add_argument(
        "--expected-owner",
        type=str,
        default=None,
        help="지정 시 해당 owner 또는 run_id가 점유한 락만 해제(타 프로세스 락 보호)",
    )

    return parser


def _log_cli_unexpected_error(
    args: argparse.Namespace,
    exc: BaseException,
) -> dict[str, Any]:
    """CLI 초기화·설정 파싱 등 오케스트레이터 진입 전 규격 외 오류를 AI 자연어 로그로 기록한다."""
    ops_dir = Path(args.ops_dir) if args.ops_dir else DEFAULT_OPS_DIR
    reporter = OpsReporter(
        reports_dir=ops_dir / "reports",
        publish_to_github=bool(getattr(args, "publish_github", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    try:
        backend = create_agent_backend(
            args.agent_backend,
            ollama_base_url=args.ollama_base_url,
            ollama_model=args.ollama_model,
        )
    except Exception:
        backend = None

    supervisor = OpsAgentSupervisor(backend=backend, reporter=reporter)
    tb_tail = redact_secrets(
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    )
    outcome = supervisor.run(
        AgentContext(
            event_type="unexpected_error",
            ops_state=OPS_STATE_BLOCKED,
            stage="cli_bootstrap",
            error_type=type(exc).__name__,
            hard_guardrail_passed=False,
            retry_eligible=False,
            escalation_allowed=True,
            error_tail=tb_tail,
        )
    )
    if backend is not None and backend.backend_name == "ollama":
        unload_ollama_model(
            base_url=args.ollama_base_url,
            model_name=args.ollama_model,
        )
    return {
        "workflow": str(args.command),
        "status": "blocked",
        "ops_state": OPS_STATE_BLOCKED,
        "action": "unexpected_error_logged",
        "stage": "cli_bootstrap",
        "error_type": type(exc).__name__,
        "error": redact_secrets(str(exc)),
        "incident_log_path": outcome.incident_log_path,
        "agent": outcome.to_dict(),
        "executed_at": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)

    if args.command == "unlock-gpu":
        removed = force_release_gpu_lock(
            args.gpu_lock_path,
            expected_owner=args.expected_owner,
        )
        unload_res = (
            unload_ollama_model(
                base_url=args.ollama_base_url,
                model_name=args.ollama_model,
            )
            if args.unload_ollama
            else None
        )
        result: dict[str, Any] = {
            "command": "unlock-gpu",
            "lock_removed": removed,
            "expected_owner": args.expected_owner,
            "ollama_unload": unload_res,
        }
        if args.json_summary:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    try:
        cfg = load_config(Path(args.config))
        seed = int(cfg.get("project", {}).get("seed", 42))
        set_seed(seed)

        ops_cfg = _build_ops_config(
            cfg,
            ops_dir=Path(args.ops_dir) if args.ops_dir else None,
            gpu_lock_path=Path(args.gpu_lock_path) if args.gpu_lock_path else None,
            ollama_base_url=args.ollama_base_url,
            ollama_model=args.ollama_model,
        )
        backend = create_agent_backend(
            args.agent_backend,
            ollama_base_url=args.ollama_base_url,
            ollama_model=args.ollama_model,
        )
        reporter = OpsReporter(
            reports_dir=ops_cfg.ops_dir / "reports",
            publish_to_github=args.publish_github,
            dry_run=getattr(args, "dry_run", False),
        )
        supervisor = OpsAgentSupervisor(backend=backend, reporter=reporter)

        def _sync_wrapper(
            *,
            dry_run: bool,
            manifest_path: Path,
            reference_today: Any,
        ) -> dict[str, Any]:
            api_key = get_api_key()
            return sync_operational_data(
                api_key=api_key,
                target="all",
                mode="incremental",
                reference_today=reference_today,
                manifest_path=manifest_path,
                dry_run=dry_run,
            )

        def _preprocess_wrapper() -> dict[str, Any]:
            return run_pipeline(
                mode="train",
                step="preprocess",
                config_dict=cfg,
                features_path=ops_cfg.features_path,
            )

        def _train_wrapper(
            *,
            enforce_promotion_gate: bool,
            staging_dir: Path,
        ) -> dict[str, Any]:
            train_step = "train_eval" if ops_cfg.features_path.exists() else "all"
            return run_pipeline(
                mode="train",
                step=train_step,
                config_dict=cfg,
                features_path=ops_cfg.features_path,
                staging_dir=staging_dir,
                enforce_promotion_gate=enforce_promotion_gate,
            )

        def _predict_wrapper(**kwargs: Any) -> dict[str, Any]:
            return run_pipeline(mode="predict", config_dict=cfg, **kwargs)

        orchestrator = OpsOrchestrator(
            config=ops_cfg,
            sync_fn=_sync_wrapper,
            preprocess_fn=_preprocess_wrapper,
            train_fn=_train_wrapper,
            predict_fn=_predict_wrapper,
            supervisor=supervisor,
        )

        if args.command == "sync-and-train":
            result = orchestrator.run_sync_and_train(
                force_train=args.force_train,
                dry_run=args.dry_run,
            )
            _write_github_outputs(
                {
                    "ops_state": result.get("ops_state"),
                    "action": result.get("action"),
                    "promoted": bool(result.get("promoted", False)),
                    "promoted_version": result.get("promoted_version") or "",
                }
            )
        else:
            result = orchestrator.run_batch_predict(
                days=args.days,
                track=args.track,
                tier=args.tier,
                dry_run=args.dry_run,
            )
            _write_github_outputs(
                {
                    "ops_state": result.get("ops_state"),
                    "action": result.get("action"),
                }
            )
    except Exception as exc:
        result = _log_cli_unexpected_error(args, exc)
        _write_github_outputs(
            {
                "ops_state": result.get("ops_state"),
                "action": result.get("action"),
                "promoted": False,
                "promoted_version": "",
            }
        )

    if args.json_summary:
        print(json.dumps(result, ensure_ascii=False, indent=2))

    if (
        getattr(args, "fail_on_blocked", False)
        and result.get("ops_state") == OPS_STATE_BLOCKED
    ):
        sys.exit(1)

    return result


if __name__ == "__main__":
    main()
