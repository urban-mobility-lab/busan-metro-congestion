"""운영 MLOps 산출물(활성 모델 지표, 최근 운영 실행 매니페스트) 읽기 전용 요약.

WebUI 운영 콘솔의 KPI 카드용이다. 산출물 파일이 없거나 손상되어도 해당 항목만
`None`/생략으로 돌려주고 오류로 만들지 않는다.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any

from busan_metro_congestion.api.schemas import (
    OpsModelSummary,
    OpsRunSummary,
    OpsStatusResponse,
)
from busan_metro_congestion.modeling.predict import (
    DEFAULT_CHECKPOINT_DIR,
    get_checkpoint_paths,
)
from busan_metro_congestion.ops.orchestrator import (
    DEFAULT_METRICS_PATH,
    DEFAULT_OPS_DIR,
)

logger = logging.getLogger(__name__)

RUN_MANIFESTS = (
    ("sync_and_train", "ops_run_manifest.json"),
    ("batch_predict", "ops_predict_manifest.json"),
)
METRIC_KEYS = ("rmse", "mae", "wape", "peak_mae", "r2", "pearson_r")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("운영 산출물을 읽지 못했습니다: %s", path, exc_info=True)
        return None
    return payload if isinstance(payload, dict) else None


def _parse_datetime(value: Any) -> dt.datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return dt.datetime.fromisoformat(value)
    except ValueError:
        return None


def _parse_date(value: Any) -> dt.date | None:
    if not isinstance(value, str):
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        return None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _primary_metrics(metrics: dict[str, Any]) -> dict[str, float] | None:
    primary = metrics.get("primary_tier")
    tiers = metrics.get("tiers")
    block: Any = None
    if isinstance(tiers, dict) and isinstance(tiers.get(primary), dict):
        block = tiers[primary].get("accurate_track_ensemble")
    if not isinstance(block, dict):
        models = metrics.get("models")
        block = (
            models.get("accurate_track_ensemble") if isinstance(models, dict) else None
        )
    if not isinstance(block, dict):
        return None
    picked = {
        key: float(block[key])
        for key in METRIC_KEYS
        if isinstance(block.get(key), (int, float)) and not isinstance(block[key], bool)
    }
    return picked or None


def _model_summary(metrics_path: Path, checkpoint_dir: Path) -> OpsModelSummary | None:
    metrics = _read_json(metrics_path)
    try:
        manifest_path = get_checkpoint_paths(checkpoint_dir)["manifest"]
    except ValueError:
        manifest = None
    else:
        manifest = _read_json(manifest_path)
    if metrics is None and manifest is None:
        return None
    metrics = metrics or {}
    manifest = manifest or {}

    gate = metrics.get("promotion_gate")
    train_range = manifest.get("train_date_range")
    train_range = train_range if isinstance(train_range, dict) else {}
    return OpsModelSummary(
        model_version=_str_or_none(manifest.get("model_version"))
        or _str_or_none(metrics.get("model_version")),
        feature_set=_str_or_none(manifest.get("feature_set"))
        or _str_or_none(metrics.get("feature_set")),
        primary_tier=_str_or_none(manifest.get("primary_tier"))
        or _str_or_none(metrics.get("primary_tier")),
        trained_at=_parse_datetime(manifest.get("trained_at")),
        train_date_from=_parse_date(train_range.get("min_date")),
        train_date_to=_parse_date(train_range.get("max_date")),
        metrics=_primary_metrics(metrics),
        promotion_decision=_str_or_none(gate.get("decision"))
        if isinstance(gate, dict)
        else None,
    )


def _run_summary(workflow: str, payload: dict[str, Any]) -> OpsRunSummary:
    agent = payload.get("agent")
    summary = agent.get("summary") if isinstance(agent, dict) else None
    promoted = payload.get("promoted")
    return OpsRunSummary(
        workflow=_str_or_none(payload.get("workflow")) or workflow,
        status=_str_or_none(payload.get("status")),
        ops_state=_str_or_none(payload.get("ops_state")),
        action=_str_or_none(payload.get("action")),
        promoted=promoted if isinstance(promoted, bool) else None,
        executed_at=_parse_datetime(payload.get("executed_at")),
        agent_summary=_str_or_none(summary),
    )


def read_ops_status(
    *,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    ops_dir: Path = DEFAULT_OPS_DIR,
    gpu_lock_path: Path,
) -> OpsStatusResponse:
    runs = []
    for workflow, filename in RUN_MANIFESTS:
        payload = _read_json(Path(ops_dir) / filename)
        if payload is not None:
            runs.append(_run_summary(workflow, payload))
    return OpsStatusResponse(
        model=_model_summary(Path(metrics_path), Path(checkpoint_dir)),
        training_in_progress=Path(gpu_lock_path).exists(),
        last_runs=runs,
    )
