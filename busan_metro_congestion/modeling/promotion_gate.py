"""
결정론적 Champion vs Challenger 평가 진단 및 3구간 승격 게이트 모듈

운영 파이프라인 학습 후 6개 지표, 평일/공휴일 분해 오차, 상위 오차 날짜/역 Top-5를 산출하고
하드 가드레일(즉시 차단 / 즉시 승격 / 회색 지대) 판정 결과를 구조화 JSON으로 생성합니다.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from busan_metro_congestion.modeling.metrics import (
    calculate_mae,
    calculate_rmse,
    evaluate_predictions,
)

DEFAULT_MAX_RMSE_DEGRADATION_RATIO = 1.02


def compute_eval_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    hours: np.ndarray,
    station_ids: np.ndarray,
    is_holiday: np.ndarray,
    top_k: int = 5,
) -> dict[str, Any]:
    """6개 핵심 지표, 평일/공휴일 분해 오차, 오차 상위 날짜·역 Top-K를 산출합니다."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    hrs = np.asarray(hours).reshape(-1)
    dts = np.asarray(dates).reshape(-1)
    stns = np.asarray(station_ids).reshape(-1)
    hol = np.asarray(is_holiday, dtype=bool).reshape(-1)

    metrics = evaluate_predictions(yt, yp, hours=hrs)

    normal_mask = ~hol
    holiday_breakdown = {
        "normal_rmse": round(calculate_rmse(yt[normal_mask], yp[normal_mask]), 4)
        if normal_mask.any()
        else None,
        "normal_mae": round(calculate_mae(yt[normal_mask], yp[normal_mask]), 4)
        if normal_mask.any()
        else None,
        "holiday_rmse": round(calculate_rmse(yt[hol], yp[hol]), 4)
        if hol.any()
        else None,
        "holiday_mae": round(calculate_mae(yt[hol], yp[hol]), 4) if hol.any() else None,
    }

    sq_err = (yt - yp) ** 2
    abs_err = np.abs(yt - yp)

    u_dates, d_inv = np.unique(dts, return_inverse=True)
    d_cnt = np.bincount(d_inv)
    d_rmse = np.sqrt(np.bincount(d_inv, weights=sq_err) / np.maximum(d_cnt, 1))
    d_mae = np.bincount(d_inv, weights=abs_err) / np.maximum(d_cnt, 1)
    top_date_idx = np.argsort(-d_rmse)[:top_k]
    top_error_dates = [
        {
            "date": str(u_dates[i]),
            "rmse": round(float(d_rmse[i]), 2),
            "mae": round(float(d_mae[i]), 2),
            "is_holiday": bool(hol[d_inv == i].any()),
        }
        for i in top_date_idx
    ]

    u_stns, s_inv = np.unique(stns, return_inverse=True)
    s_cnt = np.bincount(s_inv)
    s_rmse = np.sqrt(np.bincount(s_inv, weights=sq_err) / np.maximum(s_cnt, 1))
    s_mae = np.bincount(s_inv, weights=abs_err) / np.maximum(s_cnt, 1)
    top_stn_idx = np.argsort(-s_rmse)[:top_k]
    top_error_stations = [
        {
            "station_id": int(u_stns[i]),
            "rmse": round(float(s_rmse[i]), 2),
            "mae": round(float(s_mae[i]), 2),
        }
        for i in top_stn_idx
    ]

    return {
        "metrics": metrics,
        "holiday_breakdown": holiday_breakdown,
        "top_error_dates": top_error_dates,
        "top_error_stations": top_error_stations,
    }


def evaluate_promotion_gate(
    challenger_metrics: dict[str, float],
    champion_metrics: dict[str, float] | None = None,
    schema_valid: bool = True,
    max_rmse_degradation_ratio: float = DEFAULT_MAX_RMSE_DEGRADATION_RATIO,
) -> dict[str, Any]:
    """
    하드 가드레일 기반 3구간 승격 게이트 판정:
    - hard_reject: 스키마/수치 무결성 위반 또는 RMSE 악화율 상한 초과
    - auto_promote: 초기 모델이거나, RMSE와 Peak MAE가 모두 악화되지 않은 경우
    - gray_zone: 하드 상한 이내이나 지표 간 트레이드오프가 존재하는 경우
    """
    reasons: list[str] = []
    if not schema_valid:
        return {
            "decision": "hard_reject",
            "hard_guardrail_passed": False,
            "reasons": ["예측/스키마 무결성 검증에 실패했습니다."],
            "deltas": {},
        }

    req_keys = ("rmse", "mae", "peak_mae", "wape", "r2", "pearson_r")
    for k in req_keys:
        val = challenger_metrics.get(k)
        if val is None or not math.isfinite(float(val)):
            return {
                "decision": "hard_reject",
                "hard_guardrail_passed": False,
                "reasons": [
                    f"Challenger 지표 '{k}'가 누락되었거나 유한하지 않습니다: {val}"
                ],
                "deltas": {},
            }

    if (
        float(challenger_metrics["rmse"]) < 0.0
        or float(challenger_metrics["mae"]) < 0.0
    ):
        return {
            "decision": "hard_reject",
            "hard_guardrail_passed": False,
            "reasons": ["오차 지표가 음수입니다."],
            "deltas": {},
        }

    if champion_metrics is None or "rmse" not in champion_metrics:
        return {
            "decision": "auto_promote",
            "hard_guardrail_passed": True,
            "reasons": ["기존 Champion 지표가 없어 초기 모델로 자동 승격합니다."],
            "deltas": {},
        }

    c_rmse = float(challenger_metrics["rmse"])
    p_rmse = float(champion_metrics["rmse"])
    c_peak = float(challenger_metrics["peak_mae"])
    p_peak = float(champion_metrics.get("peak_mae", c_peak))

    deltas = {
        k: round(float(challenger_metrics[k]) - float(champion_metrics[k]), 4)
        for k in req_keys
        if k in champion_metrics and math.isfinite(float(champion_metrics[k]))
    }

    if p_rmse > 0.0 and c_rmse > p_rmse * max_rmse_degradation_ratio:
        degr_pct = (c_rmse - p_rmse) / p_rmse * 100.0
        reasons.append(
            f"RMSE가 Champion 대비 +{degr_pct:.2f}% 악화되어 하드 상한"
            f"(+{(max_rmse_degradation_ratio - 1.0) * 100.0:.1f}%)을 초과했습니다."
        )
        return {
            "decision": "hard_reject",
            "hard_guardrail_passed": False,
            "reasons": reasons,
            "deltas": deltas,
        }

    if c_rmse <= p_rmse and c_peak <= p_peak:
        reasons.append(
            f"RMSE({p_rmse:.2f} -> {c_rmse:.2f})와 Peak MAE({p_peak:.2f} -> {c_peak:.2f})가 모두 개선 또는 유지되었습니다."
        )
        return {
            "decision": "auto_promote",
            "hard_guardrail_passed": True,
            "reasons": reasons,
            "deltas": deltas,
        }

    reasons.append(
        f"하드 상한 이내이나 지표 간 트레이드오프가 감지되었습니다 "
        f"(RMSE {p_rmse:.2f} -> {c_rmse:.2f}, Peak MAE {p_peak:.2f} -> {c_peak:.2f})."
    )
    return {
        "decision": "gray_zone",
        "hard_guardrail_passed": True,
        "reasons": reasons,
        "deltas": deltas,
    }
