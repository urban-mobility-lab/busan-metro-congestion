"""
2-Tier Gap-Safe 운영 배치 추론(predict.py) 스키마 계약, 행별 라우팅,
앙상블 수치 정합성, 체크포인트 계약 및 실패 경로 단위 테스트
"""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

import busan_metro_congestion.modeling.predict as predict_mod
import busan_metro_congestion.preprocess.features as features_mod
from busan_metro_congestion.config import REFERENCE_DATA_DIR, SAMPLES_DIR
from busan_metro_congestion.modeling.baseline import SafeRandomForestRegressor
from busan_metro_congestion.modeling.ensemble import blend_fast_track
from busan_metro_congestion.modeling.predict import (
    OPERATIONAL_FEATURE_SET,
    PREDICTION_COLUMNS,
    PREDICTION_SCHEMA,
    atomic_write_json,
    atomic_write_parquet,
    build_future_features,
    get_checkpoint_paths,
    load_inference_artifacts,
    resolve_prediction_date_range,
    run_batch_inference,
    save_predictions_atomic,
    validate_predictions_df,
)
from busan_metro_congestion.preprocess.gap_safe import (
    TARGET_COL,
    TIER0_FEATURES,
    StationProfileEncoder,
)
from busan_metro_congestion.preprocess.same_week import (
    MAIN_TIER_FEATURES,
    MAX_HISTORY_GAP_DAYS,
    attach_inference_same_week_features,
)
from busan_metro_congestion.preprocess.subway import StationTargetEncoder
from busan_metro_congestion.run_pipeline import run_pipeline
from tests.test_gap_safe_models import make_synthetic_operational_df
from tests.test_run_pipeline import FAST_TEST_CONFIG


def _make_synthetic_calendar_df(n_days: int = 1096) -> pl.DataFrame:
    """2023-01-01부터 n_days일(기본 2025-12-31까지) 합성 달력 마스터 DataFrame을 생성합니다."""
    cal_rows = []
    for off in range(n_days):
        d = date(2023, 1, 1) + timedelta(days=off)
        wd = d.weekday()
        cal_rows.append(
            {
                "date": d,
                "is_weekend": wd >= 5,
                "is_holiday": d.month == 1 and d.day == 1,
                "is_holiday_eve": d.month == 12 and d.day == 31,
                "season": (d.month % 12) // 3 + 1,
                "month_sin": float(0.0),
                "month_cos": float(1.0),
                "weekday_sin": float(0.0),
                "weekday_cos": float(1.0),
            }
        )
    return pl.DataFrame(cal_rows).with_columns(
        pl.col("season").cast(pl.Int8),
        pl.col("month_sin").cast(pl.Float32),
        pl.col("month_cos").cast(pl.Float32),
        pl.col("weekday_sin").cast(pl.Float32),
        pl.col("weekday_cos").cast(pl.Float32),
    )


@pytest.fixture(scope="module")
def trained_2tier_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """2개 역(101, 102) 640일 합성 데이터로 Tier 1b + Tier 0 체크포인트와 참조 마스터를 구축합니다."""
    root = tmp_path_factory.mktemp("predict_2tier_env")
    history_df = make_synthetic_operational_df(
        date(2023, 1, 1), days=640, stations=(101, 102)
    )
    hist_path = root / "metro_features_operational.parquet"
    history_df.write_parquet(hist_path)

    out_dir = root / "artifacts"
    res = run_pipeline(
        step="train_eval",
        config_dict=FAST_TEST_CONFIG,
        output_dir=out_dir,
        features_path=hist_path,
    )
    assert res["tier1b_available"] is True

    # 역사 마스터: 학습된 101, 102 + 신규 미관측 역 999 포함
    stn_master = pl.DataFrame(
        {
            "station_id": pl.Series([101, 102, 999], dtype=pl.Int64),
            "station_name": pl.Series(["역101", "역102", "신규역999"], dtype=pl.String),
            "line_num": pl.Series([1, 1, 2], dtype=pl.Int8),
        }
    )
    stn_path = root / "station_master.parquet"
    stn_master.write_parquet(stn_path)

    # 학습 역(101, 102)만 포함하는 역사 마스터 (tier='tier1b' 정상 성공 경로용)
    stn_trained_path = root / "station_master_trained_only.parquet"
    stn_master.filter(pl.col("station_id") != 999).write_parquet(stn_trained_path)

    # 달력 마스터: 2023-01-01 ~ 2026-12-31 (마지막 실적일 2024-10-01 + 728일을 덮음)
    cal_df = _make_synthetic_calendar_df(n_days=1461)
    cal_path = root / "calendar_master.parquet"
    cal_df.write_parquet(cal_path)

    return {
        "root": root,
        "ckpt_dir": out_dir / "checkpoints",
        "history_path": hist_path,
        "max_actual_date": history_df["date"].max(),
        "station_master_path": stn_path,
        "station_master_trained_path": stn_trained_path,
        "calendar_master_path": cal_path,
        "model_version": res["model_version"],
    }


def _make_valid_prediction_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": pl.Series([101, 101], dtype=pl.Int64),
            "station_name": pl.Series(["역101", "역101"], dtype=pl.String),
            "line_num": pl.Series([1, 1], dtype=pl.Int8),
            "target_date": pl.Series(
                [date(2024, 7, 1), date(2024, 7, 1)], dtype=pl.Date
            ),
            "target_hour": pl.Series([23, 24], dtype=pl.Int8),
            "target_datetime": pl.Series(
                [datetime(2024, 7, 1, 23, 0, 0), datetime(2024, 7, 2, 0, 0, 0)],
                dtype=pl.Datetime("us"),
            ),
            "predicted_passengers": pl.Series([120.5, 15.0], dtype=pl.Float32),
            "model_version": pl.Series(["0.2.0-test", "0.2.0-test"], dtype=pl.String),
            "generated_at": pl.Series(
                [datetime(2024, 7, 1, 0, 0, 0)] * 2, dtype=pl.Datetime("us")
            ),
        }
    )


def test_validate_predictions_df_contract_and_all_rejections():
    """9컬럼 PREDICTION_SCHEMA 계약, 심야 24시 규약 및 모든 위반 거부 경로를 검증합니다."""
    valid_df = _make_valid_prediction_df()
    validate_predictions_df(valid_df)

    # 1. 0행 거부
    with pytest.raises(ValueError, match="비어 있습니다"):
        validate_predictions_df(valid_df.head(0))

    # 2. 컬럼 목록·순서 불일치 거부
    with pytest.raises(ValueError, match="컬럼이 스키마 계약"):
        validate_predictions_df(valid_df.select(list(reversed(PREDICTION_COLUMNS))))

    # 3. 컬럼 타입 불일치 거부
    with pytest.raises(ValueError, match="타입이 일치하지 않습니다"):
        validate_predictions_df(
            valid_df.with_columns(pl.col("predicted_passengers").cast(pl.Float64))
        )

    # 4. 결측치 거부
    with pytest.raises(ValueError, match="결측치"):
        validate_predictions_df(
            valid_df.with_columns(
                pl.Series("station_name", ["역101", None], dtype=pl.String)
            )
        )

    # 5. (station_id, target_date, target_hour) 중복 키 거부
    with pytest.raises(ValueError, match="중복 키"):
        validate_predictions_df(pl.concat([valid_df, valid_df.head(1)]))

    # 6. 허용 외 line_num 거부
    with pytest.raises(ValueError, match="line_num"):
        validate_predictions_df(
            valid_df.with_columns(pl.lit(9, dtype=pl.Int8).alias("line_num"))
        )

    # 7. target_hour 범위 위반(0, 25) 거부
    for bad_hour in (0, 25):
        with pytest.raises(ValueError, match="target_hour"):
            validate_predictions_df(
                valid_df.with_columns(
                    pl.Series("target_hour", [23, bad_hour], dtype=pl.Int8)
                )
            )

    # 8. target_datetime 불일치(24시를 당일 00:00으로 잘못 매핑) 거부
    with pytest.raises(ValueError, match="target_datetime"):
        validate_predictions_df(
            valid_df.with_columns(
                pl.Series(
                    "target_datetime",
                    [datetime(2024, 7, 1, 23, 0, 0), datetime(2024, 7, 1, 0, 0, 0)],
                    dtype=pl.Datetime("us"),
                )
            )
        )

    # 9. 음수 / NaN / Inf 예측 거부
    with pytest.raises(ValueError, match="음수"):
        validate_predictions_df(
            valid_df.with_columns(
                pl.lit(-1.0, dtype=pl.Float32).alias("predicted_passengers")
            )
        )
    with pytest.raises(ValueError, match="NaN"):
        validate_predictions_df(
            valid_df.with_columns(
                pl.lit(float("nan"), dtype=pl.Float32).alias("predicted_passengers")
            )
        )
    with pytest.raises(ValueError, match="무한대"):
        validate_predictions_df(
            valid_df.with_columns(
                pl.lit(float("inf"), dtype=pl.Float32).alias("predicted_passengers")
            )
        )

    # 10. 공백 model_version 거부
    with pytest.raises(ValueError, match="model_version"):
        validate_predictions_df(
            valid_df.with_columns(pl.lit("   ", dtype=pl.String).alias("model_version"))
        )


def test_resolve_prediction_date_range_boundaries():
    """날짜 범위 해석의 기본 말일, 경계값, 타입·형식 오류 및 내부 누락일 거부를 검증합니다."""
    cal_df = _make_synthetic_calendar_df()
    cal_max = cal_df["date"].max()
    assert isinstance(cal_max, date)

    # 1) days 지정 / end_date 지정 / 기본값(reference_today ~ cal_max)
    s, e = resolve_prediction_date_range(cal_df, start_date="2024-07-01", days=7)
    assert s == date(2024, 7, 1) and e == date(2024, 7, 7)

    s2, e2 = resolve_prediction_date_range(
        cal_df, start_date=date(2024, 7, 1), end_date="2024-07-03"
    )
    assert s2 == date(2024, 7, 1) and e2 == date(2024, 7, 3)

    s_def, e_def = resolve_prediction_date_range(
        cal_df, reference_today=date(2025, 12, 20)
    )
    assert s_def == date(2025, 12, 20) and e_def == cal_max

    # 2) 상호 배타 / days < 1 / start > end / start > cal_max(기본 말일)
    with pytest.raises(ValueError, match="동시에 지정"):
        resolve_prediction_date_range(
            cal_df, start_date="2024-07-01", end_date="2024-07-07", days=7
        )
    with pytest.raises(ValueError, match="1 이상"):
        resolve_prediction_date_range(cal_df, start_date="2024-07-01", days=0)
    with pytest.raises(ValueError, match="앞설 수 없습니다"):
        resolve_prediction_date_range(
            cal_df, start_date="2024-07-10", end_date="2024-07-05"
        )
    with pytest.raises(ValueError, match="calendar_master 말일"):
        resolve_prediction_date_range(
            cal_df, reference_today=cal_max + timedelta(days=5)
        )

    # 3) 잘못된 날짜 형식 / 타입 / 빈 달력 / 잘못된 컬럼 타입
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        resolve_prediction_date_range(cal_df, start_date="2024/07/01", days=1)
    with pytest.raises(ValueError, match="지원하지 않는"):
        resolve_prediction_date_range(cal_df, start_date=20240701, days=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="비어 있거나"):
        resolve_prediction_date_range(cal_df.head(0), start_date="2024-07-01", days=1)
    with pytest.raises(ValueError, match="Date 타입"):
        resolve_prediction_date_range(
            cal_df.with_columns(pl.col("date").cast(pl.String)),
            start_date="2024-07-01",
            days=1,
        )

    # 4) 말일 초과 및 내부 공백일(시작일·종료일은 존재하나 중간 날짜 누락) 거부
    with pytest.raises(ValueError, match="달력 마스터에 수록되지 않은"):
        resolve_prediction_date_range(cal_df, start_date="2025-12-25", days=20)

    cal_with_hole = cal_df.filter(pl.col("date") != date(2024, 7, 3))
    with pytest.raises(ValueError, match="달력 마스터에 수록되지 않은"):
        resolve_prediction_date_range(
            cal_with_hole, start_date="2024-07-01", end_date="2024-07-05"
        )


def test_auto_tier_routing_two_year_switch_and_ensemble_numerical_accuracy(
    trained_2tier_env: dict[str, Any], tmp_path: Path
):
    """tier='auto'의 행별 라우팅, 1년 전 -> 2년 전 실적 전환 경계, 결합 예측 수치 정확성과 멱등성을 검증합니다."""
    max_actual: date = trained_2tier_env["max_actual_date"]
    # 실적 공백 363·364일(1년 전 실적), 365일(2년 전 실적) -> 3일 × 3역 × 24h = 216행
    # Tier 1b: 역 101, 102 × 3일 × 24h = 144행 (그중 공백 365일 48행은 2년 전 실적 사용)
    # Tier 0: 미학습 역 999 × 3일 × 24h = 72행
    start_d = max_actual + timedelta(days=363)
    manifest_out = tmp_path / "inference_manifest.json"
    out_parquet = tmp_path / "predictions.parquet"

    res = run_batch_inference(
        start_date=start_d,
        days=3,
        tier="auto",
        checkpoint_dir=trained_2tier_env["ckpt_dir"],
        output_path=out_parquet,
        manifest_out=manifest_out,
        history_path=trained_2tier_env["history_path"],
        station_master_path=trained_2tier_env["station_master_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )

    assert res["status"] == "ok"
    assert res["feature_set"] == OPERATIONAL_FEATURE_SET
    assert res["row_count"] == 216
    assert res["tier1b_rows"] == 144
    assert res["tier1b_two_year_rows"] == 48
    assert res["tier0_fallback_rows"] == 72
    assert res["fallback_ratio"] == pytest.approx(72 / 216, abs=1e-4)
    assert res["max_actual_date"] == max_actual.isoformat()
    assert res["max_gap_days"] == 365
    assert res["gap_days_limit"] == MAX_HISTORY_GAP_DAYS
    assert "track" not in res

    saved_df = pl.read_parquet(out_parquet)
    assert saved_df.columns == PREDICTION_COLUMNS
    assert dict(saved_df.schema) == PREDICTION_SCHEMA
    validate_predictions_df(saved_df)
    assert json.loads(manifest_out.read_text(encoding="utf-8"))["tier1b_rows"] == 144

    # 동일 인자 2회 실행 멱등성(결정론적 예측 일치) 검증
    res_repeat = run_batch_inference(
        start_date=start_d,
        days=3,
        tier="auto",
        checkpoint_dir=trained_2tier_env["ckpt_dir"],
        output_path=tmp_path / "predictions_repeat.parquet",
        history_path=trained_2tier_env["history_path"],
        station_master_path=trained_2tier_env["station_master_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )
    np.testing.assert_array_equal(
        saved_df["predicted_passengers"].to_numpy(),
        res_repeat["predictions"]["predicted_passengers"].to_numpy(),
    )

    # 입력값 독립 대조: 공백 364일 이하는 D-364·D-371, 365일은 D-728·D-735 실적이 주 모델 입력 자리에 들어간다
    artifacts = load_inference_artifacts(checkpoint_dir=trained_2tier_env["ckpt_dir"])
    assert artifacts.tier1b is not None
    assert artifacts.max_gap_days == MAX_HISTORY_GAP_DAYS
    history_df = pl.read_parquet(trained_2tier_env["history_path"])
    grid = build_future_features(
        start_date=start_d,
        days=3,
        target_encoder=artifacts.target_encoder,
        profile_encoder=artifacts.profile_encoder,
        station_master_path=trained_2tier_env["station_master_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )
    enriched, reported_max = attach_inference_same_week_features(
        grid, history_df, trained_station_ids={101, 102}
    )
    assert reported_max == max_actual
    actual = history_df.select(
        "station_id",
        pl.col("date").alias("_src_date"),
        pl.col("hour").cast(pl.Int8).alias("target_hour"),
        pl.col(TARGET_COL).cast(pl.Float32).alias("_src_val"),
    )
    checked = 0
    for years, gap in ((1, 363), (1, 364), (2, 365)):
        rows = enriched.filter(
            (pl.col("_gap_days") == gap) & pl.col("station_id").is_in([101, 102])
        )
        assert rows["_history_years"].unique().to_list() == [years]
        for col, back in (("lag_364d", 364 * years), ("lag_371d", 364 * years + 7)):
            joined = rows.with_columns(
                (pl.col("target_date") - pl.duration(days=back)).alias("_src_date")
            ).join(actual, on=["station_id", "_src_date", "target_hour"], how="left")
            np.testing.assert_allclose(
                joined[col].to_numpy(), joined["_src_val"].to_numpy(), rtol=1e-6
            )
            checked += len(joined)
    assert checked == 2 * 3 * 48

    # 결합 예측 수식(RF·LGB 가중 결합) 독립 재계산 1:1 정합성
    def _recompute(tier_models: Any, rows_df: pl.DataFrame) -> np.ndarray:
        X = np.ascontiguousarray(
            rows_df.select(tier_models.selected_features).to_numpy(), dtype=np.float32
        )
        p_rf = np.clip(
            np.asarray(tier_models.rf_model.predict(X), dtype=np.float64), 0.0, None
        )
        p_lgb = np.clip(
            np.asarray(tier_models.lgbm_booster.predict(X), dtype=np.float64), 0.0, None
        )
        return np.clip(
            blend_fast_track(
                p_rf,
                p_lgb,
                w_rf=tier_models.weights["w_rf"],
                w_lgb=tier_models.weights["w_lgb"],
            ),
            0.0,
            None,
        ).astype(np.float32)

    t1_rows = enriched.filter(pl.col("_tier1b_eligible"))
    t0_rows = enriched.filter(~pl.col("_tier1b_eligible"))
    assert len(t1_rows) == 144 and set(t0_rows["station_id"].to_list()) == {999}
    expected_df = pl.concat(
        [
            t1_rows.select(["station_id", "target_date", "target_hour"]).with_columns(
                pl.Series("_expected", _recompute(artifacts.tier1b, t1_rows))
            ),
            t0_rows.select(["station_id", "target_date", "target_hour"]).with_columns(
                pl.Series("_expected", _recompute(artifacts.tier0, t0_rows))
            ),
        ]
    )
    joined = saved_df.join(
        expected_df, on=["station_id", "target_date", "target_hour"], how="inner"
    )
    assert len(joined) == len(saved_df)
    np.testing.assert_allclose(
        joined["predicted_passengers"].to_numpy(),
        joined["_expected"].to_numpy(),
        rtol=1e-5,
        atol=1e-4,
    )

    # 미학습 역(999)이 history_df에 존재하더라도 Tier 0 폴백 라우팅
    hist_with_unseen = pl.concat(
        [
            history_df,
            make_synthetic_operational_df(date(2023, 1, 1), days=640, stations=(999,)),
        ]
    )
    hist_with_unseen_path = tmp_path / "history_with_unseen_999.parquet"
    hist_with_unseen.write_parquet(hist_with_unseen_path)
    res_unseen = run_batch_inference(
        start_date=start_d,
        days=3,
        tier="auto",
        checkpoint_dir=trained_2tier_env["ckpt_dir"],
        output_path=tmp_path / "pred_unseen_in_hist.parquet",
        history_path=hist_with_unseen_path,
        station_master_path=trained_2tier_env["station_master_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )
    assert res_unseen["tier1b_rows"] == 144
    assert res_unseen["tier0_fallback_rows"] == 72


def test_default_range_gap_limit_and_missing_history_routing(
    trained_2tier_env: dict[str, Any], tmp_path: Path
):
    """기본 예측 종료일(마지막 실적일 + 728일, 달력 말일 이내), 728일 상한 거부, 실적 결측 행 Tier 0 폴백을 검증합니다."""
    max_actual: date = trained_2tier_env["max_actual_date"]
    limit_day = max_actual + timedelta(days=MAX_HISTORY_GAP_DAYS)
    common = {
        "checkpoint_dir": trained_2tier_env["ckpt_dir"],
        "history_path": trained_2tier_env["history_path"],
        "station_master_path": trained_2tier_env["station_master_trained_path"],
        "calendar_master_path": trained_2tier_env["calendar_master_path"],
    }

    # 1) 종료일 미지정: 오늘 ~ 마지막 실적일 + 728일
    today = limit_day - timedelta(days=4)
    res_default = run_batch_inference(
        tier="auto",
        output_path=tmp_path / "pred_default.parquet",
        reference_today=today,
        **common,
    )
    assert res_default["start_date"] == today.isoformat()
    assert res_default["end_date"] == limit_day.isoformat()
    assert res_default["max_gap_days"] == MAX_HISTORY_GAP_DAYS
    assert res_default["row_count"] == 5 * 2 * 24
    assert res_default["tier1b_rows"] == res_default["tier1b_two_year_rows"] == 240

    # 달력 마스터가 더 일찍 끝나면 달력 말일까지만 예측
    short_cal = tmp_path / "calendar_short.parquet"
    pl.read_parquet(trained_2tier_env["calendar_master_path"]).filter(
        pl.col("date") <= limit_day - timedelta(days=2)
    ).write_parquet(short_cal)
    res_short_cal = run_batch_inference(
        tier="auto",
        output_path=tmp_path / "pred_short_cal.parquet",
        reference_today=today,
        **{**common, "calendar_master_path": short_cal},
    )
    assert res_short_cal["end_date"] == (limit_day - timedelta(days=2)).isoformat()

    # 2) 728일을 넘는 종료일은 tier='auto'·'tier1b' 모두 거부, tier='tier0'은 허용
    for tier in ("auto", "tier1b"):
        with pytest.raises(ValueError, match="최대 예측일"):
            run_batch_inference(
                start_date=limit_day - timedelta(days=1),
                days=3,
                tier=tier,
                output_path=tmp_path / f"pred_over_{tier}.parquet",
                **common,
            )
    res_t0_far = run_batch_inference(
        start_date=limit_day + timedelta(days=30),
        days=1,
        tier="tier0",
        output_path=tmp_path / "pred_t0_far.parquet",
        **{**common, "history_path": None},
    )
    assert res_t0_far["tier0_fallback_rows"] == res_t0_far["row_count"] == 2 * 24

    # 실적이 728일보다 오래되어 오늘조차 예측할 수 없으면 기본 기간 산정 실패
    with pytest.raises(ValueError, match="실적 동기화"):
        run_batch_inference(
            tier="auto",
            output_path=tmp_path / "pred_stale.parquet",
            reference_today=limit_day + timedelta(days=1),
            **common,
        )

    # 3) 같은 요일 실적 결측(역 101의 D-364 하루 삭제): auto는 그 날 역 101만 Tier 0, tier1b 강제는 거부
    target_day = max_actual + timedelta(days=100)
    hist_hole = pl.read_parquet(trained_2tier_env["history_path"]).filter(
        ~(
            (pl.col("station_id") == 101)
            & (pl.col("date") == target_day - timedelta(days=364))
        )
    )
    hole_path = tmp_path / "history_hole.parquet"
    hist_hole.write_parquet(hole_path)
    res_hole = run_batch_inference(
        start_date=target_day,
        days=2,
        tier="auto",
        output_path=tmp_path / "pred_hole.parquet",
        **{**common, "history_path": hole_path},
    )
    assert res_hole["tier0_fallback_rows"] == 24
    assert res_hole["tier1b_rows"] == 2 * 2 * 24 - 24
    with pytest.raises(ValueError, match="강제 추론 불가"):
        run_batch_inference(
            start_date=target_day,
            days=1,
            tier="tier1b",
            output_path=tmp_path / "pred_hole_forced.parquet",
            **{**common, "history_path": hole_path},
        )


def test_tier0_tier1b_success_and_auto_fallbacks(
    trained_2tier_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """tier='tier0', tier='tier1b' 성공, 실적/모델 부재 시 tier='auto' 폴백 및 명시 실패 경로를 검증합니다."""
    max_actual: date = trained_2tier_env["max_actual_date"]

    # 1) tier='tier0' 실적 없이 정상 추론
    res_t0 = run_batch_inference(
        start_date="2024-11-01",
        days=2,
        tier="tier0",
        checkpoint_dir=trained_2tier_env["ckpt_dir"],
        output_path=tmp_path / "pred_tier0_fast.parquet",
        history_path=None,
        station_master_path=trained_2tier_env["station_master_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )
    assert res_t0["tier1b_rows"] == 0
    assert res_t0["tier0_fallback_rows"] == 3 * 2 * 24
    assert res_t0["fallback_ratio"] == 1.0
    validate_predictions_df(res_t0["predictions"])

    # 2) tier='tier1b' 정상 성공 경로 (학습된 역 101, 102만 + 공백 이내 날짜)
    res_t1 = run_batch_inference(
        start_date=max_actual + timedelta(days=10),
        days=2,
        tier="tier1b",
        checkpoint_dir=trained_2tier_env["ckpt_dir"],
        output_path=tmp_path / "pred_tier1b_ok.parquet",
        history_path=trained_2tier_env["history_path"],
        station_master_path=trained_2tier_env["station_master_trained_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )
    assert res_t1["tier1b_rows"] == 2 * 2 * 24
    assert res_t1["tier0_fallback_rows"] == 0
    assert res_t1["fallback_ratio"] == 0.0
    validate_predictions_df(res_t1["predictions"])

    # 3) DEFAULT_HISTORY_PATH가 없을 때: tier='auto'는 Tier 0 단독 폴백, tier='tier1b'는 FileNotFoundError
    monkeypatch.setattr(
        predict_mod, "DEFAULT_HISTORY_PATH", tmp_path / "no_default_history.parquet"
    )
    res_auto_no_hist = run_batch_inference(
        start_date="2024-11-01",
        days=1,
        tier="auto",
        checkpoint_dir=trained_2tier_env["ckpt_dir"],
        output_path=tmp_path / "pred_auto_no_hist.parquet",
        history_path=None,
        station_master_path=trained_2tier_env["station_master_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )
    assert res_auto_no_hist["tier1b_rows"] == 0
    assert res_auto_no_hist["fallback_ratio"] == 1.0

    with pytest.raises(FileNotFoundError, match="tier='tier1b'"):
        run_batch_inference(
            start_date="2024-11-01",
            days=1,
            tier="tier1b",
            checkpoint_dir=trained_2tier_env["ckpt_dir"],
            output_path=tmp_path / "fail_no_hist.parquet",
            history_path=None,
            station_master_path=trained_2tier_env["station_master_path"],
            calendar_master_path=trained_2tier_env["calendar_master_path"],
        )

    # 4) Tier 0 전용 체크포인트(tier1b.available=False): tier='auto'는 Tier 0 폴백, tier='tier1b'는 FileNotFoundError
    t0_only_ckpt = tmp_path / "ckpt_tier0_only"
    shutil.copytree(trained_2tier_env["ckpt_dir"], t0_only_ckpt)
    m_path = get_checkpoint_paths(t0_only_ckpt)["manifest"]
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["tiers"]["tier1b"]["available"] = False
    m_path.write_text(json.dumps(m_data), encoding="utf-8")

    res_auto_t0_ckpt = run_batch_inference(
        start_date=max_actual + timedelta(days=10),
        days=1,
        tier="auto",
        checkpoint_dir=t0_only_ckpt,
        output_path=tmp_path / "pred_auto_t0_ckpt.parquet",
        history_path=trained_2tier_env["history_path"],
        station_master_path=trained_2tier_env["station_master_trained_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
    )
    assert res_auto_t0_ckpt["tier1b_rows"] == 0
    assert res_auto_t0_ckpt["fallback_ratio"] == 1.0

    with pytest.raises(FileNotFoundError, match="'tier1b' 모델이 존재하지 않습니다"):
        run_batch_inference(
            start_date=max_actual + timedelta(days=10),
            days=1,
            tier="tier1b",
            checkpoint_dir=t0_only_ckpt,
            output_path=tmp_path / "fail_no_t1.parquet",
            history_path=trained_2tier_env["history_path"],
            station_master_path=trained_2tier_env["station_master_trained_path"],
            calendar_master_path=trained_2tier_env["calendar_master_path"],
        )

    # 5) 명시적 history_path 누락(FileNotFoundError), 미관측 역 포함 강제 tier1b(ValueError), 잘못된 tier(ValueError)
    with pytest.raises(FileNotFoundError, match="과거 실적"):
        run_batch_inference(
            start_date="2024-07-01",
            days=1,
            tier="auto",
            checkpoint_dir=trained_2tier_env["ckpt_dir"],
            output_path=tmp_path / "out.parquet",
            history_path=tmp_path / "missing_history.parquet",
            station_master_path=trained_2tier_env["station_master_path"],
            calendar_master_path=trained_2tier_env["calendar_master_path"],
        )

    with pytest.raises(ValueError, match="강제 추론 불가"):
        run_batch_inference(
            start_date=max_actual + timedelta(days=10),
            days=1,
            tier="tier1b",
            checkpoint_dir=trained_2tier_env["ckpt_dir"],
            output_path=tmp_path / "out2.parquet",
            history_path=trained_2tier_env["history_path"],
            station_master_path=trained_2tier_env["station_master_path"],
            calendar_master_path=trained_2tier_env["calendar_master_path"],
        )

    with pytest.raises(ValueError, match="지원하지 않는 추론 티어"):
        run_batch_inference(
            start_date="2024-07-01",
            days=1,
            tier="tier99",
            checkpoint_dir=trained_2tier_env["ckpt_dir"],
            output_path=tmp_path / "out3.parquet",
        )


@pytest.mark.parametrize(
    "missing_key",
    [
        "manifest",
        "target_encoder",
        "profile_encoder",
        "tier0_lgbm",
        "tier0_rf",
        "tier1b_lgbm",
        "tier1b_rf",
    ],
)
def test_load_inference_artifacts_missing_each_file_raises_file_not_found(
    trained_2tier_env: dict[str, Any], tmp_path: Path, missing_key: str
):
    """7개 필수 체크포인트 중 어느 하나라도 누락되면 폴백 없이 FileNotFoundError가 발생합니다."""
    ckpt_copy = tmp_path / f"ckpt_missing_{missing_key}"
    shutil.copytree(trained_2tier_env["ckpt_dir"], ckpt_copy)
    paths = get_checkpoint_paths(ckpt_copy)
    paths[missing_key].unlink()

    with pytest.raises(FileNotFoundError):
        load_inference_artifacts(checkpoint_dir=ckpt_copy)


def test_load_inference_artifacts_contract_validation(
    trained_2tier_env: dict[str, Any], tmp_path: Path
):
    """신경망 파일 없는 트리 전용 체크포인트 로드, 매니페스트 계약·공백 한도·가중치·모델 피처 차원 불일치 거부를 검증합니다."""
    # 1) 체크포인트는 Random Forest·LightGBM·인코더·매니페스트만으로 구성된다
    loaded = load_inference_artifacts(checkpoint_dir=trained_2tier_env["ckpt_dir"])
    assert loaded.tier1b is not None
    assert loaded.tier1b.selected_features == MAIN_TIER_FEATURES
    assert loaded.tier0.selected_features == TIER0_FEATURES
    active_dir = get_checkpoint_paths(trained_2tier_env["ckpt_dir"])["manifest"].parent
    assert not any(p.suffix == ".pt" for p in active_dir.iterdir())

    def _clone_and_mutate_manifest(name: str, mutator: Any) -> Path:
        d = tmp_path / name
        shutil.copytree(trained_2tier_env["ckpt_dir"], d)
        mp = get_checkpoint_paths(d)["manifest"]
        data = json.loads(mp.read_text(encoding="utf-8"))
        mutator(data)
        mp.write_text(json.dumps(data), encoding="utf-8")
        return d

    # 3) 매니페스트 계약 위반 (feature_set / model_version / tier0.available / selected_features)
    bad_fs = _clone_and_mutate_manifest(
        "bad_fs", lambda m: m.__setitem__("feature_set", "legacy_set")
    )
    with pytest.raises(ValueError, match="피처셋"):
        load_inference_artifacts(bad_fs)

    bad_ver = _clone_and_mutate_manifest(
        "bad_ver", lambda m: m.__setitem__("model_version", "  ")
    )
    with pytest.raises(ValueError, match="model_version"):
        load_inference_artifacts(bad_ver)

    bad_t0 = _clone_and_mutate_manifest(
        "bad_t0", lambda m: m["tiers"]["tier0"].__setitem__("available", False)
    )
    with pytest.raises(ValueError, match="'tier0'"):
        load_inference_artifacts(bad_t0)

    bad_cols = _clone_and_mutate_manifest(
        "bad_cols",
        lambda m: m["tiers"]["tier0"].__setitem__(
            "selected_features", TIER0_FEATURES[:-1]
        ),
    )
    with pytest.raises(ValueError, match="피처 구성"):
        load_inference_artifacts(bad_cols)

    bad_t1_cols = _clone_and_mutate_manifest(
        "bad_t1_cols",
        lambda m: m["tiers"]["tier1b"].__setitem__(
            "selected_features", MAIN_TIER_FEATURES[:-1]
        ),
    )
    with pytest.raises(ValueError, match="tier1b"):
        load_inference_artifacts(bad_t1_cols)

    # 실적 공백 한도 위반 (누락 / 0 / 2년 초과 / 문자열)
    for idx, bad_gap in enumerate((None, 0, MAX_HISTORY_GAP_DAYS + 1, "728")):
        bad_gap_dir = _clone_and_mutate_manifest(
            f"bad_gap_{idx}", lambda m, v=bad_gap: m.__setitem__("max_gap_days", v)
        )
        with pytest.raises(ValueError, match="max_gap_days"):
            load_inference_artifacts(bad_gap_dir)

    # 4) 앙상블 가중치 위반 (누락 / 음수 / 합 != 1.0)
    bad_w_missing = _clone_and_mutate_manifest(
        "bad_w_missing",
        lambda m: m["tiers"]["tier0"]["weights"].pop("w_rf"),
    )
    with pytest.raises(ValueError, match="누락"):
        load_inference_artifacts(bad_w_missing)

    bad_w_neg = _clone_and_mutate_manifest(
        "bad_w_neg",
        lambda m: m["tiers"]["tier0"].__setitem__(
            "weights", {"w_rf": -0.2, "w_lgb": 1.2}
        ),
    )
    with pytest.raises(ValueError, match="유효하지 않은"):
        load_inference_artifacts(bad_w_neg)

    bad_w_sum = _clone_and_mutate_manifest(
        "bad_w_sum",
        lambda m: m["tiers"]["tier0"].__setitem__(
            "weights", {"w_rf": 0.7, "w_lgb": 0.7}
        ),
    )
    with pytest.raises(ValueError, match="합은 1.0"):
        load_inference_artifacts(bad_w_sum)

    # 5) 모델 피처 차원 불일치 (LGBM num_feature / RF n_features_in_)
    rng = np.random.default_rng(0)
    X_wrong = rng.standard_normal((30, 3)).astype(np.float32)
    y_wrong = rng.standard_normal(30).astype(np.float32)

    bad_lgb_dir = tmp_path / "bad_lgb_dim"
    shutil.copytree(trained_2tier_env["ckpt_dir"], bad_lgb_dir)
    wrong_lgb = lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(X_wrong, y_wrong)
    wrong_lgb.booster_.save_model(str(get_checkpoint_paths(bad_lgb_dir)["tier0_lgbm"]))
    with pytest.raises(ValueError, match="LightGBM 피처 수"):
        load_inference_artifacts(bad_lgb_dir)

    bad_rf_dir = tmp_path / "bad_rf_dim"
    shutil.copytree(trained_2tier_env["ckpt_dir"], bad_rf_dir)
    wrong_rf = SafeRandomForestRegressor(n_estimators=3, random_state=42).fit(
        X_wrong, y_wrong
    )
    joblib.dump(wrong_rf, get_checkpoint_paths(bad_rf_dir)["tier0_rf"])
    with pytest.raises(ValueError, match="Random Forest 피처 수"):
        load_inference_artifacts(bad_rf_dir)

    bad_t1_lgb_dir = tmp_path / "bad_t1_lgb_dim"
    shutil.copytree(trained_2tier_env["ckpt_dir"], bad_t1_lgb_dir)
    wrong_lgb.booster_.save_model(
        str(get_checkpoint_paths(bad_t1_lgb_dir)["tier1b_lgbm"])
    )
    with pytest.raises(ValueError, match="tier1b.*LightGBM 피처 수"):
        load_inference_artifacts(bad_t1_lgb_dir)


def test_build_future_features_values_errors_and_reference_integration(
    trained_2tier_env: dict[str, Any], tmp_path: Path
):
    """build_future_features의 연도 전환 24시 경계·무결측·실패 경로 및 실제 참조/샘플 계약을 검증합니다."""
    paths = get_checkpoint_paths(trained_2tier_env["ckpt_dir"])

    # 1) 경로 기반 로드 + 연도 전환(2024-12-31 24시 -> 2025-01-01 00:00:00) 검증
    df_feat = build_future_features(
        start_date="2024-12-31",
        days=2,
        station_master_path=trained_2tier_env["station_master_path"],
        calendar_master_path=trained_2tier_env["calendar_master_path"],
        target_encoder_path=paths["target_encoder"],
        profile_encoder_path=paths["profile_encoder"],
    )
    assert len(df_feat) == 3 * 2 * 24
    assert set(TIER0_FEATURES).issubset(set(df_feat.columns))
    assert df_feat.select(TIER0_FEATURES).null_count().sum_horizontal().item() == 0
    assert df_feat["target_hour"].min() == 1 and df_feat["target_hour"].max() == 24
    nye_24 = df_feat.filter(
        (pl.col("station_id") == 101)
        & (pl.col("target_date") == date(2024, 12, 31))
        & (pl.col("target_hour") == 24)
    )
    assert nye_24["target_datetime"][0] == datetime(2025, 1, 1, 0, 0, 0)

    # 2) 인코더 객체 직접 전달 및 실제 data/reference 마스터 연동 검증
    stn_enc = StationTargetEncoder.load_mapping(paths["target_encoder"])
    prof_enc = StationProfileEncoder.load_mapping(paths["profile_encoder"])
    real_stn = pl.read_parquet(REFERENCE_DATA_DIR / "station_master.parquet")
    real_cal = pl.read_parquet(REFERENCE_DATA_DIR / "calendar_master.parquet")
    sample_day = real_cal["date"].min()
    assert isinstance(sample_day, date)
    df_real = build_future_features(
        start_date=sample_day,
        days=1,
        target_encoder=stn_enc,
        profile_encoder=prof_enc,
    )
    assert len(df_real) == real_stn["station_id"].n_unique() * 24
    assert df_real.select(TIER0_FEATURES).null_count().sum_horizontal().item() == 0

    # 3) 인코더/참조 파일 누락 및 빈 마스터 실패 경로
    with pytest.raises(ValueError, match="target_encoder"):
        build_future_features(start_date="2024-08-01", days=1, profile_encoder=prof_enc)
    with pytest.raises(ValueError, match="profile_encoder"):
        build_future_features(start_date="2024-08-01", days=1, target_encoder=stn_enc)
    with pytest.raises(FileNotFoundError, match="역사 마스터"):
        build_future_features(
            start_date="2024-08-01",
            days=1,
            target_encoder=stn_enc,
            profile_encoder=prof_enc,
            station_master_path=tmp_path / "missing_stn.parquet",
        )
    with pytest.raises(FileNotFoundError, match="달력 마스터"):
        build_future_features(
            start_date="2024-08-01",
            days=1,
            target_encoder=stn_enc,
            profile_encoder=prof_enc,
            station_master_path=trained_2tier_env["station_master_path"],
            calendar_master_path=tmp_path / "missing_cal.parquet",
        )

    empty_stn = tmp_path / "empty_stn.parquet"
    pl.read_parquet(trained_2tier_env["station_master_path"]).head(0).write_parquet(
        empty_stn
    )
    with pytest.raises(ValueError, match="역사 마스터 파일이 비어"):
        build_future_features(
            start_date="2024-08-01",
            days=1,
            target_encoder=stn_enc,
            profile_encoder=prof_enc,
            station_master_path=empty_stn,
            calendar_master_path=trained_2tier_env["calendar_master_path"],
        )

    # 4) 오프라인 예측 샘플 파일 스키마 계약 검증
    sample_pred_path = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
    assert sample_pred_path.exists()
    validate_predictions_df(pl.read_parquet(sample_pred_path))


def test_atomic_write_and_save_predictions_cleanup_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """원자적 저장 중 스키마 실패 또는 os.replace 실패 시 기존 파일 보존과 임시 파일 정리를 검증합니다."""
    valid_df = _make_valid_prediction_df()
    parquet_target = tmp_path / "predictions.parquet"
    save_predictions_atomic(valid_df, parquet_target)
    orig_parquet_bytes = parquet_target.read_bytes()

    # 1) 스키마 검증 실패 시 기존 파일 유지 및 임시 파일 미생성
    with pytest.raises(ValueError, match="음수"):
        save_predictions_atomic(
            valid_df.with_columns(
                pl.lit(-5.0, dtype=pl.Float32).alias("predicted_passengers")
            ),
            parquet_target,
        )
    assert parquet_target.read_bytes() == orig_parquet_bytes
    assert list(tmp_path.glob("*.tmp*")) == []

    # 2) os.replace 실패 시 Parquet·JSON 모두 기존 파일 유지 및 임시 파일 정리
    json_target = tmp_path / "manifest.json"
    atomic_write_json({"status": "ok"}, json_target)
    orig_json_bytes = json_target.read_bytes()

    def _boom_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(predict_mod.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_parquet(valid_df, parquet_target)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_json({"status": "corrupted"}, json_target)

    assert parquet_target.read_bytes() == orig_parquet_bytes
    assert json_target.read_bytes() == orig_json_bytes
    assert list(tmp_path.glob("*.tmp*")) == []


def test_operational_e2e_without_weather_or_festival_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """기상·축제 전처리기가 전혀 호출되지 않는 환경에서 train(step='all') -> predict E2E 자립 실행을 검증합니다."""
    import busan_metro_congestion.run_pipeline as pipeline_mod

    def _forbid_external(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("운영 경로에서 기상·축제 전처리기가 호출되었습니다.")

    monkeypatch.setattr(features_mod, "process_weather_data", _forbid_external)
    monkeypatch.setattr(features_mod, "build_festival_processed", _forbid_external)

    real_run_fp = features_mod.run_feature_pipeline
    features_out = tmp_path / "features" / "metro_features_operational.parquet"

    def _run_sample_fp(**kwargs: Any) -> pl.DataFrame:
        kwargs["subway_path"] = SAMPLES_DIR / "subway" / "subway_2023_sample.csv"
        kwargs["output_path"] = features_out
        return real_run_fp(**kwargs)

    monkeypatch.setattr(pipeline_mod, "run_feature_pipeline", _run_sample_fp)

    artifacts_dir = tmp_path / "artifacts"
    train_res = run_pipeline(
        mode="train",
        step="all",
        config_dict=FAST_TEST_CONFIG,
        output_dir=artifacts_dir,
        features_path=features_out,
    )
    assert train_res["promoted"] is True

    pred_out = tmp_path / "predictions" / "predictions.parquet"
    pred_res = run_batch_inference(
        start_date="2026-01-01",
        days=2,
        tier="auto",
        checkpoint_dir=artifacts_dir / "checkpoints",
        output_path=pred_out,
        history_path=features_out,
    )
    assert pred_res["status"] == "ok"
    assert pred_res["tier0_fallback_rows"] == pred_res["row_count"]
    validate_predictions_df(pl.read_parquet(pred_out))
