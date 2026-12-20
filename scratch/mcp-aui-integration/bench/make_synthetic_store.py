"""벤치마크용 합성 예측 저장소 생성 (운영 1년 예측 규모: 114역 × 358일 × 24시간 ≈ 98만 행).

값은 샘플 저장소 4개 역의 시간대 모양을 역마다 배율만 바꿔 복제한 것으로, 크기·스키마 검증용이다.
실행: uv run python scratch/mcp-aui-integration/bench/make_synthetic_store.py <출력.parquet> [--days 358]
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from busan_metro_congestion.config import PROJECT_ROOT, SAMPLES_DIR
from busan_metro_congestion.modeling.predict import (
    PREDICTION_SCHEMA,
    validate_predictions_df,
)

START = dt.date(2026, 12, 1)
GENERATED_AT_UTC = dt.datetime(2026, 11, 25, 10, 0, 0)


def build(days: int) -> pl.DataFrame:
    sample = pl.read_parquet(SAMPLES_DIR / "predictions" / "predictions_sample.parquet")
    shapes = (
        sample.sort(["station_id", "target_date", "target_hour"])
        .group_by(["station_id", "target_date"], maintain_order=True)
        .agg(pl.col("predicted_passengers"))["predicted_passengers"]
        .to_list()
    )
    master = pl.read_parquet(
        PROJECT_ROOT / "data" / "reference" / "station_master.parquet"
    ).sort("station_id")
    rng = np.random.default_rng(42)

    n_st, n_hours = master.height, 24
    dates = [START + dt.timedelta(days=d) for d in range(days)]
    shape_idx = rng.integers(0, len(shapes), size=(n_st, days))
    scale = rng.uniform(0.2, 1.2, size=(n_st, 1)) * rng.uniform(0.85, 1.15, (n_st, days))
    shape_arr = np.asarray(shapes, dtype=np.float32)
    values = shape_arr[shape_idx] * scale[..., None]

    st_ids = np.repeat(master["station_id"].to_numpy(), days * n_hours)
    st_names = np.repeat(master["station_name"].to_numpy(), days * n_hours)
    line_nums = np.repeat(master["line_num"].to_numpy(), days * n_hours)
    date_col = np.tile(np.repeat(np.array(dates, dtype="datetime64[D]"), n_hours), n_st)
    hour_col = np.tile(np.arange(1, 25, dtype=np.int8), n_st * days)
    target_dt = date_col.astype("datetime64[us]") + hour_col.astype("timedelta64[h]")

    df = pl.DataFrame(
        {
            "station_id": st_ids,
            "station_name": st_names,
            "line_num": line_nums,
            "target_date": date_col,
            "target_hour": hour_col,
            "target_datetime": target_dt,
            "predicted_passengers": np.round(values.reshape(-1), 1),
            "model_version": "bench-synthetic",
            "generated_at": GENERATED_AT_UTC,
        }
    )
    return df.cast(PREDICTION_SCHEMA).select(list(PREDICTION_SCHEMA))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--days", type=int, default=358)
    args = parser.parse_args()
    df = build(args.days)
    validate_predictions_df(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.output)
    print(f"{args.output} rows={df.height:,} size={args.output.stat().st_size / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
