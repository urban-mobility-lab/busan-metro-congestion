"""
운영 피처 기반 연구 모델 비교 평가 파이프라인 (v1.0-baseline 대비)

- 운영 피처: 지하철 승하차 + 달력 특일·공휴일 + 주기성 (기상·행사 Feature 제외)
- 분할: 학습 2023-08-01 ~ 2025-07-31, 홀드아웃 평가 2025-08-01 ~ 2026-07-31
- 역 타깃 인코딩은 학습 구간으로만 다시 계산하고(학습 행 OOF), 평가 구간 실적은 쓰지 않습니다.
- 예측 시점은 D-1일 17시이며, 과거 실적은 D-2일까지만 입력에 씁니다.

비교 모델:
- v1_fast: v1.0-baseline Set 1 Fast-Track (RF + LightGBM)
- v2_fast: 동일 운영 피처, 재튜닝 파라미터·가중치 Fast-Track
- v2_history_fast: 운영 피처 + D-2일까지의 주간·최근 과거 실적 Feature Fast-Track
- v2_seq2seq: 168시간(D-8 ~ D-2) 인코더 + 24시간 동시 출력 Seq2Seq LSTM (역 임베딩)
- v2_blend: v2_history_fast + v2_seq2seq (최종 Accurate-Track)

산출물:
- artifacts/ablation/ablation_optuna_2track_rolling_results.json
- artifacts/ablation/ablation_optuna_2track_tables.md

실행:
    uv run python scripts/run_optuna_2track_ablation.py
    uv run python scripts/run_optuna_2track_ablation.py --tables-only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from busan_metro_congestion.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DEVICE,
    FEATURES_DATA_DIR,
    set_seed,
)
from busan_metro_congestion.modeling.baseline import (  # noqa: E402
    CALENDAR_TEMPORAL_FEATURES,
    SUBWAY_BASE_FEATURES,
    SafeRandomForestRegressor,
)
from busan_metro_congestion.modeling.ensemble import blend_fast_track  # noqa: E402
from busan_metro_congestion.modeling.metrics import (  # noqa: E402
    calculate_rmse,
    evaluate_predictions,
)
from busan_metro_congestion.preprocess.subway import StationTargetEncoder  # noqa: E402

logger = logging.getLogger("research_ablation")

TARGET_COL = "accumulated_passengers"
KEYS = ["station_id", "date", "hour"]
SEED = 42
N_JOBS = 8

TRAIN_START = date(2023, 8, 1)
TRAIN_END = date(2025, 7, 31)
TEST_START = date(2025, 8, 1)
TEST_END = date(2026, 7, 31)

# ---------------------------------------------------------------------
# 1. D-2 과거 수요 피처 정의 및 생성
# ---------------------------------------------------------------------

HISTORY_WEEKLY_FEATURES = [
    "lag_7d",
    "lag_14d",
    "lag_21d",
    "lag_28d",
    "mean_4w_same_hour",
    "lag_7d_is_holiday",
]
HISTORY_RECENT_FEATURES = [
    "lag_2d",
    "lag_2d_is_holiday",
    "mean_7d_same_hour",
    "total_7d",
    "trend_7d",
]
HISTORY_FEATURES = HISTORY_WEEKLY_FEATURES + HISTORY_RECENT_FEATURES
HISTORY_WARMUP_DAYS = 29
LATEST_ACTUAL_OFFSET_DAYS = 2

OPERATIONAL_FEATURES = SUBWAY_BASE_FEATURES + CALENDAR_TEMPORAL_FEATURES
HISTORY_OPERATIONAL_FEATURES = OPERATIONAL_FEATURES + HISTORY_FEATURES

OUTPUT_DIR = ARTIFACTS_DIR / "ablation"
RESULTS_FILENAME = "ablation_optuna_2track_rolling_results.json"
TABLES_FILENAME = "ablation_optuna_2track_tables.md"
FEATURE_PATH = FEATURES_DATA_DIR / "metro_features_operational.parquet"

# ---------------------------------------------------------------------
# 2. 기준선(v1.0-baseline) 및 v2 튜닝 파라미터·가중치 (홀드아웃 이전 검증 월 산출)
# ---------------------------------------------------------------------

V1_BASELINE: dict[str, Any] = {
    "params": {
        "lgb": {
            "num_leaves": 79,
            "n_estimators": 160,
            "learning_rate": 0.14773209532401602,
            "max_depth": 9,
            "min_child_samples": 32,
            "subsample": 0.7178206351784565,
            "colsample_bytree": 0.7130726283917582,
            "reg_alpha": 0.11288370405843942,
            "reg_lambda": 0.09753053185235536,
        },
        "rf": {
            "max_depth": 16,
            "n_estimators": 75,
            "min_samples_split": 8,
            "min_samples_leaf": 3,
            "max_samples": 0.3,
        },
    },
    "weights": {
        "w_rf": 0.7752760028066922,
        "w_lgb": 0.2247239971933078,
    },
}

V2_TREE_PARAMS: dict[str, dict[str, Any]] = {
    "lgb": {
        "n_estimators": 120,
        "learning_rate": 0.09224717157613284,
        "num_leaves": 80,
        "max_depth": 10,
        "min_child_samples": 16,
        "subsample": 0.7196425388297226,
        "colsample_bytree": 0.7408242887997989,
        "reg_alpha": 0.976720358115074,
        "reg_lambda": 0.02617647983747478,
    },
    "rf": {
        "n_estimators": 75,
        "max_depth": 16,
        "min_samples_split": 8,
        "min_samples_leaf": 3,
        "max_samples": 0.3,
    },
}

V2_SEQ2SEQ_PARAMS: dict[str, Any] = {
    "hidden_dim": 64,
    "dropout": 0.28184968246925673,
    "lr": 0.002354770601447807,
    "weight_decay": 0.0002463768595899747,
    "epochs": 30,
}
V2_SEQ2SEQ_SEEDS = (42, 43, 44)

V2_WEIGHTS: dict[str, dict[str, float]] = {
    "v2_fast": {"w_rf": 0.9032114849882324, "w_lgb": 0.09678851501176755},
    "v2_history_fast": {"w_rf": 0.3286743807545822, "w_lgb": 0.6713256192454178},
    "v2_blend": {"w_seq2seq": 0.4481601443170572, "w_fast": 0.5518398556829428},
}

MODEL_LABELS = {
    "v1_fast": "v1.0-baseline Fast-Track (Set 1)",
    "v2_fast": "v2 Fast-Track (재튜닝)",
    "v2_history_fast": "v2 Fast-Track + 과거 실적",
    "v2_seq2seq": "v2 Seq2Seq LSTM",
    "v2_blend": "v2 Fast-Track(과거 실적) + Seq2Seq (최종)",
}
REFERENCE_MODEL = "v1_fast"
METRIC_COLUMNS = [
    ("rmse", "RMSE"),
    ("mae", "MAE"),
    ("r2", "R²"),
    ("pearson_r", "Pearson r"),
    ("wape", "WAPE (%)"),
    ("peak_mae", "Peak MAE"),
]

# ---------------------------------------------------------------------
# 3. Seq2Seq LSTM 상수 및 모델 정의
# ---------------------------------------------------------------------

ENCODER_CALENDAR = [
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "is_weekend",
    "is_holiday",
    "is_holiday_eve",
]
DECODER_CALENDAR = [*ENCODER_CALENDAR, "month_sin", "month_cos"]
DECODER_LAGS = ["lag_7d", "lag_14d", "lag_21d", "lag_28d"]
ENCODER_DAY_OFFSETS = np.arange(-8, -1)
HOURS_PER_DAY = 24


def _shift_date(days: int) -> pl.Expr:
    return (pl.col("date") + pl.duration(days=days)).alias("date")


def add_history_features(
    df: pl.DataFrame, target_col: str = TARGET_COL
) -> pl.DataFrame:
    """D-2일까지의 target_col 과거 실적으로 HISTORY_FEATURES를 계산해 추가합니다."""
    value = pl.col(target_col).cast(pl.Float64)

    result = df
    for days in (LATEST_ACTUAL_OFFSET_DAYS, 7, 14, 21, 28):
        lagged = df.select(
            "station_id", _shift_date(days), "hour", value.alias(f"lag_{days}d")
        )
        result = result.join(lagged, on=KEYS, how="left")

    holidays = df.select("date", pl.col("is_holiday").cast(pl.Float32)).unique("date")
    for days in (LATEST_ACTUAL_OFFSET_DAYS, 7):
        result = result.join(
            holidays.select(
                _shift_date(days), pl.col("is_holiday").alias(f"lag_{days}d_is_holiday")
            ),
            on="date",
            how="left",
        )

    same_hour = df.sort("date").select(
        "station_id",
        _shift_date(LATEST_ACTUAL_OFFSET_DAYS),
        "hour",
        value.rolling_mean_by(pl.col("date"), window_size="7d")
        .over(["station_id", "hour"])
        .alias("mean_7d_same_hour"),
    )
    daily = (
        df.group_by(["station_id", "date"])
        .agg(value.sum().alias("_total"))
        .sort("date")
        .with_columns(
            pl.col("_total")
            .rolling_sum_by(pl.col("date"), window_size="7d")
            .over("station_id")
            .alias("total_7d")
        )
    )
    previous_week = daily.select(
        "station_id", _shift_date(7), pl.col("total_7d").alias("_previous_7d")
    )
    totals = (
        daily.join(previous_week, on=["station_id", "date"], how="left")
        .with_columns(
            pl.when(pl.col("_previous_7d") > 0)
            .then(pl.col("total_7d") / pl.col("_previous_7d"))
            .alias("trend_7d")
        )
        .select(
            "station_id",
            _shift_date(LATEST_ACTUAL_OFFSET_DAYS),
            "total_7d",
            "trend_7d",
        )
    )
    return (
        result.join(same_hour, on=KEYS, how="left")
        .join(totals, on=["station_id", "date"], how="left")
        .with_columns(
            pl.mean_horizontal("lag_7d", "lag_14d", "lag_21d", "lag_28d").alias(
                "mean_4w_same_hour"
            ),
            *[pl.col(c).cast(pl.Float32) for c in ("total_7d", "trend_7d")],
        )
    )


def drop_history_warmup(df: pl.DataFrame) -> pl.DataFrame:
    """과거 실적이 모자란 데이터 시작 구간을 모든 모델의 학습에서 동일하게 제외합니다."""
    first_day = df["date"].min()
    return df.filter(
        pl.col("date") >= first_day + pl.duration(days=HISTORY_WARMUP_DAYS)
    )


@dataclass
class SequencePanel:
    """역×일×시간 격자로 정렬한 입력 배열"""

    stations: np.ndarray
    dates: list[date]
    y: np.ndarray
    calendar_enc: np.ndarray
    calendar_dec: np.ndarray
    lags: np.ndarray
    extras: np.ndarray


def build_sequence_panel(
    df: pl.DataFrame, extra_cols: list[str] | None = None
) -> SequencePanel:
    """피처 테이블을 (역, 일, 24시간) 배열로 변환합니다. 격자에 빈칸이 있으면 오류를 냅니다."""
    extra_cols = extra_cols or []
    ordered = df.sort(KEYS)
    stations = ordered["station_id"].unique(maintain_order=True).to_numpy()
    dates = ordered["date"].unique().sort().to_list()
    n_stations, n_days = len(stations), len(dates)

    contiguous = (dates[-1] - dates[0]).days + 1 == n_days
    if not contiguous or len(ordered) != n_stations * n_days * HOURS_PER_DAY:
        raise ValueError("역×일×시간 격자가 완전하지 않아 시퀀스를 만들 수 없습니다.")
    if ordered.select(DECODER_LAGS).null_count().sum_horizontal().item() > 0:
        raise ValueError("과거 실적 Feature에 결측이 있습니다.")

    def to_array(columns: list[str]) -> np.ndarray:
        shape = (n_stations, n_days, HOURS_PER_DAY, len(columns))
        if not columns:
            return np.zeros(shape, dtype=np.float32)
        values = ordered.select(pl.col(columns).cast(pl.Float32)).to_numpy()
        return np.array(values, dtype=np.float32).reshape(shape)

    return SequencePanel(
        stations=stations,
        dates=dates,
        y=to_array([TARGET_COL])[..., 0],
        calendar_enc=to_array(ENCODER_CALENDAR)[0],
        calendar_dec=to_array(DECODER_CALENDAR)[0],
        lags=to_array(DECODER_LAGS),
        extras=to_array(extra_cols),
    )


class DayAheadSeq2Seq(nn.Module):
    """인코더 상태에서 시작해 예측일 24개 시간대의 보정값을 출력하는 Seq2Seq LSTM"""

    def __init__(
        self,
        n_stations: int,
        encoder_dim: int,
        decoder_dim: int,
        hidden_dim: int = 64,
        embedding_dim: int = 16,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_stations, embedding_dim)
        layer_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            encoder_dim + embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=layer_dropout,
        )
        self.decoder = nn.LSTM(
            decoder_dim + embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=layer_dropout,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, encoder_x: torch.Tensor, decoder_x: torch.Tensor, station: torch.Tensor
    ) -> torch.Tensor:
        embedded = self.embedding(station).unsqueeze(1)
        enc_static = embedded.expand(-1, encoder_x.shape[1], -1)
        dec_static = embedded.expand(-1, decoder_x.shape[1], -1)
        _, state = self.encoder(torch.cat([encoder_x, enc_static], dim=-1))
        out, _ = self.decoder(torch.cat([decoder_x, dec_static], dim=-1), state)
        return self.head(out).squeeze(-1)


class SequenceBatcher:
    """한 폴드의 정규화 기준을 고정하고 (역, 일) 샘플을 배치 텐서로 조립합니다."""

    def __init__(
        self,
        panel: SequencePanel,
        train_start: date,
        train_end: date,
        device: torch.device,
    ) -> None:
        self.panel = panel
        self.device = device
        train_days = self.day_indices(panel, train_start, train_end)
        train_y = panel.y[:, train_days]

        scale = np.maximum(train_y.mean(axis=(1, 2)), 1.0)
        extra_scale = np.abs(panel.extras[:, train_days]).max(axis=(0, 1, 2))
        extra_scale = np.where(extra_scale > 0, extra_scale, 1.0)

        self.scale = torch.as_tensor(scale, dtype=torch.float32, device=device)
        self.loss_scale = float(scale.mean())
        self.y = torch.as_tensor(panel.y, device=device)
        self.calendar_enc = torch.as_tensor(panel.calendar_enc, device=device)
        self.calendar_dec = torch.as_tensor(panel.calendar_dec, device=device)
        self.lags = torch.as_tensor(panel.lags, device=device)
        self.extras = torch.as_tensor(panel.extras / extra_scale, device=device)
        self.offsets = torch.as_tensor(ENCODER_DAY_OFFSETS, device=device)

    @staticmethod
    def day_indices(panel: SequencePanel, start: date, end: date) -> np.ndarray:
        """구간 안에서 인코더 입력 7일을 모두 확보할 수 있는 날짜 인덱스를 반환합니다."""
        first = -int(ENCODER_DAY_OFFSETS.min())
        return np.array(
            [i for i, d in enumerate(panel.dates) if start <= d <= end and i >= first],
            dtype=np.int64,
        )

    @property
    def encoder_dim(self) -> int:
        return 1 + self.calendar_enc.shape[-1]

    @property
    def decoder_dim(self) -> int:
        return self.calendar_dec.shape[-1] + self.lags.shape[-1] + self.extras.shape[-1]

    def assemble(
        self, station: torch.Tensor, day: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """인코더 입력, 디코더 입력, 과거 4주 평균 비율을 반환합니다."""
        scale = self.scale[station]
        enc_days = day.unsqueeze(1) + self.offsets
        history = self.y[station.unsqueeze(1), enc_days].flatten(1)
        encoder_x = torch.cat(
            [
                (history / scale.unsqueeze(1)).unsqueeze(-1),
                self.calendar_enc[enc_days].flatten(1, 2),
            ],
            dim=-1,
        )
        lag_ratio = self.lags[station, day] / scale.view(-1, 1, 1)
        decoder_x = torch.cat(
            [self.calendar_dec[day], lag_ratio, self.extras[station, day]], dim=-1
        )
        return encoder_x, decoder_x, lag_ratio.mean(dim=-1)


def _make_samples(
    n_stations: int, days: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    station, day = np.meshgrid(np.arange(n_stations), days, indexing="ij")
    return (
        torch.as_tensor(station.ravel(), device=device),
        torch.as_tensor(day.ravel(), device=device),
    )


def fit_seq2seq(
    panel: SequencePanel,
    train_start: date,
    train_end: date,
    params: dict[str, Any],
    seed: int = 42,
    device: torch.device = DEVICE,
) -> tuple[DayAheadSeq2Seq, SequenceBatcher]:
    """학습 구간의 (역, 일) 샘플로 고정된 에폭 수만큼 학습합니다."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    batcher = SequenceBatcher(panel, train_start, train_end, device)
    model = DayAheadSeq2Seq(
        n_stations=len(panel.stations),
        encoder_dim=batcher.encoder_dim,
        decoder_dim=batcher.decoder_dim,
        hidden_dim=params.get("hidden_dim", 64),
        dropout=params.get("dropout", 0.1),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params.get("lr", 1e-3),
        weight_decay=params.get("weight_decay", 1e-4),
    )
    epochs = params.get("epochs", 20)
    batch_size = params.get("batch_size", 512)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    days = SequenceBatcher.day_indices(panel, train_start, train_end)
    station, day = _make_samples(len(panel.stations), days, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(station), device=device, generator=generator)
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            batch_station, batch_day = station[index], day[index]
            encoder_x, decoder_x, base = batcher.assemble(batch_station, batch_day)
            ratio = base + model(encoder_x, decoder_x, batch_station)
            scale = batcher.scale[batch_station].unsqueeze(1)
            residual = (ratio * scale - batcher.y[batch_station, batch_day]) / (
                batcher.loss_scale
            )
            loss = residual.pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    return model, batcher


def predict_seq2seq_panel(
    model: DayAheadSeq2Seq,
    batcher: SequenceBatcher,
    start: date,
    end: date,
    batch_size: int = 2048,
) -> pl.DataFrame:
    """구간의 모든 역·시간대 예측값을 키 컬럼과 함께 반환합니다."""
    panel = batcher.panel
    days = SequenceBatcher.day_indices(panel, start, end)
    station, day = _make_samples(len(panel.stations), days, batcher.device)
    outputs = []
    model.eval()
    with torch.no_grad():
        for first in range(0, len(station), batch_size):
            batch_station = station[first : first + batch_size]
            batch_day = day[first : first + batch_size]
            encoder_x, decoder_x, base = batcher.assemble(batch_station, batch_day)
            ratio = base + model(encoder_x, decoder_x, batch_station)
            outputs.append(ratio * batcher.scale[batch_station].unsqueeze(1))
    prediction = torch.cat(outputs).clamp(min=0.0).cpu().numpy().ravel()

    station_idx = np.repeat(station.cpu().numpy(), HOURS_PER_DAY)
    day_idx = np.repeat(day.cpu().numpy(), HOURS_PER_DAY)
    hours = np.tile(np.arange(1, HOURS_PER_DAY + 1), len(station))
    first_date = panel.dates[0]
    return pl.DataFrame(
        {
            "station_id": panel.stations[station_idx],
            "date": [first_date + timedelta(days=int(i)) for i in day_idx],
            "hour": hours,
            "prediction": prediction,
        }
    ).with_columns(pl.col("hour").cast(pl.Int8), pl.col("date").cast(pl.Date))


def fit_predict_seq2seq(
    panel: SequencePanel,
    train_start: date,
    train_end: date,
    test_start: date,
    test_end: date,
    params: dict[str, Any],
    seeds: tuple[int, ...] = (42,),
    device: torch.device = DEVICE,
) -> pl.DataFrame:
    """시드별로 학습해 예측값을 평균합니다."""
    averaged: pl.DataFrame | None = None
    for seed in seeds:
        model, batcher = fit_seq2seq(
            panel, train_start, train_end, params, seed=seed, device=device
        )
        current = predict_seq2seq_panel(model, batcher, test_start, test_end)
        averaged = (
            current
            if averaged is None
            else averaged.with_columns(
                pl.col("prediction") + current["prediction"],
            )
        )
    assert averaged is not None
    return averaged.with_columns(pl.col("prediction") / len(seeds))


# ---------------------------------------------------------------------
# 4. 홀드아웃 비교 평가 및 리포트 생성
# ---------------------------------------------------------------------


def lgb_params(best: dict[str, Any], seed: int = SEED) -> dict[str, Any]:
    return {
        "subsample_freq": 1,
        **best,
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": N_JOBS,
        "verbose": -1,
    }


def rf_params(best: dict[str, Any], seed: int = SEED) -> dict[str, Any]:
    return {**best, "random_state": seed, "n_jobs": N_JOBS}


def prepare_frame(df: pl.DataFrame) -> pl.DataFrame:
    """운영 피처만 남기고 D-2일까지의 과거 실적 Feature를 붙인 뒤 시작 구간을 제외합니다."""
    columns = list(
        dict.fromkeys([*KEYS, TARGET_COL, *OPERATIONAL_FEATURES, "datetime"])
    )
    frame = df.select([c for c in columns if c in df.columns])
    return drop_history_warmup(add_history_features(frame)).sort(KEYS)


def split_period(
    frame: pl.DataFrame,
    train_start: date = TRAIN_START,
    train_end: date = TRAIN_END,
    test_start: date = TEST_START,
    test_end: date = TEST_END,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """학습·평가 행을 나누고 역 타깃 인코딩을 학습 구간으로만 다시 계산합니다."""
    if train_end >= test_start:
        raise ValueError("학습 구간은 평가 구간보다 앞서야 합니다.")
    train = frame.filter(pl.col("date").is_between(train_start, train_end))
    test = frame.filter(pl.col("date").is_between(test_start, test_end)).sort(KEYS)
    if train.is_empty() or test.is_empty():
        raise ValueError("학습 또는 평가 구간 데이터가 없습니다.")
    encoder = StationTargetEncoder(m=10.0, n_splits=5, seed=SEED)
    encoded_train = encoder.fit_transform(
        train.drop("station_target_encoded", strict=False),
        station_col="station_id",
        target_col=TARGET_COL,
    )
    encoded_test = encoder.transform(
        test.drop("station_target_encoded", strict=False), station_col="station_id"
    )
    return encoded_train, encoded_test


def _matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return np.ascontiguousarray(df.select(columns).to_numpy(), dtype=np.float32)


def fit_predict_fast(
    train: pl.DataFrame,
    test: pl.DataFrame,
    columns: list[str],
    params: dict[str, dict[str, Any]],
    weights: dict[str, float],
    seed: int = SEED,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """RF·LightGBM을 학습해 개별 예측과 Fast-Track 결합 예측, 학습·예측 시간을 반환합니다."""
    X_train, X_test = _matrix(train, columns), _matrix(test, columns)
    y_train = np.ascontiguousarray(train[TARGET_COL].to_numpy(), dtype=np.float32)
    preds: dict[str, np.ndarray] = {}
    seconds: dict[str, float] = {}
    for key, model in (
        ("rf", SafeRandomForestRegressor(**rf_params(params["rf"], seed))),
        ("lgb", lgb.LGBMRegressor(**lgb_params(params["lgb"], seed))),
    ):
        start = time.perf_counter()
        model.fit(X_train, y_train)
        raw = (
            model.predict(X_test, chunk_size=100_000)
            if key == "rf"
            else model.predict(X_test)
        )
        preds[key] = np.clip(np.asarray(raw, dtype=np.float64), 0.0, None)
        seconds[key] = time.perf_counter() - start
    preds["fast"] = blend_fast_track(
        preds["rf"], preds["lgb"], w_rf=weights["w_rf"], w_lgb=weights["w_lgb"]
    )
    return preds, seconds


def predict_seq2seq(
    frame: pl.DataFrame,
    test_keys: pl.DataFrame,
    params: dict[str, Any] = V2_SEQ2SEQ_PARAMS,
    seeds: tuple[int, ...] = V2_SEQ2SEQ_SEEDS,
    train_start: date = TRAIN_START,
    train_end: date = TRAIN_END,
    device: torch.device = DEVICE,
) -> np.ndarray:
    """Seq2Seq LSTM을 시드별로 학습해 평균 예측을 평가 행 순서(test_keys)에 맞춰 반환합니다."""
    panel = build_sequence_panel(frame)
    result = fit_predict_seq2seq(
        panel,
        train_start,
        train_end,
        test_keys["date"].min(),
        test_keys["date"].max(),
        params,
        seeds=seeds,
        device=device,
    )
    aligned = test_keys.select(KEYS).join(
        result.with_columns(pl.col("station_id").cast(test_keys["station_id"].dtype)),
        on=KEYS,
        how="left",
        maintain_order="left",
    )
    if aligned["prediction"].null_count():
        raise ValueError("Seq2Seq 예측이 평가 행 일부를 채우지 못했습니다.")
    return aligned["prediction"].to_numpy().astype(np.float64)


def blend_with_seq2seq(
    fast: np.ndarray, seq2seq: np.ndarray, w_seq2seq: float, w_fast: float
) -> np.ndarray:
    if abs(w_seq2seq + w_fast - 1.0) > 1e-4 or min(w_seq2seq, w_fast) < 0.0:
        raise ValueError("Seq2Seq 결합 가중치는 0 이상이고 합이 1이어야 합니다.")
    return w_seq2seq * np.asarray(seq2seq) + w_fast * np.asarray(fast)


def bootstrap_rmse_difference(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    dates: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """RMSE(a) - RMSE(b)와 날짜 단위 부트스트랩 95% 신뢰구간을 계산합니다."""
    _, day_index = np.unique(dates, return_inverse=True)
    n_days = int(day_index.max()) + 1
    sse_a = np.bincount(day_index, (y_true - pred_a) ** 2, n_days)
    sse_b = np.bincount(day_index, (y_true - pred_b) ** 2, n_days)
    counts = np.bincount(day_index, minlength=n_days)

    sampled = np.random.default_rng(seed).integers(0, n_days, (n_boot, n_days))
    n_rows = counts[sampled].sum(axis=1)
    diffs = np.sqrt(sse_a[sampled].sum(axis=1) / n_rows) - np.sqrt(
        sse_b[sampled].sum(axis=1) / n_rows
    )
    low, high = np.quantile(diffs, [0.025, 0.975])
    return {
        "diff": calculate_rmse(y_true, pred_a) - calculate_rmse(y_true, pred_b),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def summarize(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    hours: np.ndarray,
    dates: np.ndarray,
    reference: str = REFERENCE_MODEL,
) -> dict[str, Any]:
    """모델별 6개 지표와 기준선 대비 RMSE 차이·개선율·신뢰구간을 계산합니다."""
    metrics = {
        name: evaluate_predictions(y_true, pred, hours=hours)
        for name, pred in preds.items()
    }
    base = preds[reference]
    base_rmse = calculate_rmse(y_true, base)
    versus = {}
    for name, pred in preds.items():
        if name == reference:
            continue
        diff = bootstrap_rmse_difference(y_true, pred, base, dates)
        versus[name] = {
            **diff,
            "improvement_pct": -diff["diff"] / base_rmse * 100.0 if base_rmse else 0.0,
        }
    return {"metrics": metrics, "versus_reference": versus}


def render_markdown(results: dict[str, Any]) -> str:
    """비교 결과 JSON을 Markdown 표로 바꿉니다."""
    period = results["period"]
    lines = [
        "# 운영 피처 v2 모델 비교 평가 (v1.0-baseline 대비)",
        "",
        f"- 학습 {period['train']}, 평가(홀드아웃) {period['test']}, "
        f"평가 {results['n_test_rows']:,}행",
        "- 운영 피처: 지하철 승하차 + 달력 특일·공휴일 + 주기성 (기상·행사 제외)",
        "- 예측 시점 D-1일 17시, 과거 실적은 D-2일까지만 사용",
        "- 모든 모델의 역 타깃 인코딩을 학습 구간으로만 다시 계산",
        "",
        "## 6개 지표",
        "",
        "| 모델 | " + " | ".join(label for _, label in METRIC_COLUMNS) + " |",
        "| :--- | " + " | ".join("---:" for _ in METRIC_COLUMNS) + " |",
    ]
    for name, metric in results["metrics"].items():
        values = []
        for key, _ in METRIC_COLUMNS:
            digits = 4 if key in ("r2", "pearson_r") else 2
            values.append(f"{metric[key]:.{digits}f}")
        lines.append(f"| {MODEL_LABELS.get(name, name)} | " + " | ".join(values) + " |")

    lines += [
        "",
        f"## {MODEL_LABELS[results['reference']]} 대비 RMSE",
        "",
        "| 모델 | RMSE 차이 | 개선율 | 날짜 부트스트랩 95% 신뢰구간 |",
        "| :--- | ---: | ---: | :---: |",
    ]
    for name, diff in results["versus_reference"].items():
        lines.append(
            f"| {MODEL_LABELS.get(name, name)} | {diff['diff']:+.2f} | "
            f"{diff['improvement_pct']:+.2f}% | "
            f"[{diff['ci_low']:+.2f}, {diff['ci_high']:+.2f}] |"
        )
    lines += [
        "",
        "음수 RMSE 차이(양수 개선율)는 기준선보다 정확하다는 뜻입니다. "
        "신뢰구간이 0을 포함하지 않으면 날짜 단위로 봐도 차이가 유지됩니다.",
        "",
        "## 학습·예측 시간 (초)",
        "",
        "| 모델 | 시간 |",
        "| :--- | ---: |",
    ]
    for name, seconds in results["seconds"].items():
        lines.append(f"| {name} | {seconds:.1f} |")
    return "\n".join(lines) + "\n"


def _cached(cache_dir: Path, name: str, compute: Any) -> np.ndarray:
    path = cache_dir / f"{name}.npy"
    if path.exists():
        return np.load(path)
    values = np.asarray(compute(), dtype=np.float64)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, values)
    return values


def run_comparison(
    df: pl.DataFrame,
    output_dir: Path = OUTPUT_DIR,
    v1: dict[str, Any] | None = None,
    seq2seq_params: dict[str, Any] = V2_SEQ2SEQ_PARAMS,
    seq2seq_seeds: tuple[int, ...] = V2_SEQ2SEQ_SEEDS,
    period: tuple[date, date, date, date] = (
        TRAIN_START,
        TRAIN_END,
        TEST_START,
        TEST_END,
    ),
    device: torch.device = DEVICE,
) -> dict[str, Any]:
    """기준선과 v2 모델을 같은 분할로 학습·평가하고 JSON·Markdown을 저장합니다."""
    set_seed(SEED)
    v1 = v1 or V1_BASELINE
    train_start, train_end, test_start, test_end = period
    frame = prepare_frame(df)
    train, test = split_period(frame, *period)
    cache_dir = output_dir / "checkpoints"
    preds: dict[str, np.ndarray] = {}
    seconds: dict[str, float] = {}

    for name, columns, params, weights in (
        ("v1_fast", OPERATIONAL_FEATURES, v1["params"], v1["weights"]),
        ("v2_fast", OPERATIONAL_FEATURES, V2_TREE_PARAMS, V2_WEIGHTS["v2_fast"]),
        (
            "v2_history_fast",
            HISTORY_OPERATIONAL_FEATURES,
            V2_TREE_PARAMS,
            V2_WEIGHTS["v2_history_fast"],
        ),
    ):
        start = time.perf_counter()
        preds[name] = _cached(
            cache_dir,
            name,
            lambda c=columns, p=params, w=weights: fit_predict_fast(
                train, test, c, p, w
            )[0]["fast"],
        )
        seconds[name] = time.perf_counter() - start
        logger.info(
            f"[{name}] RMSE {calculate_rmse(test[TARGET_COL], preds[name]):.2f}"
        )

    start = time.perf_counter()
    preds["v2_seq2seq"] = _cached(
        cache_dir,
        "v2_seq2seq",
        lambda: predict_seq2seq(
            frame,
            test.select(KEYS),
            seq2seq_params,
            seq2seq_seeds,
            train_start,
            train_end,
            device,
        ),
    )
    seconds["v2_seq2seq"] = time.perf_counter() - start
    weights = V2_WEIGHTS["v2_blend"]
    preds["v2_blend"] = blend_with_seq2seq(
        preds["v2_history_fast"],
        preds["v2_seq2seq"],
        weights["w_seq2seq"],
        weights["w_fast"],
    )

    y_true = test[TARGET_COL].to_numpy().astype(np.float64)
    summary = summarize(y_true, preds, test["hour"].to_numpy(), test["date"].to_numpy())
    results = {
        "period": {
            "train": f"{train_start} ~ {train_end}",
            "test": f"{test_start} ~ {test_end}",
        },
        "n_test_rows": len(test),
        "reference": REFERENCE_MODEL,
        "features": {
            "operational": OPERATIONAL_FEATURES,
            "history": HISTORY_FEATURES,
        },
        "params": {
            "v1_fast": v1,
            "v2_trees": V2_TREE_PARAMS,
            "v2_seq2seq": {**seq2seq_params, "seeds": list(seq2seq_seeds)},
            "v2_weights": V2_WEIGHTS,
        },
        **summary,
        "seconds": seconds,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RESULTS_FILENAME).write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / TABLES_FILENAME).write_text(
        render_markdown(results), encoding="utf-8"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="운영 피처 v2 모델 비교 평가")
    parser.add_argument("--feature-path", type=Path, default=FEATURE_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="저장된 결과 JSON으로 Markdown 표만 재생성합니다.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    if args.tables_only:
        results_path = args.output_dir / RESULTS_FILENAME
        if not results_path.exists():
            raise FileNotFoundError(f"비교 결과 JSON이 없습니다: {results_path}")
        results = json.loads(results_path.read_text(encoding="utf-8"))
        tables_path = args.output_dir / TABLES_FILENAME
        tables_path.write_text(render_markdown(results), encoding="utf-8")
        logger.info(f"Markdown 표 재생성 완료: {tables_path}")
        return

    if not args.feature_path.exists():
        raise FileNotFoundError(f"피처 데이터셋이 없습니다: {args.feature_path}")
    results = run_comparison(pl.read_parquet(args.feature_path), args.output_dir)
    for name, metric in results["metrics"].items():
        logger.info(f"{MODEL_LABELS[name]}: RMSE {metric['rmse']:.2f}")


if __name__ == "__main__":
    main()
