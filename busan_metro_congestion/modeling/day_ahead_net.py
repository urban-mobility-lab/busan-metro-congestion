"""
공백기 내성 2-Tier Day-Ahead 신경망 모듈 (Tier 0 Zero-Lag Bi-LSTM & Tier 1b Gap-Safe Seq2Seq LSTM)

- Tier 0 ('zero_lag'): 과거 실적 래그 0개. 역 임베딩 + 학습셋 (역×요일유형×시간대) 프로파일 +
  D일 24시간 달력을 입력받아 Bidirectional LSTM으로 24시간 보정값을 동시 출력합니다.
- Tier 1b ('gap77_yoy'): D-83~D-77(168시간) + 전년 동기 D-370~D-364(168시간) 듀얼 채널
  인코더 LSTM과 D일 24시간 디코더 LSTM으로 24시간 보정값을 동시 출력합니다.
- 두 모델 모두 역별 학습 평균으로 정규화한 비율 공간에서 기저 프로파일 대비 잔차만 예측하고,
  원 단위 오차 손실과 미관측 역(<UNK>) 안전 폴백을 지원합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import yaml

from busan_metro_congestion.config import CONFIGS_DIR, DEVICE
from busan_metro_congestion.preprocess.gap_safe import (
    TARGET_COL,
    YOY_LAG_DAYS,
    add_day_type,
)

DEFAULT_CONFIG_PATH = CONFIGS_DIR / "config.yaml"

HOURS_PER_DAY = 24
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
TIER1B_DECODER_LAGS_GAP = ["lag_77d", "lag_84d", "lag_91d", "lag_98d"]
TIER1B_DECODER_LAGS_YOY = ["lag_364d", "lag_371d", "yoy_scaled_lag_364d"]


class DayAheadNet(nn.Module):
    """
    24시간 동시 출력 Day-Ahead LSTM 아키텍처.

    - encoder_dim == 0 (Tier 0): Bidirectional LSTM over D일 24시간
    - encoder_dim > 0 (Tier 1b): Dual-Channel 168시간 Encoder LSTM + 24시간 Decoder LSTM
    - embedding 크기 = n_stations + 1 (마지막 인덱스는 미관측 역 <UNK>용 평균 임베딩)
    """

    def __init__(
        self,
        n_stations: int,
        encoder_dim: int,
        decoder_dim: int,
        hidden_dim: int,
        embedding_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_stations = n_stations
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_encoder = encoder_dim > 0

        # 마지막 인덱스(n_stations)는 미관측/신규 역용 <UNK> 슬롯
        self.embedding = nn.Embedding(n_stations + 1, embedding_dim)
        layer_drop = dropout if num_layers > 1 else 0.0
        if self.use_encoder:
            self.encoder = nn.LSTM(
                encoder_dim + embedding_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=layer_drop,
            )
            self.decoder = nn.LSTM(
                decoder_dim + embedding_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=layer_drop,
            )
            head_in = hidden_dim
        else:
            self.decoder = nn.LSTM(
                decoder_dim + embedding_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=layer_drop,
            )
            head_in = hidden_dim * 2

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def sync_unk_embedding(self) -> None:
        """학습된 역 임베딩들의 평균을 <UNK> 슬롯(인덱스 n_stations)에 동기화합니다."""
        with torch.no_grad():
            if self.n_stations > 0:
                self.embedding.weight[self.n_stations].copy_(
                    self.embedding.weight[: self.n_stations].mean(dim=0)
                )

    def forward(
        self,
        encoder_x: torch.Tensor | None,
        decoder_x: torch.Tensor,
        station: torch.Tensor,
    ) -> torch.Tensor:
        emb = self.embedding(station).unsqueeze(1)
        dec_in = torch.cat([decoder_x, emb.expand(-1, decoder_x.shape[1], -1)], dim=-1)
        if self.use_encoder:
            if encoder_x is None:
                raise ValueError("Seq2Seq 모드에서는 encoder_x가 필수입니다.")
            enc_in = torch.cat(
                [encoder_x, emb.expand(-1, encoder_x.shape[1], -1)], dim=-1
            )
            _, state = self.encoder(enc_in)
            out, _ = self.decoder(dec_in, state)
        else:
            out, _ = self.decoder(dec_in)
        return self.head(out).squeeze(-1)


@dataclass
class DayAheadBundle:
    """시드 앙상블 DayAheadNet과 역별 정규화·기저 프로파일 메타데이터 번들."""

    mode: str  # "zero_lag" | "gap77_yoy"
    gap_days: int
    station_ids: list[int]
    scale: np.ndarray  # (n_stations + 1,) 마지막은 전역 평균
    prof_dt: np.ndarray  # (n_stations + 1, 3, 24)
    prof_wd: np.ndarray  # (n_stations + 1, 8, 24)
    loss_scale: float
    arch_config: dict[str, Any]
    models: list[DayAheadNet]

    @property
    def station_to_idx(self) -> dict[int, int]:
        return {int(s): idx for idx, s in enumerate(self.station_ids)}

    @property
    def unk_idx(self) -> int:
        return len(self.station_ids)

    def save(self, path: Path | str) -> Path:
        """모델 가중치와 메타데이터를 단일 PyTorch 체크포인트 파일로 저장합니다."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": self.mode,
            "gap_days": int(self.gap_days),
            "station_ids": [int(s) for s in self.station_ids],
            "scale": torch.as_tensor(self.scale, dtype=torch.float32),
            "prof_dt": torch.as_tensor(self.prof_dt, dtype=torch.float32),
            "prof_wd": torch.as_tensor(self.prof_wd, dtype=torch.float32),
            "loss_scale": float(self.loss_scale),
            "arch_config": dict(self.arch_config),
            "state_dicts": [
                {k: v.detach().cpu() for k, v in m.state_dict().items()}
                for m in self.models
            ],
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: Path | str, device: torch.device = DEVICE) -> DayAheadBundle:
        """저장된 체크포인트에서 DayAheadBundle을 복원합니다."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Day-Ahead 신경망 체크포인트가 없습니다: {p}")

        payload = torch.load(p, map_location=device, weights_only=True)
        arch = dict(payload["arch_config"])
        models: list[DayAheadNet] = []
        for sd in payload["state_dicts"]:
            net = DayAheadNet(**arch)
            net.load_state_dict(sd)
            net.to(device)
            net.eval()
            models.append(net)

        return cls(
            mode=str(payload["mode"]),
            gap_days=int(payload["gap_days"]),
            station_ids=[int(s) for s in payload["station_ids"]],
            scale=payload["scale"].cpu().numpy().astype(np.float32),
            prof_dt=payload["prof_dt"].cpu().numpy().astype(np.float32),
            prof_wd=payload["prof_wd"].cpu().numpy().astype(np.float32),
            loss_scale=float(payload["loss_scale"]),
            arch_config=arch,
            models=models,
        )


def _compute_station_profile_arrays(
    train_df: pl.DataFrame,
    station_ids: list[int],
    target_col: str = TARGET_COL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """학습 구간 데이터만으로 역별 스케일, (역, day_type, 24h), (역, weekday, 24h) 배열을 생성합니다."""
    work = (
        add_day_type(train_df, date_col="date")
        if "day_type" not in train_df.columns or "weekday_num" not in train_df.columns
        else train_df
    )
    n_s = len(station_ids)
    stn_to_idx = {int(s): i for i, s in enumerate(station_ids)}

    global_mean = max(float(work[target_col].cast(pl.Float64).mean() or 1.0), 1.0)
    scale = np.full(n_s + 1, global_mean, dtype=np.float32)

    stn_stats = work.group_by("station_id").agg(
        pl.col(target_col).cast(pl.Float64).mean().alias("_m")
    )
    for row in stn_stats.iter_rows(named=True):
        idx = stn_to_idx.get(int(row["station_id"]))
        if idx is not None and row["_m"] is not None:
            scale[idx] = max(float(row["_m"]), 1.0)
    scale[n_s] = float(np.maximum(scale[:n_s].mean() if n_s > 0 else global_mean, 1.0))

    prof_dt = np.broadcast_to(scale[:, None, None], (n_s + 1, 3, HOURS_PER_DAY)).copy()
    dt_stats = work.group_by(["station_id", "day_type", "hour"]).agg(
        pl.col(target_col).cast(pl.Float64).mean().alias("_m")
    )
    for row in dt_stats.iter_rows(named=True):
        idx = stn_to_idx.get(int(row["station_id"]))
        h = int(row["hour"]) - 1
        dt_val = int(row["day_type"])
        if (
            idx is not None
            and 0 <= dt_val < 3
            and 0 <= h < HOURS_PER_DAY
            and row["_m"] is not None
        ):
            prof_dt[idx, dt_val, h] = float(row["_m"])
    if n_s > 0:
        prof_dt[n_s] = prof_dt[:n_s].mean(axis=0)

    prof_wd = np.broadcast_to(scale[:, None, None], (n_s + 1, 8, HOURS_PER_DAY)).copy()
    wd_stats = work.group_by(["station_id", "weekday_num", "hour"]).agg(
        pl.col(target_col).cast(pl.Float64).mean().alias("_m")
    )
    for row in wd_stats.iter_rows(named=True):
        idx = stn_to_idx.get(int(row["station_id"]))
        h = int(row["hour"]) - 1
        wd_val = int(row["weekday_num"])
        if (
            idx is not None
            and 1 <= wd_val <= 7
            and 0 <= h < HOURS_PER_DAY
            and row["_m"] is not None
        ):
            prof_wd[idx, wd_val, h] = float(row["_m"])
    if n_s > 0:
        prof_wd[n_s] = prof_wd[:n_s].mean(axis=0)

    loss_scale = float(scale[:n_s].mean()) if n_s > 0 else global_mean
    return scale, prof_dt, prof_wd, loss_scale


def _extract_complete_day_samples(
    df: pl.DataFrame,
    station_to_idx: dict[int, int],
    unk_idx: int,
    date_col: str = "date",
    hour_col: str = "hour",
    include_target: bool = False,
    extra_cols: list[str] | None = None,
) -> dict[str, Any]:
    """24시간 완전 격자를 갖춘 (station_id, date) 샘플들을 배치 텐서용 NumPy 배열로 조립합니다."""
    work = (
        add_day_type(df, date_col=date_col)
        if "day_type" not in df.columns or "weekday_num" not in df.columns
        else df
    )
    complete_keys = (
        work.group_by(["station_id", date_col])
        .agg(pl.len().alias("_cnt"))
        .filter(pl.col("_cnt") == HOURS_PER_DAY)
        .select(["station_id", date_col])
        .sort(["station_id", date_col])
    )
    ordered = work.join(complete_keys, on=["station_id", date_col], how="inner").sort(
        ["station_id", date_col, hour_col]
    )
    n_samples = len(complete_keys)
    if n_samples == 0:
        return {"n_samples": 0}

    stns = complete_keys["station_id"].to_list()
    dates = complete_keys[date_col].to_list()
    stn_indices = np.array(
        [station_to_idx.get(int(s), unk_idx) for s in stns], dtype=np.int64
    )
    day_rows = ordered.filter(pl.col(hour_col) == 1)
    day_types = day_rows["day_type"].to_numpy().astype(np.int64)
    weekdays = day_rows["weekday_num"].to_numpy().astype(np.int64)

    cal_dec = (
        ordered.select(
            [pl.col(c).cast(pl.Float32).fill_null(0.0) for c in DECODER_CALENDAR]
        )
        .to_numpy()
        .astype(np.float32)
        .reshape(n_samples, HOURS_PER_DAY, len(DECODER_CALENDAR))
    )

    out: dict[str, Any] = {
        "n_samples": n_samples,
        "station_ids": stns,
        "dates": dates,
        "stn_idx": stn_indices,
        "day_type": day_types,
        "weekday_num": weekdays,
        "cal_dec": cal_dec,
    }
    if include_target:
        out["y"] = (
            ordered[TARGET_COL]
            .cast(pl.Float32)
            .to_numpy()
            .reshape(n_samples, HOURS_PER_DAY)
        )
    if extra_cols:
        out["extras"] = (
            ordered.select(
                [pl.col(c).cast(pl.Float32).fill_null(0.0) for c in extra_cols]
            )
            .to_numpy()
            .astype(np.float32)
            .reshape(n_samples, HOURS_PER_DAY, len(extra_cols))
        )
    return out


def _build_history_index(
    history_df: pl.DataFrame,
) -> tuple[dict[tuple[int, date], np.ndarray], dict[date, np.ndarray]]:
    """history_df에서 (station_id, date) -> 24시간 승객 수 및 date -> 24시간 인코더 달력 딕셔너리를 생성합니다."""
    ordered = history_df.sort(["station_id", "date", "hour"])
    complete = (
        ordered.group_by(["station_id", "date"])
        .agg(pl.len().alias("_cnt"))
        .filter(pl.col("_cnt") == HOURS_PER_DAY)
        .select(["station_id", "date"])
        .sort(["station_id", "date"])
    )
    valid = ordered.join(complete, on=["station_id", "date"], how="inner").sort(
        ["station_id", "date", "hour"]
    )
    n_pairs = len(complete)
    y_mat = (
        valid[TARGET_COL].cast(pl.Float32).to_numpy().reshape(n_pairs, HOURS_PER_DAY)
    )
    y_map: dict[tuple[int, date], np.ndarray] = {}
    for i, (s, d) in enumerate(
        zip(complete["station_id"].to_list(), complete["date"].to_list())
    ):
        y_map[(int(s), d)] = y_mat[i]

    cal_unique = (
        valid.select(["date", "hour", *ENCODER_CALENDAR])
        .unique(subset=["date", "hour"], keep="first")
        .sort(["date", "hour"])
    )
    cal_dates = (
        cal_unique.group_by("date")
        .agg(pl.len().alias("_cnt"))
        .filter(pl.col("_cnt") == HOURS_PER_DAY)["date"]
        .sort()
        .to_list()
    )
    cal_valid = cal_unique.filter(pl.col("date").is_in(cal_dates)).sort(
        ["date", "hour"]
    )
    cal_mat = (
        cal_valid.select(
            [pl.col(c).cast(pl.Float32).fill_null(0.0) for c in ENCODER_CALENDAR]
        )
        .to_numpy()
        .astype(np.float32)
        .reshape(len(cal_dates), HOURS_PER_DAY, len(ENCODER_CALENDAR))
    )
    cal_map = {d: cal_mat[i] for i, d in enumerate(cal_dates)}
    return y_map, cal_map


def _build_tier1b_encoder_arrays(
    station_ids: list[int],
    dates: list[date],
    y_map: dict[tuple[int, date], np.ndarray],
    cal_map: dict[date, np.ndarray],
    scale_per_sample: np.ndarray,
    gap_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """각 (station_id, date) 샘플에 대해 듀얼 168시간 인코더 텐서와 유효 마스크를 생성합니다."""
    n = len(station_ids)
    c_enc = 1 + len(ENCODER_CALENDAR)
    enc_arr = np.zeros((n, 7 * HOURS_PER_DAY, 2 * c_enc), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)
    off_gap = list(range(-(gap_days + 6), -gap_days + 1))
    off_yoy = list(range(-(YOY_LAG_DAYS + 6), -YOY_LAG_DAYS + 1))

    for i, (s, d) in enumerate(zip(station_ids, dates)):
        s_int = int(s)
        sc = float(scale_per_sample[i])
        gap_dates = [d + timedelta(days=o) for o in off_gap]
        yoy_dates = [d + timedelta(days=o) for o in off_yoy]
        if not all((s_int, gd) in y_map and gd in cal_map for gd in gap_dates):
            continue
        if not all((s_int, yd) in y_map and yd in cal_map for yd in yoy_dates):
            continue

        y_g = np.concatenate([y_map[(s_int, gd)] for gd in gap_dates]) / sc
        c_g = np.concatenate([cal_map[gd] for gd in gap_dates], axis=0)
        y_y = np.concatenate([y_map[(s_int, yd)] for yd in yoy_dates]) / sc
        c_y = np.concatenate([cal_map[yd] for yd in yoy_dates], axis=0)

        enc_arr[i, :, 0] = y_g
        enc_arr[i, :, 1:c_enc] = c_g
        enc_arr[i, :, c_enc] = y_y
        enc_arr[i, :, c_enc + 1 :] = c_y
        valid_mask[i] = True

    return enc_arr, valid_mask


def load_day_ahead_config(
    mode: str,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> tuple[dict[str, Any], int]:
    """configs/config.yaml에서 해당 모드('zero_lag'->tier0, 'gap77_yoy'->tier1b)의 하이퍼파라미터와 gap_days를 로드합니다."""
    if mode == "zero_lag":
        tier_key = "tier0"
    elif mode == "gap77_yoy":
        tier_key = "tier1b"
    else:
        raise ValueError(f"지원하지 않는 Day-Ahead 모드입니다: {mode}")

    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict) or not isinstance(model_cfg.get(tier_key), dict):
        raise ValueError(f"설정 파일({cfg_path})에 'model.{tier_key}' 섹션이 없습니다.")
    if "gap_days" not in model_cfg or model_cfg["gap_days"] is None:
        raise ValueError(f"설정 파일({cfg_path})에 'model.gap_days'가 없습니다.")
    da_cfg = model_cfg[tier_key].get("day_ahead")
    if not isinstance(da_cfg, dict):
        raise ValueError(
            f"설정 파일({cfg_path})에 'model.{tier_key}.day_ahead' 섹션이 없습니다."
        )
    required = (
        "hidden_dim",
        "embedding_dim",
        "num_layers",
        "dropout",
        "lr",
        "weight_decay",
        "epochs",
        "batch_size",
        "seeds",
    )
    missing = [k for k in required if k not in da_cfg or da_cfg[k] is None]
    if missing:
        raise ValueError(
            f"설정 파일({cfg_path}) 'model.{tier_key}.day_ahead'에 필수 키가 누락되었습니다: {missing}"
        )
    return da_cfg, int(model_cfg["gap_days"])


def fit_day_ahead_bundle(
    train_df: pl.DataFrame,
    mode: str = "zero_lag",
    history_df: pl.DataFrame | None = None,
    gap_days: int | None = None,
    hidden_dim: int | None = None,
    embedding_dim: int | None = None,
    num_layers: int | None = None,
    dropout: float | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    seeds: tuple[int, ...] | None = None,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    device: torch.device = DEVICE,
) -> DayAheadBundle:
    """Tier 0('zero_lag') 또는 Tier 1b('gap77_yoy') Day-Ahead 신경망 번들을 학습합니다.

    미지정 하이퍼파라미터는 코드 내 하드코딩 대신 configs/config.yaml의 해당 티어 설정에서 로드합니다.
    """
    if mode not in ("zero_lag", "gap77_yoy"):
        raise ValueError(f"지원하지 않는 Day-Ahead 모드입니다: {mode}")

    need_cfg = any(
        v is None
        for v in (
            gap_days,
            hidden_dim,
            embedding_dim,
            num_layers,
            dropout,
            lr,
            weight_decay,
            epochs,
            batch_size,
            seeds,
        )
    )
    if need_cfg:
        yaml_da, yaml_gap_days = load_day_ahead_config(mode, config_path=config_path)
        gap_days = int(yaml_gap_days if gap_days is None else gap_days)
        hidden_dim = int(yaml_da["hidden_dim"] if hidden_dim is None else hidden_dim)
        embedding_dim = int(
            yaml_da["embedding_dim"] if embedding_dim is None else embedding_dim
        )
        num_layers = int(yaml_da["num_layers"] if num_layers is None else num_layers)
        dropout = float(yaml_da["dropout"] if dropout is None else dropout)
        lr = float(yaml_da["lr"] if lr is None else lr)
        weight_decay = float(
            yaml_da["weight_decay"] if weight_decay is None else weight_decay
        )
        epochs = int(yaml_da["epochs"] if epochs is None else epochs)
        batch_size = int(yaml_da["batch_size"] if batch_size is None else batch_size)
        seeds = (
            tuple(int(s) for s in yaml_da["seeds"])
            if seeds is None
            else tuple(int(s) for s in seeds)
        )

    assert gap_days is not None
    assert hidden_dim is not None
    assert embedding_dim is not None
    assert num_layers is not None
    assert dropout is not None
    assert lr is not None
    assert weight_decay is not None
    assert epochs is not None
    assert batch_size is not None
    assert seeds is not None

    station_ids = sorted(int(s) for s in train_df["station_id"].unique().to_list())
    scale, prof_dt, prof_wd, loss_scale = _compute_station_profile_arrays(
        train_df, station_ids
    )
    stn_to_idx = {s: i for i, s in enumerate(station_ids)}
    unk_idx = len(station_ids)

    extra_cols = (
        TIER1B_DECODER_LAGS_GAP + TIER1B_DECODER_LAGS_YOY
        if mode == "gap77_yoy"
        else None
    )
    samples = _extract_complete_day_samples(
        train_df,
        stn_to_idx,
        unk_idx,
        include_target=True,
        extra_cols=extra_cols,
    )
    if samples["n_samples"] == 0:
        raise ValueError("24시간 완전 격자를 가진 학습 샘플이 없습니다.")

    stn_idx = samples["stn_idx"]
    sample_scale = scale[stn_idx]
    p_dt_ratio = prof_dt[stn_idx, samples["day_type"]] / sample_scale[:, None]
    p_wd_ratio = prof_wd[stn_idx, samples["weekday_num"]] / sample_scale[:, None]

    dec_parts = [
        samples["cal_dec"],
        p_dt_ratio[:, :, None],
        p_wd_ratio[:, :, None],
    ]
    enc_arr: np.ndarray | None = None

    if mode == "zero_lag":
        base_ratio = p_dt_ratio
        valid_mask = np.ones(samples["n_samples"], dtype=bool)
        encoder_dim = 0
    else:
        hist_src = history_df if history_df is not None else train_df
        y_map, cal_map = _build_history_index(hist_src)
        enc_arr_full, enc_valid = _build_tier1b_encoder_arrays(
            samples["station_ids"],
            samples["dates"],
            y_map,
            cal_map,
            sample_scale,
            gap_days=gap_days,
        )
        extras_ratio = samples["extras"] / sample_scale[:, None, None]
        # lag_77d..98d (4) + lag_364d, lag_371d, yoy_scaled_lag_364d (3)
        dec_parts.append(extras_ratio)
        base_ratio = 0.5 * p_dt_ratio + 0.5 * extras_ratio[:, :, 6]
        non_zero_yoy = samples["extras"][:, :, 4].sum(axis=1) > 0
        valid_mask = enc_valid & non_zero_yoy
        if not valid_mask.any():
            raise ValueError(
                "Tier 1b 학습에 사용할 유효 168시간 인코더 샘플이 없습니다."
            )
        enc_arr = enc_arr_full[valid_mask]
        encoder_dim = enc_arr.shape[-1]

    dec_arr = np.concatenate(dec_parts, axis=-1)[valid_mask]
    base_arr = base_ratio[valid_mask]
    y_arr = samples["y"][valid_mask]
    stn_arr = stn_idx[valid_mask]
    sc_arr = sample_scale[valid_mask]

    t_enc = (
        torch.as_tensor(enc_arr, dtype=torch.float32, device=device)
        if enc_arr is not None
        else None
    )
    t_dec = torch.as_tensor(dec_arr, dtype=torch.float32, device=device)
    t_base = torch.as_tensor(base_arr, dtype=torch.float32, device=device)
    t_y = torch.as_tensor(y_arr, dtype=torch.float32, device=device)
    t_stn = torch.as_tensor(stn_arr, dtype=torch.long, device=device)
    t_sc = torch.as_tensor(sc_arr, dtype=torch.float32, device=device).unsqueeze(1)

    arch_config: dict[str, Any] = {
        "n_stations": len(station_ids),
        "encoder_dim": int(encoder_dim),
        "decoder_dim": int(dec_arr.shape[-1]),
        "hidden_dim": int(hidden_dim),
        "embedding_dim": int(embedding_dim),
        "num_layers": int(num_layers),
        "dropout": float(dropout),
    }

    trained_models: list[DayAheadNet] = []
    n_train = len(t_stn)
    eff_bs = min(int(batch_size), max(n_train, 1))

    for seed in seeds:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = DayAheadNet(**arch_config).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        gen = torch.Generator(device=device).manual_seed(seed)

        model.train()
        for _ in range(epochs):
            order = torch.randperm(n_train, device=device, generator=gen)
            for first in range(0, n_train, eff_bs):
                idx = order[first : first + eff_bs]
                b_enc = t_enc[idx] if t_enc is not None else None
                ratio = t_base[idx] + model(b_enc, t_dec[idx], t_stn[idx])
                resid = (ratio * t_sc[idx] - t_y[idx]) / loss_scale
                loss = resid.pow(2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.sync_unk_embedding()
        model.eval()
        trained_models.append(model)

    return DayAheadBundle(
        mode=mode,
        gap_days=gap_days,
        station_ids=station_ids,
        scale=scale,
        prof_dt=prof_dt,
        prof_wd=prof_wd,
        loss_scale=loss_scale,
        arch_config=arch_config,
        models=trained_models,
    )


def predict_day_ahead_bundle(
    bundle: DayAheadBundle,
    target_df: pl.DataFrame,
    history_df: pl.DataFrame | None = None,
    date_col: str = "date",
    hour_col: str = "hour",
    batch_size: int = 2048,
    device: torch.device = DEVICE,
) -> np.ndarray:
    """
    DayAheadBundle로 target_df 각 행에 1:1 정렬된 예측 배열(float64, 비음수)을 반환합니다.

    24시간 격자가 완전한 (station_id, date)는 신경망으로 추론하고,
    부분 시간대 행이 섞여 있는 경우 기저 프로파일로 안전하게 채웁니다.
    """
    if len(target_df) == 0:
        return np.array([], dtype=np.float64)

    stn_to_idx = bundle.station_to_idx
    unk_idx = bundle.unk_idx
    extra_cols = (
        TIER1B_DECODER_LAGS_GAP + TIER1B_DECODER_LAGS_YOY
        if bundle.mode == "gap77_yoy"
        else None
    )
    samples = _extract_complete_day_samples(
        target_df,
        stn_to_idx,
        unk_idx,
        date_col=date_col,
        hour_col=hour_col,
        include_target=False,
        extra_cols=extra_cols,
    )
    if samples["n_samples"] == 0:
        # 24시간 미완성 미니 배치 폴백 (단위 테스트/부분 시간 조회 안전장치)
        work = (
            add_day_type(target_df, date_col=date_col)
            if "day_type" not in target_df.columns
            else target_df
        )
        s_idx = np.array(
            [stn_to_idx.get(int(s), unk_idx) for s in work["station_id"].to_list()],
            dtype=np.int64,
        )
        dt_arr = work["day_type"].to_numpy().astype(np.int64)
        hr_arr = np.clip(work[hour_col].to_numpy().astype(np.int64) - 1, 0, 23)
        return np.clip(
            bundle.prof_dt[s_idx, dt_arr, hr_arr].astype(np.float64), 0.0, None
        )

    stn_idx = samples["stn_idx"]
    sample_scale = bundle.scale[stn_idx]
    p_dt_ratio = bundle.prof_dt[stn_idx, samples["day_type"]] / sample_scale[:, None]
    p_wd_ratio = bundle.prof_wd[stn_idx, samples["weekday_num"]] / sample_scale[:, None]

    dec_parts = [
        samples["cal_dec"],
        p_dt_ratio[:, :, None],
        p_wd_ratio[:, :, None],
    ]
    enc_arr: np.ndarray | None = None

    if bundle.mode == "zero_lag":
        base_ratio = p_dt_ratio
        valid_mask = np.ones(samples["n_samples"], dtype=bool)
    else:
        if history_df is None:
            raise ValueError("Tier 1b('gap77_yoy') 추론에는 history_df가 필요합니다.")
        y_map, cal_map = _build_history_index(history_df)
        enc_arr_full, enc_valid = _build_tier1b_encoder_arrays(
            samples["station_ids"],
            samples["dates"],
            y_map,
            cal_map,
            sample_scale,
            gap_days=bundle.gap_days,
        )
        extras_ratio = samples["extras"] / sample_scale[:, None, None]
        dec_parts.append(extras_ratio)
        base_ratio = 0.5 * p_dt_ratio + 0.5 * extras_ratio[:, :, 6]
        valid_mask = enc_valid
        enc_arr = enc_arr_full

    dec_arr = np.concatenate(dec_parts, axis=-1)
    pred_2d = np.clip(base_ratio * sample_scale[:, None], 0.0, None).astype(np.float64)

    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) > 0:
        t_dec = torch.as_tensor(dec_arr[valid_idx], dtype=torch.float32, device=device)
        t_base = torch.as_tensor(
            base_ratio[valid_idx], dtype=torch.float32, device=device
        )
        t_stn = torch.as_tensor(stn_idx[valid_idx], dtype=torch.long, device=device)
        t_sc = torch.as_tensor(
            sample_scale[valid_idx], dtype=torch.float32, device=device
        ).unsqueeze(1)
        t_enc = (
            torch.as_tensor(enc_arr[valid_idx], dtype=torch.float32, device=device)
            if enc_arr is not None
            else None
        )

        acc = np.zeros((len(valid_idx), HOURS_PER_DAY), dtype=np.float64)
        for model in bundle.models:
            model.to(device)
            model.eval()
            outs: list[torch.Tensor] = []
            with torch.no_grad():
                for first in range(0, len(valid_idx), batch_size):
                    sl = slice(first, first + batch_size)
                    b_enc = t_enc[sl] if t_enc is not None else None
                    ratio = t_base[sl] + model(b_enc, t_dec[sl], t_stn[sl])
                    outs.append(ratio * t_sc[sl])
            acc += torch.cat(outs).clamp(min=0.0).cpu().numpy().astype(np.float64)
        pred_2d[valid_idx] = acc / max(len(bundle.models), 1)

    n_s = samples["n_samples"]
    stn_rep = np.repeat(
        np.asarray(samples["station_ids"], dtype=np.int64), HOURS_PER_DAY
    )
    date_rep = [d for d in samples["dates"] for _ in range(HOURS_PER_DAY)]
    hour_rep = np.tile(np.arange(1, HOURS_PER_DAY + 1, dtype=np.int8), n_s)

    pred_df = pl.DataFrame(
        {
            "station_id": stn_rep,
            date_col: date_rep,
            hour_col: hour_rep,
            "_pred": pred_2d.ravel(),
        }
    ).with_columns(
        pl.col("station_id").cast(target_df["station_id"].dtype),
        pl.col(date_col).cast(target_df[date_col].dtype),
        pl.col(hour_col).cast(target_df[hour_col].dtype),
    )

    aligned = target_df.select(["station_id", date_col, hour_col]).join(
        pred_df,
        on=["station_id", date_col, hour_col],
        how="left",
        maintain_order="left",
    )
    if aligned["_pred"].null_count() > 0:
        # 24시간 불완전 날짜 잔여 행은 역 평균으로 안전 보정
        work = (
            add_day_type(target_df, date_col=date_col)
            if "day_type" not in target_df.columns
            else target_df
        )
        s_idx = np.array(
            [stn_to_idx.get(int(s), unk_idx) for s in work["station_id"].to_list()],
            dtype=np.int64,
        )
        dt_arr = work["day_type"].to_numpy().astype(np.int64)
        hr_arr = np.clip(work[hour_col].to_numpy().astype(np.int64) - 1, 0, 23)
        fallback_vals = bundle.prof_dt[s_idx, dt_arr, hr_arr].astype(np.float64)
        raw = aligned["_pred"].to_numpy()
        missing = np.isnan(raw)
        raw = np.where(missing, fallback_vals, raw)
        return np.clip(raw, 0.0, None)

    return np.clip(aligned["_pred"].to_numpy().astype(np.float64), 0.0, None)
