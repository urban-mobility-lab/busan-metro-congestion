"""활성 체크포인트의 역사 기저 프로파일(`station_profiles.parquet`) 조회.

프로파일은 학습 구간만으로 적합한 (역 × 요일 유형 × 시간대) 평균 승객 수이며,
WebUI에서 예측값과 나란히 보여 주는 '평시 동일 요일 유형 기준'으로 쓴다.
체크포인트가 없거나 손상되어도 예측 조회는 계속되어야 하므로 실패 시 `None`을 돌려준다.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from busan_metro_congestion.modeling.predict import (
    DEFAULT_CHECKPOINT_DIR,
    get_checkpoint_paths,
)

logger = logging.getLogger(__name__)

HOURS = range(1, 25)


@dataclass(frozen=True)
class _ProfileSnapshot:
    signature: tuple[str, int, int]
    by_day_type: dict[int, dict[int, list[float]]]


def _parse_profiles(df: pl.DataFrame) -> dict[int, dict[int, list[float]]]:
    rows = df.filter(
        (pl.col("kind") == "daytype") & pl.col("hour").is_between(1, 24)
    ).select(
        pl.col("key").cast(pl.Int64).alias("day_type"),
        pl.col("station_id").cast(pl.Int64),
        pl.col("hour").cast(pl.Int64),
        pl.col("value").cast(pl.Float64),
    )
    grouped: dict[int, dict[int, dict[int, float]]] = {}
    for day_type, station_id, hour, value in rows.iter_rows():
        grouped.setdefault(day_type, {}).setdefault(station_id, {})[hour] = value
    return {
        day_type: {
            station_id: [round(max(0.0, by_hour[h]), 1) for h in HOURS]
            for station_id, by_hour in stations.items()
            if all(h in by_hour for h in HOURS)
        }
        for day_type, stations in grouped.items()
    }


class BaselineProfileStore:
    def __init__(self, checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR) -> None:
        self._checkpoint_dir = Path(checkpoint_dir)
        self._snapshot: _ProfileSnapshot | None = None
        self._lock = threading.Lock()

    def _current(self) -> _ProfileSnapshot | None:
        try:
            path = get_checkpoint_paths(self._checkpoint_dir)["profile_encoder"]
            stat = path.stat()
        except (OSError, ValueError):
            return None
        signature = (str(path), stat.st_mtime_ns, stat.st_size)

        with self._lock:
            if self._snapshot is not None and self._snapshot.signature == signature:
                return self._snapshot
            try:
                parsed = _parse_profiles(pl.read_parquet(path))
            except Exception:
                logger.warning(
                    "기저 프로파일을 읽지 못했습니다: %s", path, exc_info=True
                )
                self._snapshot = None
                return None
            self._snapshot = _ProfileSnapshot(signature, parsed)
            return self._snapshot

    def for_day_type(self, day_type: int) -> dict[int, list[float]]:
        """요일 유형(0=평일, 1=토, 2=일·공휴일)의 역별 시간대 1~24 기준값. 없으면 빈 dict."""
        snapshot = self._current()
        if snapshot is None:
            return {}
        return snapshot.by_day_type.get(day_type, {})
