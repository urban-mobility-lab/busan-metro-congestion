"""시간대 예측값의 분 단위 보간 (WebUI `web/assets/app.js`의 `evalPchipAtMins`와 같은 규칙).

- 시간대 h(1~24)의 예측값은 h시~h+1시 한 시간 합계다. 이를 구간 중앙 h:30에 두고
  Fritsch–Carlson 단조 3차 Hermite(PCHIP)로 잇는다. 매시 30분 값은 그 시간대 예측값과 같다.
- 보간값은 "그 시각 무렵의 시간당 환산 인원"이며 "그 몇 분 동안의 인원"이 아니다.
- 입력은 WebUI와 같게 0 이상 정수로 반올림(JavaScript `Math.round`)한 뒤 보간하고,
  결과도 0 미만을 0으로 자른 정수로 돌려준다.
- 00:00~00:59는 운행일의 24시간대(익일 00~01시)로 본다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

HOURS_PER_DAY = 24
MINUTES_PER_DAY = 1440
FIRST_KNOT_MINUTES = 90
SERVICE_START_MINUTES = 300
SERVICE_END_MINUTES = MINUTES_PER_DAY


def js_round(value: float) -> int:
    """JavaScript `Math.round`: 가장 가까운 정수, 정확히 .5면 +∞ 방향."""
    floor = math.floor(value)
    return floor + 1 if value - floor >= 0.5 else floor


def normalize_series(values: Sequence[float]) -> list[int]:
    """시간대 1~24 예측값을 WebUI와 같은 0 이상 정수 입력으로 바꾼다."""
    if len(values) != HOURS_PER_DAY:
        raise ValueError(f"시간대 예측값은 24개여야 합니다. 받은 개수: {len(values)}")
    return [max(0, js_round(float(v))) for v in values]


def _pchip_slopes(y: Sequence[float]) -> list[float]:
    n = len(y)
    d = [y[i + 1] - y[i] for i in range(n - 1)]
    m = [0.0] * n
    m[0] = d[0]
    m[n - 1] = d[n - 2]
    for i in range(1, n - 1):
        m[i] = 0 if d[i - 1] * d[i] <= 0 else (2 * d[i - 1] * d[i]) / (d[i - 1] + d[i])
    return m


def _knot_position(total_minutes: int) -> float:
    wrapped = total_minutes % MINUTES_PER_DAY
    minutes = wrapped + MINUTES_PER_DAY if wrapped < 60 else wrapped
    return max(0.0, min(23.0, (minutes - FIRST_KNOT_MINUTES) / 60))


def eval_pchip_at_minutes(series: Sequence[int], total_minutes: int) -> int:
    """정수 시간대 예측값 24개(`normalize_series` 결과)를 운행일 0시 기준 분 시각에서 보간한다."""
    x = _knot_position(total_minutes)
    i = min(22, math.floor(x))
    t = x - i
    if t == 0:
        return max(0, js_round(series[i]))
    m = _pchip_slopes(series)
    t2 = t * t
    t3 = t2 * t
    val = (
        (2 * t3 - 3 * t2 + 1) * series[i]
        + (t3 - 2 * t2 + t) * m[i]
        + (-2 * t3 + 3 * t2) * series[i + 1]
        + (t3 - t2) * m[i + 1]
    )
    return max(0, js_round(val))


def source_hours(total_minutes: int) -> list[int]:
    """보간에 쓰인 시간대(1~24). 매시 30분이면 그 시간대 하나, 그 밖에는 앞뒤 두 시간대."""
    x = _knot_position(total_minutes)
    i = min(22, math.floor(x))
    if x - i == 0:
        return [i + 1]
    if x == 23.0:
        return [24]
    return [i + 1, i + 2]


def is_knot(total_minutes: int) -> bool:
    """보간 없이 시간대 예측값과 같은 시각(매시 30분)인지."""
    return len(source_hours(total_minutes)) == 1
