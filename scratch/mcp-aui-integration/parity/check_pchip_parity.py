"""web/assets/app.js의 evalPchipAtMins와 api/interpolation.py 결과 비교 (일회성 확인용).

실행: uv run --with quickjs python scratch/mcp-aui-integration/parity/check_pchip_parity.py
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import quickjs

from busan_metro_congestion.api.interpolation import (
    eval_pchip_at_minutes,
    normalize_series,
)
from busan_metro_congestion.config import PROJECT_ROOT, SAMPLES_DIR

APP_JS = PROJECT_ROOT / "web" / "assets" / "app.js"
START = "  const _pchipSlopeCache = new WeakMap();"
END = "  function getSmoothPax("


def load_js_eval() -> quickjs.Context:
    src = APP_JS.read_text(encoding="utf-8")
    body = src[src.index(START) : src.index(END)]
    ctx = quickjs.Context()
    ctx.eval(body)
    ctx.eval(
        "function evalMany(seriesJson, minsJson) {"
        " const y = JSON.parse(seriesJson).map(v => Math.max(0, Math.round(v)));"
        " return JSON.stringify(JSON.parse(minsJson).map(m => evalPchipAtMins(y, m))); }"
    )
    return ctx


def main() -> None:
    df = pl.read_parquet(SAMPLES_DIR / "predictions" / "predictions_sample.parquet")
    ctx = load_js_eval()
    minutes = list(range(300, 1441, 5)) + [0, 30, 59, 60, 89, 90, 1450, 1470, 1499]
    total = mismatches = 0
    expected: dict[str, dict[int, int]] = {}
    for (sid, date), g in df.sort("target_hour").group_by(
        ["station_id", "target_date"], maintain_order=True
    ):
        raw = [round(float(v), 1) for v in g["predicted_passengers"]]
        js = json.loads(
            ctx.eval(f"evalMany({json.dumps(json.dumps(raw))}, '{json.dumps(minutes)}')")
        )
        py = [eval_pchip_at_minutes(normalize_series(raw), m) for m in minutes]
        total += len(minutes)
        for m, a, b in zip(minutes, js, py):
            if a != b:
                mismatches += 1
                print("MISMATCH", sid, date, m, a, b)
        expected[f"{sid}/{date}"] = dict(zip(minutes, js))
    print(f"compared={total} mismatches={mismatches}")
    pick = [300, 480, 490, 500, 510, 520, 1080, 1110, 1130, 1440]
    for key in ("119/2026-12-01", "203/2026-12-01"):
        print(key, {m: expected[key][m] for m in pick})


if __name__ == "__main__":
    main()
