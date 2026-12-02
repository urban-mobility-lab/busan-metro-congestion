"""WebUI 연동 API(노선망 예측·운행일 달력·운영 상태) 및 정적 WebUI 제공 테스트.

`data/samples/predictions/predictions_sample.parquet`(4개 역 × 2일 × 24시간),
`data/reference/`의 역·달력 마스터와 tmp 경로에 만든 산출물만 사용한다.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from busan_metro_congestion.api.app import DEFAULT_WEB_DIR, create_app
from busan_metro_congestion.config import SAMPLES_DIR

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
SAMPLE = pl.read_parquet(SAMPLE_PATH)
SAMPLE_STATIONS = sorted(SAMPLE["station_id"].unique().to_list())
WEEKDAY = "2026-12-01"  # 화요일
SATURDAY = "2026-12-05"


def _client(
    tmp_path: Path,
    *,
    predictions_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    web_dir: Path | None = None,
) -> TestClient:
    if predictions_path is None:
        tmp_path.mkdir(parents=True, exist_ok=True)
        predictions_path = tmp_path / "predictions.parquet"
        if not predictions_path.exists():
            shutil.copyfile(SAMPLE_PATH, predictions_path)
    app = create_app(
        predictions_path=predictions_path,
        checkpoint_dir=checkpoint_dir or tmp_path / "checkpoints",
        metrics_path=tmp_path / "metrics.json",
        ops_dir=tmp_path / "ops",
        gpu_lock_path=tmp_path / ".gpu.lock",
        web_dir=web_dir,
    )
    return TestClient(app)


def _assert_error(response, status: int, code: str) -> None:
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"code", "message"}
    assert body["code"] == code


def _write_profiles(path: Path, rows: list[tuple[str, int, int, int, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema={
            "kind": pl.String,
            "station_id": pl.Int64,
            "key": pl.Int8,
            "hour": pl.Int8,
            "value": pl.Float64,
        },
        orient="row",
    ).write_parquet(path)


def _daytype_rows(station_id: int, day_type: int, base: float):
    return [
        ("daytype", station_id, day_type, h, base + h) for h in range(0, 25)
    ]  # hour 0은 저장 형식상 존재할 수 있으나 응답에서 제외되어야 한다


# ---------------------------------------------------------------------------
# GET /api/v1/predictions/network
# ---------------------------------------------------------------------------


def test_network_returns_all_stations_with_24_hours_matching_store(
    tmp_path: Path,
) -> None:
    body = (
        _client(tmp_path)
        .get("/api/v1/predictions/network", params={"date": WEEKDAY})
        .json()
    )

    assert body["date"] == WEEKDAY
    assert body["day_type"] == "weekday"
    assert body["is_holiday"] is False
    assert [s["station_id"] for s in body["stations"]] == SAMPLE_STATIONS
    for station in body["stations"]:
        expected = (
            SAMPLE.filter(
                (pl.col("station_id") == station["station_id"])
                & (pl.col("target_date") == dt.date.fromisoformat(WEEKDAY))
            )
            .sort("target_hour")["predicted_passengers"]
            .to_list()
        )
        assert station["predicted_passengers"] == pytest.approx(expected, abs=0.051)
        assert station["baseline_passengers"] is None


def test_network_saturday_day_type(tmp_path: Path) -> None:
    body = (
        _client(tmp_path)
        .get("/api/v1/predictions/network", params={"date": SATURDAY})
        .json()
    )
    assert body["weekday"] == 6
    assert body["is_weekend"] is True
    assert body["day_type"] == "saturday"


def test_network_thresholds_ignore_non_service_hours(tmp_path: Path) -> None:
    """운행이 없는 01~04시 값은 혼잡 등급 경계에 영향을 주지 않는다."""
    base = _client(tmp_path / "a")
    inflated_path = tmp_path / "inflated.parquet"
    SAMPLE.with_columns(
        pl.when(pl.col("target_hour") <= 4)
        .then(pl.lit(1_000_000.0, dtype=pl.Float32))
        .otherwise(pl.col("predicted_passengers"))
        .alias("predicted_passengers")
    ).write_parquet(inflated_path)
    inflated = _client(tmp_path / "b", predictions_path=inflated_path)

    params = {"date": WEEKDAY}
    t_base = base.get("/api/v1/predictions/network", params=params).json()
    t_infl = inflated.get("/api/v1/predictions/network", params=params).json()
    assert t_base["congestion_thresholds"] == t_infl["congestion_thresholds"]

    t = t_base["congestion_thresholds"]
    service_max = SAMPLE.filter(pl.col("target_hour") >= 5)[
        "predicted_passengers"
    ].max()
    assert 0 < t["moderate"] <= t["caution"] <= t["crowded"] <= service_max


def test_network_baseline_uses_day_type_profile(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints"
    _write_profiles(
        ckpt / "station_profiles.parquet",
        _daytype_rows(119, 1, 100.0)
        + _daytype_rows(119, 0, 500.0)
        + [("daytype", 203, 1, h, 7.0) for h in range(1, 24)]  # 24시 누락
        + [("global_mean", -1, -1, 0, 42.0)],
    )
    client = _client(tmp_path, checkpoint_dir=ckpt)

    sat = client.get("/api/v1/predictions/network", params={"date": SATURDAY})
    by_id = {s["station_id"]: s for s in sat.json()["stations"]}
    assert by_id[119]["baseline_passengers"] == [100.0 + h for h in range(1, 25)]
    assert by_id[203]["baseline_passengers"] is None
    assert by_id[305]["baseline_passengers"] is None

    wk = client.get("/api/v1/predictions/network", params={"date": WEEKDAY})
    by_id = {s["station_id"]: s for s in wk.json()["stations"]}
    assert by_id[119]["baseline_passengers"] == [500.0 + h for h in range(1, 25)]


def test_network_baseline_follows_active_checkpoint_pointer(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints"
    _write_profiles(
        ckpt / "station_profiles.parquet", _daytype_rows(119, 1, 1.0)
    )  # 포인터가 가리키지 않는 루트 파일
    _write_profiles(
        ckpt / "2026-12-01" / "run_001" / "station_profiles.parquet",
        _daytype_rows(119, 1, 900.0),
    )
    (ckpt / "active_checkpoint.json").write_text(
        json.dumps({"active_dir": "2026-12-01/run_001"}), encoding="utf-8"
    )

    body = (
        _client(tmp_path, checkpoint_dir=ckpt)
        .get("/api/v1/predictions/network", params={"date": SATURDAY})
        .json()
    )
    station = next(s for s in body["stations"] if s["station_id"] == 119)
    assert station["baseline_passengers"][0] == 901.0


def test_network_corrupt_profile_degrades_to_null_baseline(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    (ckpt / "station_profiles.parquet").write_bytes(b"not a parquet file")

    response = _client(tmp_path, checkpoint_dir=ckpt).get(
        "/api/v1/predictions/network", params={"date": SATURDAY}
    )
    assert response.status_code == 200
    assert all(s["baseline_passengers"] is None for s in response.json()["stations"])


def test_network_holiday_uses_sunday_holiday_profile(tmp_path: Path) -> None:
    store = tmp_path / "holiday.parquet"
    christmas = dt.date(2026, 12, 25)  # 금요일 공휴일
    SAMPLE.filter(pl.col("target_date") == dt.date(2026, 12, 1)).with_columns(
        pl.lit(christmas).alias("target_date"),
        (
            pl.lit(christmas).cast(pl.Datetime("us"))
            + pl.duration(hours=pl.col("target_hour").cast(pl.Int64))
        ).alias("target_datetime"),
    ).write_parquet(store)
    ckpt = tmp_path / "checkpoints"
    _write_profiles(
        ckpt / "station_profiles.parquet",
        _daytype_rows(119, 0, 10.0) + _daytype_rows(119, 2, 20.0),
    )

    body = (
        _client(tmp_path, predictions_path=store, checkpoint_dir=ckpt)
        .get("/api/v1/predictions/network", params={"date": "2026-12-25"})
        .json()
    )
    assert body["weekday"] == 5
    assert body["is_holiday"] is True
    assert body["day_type"] == "sunday_holiday"
    station = next(s for s in body["stations"] if s["station_id"] == 119)
    assert station["baseline_passengers"][0] == 21.0


def test_network_date_without_rows(tmp_path: Path) -> None:
    _assert_error(
        _client(tmp_path).get(
            "/api/v1/predictions/network", params={"date": "2026-12-03"}
        ),
        422,
        "DATE_OUT_OF_RANGE",
    )


def test_network_invalid_and_missing_date(tmp_path: Path) -> None:
    client = _client(tmp_path)
    _assert_error(client.get("/api/v1/predictions/network"), 422, "INVALID_REQUEST")
    _assert_error(
        client.get("/api/v1/predictions/network", params={"date": "2026-12-32"}),
        422,
        "INVALID_REQUEST",
    )


def test_network_missing_store_not_ready(tmp_path: Path) -> None:
    _assert_error(
        _client(tmp_path, predictions_path=tmp_path / "missing.parquet").get(
            "/api/v1/predictions/network", params={"date": WEEKDAY}
        ),
        503,
        "PREDICTION_NOT_READY",
    )


def test_network_missing_hour_not_ready(tmp_path: Path) -> None:
    store = tmp_path / "partial.parquet"
    SAMPLE.filter(
        ~((pl.col("station_id") == 203) & (pl.col("target_hour") == 24))
    ).write_parquet(store)
    _assert_error(
        _client(tmp_path, predictions_path=store).get(
            "/api/v1/predictions/network", params={"date": WEEKDAY}
        ),
        503,
        "PREDICTION_NOT_READY",
    )


# ---------------------------------------------------------------------------
# GET /api/v1/calendar
# ---------------------------------------------------------------------------


def test_calendar_returns_consecutive_days_with_holiday_flags(tmp_path: Path) -> None:
    body = (
        _client(tmp_path)
        .get(
            "/api/v1/calendar",
            params={"date_from": "2026-12-20", "date_to": "2026-12-27"},
        )
        .json()
    )
    assert [d["date"] for d in body] == [f"2026-12-{day}" for day in range(20, 28)]
    by_date = {d["date"]: d for d in body}
    assert by_date["2026-12-20"]["day_type"] == "sunday_holiday"
    assert by_date["2026-12-21"]["day_type"] == "weekday"
    assert by_date["2026-12-25"]["is_holiday"] is True
    assert by_date["2026-12-25"]["day_type"] == "sunday_holiday"
    assert by_date["2026-12-26"]["day_type"] == "saturday"


def test_calendar_single_day_and_outside_master(tmp_path: Path) -> None:
    client = _client(tmp_path)
    single = client.get(
        "/api/v1/calendar", params={"date_from": WEEKDAY, "date_to": WEEKDAY}
    )
    assert [d["date"] for d in single.json()] == [WEEKDAY]
    outside = client.get(
        "/api/v1/calendar",
        params={"date_from": "2099-01-01", "date_to": "2099-01-10"},
    )
    assert outside.status_code == 200
    assert outside.json() == []


@pytest.mark.parametrize(
    ("date_from", "date_to"),
    [("2026-12-10", "2026-12-09"), ("2026-01-01", "2026-04-03")],
)
def test_calendar_invalid_range(tmp_path: Path, date_from: str, date_to: str) -> None:
    _assert_error(
        _client(tmp_path).get(
            "/api/v1/calendar", params={"date_from": date_from, "date_to": date_to}
        ),
        422,
        "INVALID_DATE_RANGE",
    )


def test_calendar_max_span_is_inclusive_limit(tmp_path: Path) -> None:
    response = _client(tmp_path).get(
        "/api/v1/calendar",
        params={"date_from": "2026-01-01", "date_to": "2026-04-02"},
    )
    assert response.status_code == 200
    assert len(response.json()) == 92


# ---------------------------------------------------------------------------
# GET /api/v1/ops/status
# ---------------------------------------------------------------------------


def test_ops_status_without_artifacts(tmp_path: Path) -> None:
    body = _client(tmp_path).get("/api/v1/ops/status").json()
    assert body == {"model": None, "training_in_progress": False, "last_runs": []}


def test_ops_status_reads_metrics_manifest_and_runs(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "model_version": "v-metrics",
                "primary_tier": "tier1b",
                "promotion_gate": {"decision": "auto_promote"},
                "tiers": {
                    "tier0": {"accurate_track_ensemble": {"rmse": 999.0}},
                    "tier1b": {
                        "accurate_track_ensemble": {
                            "rmse": 122.5,
                            "mae": 51.1,
                            "r2": 0.98,
                            "unknown_metric": 1.0,
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    (ckpt / "model_manifest.json").write_text(
        json.dumps(
            {
                "model_version": "v-manifest",
                "feature_set": "operational_gap_safe_2tier",
                "trained_at": "2026-12-01T07:51:43+00:00",
                "train_date_range": {
                    "min_date": "2023-01-01",
                    "max_date": "2026-10-31",
                },
            }
        ),
        encoding="utf-8",
    )
    ops = tmp_path / "ops"
    ops.mkdir()
    (ops / "ops_run_manifest.json").write_text(
        json.dumps(
            {
                "workflow": "sync_and_train",
                "status": "blocked",
                "ops_state": "blocked",
                "action": "sync_failed_champion_preserved",
                "promoted": False,
                "agent": {"summary": "API 키 누락으로 수집이 중단되었습니다."},
                "executed_at": "2026-12-01T20:59:44+00:00",
            }
        ),
        encoding="utf-8",
    )
    (ops / "ops_predict_manifest.json").write_text("{broken", encoding="utf-8")
    (tmp_path / ".gpu.lock").write_text("{}", encoding="utf-8")

    body = _client(tmp_path).get("/api/v1/ops/status").json()

    model = body["model"]
    assert model["model_version"] == "v-manifest"
    assert model["primary_tier"] == "tier1b"
    assert model["train_date_from"] == "2023-01-01"
    assert model["train_date_to"] == "2026-10-31"
    assert model["metrics"] == {"rmse": 122.5, "mae": 51.1, "r2": 0.98}
    assert model["promotion_decision"] == "auto_promote"
    assert body["training_in_progress"] is True
    assert body["last_runs"] == [
        {
            "workflow": "sync_and_train",
            "status": "blocked",
            "ops_state": "blocked",
            "action": "sync_failed_champion_preserved",
            "promoted": False,
            "executed_at": "2026-12-01T20:59:44Z",
            "agent_summary": "API 키 누락으로 수집이 중단되었습니다.",
        }
    ]


def test_ops_status_metrics_only_falls_back_to_metrics_fields(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "model_version": "v-metrics",
                "models": {"accurate_track_ensemble": {"rmse": 130.0}},
            }
        ),
        encoding="utf-8",
    )
    model = _client(tmp_path).get("/api/v1/ops/status").json()["model"]
    assert model["model_version"] == "v-metrics"
    assert model["metrics"] == {"rmse": 130.0}
    assert model["trained_at"] is None


# ---------------------------------------------------------------------------
# 정적 WebUI 제공
# ---------------------------------------------------------------------------


def test_webui_served_under_ui_with_root_redirect(tmp_path: Path) -> None:
    client = _client(tmp_path, web_dir=DEFAULT_WEB_DIR)

    root = client.get("/", follow_redirects=False)
    assert root.status_code == 307
    assert root.headers["location"] == "/ui/"

    page = client.get("/ui/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    for asset in re.findall(r'(?:src|href)="\./([^"]+)"', page.text):
        assert client.get(f"/ui/{asset}").status_code == 200, asset


def test_webui_disabled_keeps_api_error_format(tmp_path: Path) -> None:
    client = _client(tmp_path, web_dir=None)
    _assert_error(client.get("/"), 404, "INVALID_REQUEST")
    _assert_error(client.get("/ui/"), 404, "INVALID_REQUEST")


def test_webui_api_calls_match_registered_routes(tmp_path: Path) -> None:
    """WebUI 스크립트가 호출하는 `/api/v1` 경로가 실제 라우트와 어긋나지 않아야 한다."""
    paths = _client(tmp_path, web_dir=DEFAULT_WEB_DIR).get("/openapi.json")
    routes = {
        (method.upper(), path)
        for path, operations in paths.json()["paths"].items()
        for method in operations
    }
    script = (DEFAULT_WEB_DIR / "assets" / "app.js").read_text(encoding="utf-8")
    calls = re.findall(
        r"apiFetch\(\s*[`'](/[^`'?$]*)(?:\$\{[^}]*\})?[`']"
        r"(?:\s*,\s*\{\s*method:\s*'([A-Z]+)')?",
        script,
    )
    assert calls, "app.js에서 API 호출을 찾지 못했습니다"
    for path, method in calls:
        full = "/api/v1" + path
        if full.endswith("/"):
            full += "{session_id}"
        assert (method or "GET", full) in routes, (method or "GET", full)
