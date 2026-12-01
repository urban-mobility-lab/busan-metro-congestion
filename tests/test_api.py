"""사전 추론 예측 결과 조회 API 테스트.

`data/samples/predictions/predictions_sample.parquet`(4개 역 × 2일 × 24시간)와
`data/reference/station_master.parquet`만 사용한다.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from busan_metro_congestion.api.app import create_app
from busan_metro_congestion.api.schemas import PredictionResponse
from busan_metro_congestion.api.stations import STATION_MASTER_PATH
from busan_metro_congestion.config import SAMPLES_DIR
from busan_metro_congestion.modeling.predict import PREDICTION_COLUMNS

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
SAMPLE = pl.read_parquet(SAMPLE_PATH)
MASTER = pl.read_parquet(STATION_MASTER_PATH)
STATION_ID = 119
SAMPLE_DATE = "2026-12-01"


def _client(
    predictions_path: Path, *, raise_server_exceptions: bool = True
) -> TestClient:
    app = create_app(predictions_path=predictions_path)
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def _assert_error(response, status: int, code: str) -> dict:
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"code", "message"}
    assert body["code"] == code
    assert body["message"]
    return body


def _bump_mtime(path: Path) -> None:
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    target = tmp_path / "predictions.parquet"
    shutil.copyfile(SAMPLE_PATH, target)
    return target


@pytest.fixture
def client(store_path: Path) -> TestClient:
    return _client(store_path)


def test_health_ignores_store_state(tmp_path: Path) -> None:
    response = _client(tmp_path / "missing.parquet").get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_app_fails_when_station_master_missing(
    tmp_path: Path, store_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        create_app(
            predictions_path=store_path,
            station_master_path=tmp_path / "missing_master.parquet",
        )


def test_stations_returns_master_sorted(client: TestClient) -> None:
    response = client.get("/api/v1/stations")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == len(MASTER)
    assert [s["station_id"] for s in body] == sorted(MASTER["station_id"].to_list())
    assert set(body[0]) == {"station_id", "station_name", "line_num", "lat", "lng"}


@pytest.mark.parametrize("line_num", [1, 2, 3, 4])
def test_stations_filter_by_line(client: TestClient, line_num: int) -> None:
    response = client.get("/api/v1/stations", params={"line_num": line_num})
    assert response.status_code == 200
    body = response.json()
    expected = MASTER.filter(pl.col("line_num") == line_num).sort("station_id")
    assert [s["station_id"] for s in body] == expected["station_id"].to_list()
    assert {s["line_num"] for s in body} == {line_num}


@pytest.mark.parametrize("line_num", [0, 5])
def test_stations_invalid_line(client: TestClient, line_num: int) -> None:
    response = client.get("/api/v1/stations", params={"line_num": line_num})
    _assert_error(response, 422, "INVALID_LINE")


def test_stations_invalid_line_type(client: TestClient) -> None:
    response = client.get("/api/v1/stations", params={"line_num": "abc"})
    body = _assert_error(response, 422, "INVALID_REQUEST")
    assert "line_num 값의 형식이 올바르지 않습니다" in body["message"]


def test_model_info_summarizes_store(client: TestClient) -> None:
    response = client.get("/api/v1/model-info")
    assert response.status_code == 200
    assert response.json() == {
        "model_version": "0.1.0-set1-sample",
        "generated_at": "2026-11-25T19:00:00+09:00",
        "available_from": "2026-12-01",
        "available_to": "2026-12-05",
        "station_count": 4,
        "row_count": len(SAMPLE),
    }


def test_predictions_all_hours(client: TestClient) -> None:
    response = client.get(
        "/api/v1/predictions", params={"station_id": STATION_ID, "date": SAMPLE_DATE}
    )
    assert response.status_code == 200
    body = response.json()
    master_row = MASTER.filter(pl.col("station_id") == STATION_ID).row(0, named=True)

    assert set(body) == set(PredictionResponse.model_fields)
    assert body["station_id"] == STATION_ID
    assert body["station_name"] == "서면"
    assert body["line_num"] == 1
    assert body["lat"] == pytest.approx(master_row["lat"])
    assert body["lng"] == pytest.approx(master_row["lng"])
    assert body["date"] == SAMPLE_DATE
    assert body["model_version"] == "0.1.0-set1-sample"
    assert body["generated_at"] == "2026-11-25T19:00:00+09:00"
    assert [p["hour"] for p in body["predictions"]] == list(range(1, 25))

    expected = SAMPLE.filter(
        (pl.col("station_id") == STATION_ID)
        & (pl.col("target_date") == dt.date.fromisoformat(SAMPLE_DATE))
    ).sort("target_hour")
    assert [p["predicted_passengers"] for p in body["predictions"]] == [
        round(v, 1) for v in expected["predicted_passengers"].to_list()
    ]


def test_predictions_selected_hours_sorted_and_deduplicated(
    client: TestClient,
) -> None:
    response = client.get(
        "/api/v1/predictions",
        params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": [24, 8, 8]},
    )
    assert response.status_code == 200
    assert response.json()["predictions"] == [
        {
            "hour": 8,
            "target_datetime": "2026-12-01T08:00:00+09:00",
            "predicted_passengers": 4195.6,
        },
        {
            "hour": 24,
            "target_datetime": "2026-12-02T00:00:00+09:00",
            "predicted_passengers": 168.0,
        },
    ]


def test_response_fields_cover_prediction_schema(client: TestClient) -> None:
    response = client.get(
        "/api/v1/predictions",
        params={"station_id": 203, "date": "2026-12-05", "hour": 24},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == set(PredictionResponse.model_fields)

    hourly = body["predictions"][0]
    row = SAMPLE.filter(
        (pl.col("station_id") == 203)
        & (pl.col("target_date") == dt.date(2026, 12, 5))
        & (pl.col("target_hour") == 24)
    ).row(0, named=True)
    master_row = MASTER.filter(pl.col("station_id") == 203).row(0, named=True)
    kst = dt.timezone(dt.timedelta(hours=9))

    generated_at = dt.datetime.fromisoformat(body["generated_at"])
    target_datetime = dt.datetime.fromisoformat(hourly["target_datetime"])
    assert generated_at.utcoffset() == dt.timedelta(hours=9)
    assert target_datetime.utcoffset() == dt.timedelta(hours=9)
    assert body["lat"] == pytest.approx(master_row["lat"])
    assert body["lng"] == pytest.approx(master_row["lng"])

    from_response = {
        "station_id": body["station_id"],
        "station_name": body["station_name"],
        "line_num": body["line_num"],
        "target_date": dt.date.fromisoformat(body["date"]),
        "target_hour": hourly["hour"],
        "target_datetime": target_datetime,
        "predicted_passengers": hourly["predicted_passengers"],
        "model_version": body["model_version"],
        "generated_at": generated_at,
    }
    from_store = {
        **row,
        "target_datetime": row["target_datetime"].replace(tzinfo=kst),
        "predicted_passengers": round(row["predicted_passengers"], 1),
        "generated_at": row["generated_at"]
        .replace(tzinfo=dt.timezone.utc)
        .astimezone(kst),
    }
    assert list(from_response) == PREDICTION_COLUMNS
    assert from_response == from_store
    assert target_datetime == dt.datetime(2026, 12, 6, tzinfo=kst)


def test_latest_generated_at_and_model_version_selected(tmp_path: Path) -> None:
    """여러 generated_at·model_version이 혼재할 때 최신 행 기준으로 응답하고 UTC→KST 날짜 경계를 반영한다."""
    path = tmp_path / "predictions.parquet"
    newer_utc = dt.datetime(2026, 11, 26, 16, 0, 0)  # 2026-11-27T01:00:00+09:00
    is_target = (
        (pl.col("station_id") == STATION_ID)
        & (pl.col("target_date") == dt.date.fromisoformat(SAMPLE_DATE))
        & (pl.col("target_hour") == 8)
    )
    mixed = SAMPLE.with_columns(
        pl.when(is_target)
        .then(pl.lit("0.2.0-newer", dtype=pl.String))
        .otherwise(pl.col("model_version"))
        .alias("model_version"),
        pl.when(is_target)
        .then(pl.lit(newer_utc, dtype=pl.Datetime("us")))
        .otherwise(pl.col("generated_at"))
        .alias("generated_at"),
    )
    mixed.write_parquet(path)
    c = _client(path)

    info = c.get("/api/v1/model-info").json()
    assert info["model_version"] == "0.2.0-newer"
    assert info["generated_at"] == "2026-11-27T01:00:00+09:00"

    with_newer = c.get(
        "/api/v1/predictions",
        params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": [7, 8]},
    ).json()
    assert with_newer["model_version"] == "0.2.0-newer"
    assert with_newer["generated_at"] == "2026-11-27T01:00:00+09:00"

    older_only = c.get(
        "/api/v1/predictions",
        params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": [7]},
    ).json()
    assert older_only["model_version"] == "0.1.0-set1-sample"
    assert older_only["generated_at"] == "2026-11-25T19:00:00+09:00"


def test_predictions_unknown_station(client: TestClient) -> None:
    response = client.get(
        "/api/v1/predictions", params={"station_id": 999, "date": SAMPLE_DATE}
    )
    body = _assert_error(response, 404, "STATION_NOT_FOUND")
    assert "999" in body["message"]


@pytest.mark.parametrize(
    ("station_id", "date"),
    [(STATION_ID, "2027-01-01"), (STATION_ID, "2026-12-03"), (101, SAMPLE_DATE)],
    ids=["after-range", "gap-inside-range", "station-not-in-store"],
)
def test_predictions_date_out_of_range(
    client: TestClient, station_id: int, date: str
) -> None:
    response = client.get(
        "/api/v1/predictions", params={"station_id": station_id, "date": date}
    )
    body = _assert_error(response, 422, "DATE_OUT_OF_RANGE")
    assert "2026-12-01 ~ 2026-12-05" in body["message"]


@pytest.mark.parametrize(
    ("hour", "expected_bad"),
    [(0, "0"), (25, "25"), ([8, 25], "25")],
    ids=["zero", "over-24", "mixed-valid-and-invalid"],
)
def test_predictions_invalid_hour(
    client: TestClient, hour: int | list[int], expected_bad: str
) -> None:
    response = client.get(
        "/api/v1/predictions",
        params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": hour},
    )
    body = _assert_error(response, 422, "INVALID_HOUR")
    assert expected_bad in body["message"]


def test_predictions_validation_precedence(tmp_path: Path) -> None:
    """검증 순서: 파라미터 형식 → hour 범위 → 역 존재 → 저장소 준비."""
    c = _client(tmp_path / "missing.parquet")

    # hour 범위 위반은 역 미존재(404)와 저장소 부재(503)보다 먼저 반환
    _assert_error(
        c.get(
            "/api/v1/predictions",
            params={"station_id": 999, "date": SAMPLE_DATE, "hour": 0},
        ),
        422,
        "INVALID_HOUR",
    )
    # 역 미존재(404)는 저장소 부재(503)보다 먼저 반환
    _assert_error(
        c.get(
            "/api/v1/predictions",
            params={"station_id": 999, "date": SAMPLE_DATE, "hour": 8},
        ),
        404,
        "STATION_NOT_FOUND",
    )


@pytest.mark.parametrize(
    ("params", "expected_snippets"),
    [
        ({"date": SAMPLE_DATE}, ["station_id 값이 필요합니다"]),
        ({"station_id": STATION_ID}, ["date 값이 필요합니다"]),
        ({}, ["station_id 값이 필요합니다", "date 값이 필요합니다"]),
        (
            {"station_id": STATION_ID, "date": "2026-12-32"},
            ["date 값의 형식이 올바르지 않습니다"],
        ),
        (
            {"station_id": "abc", "date": SAMPLE_DATE},
            ["station_id 값의 형식이 올바르지 않습니다"],
        ),
        (
            {"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": "abc"},
            ["hour 값의 형식이 올바르지 않습니다"],
        ),
    ],
    ids=[
        "missing-station",
        "missing-date",
        "missing-both",
        "bad-date",
        "bad-station",
        "bad-hour",
    ],
)
def test_predictions_invalid_request(
    client: TestClient, params: dict, expected_snippets: list[str]
) -> None:
    response = client.get("/api/v1/predictions", params=params)
    body = _assert_error(response, 422, "INVALID_REQUEST")
    for snippet in expected_snippets:
        assert snippet in body["message"]


def test_missing_store_returns_not_ready(tmp_path: Path) -> None:
    client = _client(tmp_path / "missing.parquet")
    _assert_error(client.get("/api/v1/model-info"), 503, "PREDICTION_NOT_READY")
    response = client.get(
        "/api/v1/predictions", params={"station_id": STATION_ID, "date": SAMPLE_DATE}
    )
    _assert_error(response, 503, "PREDICTION_NOT_READY")


@pytest.mark.parametrize(
    "broken",
    [SAMPLE.head(0), SAMPLE.drop("model_version")],
    ids=["empty", "missing-column"],
)
def test_invalid_store_returns_not_ready(tmp_path: Path, broken: pl.DataFrame) -> None:
    path = tmp_path / "predictions.parquet"
    broken.write_parquet(path)
    _assert_error(_client(path).get("/api/v1/model-info"), 503, "PREDICTION_NOT_READY")


def test_corrupt_parquet_returns_not_ready(tmp_path: Path) -> None:
    path = tmp_path / "predictions.parquet"
    path.write_bytes(b"not a valid parquet payload")
    _assert_error(_client(path).get("/api/v1/model-info"), 503, "PREDICTION_NOT_READY")


def test_missing_hour_in_store_returns_not_ready(tmp_path: Path) -> None:
    path = tmp_path / "predictions.parquet"
    SAMPLE.filter(
        ~((pl.col("station_id") == STATION_ID) & (pl.col("target_hour") == 8))
    ).write_parquet(path)
    client = _client(path)

    # 누락된 시간대 단독 요청
    _assert_error(
        client.get(
            "/api/v1/predictions",
            params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": 8},
        ),
        503,
        "PREDICTION_NOT_READY",
    )
    # 요청 시간대 중 일부만 누락된 경우에도 부분 응답하지 않고 503 반환
    _assert_error(
        client.get(
            "/api/v1/predictions",
            params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": [8, 9]},
        ),
        503,
        "PREDICTION_NOT_READY",
    )
    # hour 생략(전체 24시간 조회) 시에도 1개 시간대 누락이면 503 반환
    _assert_error(
        client.get(
            "/api/v1/predictions",
            params={"station_id": STATION_ID, "date": SAMPLE_DATE},
        ),
        503,
        "PREDICTION_NOT_READY",
    )
    # 존재하는 시간대만 요청하면 정상 응답
    ok = client.get(
        "/api/v1/predictions",
        params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": 9},
    )
    assert ok.status_code == 200


def test_store_caches_snapshot_when_file_unchanged(
    store_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_read_parquet = pl.read_parquet
    read_count = 0

    def counting_read_parquet(source, *args, **kwargs):
        nonlocal read_count
        if Path(source) == store_path:
            read_count += 1
        return real_read_parquet(source, *args, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", counting_read_parquet)
    c = _client(store_path)

    assert c.get("/api/v1/model-info").status_code == 200
    assert c.get("/api/v1/model-info").status_code == 200
    assert (
        c.get(
            "/api/v1/predictions",
            params={"station_id": STATION_ID, "date": SAMPLE_DATE, "hour": 8},
        ).status_code
        == 200
    )
    assert read_count == 1

    SAMPLE.write_parquet(store_path)
    _bump_mtime(store_path)
    assert c.get("/api/v1/model-info").status_code == 200
    assert read_count == 2


def test_store_recovers_after_file_appears(tmp_path: Path) -> None:
    path = tmp_path / "predictions.parquet"
    client = _client(path)
    _assert_error(client.get("/api/v1/model-info"), 503, "PREDICTION_NOT_READY")

    shutil.copyfile(SAMPLE_PATH, path)
    assert client.get("/api/v1/model-info").status_code == 200


def test_store_recovers_after_invalid_file_replaced(tmp_path: Path) -> None:
    path = tmp_path / "predictions.parquet"
    SAMPLE.head(0).write_parquet(path)
    client = _client(path)
    _assert_error(client.get("/api/v1/model-info"), 503, "PREDICTION_NOT_READY")

    shutil.copyfile(SAMPLE_PATH, path)
    _bump_mtime(path)
    assert client.get("/api/v1/model-info").status_code == 200


def test_store_invalidates_cache_on_broken_replacement_and_recovers(
    client: TestClient, store_path: Path
) -> None:
    assert client.get("/api/v1/model-info").status_code == 200

    # 정상 적재 후 파일이 무효한 Parquet로 교체되면 stale 캐시 대신 503 반환
    SAMPLE.drop("model_version").write_parquet(store_path)
    _bump_mtime(store_path)
    _assert_error(client.get("/api/v1/model-info"), 503, "PREDICTION_NOT_READY")

    # 이후 정상 파일로 복구되면 최신 내용으로 재적재
    recovered = SAMPLE.with_columns(
        pl.lit("0.3.0-recovered", dtype=pl.String).alias("model_version")
    )
    recovered.write_parquet(store_path)
    _bump_mtime(store_path)
    body = client.get("/api/v1/model-info").json()
    assert body["model_version"] == "0.3.0-recovered"


def test_store_returns_not_ready_when_file_deleted_after_load(
    client: TestClient, store_path: Path
) -> None:
    assert client.get("/api/v1/model-info").status_code == 200

    store_path.unlink()
    _assert_error(client.get("/api/v1/model-info"), 503, "PREDICTION_NOT_READY")

    shutil.copyfile(SAMPLE_PATH, store_path)
    assert client.get("/api/v1/model-info").status_code == 200


def test_store_reloads_when_file_replaced(client: TestClient, store_path: Path) -> None:
    assert client.get("/api/v1/model-info").json()["row_count"] == len(SAMPLE)

    replaced = SAMPLE.filter(pl.col("station_id") == STATION_ID).with_columns(
        pl.lit("0.2.0-set1", dtype=pl.String).alias("model_version")
    )
    replaced.write_parquet(store_path)
    _bump_mtime(store_path)

    body = client.get("/api/v1/model-info").json()
    assert body["model_version"] == "0.2.0-set1"
    assert body["station_count"] == 1
    assert body["row_count"] == len(replaced)


def test_unexpected_exception_returns_unified_not_ready(store_path: Path) -> None:
    app = create_app(predictions_path=store_path)

    @app.get("/api/v1/_test-unexpected-error")
    def _boom() -> None:
        raise RuntimeError("sensitive internal detail")

    c = TestClient(app, raise_server_exceptions=False)
    body = _assert_error(
        c.get("/api/v1/_test-unexpected-error"), 503, "PREDICTION_NOT_READY"
    )
    assert "sensitive internal detail" not in body["message"]


def test_unknown_path_and_method(client: TestClient) -> None:
    _assert_error(client.get("/api/v1/unknown"), 404, "INVALID_REQUEST")
    _assert_error(client.post("/api/v1/predictions"), 405, "INVALID_REQUEST")
