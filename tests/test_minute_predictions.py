"""분 단위 보간 예측(구간 중앙 기준 PCHIP)과 `get_predictions_by_minute` 도구·REST 테스트.

`data/samples/predictions/predictions_sample.parquet`와 `data/reference/`만 사용한다.
WebUI 기대값은 `web/assets/app.js`의 `evalPchipAtMins`를 JavaScript 엔진(QuickJS)으로
같은 샘플에 실행해 얻은 값이다(서면 1호선·해운대 2026-12-01).
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from busan_metro_congestion.api.app import create_app
from busan_metro_congestion.api.calendar import CalendarRepository
from busan_metro_congestion.api.interpolation import (
    eval_pchip_at_minutes,
    js_round,
    normalize_series,
    source_hours,
)
from busan_metro_congestion.api.predictions import KST, PredictionStore
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.api.tools import ToolRegistry, build_prediction_tools
from busan_metro_congestion.config import SAMPLES_DIR

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
FIXED_NOW = dt.datetime(2026, 11, 30, 19, 0, 0, tzinfo=KST)

# 서면 1호선(119) 2026-12-01 시간대 1~24 예측값 (소수 첫째 자리, /predictions 응답과 동일)
SEOMYEON_1201 = [
    7.0, 7.0, 7.0, 7.0, 430.8, 1260.6, 3005.8, 4195.6, 3388.0, 2010.2, 1501.1, 1540.0,
    1612.6, 1637.1, 1869.3, 2719.8, 4030.8, 4615.6, 3648.6, 1970.2, 799.0, 341.4, 231.1,
    168.0,
]  # fmt: skip

# app.js evalPchipAtMins 실행 결과 (운행일 0시 기준 분 → 값)
WEBUI_EXPECTED = {
    119: {
        300: 149, 480: 3778, 490: 3992, 500: 4141, 510: 4196, 520: 4160,
        1080: 4425, 1110: 4616, 1130: 4456, 1440: 197,
    },
    203: {
        300: 122, 480: 3103, 490: 3279, 500: 3401, 510: 3446, 520: 3416,
        1080: 3634, 1110: 3791, 1130: 3660, 1440: 162,
    },
}  # fmt: skip
WEBUI_WRAP_EXPECTED_119 = {
    0: 197, 30: 168, 59: 168, 60: 7, 89: 7, 90: 7, 100: 7, 1450: 188, 1470: 168, 1499: 168,
}  # fmt: skip


class ScriptedLlm:
    model_name = "scripted-test"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.calls.append(json.loads(json.dumps(messages)))
        return self._responses.pop(0)


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    target = tmp_path / "predictions.parquet"
    shutil.copyfile(SAMPLE_PATH, target)
    return target


@pytest.fixture
def client(store_path: Path, tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(predictions_path=store_path, gpu_lock_path=tmp_path / ".lock")
    )


def _minutely(client: TestClient, **params: Any) -> Any:
    query: list[tuple[str, Any]] = []
    for key, value in params.items():
        for item in value if isinstance(value, list) else [value]:
            query.append((key, item))
    return client.get("/api/v1/predictions/minutely", params=query)


def test_js_round_and_series_normalization_match_javascript() -> None:
    assert [js_round(v) for v in (2.5, 3.5, -0.5, 0.49999999999999994, 4195.6)] == [
        3,
        4,
        0,
        0,
        4196,
    ]
    assert normalize_series([-3.2] + [0.0] * 23)[0] == 0
    with pytest.raises(ValueError, match="24개"):
        normalize_series([1.0] * 23)


def test_interpolation_matches_webui_including_midnight_wrap() -> None:
    series = normalize_series(SEOMYEON_1201)
    for minutes, expected in {**WEBUI_EXPECTED[119], **WEBUI_WRAP_EXPECTED_119}.items():
        assert eval_pchip_at_minutes(series, minutes) == expected, minutes


def test_rest_values_match_webui_for_sample_stations(client: TestClient) -> None:
    for station_id, expected in WEBUI_EXPECTED.items():
        body = _minutely(
            client,
            station_id=station_id,
            date="2026-12-01",
            time=[f"{m // 60:02d}:{m % 60:02d}" for m in expected],
        ).json()
        assert {s["time"]: s["value"] for s in body["slots"]} == {
            f"{m // 60:02d}:{m % 60:02d}": v for m, v in expected.items()
        }


def test_mid_hour_knots_equal_hourly_predictions_and_bound_interpolation(
    client: TestClient,
) -> None:
    hourly = client.get(
        "/api/v1/predictions", params={"station_id": 119, "date": "2026-12-01"}
    ).json()["predictions"]
    by_hour = {p["hour"]: js_round(p["predicted_passengers"]) for p in hourly}

    body = _minutely(client, station_id=119, date="2026-12-01", step_minutes=5).json()
    assert body["anchor"] == "hour_center" and body["basis"] == "hourly_rate"
    slots = {s["time"]: s for s in body["slots"]}
    assert len(slots) == (1440 - 300) // 5 + 1

    for h in range(5, 24):
        knot = slots[f"{h:02d}:30"]
        assert knot["value"] == by_hour[h]
        assert knot["is_interpolated"] is False
        assert knot["source_hours"] == [h]
        # 인접한 두 시간대 사이 값은 두 예측값 범위를 넘지 않는다 (단조 보간)
        lo, hi = sorted((by_hour[h], by_hour[h + 1]))
        for minute in range(35, 90, 5):
            total = h * 60 + minute
            if total > 1440:
                break
            slot = slots[f"{total // 60:02d}:{total % 60:02d}"]
            assert lo <= slot["value"] <= hi, slot["time"]
            assert slot["is_interpolated"] is True
            assert slot["source_hours"] == [h, h + 1]

    # 24:00은 23·24시간대 사이, 익일 00:00 시각
    assert slots["24:00"]["source_hours"] == [23, 24]
    assert slots["24:00"]["target_datetime"] == "2026-12-02T00:00:00+09:00"
    assert source_hours(30) == [24] and source_hours(300) == [4, 5]


def test_summary_peak_and_quiet_slots(client: TestClient) -> None:
    body = _minutely(client, station_id=119, date="2026-12-01").json()
    assert body["step_minutes"] == 10
    slots = body["slots"]
    assert body["summary"]["count"] == len(slots) == 115

    peak = body["summary"]["peak_slot"]
    assert peak["value"] == max(s["value"] for s in slots)
    # 단조 보간은 시간대 값을 넘지 않으므로 피크는 가장 붐비는 시간대(18시)의 30분이다
    assert peak == {"time": "18:30", "value": 4616}

    window = [s for s in slots if "06:00" <= s["time"] < "22:00"]
    expected_quiet = sorted(window, key=lambda s: (s["value"], s["time"]))[:3]
    assert body["summary"]["quiet_top3_slots_06_22"] == [
        {"time": s["time"], "value": s["value"]} for s in expected_quiet
    ]
    assert [q["time"] for q in body["summary"]["quiet_top3_slots_06_22"]] == [
        "21:50",
        "21:40",
        "06:00",
    ]

    # 특정 시각 조회: 중복 제거·정렬, step_minutes 무시, 한산 목록 없음
    picked = _minutely(
        client,
        station_id=119,
        date="2026-12-01",
        time=["08:30", "08:10", "08:10"],
        step_minutes=7,
    ).json()
    assert [s["time"] for s in picked["slots"]] == ["08:10", "08:30"]
    assert picked["step_minutes"] is None
    assert picked["summary"]["quiet_top3_slots_06_22"] is None
    assert picked["summary"]["peak_slot"] == {"time": "08:30", "value": 4196}


@pytest.mark.parametrize(
    ("params", "status", "code"),
    [
        ({"time": "04:59"}, 422, "INVALID_TIME"),
        ({"time": "24:01"}, 422, "INVALID_TIME"),
        ({"time": "00:30"}, 422, "INVALID_TIME"),
        ({"time": "8시"}, 422, "INVALID_TIME"),
        ({"time": "08:60"}, 422, "INVALID_TIME"),
        ({"step_minutes": 7}, 422, "INVALID_TIME"),
        ({"step_minutes": 60}, 422, "INVALID_TIME"),
        ({"step_minutes": "ten"}, 422, "INVALID_REQUEST"),
        ({"station_id": 999}, 404, "STATION_NOT_FOUND"),
        ({"date": "2026-12-03"}, 422, "DATE_OUT_OF_RANGE"),
    ],
)
def test_minutely_error_paths(
    client: TestClient, params: dict[str, Any], status: int, code: str
) -> None:
    resp = _minutely(client, **{"station_id": 119, "date": "2026-12-01", **params})
    assert resp.status_code == status
    assert resp.json()["code"] == code


def test_tool_body_equals_rest_and_validates_arguments(
    store_path: Path, client: TestClient
) -> None:
    registry = ToolRegistry(
        build_prediction_tools(
            stations=StationRepository(),
            store=PredictionStore(store_path),
            calendar=CalendarRepository(),
            now_provider=lambda: FIXED_NOW,
        )
    )
    rest = _minutely(
        client, station_id=203, date="2026-12-05", time=["18:40", "08:10"]
    ).json()
    tool = registry.execute(
        "get_predictions_by_minute",
        {"station_id": 203, "date": "2026-12-05", "times": ["18:40", "08:10"]},
    )
    assert tool.status_code == 200
    assert tool.body == rest

    single = registry.execute(
        "get_predictions_by_minute",
        {"station_id": 203, "date": "2026-12-05", "times": "08:10"},
    )
    assert [s["time"] for s in single.body["slots"]] == ["08:10"]

    # 빈 times는 생략과 같다 (05:00~24:00, 10분 간격)
    empty = registry.execute(
        "get_predictions_by_minute",
        {"station_id": 203, "date": "2026-12-05", "times": []},
    )
    assert empty.status_code == 200 and empty.body["step_minutes"] == 10

    for args, code in [
        ({"station_id": 203, "date": "2026-12-05", "times": [810]}, "INVALID_REQUEST"),
        (
            {"station_id": 203, "date": "2026-12-05", "step_minutes": True},
            "INVALID_REQUEST",
        ),
        ({"date": "2026-12-05"}, "INVALID_REQUEST"),
    ]:
        result = registry.execute("get_predictions_by_minute", args)
        assert (result.status_code, result.body["code"]) == (422, code), args


def test_chat_uses_minute_tool_with_hourly_rate_rule(
    store_path: Path, tmp_path: Path
) -> None:
    llm = ScriptedLlm(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_predictions_by_minute",
                            "arguments": {
                                "station_id": 119,
                                "date": "2026-12-01",
                                "times": ["08:10"],
                            },
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "08:10 무렵 시간당 환산 약 3,992명(시간대 예측을 보간한 값)",
            },
        ]
    )
    resp = TestClient(
        create_app(
            predictions_path=store_path,
            chat_backend=llm,
            gpu_lock_path=tmp_path / ".lock",
            now_provider=lambda: FIXED_NOW,
        )
    ).post("/api/v1/chat", json={"message": "내일 서면 1호선 8시 10분쯤 몇 명?"})
    assert resp.status_code == 200
    assert resp.json()["tool_calls"][0] == {
        "tool": "get_predictions_by_minute",
        "arguments": {"station_id": 119, "date": "2026-12-01", "times": ["08:10"]},
        "status_code": 200,
    }

    system_prompt = llm.calls[0][0]["content"]
    assert "`get_predictions_by_minute`를 쓴다" in system_prompt
    assert "기본으로 `get_predictions_by_minute`를 쓴다" in system_prompt
    assert "`get_predictions`를 함께 중복 호출하지 않는다" in system_prompt
    assert "'○분 동안 ○명'으로 말하지 않는다" in system_prompt

    payload = json.loads(llm.calls[1][-1]["content"])
    assert payload["body"]["slots"][0]["value"] == 3992
    assert payload["body"]["basis"] == "hourly_rate"


def test_tool_descriptions_prioritize_minutely_for_general_queries(
    store_path: Path,
) -> None:
    specs = build_prediction_tools(
        stations=StationRepository(),
        store=PredictionStore(store_path),
        calendar=CalendarRepository(),
        now_provider=lambda: FIXED_NOW,
    )
    by_name = {spec.definition.name: spec.definition.description for spec in specs}
    assert "기본 조회 도구" in by_name["get_predictions_by_minute"]
    assert "get_predictions_by_minute만 사용한다" in by_name["get_predictions"]
    assert "하루 총합" in by_name["get_predictions"]
    assert "출퇴근 등 여러 시간 구간 합계" not in by_name["get_predictions"]
