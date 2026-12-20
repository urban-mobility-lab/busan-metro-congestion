"""장기 예측 기간 대응 테스트: 날짜 해석 도구(get_calendar), 예측 거리(lead_days), 먼 날짜 안내.

`data/samples/predictions/predictions_sample.parquet`(생성 2026-11-25 19:00 KST,
운행일 2026-12-01·12-05)와 `data/reference/calendar_master.parquet`(~2028-12-31)만 사용한다.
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
from busan_metro_congestion.api.predictions import (
    DEFAULT_FAR_DATE_NOTICE_DAYS,
    KST,
    PredictionStore,
    far_date_notice_days_from_env,
)
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.api.tools import ToolRegistry, build_prediction_tools
from busan_metro_congestion.config import SAMPLES_DIR

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
FIXED_NOW = dt.datetime(2026, 11, 30, 19, 0, 0, tzinfo=KST)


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


def _registry(store_path: Path, notice_days: int = 14) -> ToolRegistry:
    return ToolRegistry(
        build_prediction_tools(
            stations=StationRepository(),
            store=PredictionStore(store_path),
            calendar=CalendarRepository(),
            now_provider=lambda: FIXED_NOW,
            far_date_notice_days=notice_days,
        )
    )


def test_get_calendar_matches_rest_calendar_and_adds_context(
    store_path: Path, tmp_path: Path
) -> None:
    registry = _registry(store_path)
    result = registry.execute(
        "get_calendar", {"date_from": "2026-11-29", "date_to": "2026-12-26"}
    )
    assert result.status_code == 200
    body = result.body
    assert body["today"] == "2026-11-30"
    assert body["prediction_range"] == {
        "available_from": "2026-12-01",
        "available_to": "2026-12-05",
    }

    rest = TestClient(
        create_app(predictions_path=store_path, gpu_lock_path=tmp_path / ".lock")
    ).get(
        "/api/v1/calendar", params={"date_from": "2026-11-29", "date_to": "2026-12-26"}
    )
    assert rest.status_code == 200
    shared = ("date", "weekday", "is_weekend", "is_holiday", "day_type")
    assert [{k: d[k] for k in shared} for d in body["days"]] == [
        {k: d[k] for k in shared} for d in rest.json()
    ]

    by_date = {d["date"]: d for d in body["days"]}
    assert by_date["2026-11-29"]["days_from_today"] == -1
    assert by_date["2026-12-25"]["weekday_ko"] == "금"
    assert by_date["2026-12-25"]["is_holiday"] is True
    assert by_date["2026-12-25"]["day_type"] == "sunday_holiday"
    in_range = [d["date"] for d in body["days"] if d["in_prediction_range"]]
    assert in_range == [f"2026-12-0{i}" for i in range(1, 6)]


def test_get_calendar_single_day_far_future_and_range_errors(
    store_path: Path, tmp_path: Path
) -> None:
    registry = _registry(store_path)

    # 달력 마스터(~2028-12-31) 밖 날짜도 요일로 채우고 공휴일 여부는 null
    beyond = registry.execute("get_calendar", {"date_from": "2029-03-10"})
    assert beyond.status_code == 200
    (day,) = beyond.body["days"]
    assert day["weekday_ko"] == "토"
    assert day["is_holiday"] is None
    assert day["day_type"] == "saturday"
    assert day["in_prediction_range"] is False

    # 92일 경계: 91일 차이(92일치)는 허용, 92일 차이는 거부. 역순·누락·형식 오류도 거부
    ok = registry.execute(
        "get_calendar", {"date_from": "2027-01-01", "date_to": "2027-04-02"}
    )
    assert ok.status_code == 200 and len(ok.body["days"]) == 92
    for args, code in [
        ({"date_from": "2027-01-01", "date_to": "2027-04-03"}, "INVALID_DATE_RANGE"),
        ({"date_from": "2027-01-02", "date_to": "2027-01-01"}, "INVALID_DATE_RANGE"),
        ({"date_to": "2027-01-01"}, "INVALID_REQUEST"),
        ({"date_from": "3월 둘째 주"}, "INVALID_REQUEST"),
    ]:
        res = registry.execute("get_calendar", args)
        assert (res.status_code, res.body["code"]) == (422, code), args

    # 예측 저장소가 없어도 달력 해석은 되고, 예측 가능 기간 정보만 null
    missing = ToolRegistry(
        build_prediction_tools(
            stations=StationRepository(),
            store=PredictionStore(tmp_path / "missing.parquet"),
            calendar=CalendarRepository(),
            now_provider=lambda: FIXED_NOW,
        )
    ).execute("get_calendar", {"date_from": "2026-12-01"})
    assert missing.status_code == 200
    assert missing.body["prediction_range"] is None
    assert missing.body["days"][0]["in_prediction_range"] is None


@pytest.mark.parametrize(
    ("notice_days", "expected"),
    [(6, (True, True)), (7, (False, True)), (10, (False, True)), (11, (False, False))],
)
def test_lead_days_and_far_date_notice_boundaries_across_endpoints(
    store_path: Path,
    tmp_path: Path,
    notice_days: int,
    expected: tuple[bool, bool],
) -> None:
    client = TestClient(
        create_app(
            predictions_path=store_path,
            gpu_lock_path=tmp_path / ".lock",
            far_date_notice_days=notice_days,
        )
    )
    registry = _registry(store_path, notice_days)
    for date, lead, far in zip(("2026-12-01", "2026-12-05"), (6, 10), expected):
        single = client.get(
            "/api/v1/predictions", params={"station_id": 119, "date": date, "hour": 8}
        ).json()
        network = client.get("/api/v1/predictions/network", params={"date": date})
        tool = registry.execute("get_predictions", {"station_id": 119, "date": date})
        for body in (single, network.json(), tool.body):
            assert (body["lead_days"], body["far_date_notice"]) == (lead, far), date


def test_far_date_notice_days_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BUSAN_METRO_FAR_DATE_NOTICE_DAYS", raising=False)
    assert far_date_notice_days_from_env() == DEFAULT_FAR_DATE_NOTICE_DAYS
    monkeypatch.setenv("BUSAN_METRO_FAR_DATE_NOTICE_DAYS", "30")
    assert far_date_notice_days_from_env() == 30
    for bad in ("한 달", "-1", "1.5"):
        monkeypatch.setenv("BUSAN_METRO_FAR_DATE_NOTICE_DAYS", bad)
        with pytest.raises(ValueError, match="BUSAN_METRO_FAR_DATE_NOTICE_DAYS"):
            far_date_notice_days_from_env()


def test_chat_resolves_far_date_with_calendar_tool_and_relays_notice(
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
                            "name": "get_calendar",
                            "arguments": {
                                "date_from": "2026-12-01",
                                "date_to": "2026-12-07",
                            },
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_predictions",
                            "arguments": {"station_id": 119, "date": "2026-12-05"},
                        }
                    }
                ],
            },
            {"role": "assistant", "content": "12월 5일(토) 서면역 예측입니다."},
        ]
    )
    client = TestClient(
        create_app(
            predictions_path=store_path,
            chat_backend=llm,
            gpu_lock_path=tmp_path / ".lock",
            now_provider=lambda: FIXED_NOW,
            far_date_notice_days=7,
        )
    )
    resp = client.post("/api/v1/chat", json={"message": "다음 주 토요일 서면역"})
    assert resp.status_code == 200
    assert [t["tool"] for t in resp.json()["tool_calls"]] == [
        "get_calendar",
        "get_predictions",
    ]

    system_prompt = llm.calls[0][0]["content"]
    assert "`get_calendar`로 요일·공휴일을 확인한다" in system_prompt
    assert "예측 가능 기간이 아니다" in system_prompt
    assert "**`2026-12-01` ~ `2026-12-05`**" in system_prompt
    assert "`far_date_notice`가 `true`면" in system_prompt

    tool_payloads = [
        json.loads(m["content"]) for m in llm.calls[2] if m["role"] == "tool"
    ]
    calendar_body, prediction_body = (p["body"] for p in tool_payloads)
    saturday = next(d for d in calendar_body["days"] if d["date"] == "2026-12-05")
    assert saturday["weekday_ko"] == "토" and saturday["in_prediction_range"] is True
    assert (prediction_body["lead_days"], prediction_body["far_date_notice"]) == (
        10,
        True,
    )
