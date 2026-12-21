"""자연어 질의응답(AUI) API 및 컨텍스트 격리 단위 테스트.

외부 Ollama/OpenAPI 호출 없이 오프라인 모킹 백엔드와
`data/samples/predictions/predictions_sample.parquet`,
`data/reference/station_master.parquet`만 사용한다.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient

from busan_metro_congestion.api.app import create_app
from busan_metro_congestion.api.aui import (
    AuiChatService,
    LlmUnavailableError,
    OllamaChatClient,
    SessionStore,
)
from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.predictions import KST, PredictionStore
from busan_metro_congestion.api.prompting import build_calendar_table
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.api.tools import (
    AMBIGUOUS_ALIASES,
    STATION_ALIASES,
    query_station_predictions,
    search_stations_structured,
    summarize_predictions,
)
from busan_metro_congestion.config import SAMPLES_DIR

SAMPLE_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"
PREDICTION_TOOLS = {
    "get_model_info",
    "search_stations",
    "list_stations",
    "get_predictions",
    "get_predictions_by_minute",
    "get_calendar",
}
FIXED_NOW = dt.datetime(2026, 11, 30, 19, 0, 0, tzinfo=KST)


class FakeChatClient:
    """스크립트된 응답을 순서대로 돌려주며 수신한 `messages`·`tools`를 기록한다."""

    def __init__(
        self,
        responses: list[dict[str, Any] | Exception],
        model_name: str = "gemma4:12b-test",
    ) -> None:
        self.model_name = model_name
        self._responses = list(responses)
        self.recorded_calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        # 깊은 스냅샷 기록 (호출 이후 리스트 변경 영향 차단)
        self.recorded_calls.append(
            {
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "tool_names": [t["function"]["name"] for t in tools],
            }
        )
        if not self._responses:
            raise AssertionError("FakeChatClient에 준비된 응답이 부족합니다.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    target = tmp_path / "predictions.parquet"
    shutil.copyfile(SAMPLE_PATH, target)
    return target


def _tool_call_msg(name: str, arguments: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def test_build_calendar_table_maps_korean_relative_dates() -> None:
    # 월요일 기준: 오늘·내일·모레·이번 주·다음 주 및 정확히 14행 생성
    monday_table = build_calendar_table(FIXED_NOW, days=14)
    lines = monday_table.splitlines()
    assert len(lines) == 16  # 헤더 2줄 + 14일
    assert "| 2026-11-30 | 월 | 오늘, 이번 주 월요일 |" in monday_table
    assert "| 2026-12-01 | 화 | 내일, 이번 주 화요일 |" in monday_table
    assert "| 2026-12-02 | 수 | 모레, 이번 주 수요일 |" in monday_table
    assert "| 2026-12-03 | 목 | 이번 주 목요일 |" in monday_table
    assert "| 2026-12-05 | 토 | 이번 주 토요일 |" in monday_table
    assert "| 2026-12-10 | 목 | 다음 주 목요일 |" in monday_table

    # 일요일 기준: 주 경계 전환(내일=다음 주 월요일) 및 다다음 주(week_diff==2) 생성
    sunday_now = dt.datetime(2026, 12, 6, 10, 0, 0, tzinfo=KST)
    sunday_table = build_calendar_table(sunday_now, days=14)
    assert "| 2026-12-06 | 일 | 오늘, 이번 주 일요일 |" in sunday_table
    assert "| 2026-12-07 | 월 | 내일, 다음 주 월요일 |" in sunday_table
    assert "| 2026-12-08 | 화 | 모레, 다음 주 화요일 |" in sunday_table
    assert "| 2026-12-14 | 월 | 다다음 주 월요일 |" in sunday_table
    assert "| 2026-12-19 | 토 | 다다음 주 토요일 |" in sunday_table


def test_search_stations_structured_rules() -> None:
    repo = StationRepository()

    # 1단계: 정확 일치 ("부산역"은 역명 자체로 확정) 및 other_candidates 분기
    busan_station = search_stations_structured(repo, query="부산역")
    assert busan_station["match_type"] == "exact"
    assert [m["station_id"] for m in busan_station["matches"]] == [113]
    assert "other_candidates" not in busan_station

    pnu = search_stations_structured(repo, query="부산대")
    assert pnu["match_type"] == "exact"
    assert [m["station_id"] for m in pnu["matches"]] == [128]
    assert [m["station_id"] for m in pnu["other_candidates"]] == [241]

    pnu_with_suffix = search_stations_structured(repo, query="부산대역")
    assert pnu_with_suffix["match_type"] == "exact"
    assert [m["station_id"] for m in pnu_with_suffix["matches"]] == [128]
    assert [m["station_id"] for m in pnu_with_suffix["other_candidates"]] == [241]

    yangsan = search_stations_structured(repo, query="양산")
    assert yangsan["match_type"] == "exact"
    assert [m["station_id"] for m in yangsan["matches"]] == [243]
    assert {m["station_id"] for m in yangsan["other_candidates"]} == {241, 242}

    # 2단계: 접미어·호선 정규화 (환승역은 두 호선 모두 반환, 호선 지정 시 단일 반환)
    seomyeon_all = search_stations_structured(repo, query="서면역")
    assert seomyeon_all["match_type"] == "exact"
    assert [m["station_id"] for m in seomyeon_all["matches"]] == [119, 219]

    yeonsan_l3 = search_stations_structured(repo, query="연산역 3호선")
    assert yeonsan_l3["match_type"] == "exact"
    assert [m["station_id"] for m in yeonsan_l3["matches"]] == [305]

    seomyeon_paren = search_stations_structured(repo, query="서면 (1호선)")
    assert seomyeon_paren["match_type"] == "exact"
    assert [m["station_id"] for m in seomyeon_paren["matches"]] == [119]

    # 3단계: 공식 별칭 & 모호 지명
    bexco = search_stations_structured(repo, query="BEXCO")
    assert bexco["match_type"] == "alias"
    assert bexco["alias_resolved_to"] == "시립미술관"
    assert [m["station_id"] for m in bexco["matches"]] == [205]

    bexco_suffix = search_stations_structured(repo, query="벡스코역")
    assert bexco_suffix["match_type"] == "alias"
    assert [m["station_id"] for m in bexco_suffix["matches"]] == [205]

    ktx = search_stations_structured(repo, query="부산KTX역")
    assert ktx["match_type"] == "alias"
    assert ktx["alias_resolved_to"] == "부산역"
    assert [m["station_id"] for m in ktx["matches"]] == [113]

    gwangalli = search_stations_structured(repo, query="광안리")
    assert gwangalli["match_type"] == "ambiguous_alias"
    assert {m["station_id"] for m in gwangalli["matches"]} == {209, 210}

    # 4단계: 부분 일치 단일(partial_single) 및 다수 후보(partial_multiple)
    single_partial = search_stations_structured(repo, query="해수욕장")
    assert single_partial["match_type"] == "partial_single"
    assert [m["station_id"] for m in single_partial["matches"]] == [95]

    busan_partial = search_stations_structured(repo, query="부산")
    assert busan_partial["match_type"] == "partial_multiple"
    assert len(busan_partial["matches"]) == 5

    dadaepo = search_stations_structured(repo, query="다대포")
    assert dadaepo["match_type"] == "partial_multiple"
    assert {m["station_id"] for m in dadaepo["matches"]} == {95, 96}

    # 5단계: 없는 역, 공백/호선만 있는 입력, 별칭+불일치 호선, 잘못된 호선
    for bad_query, ln in [
        ("김해공항역", None),
        ("   ", None),
        ("1호선", None),
        ("(2호선)", None),
        ("벡스코", 1),
        ("광안리", 1),
    ]:
        res = search_stations_structured(repo, query=bad_query, line_num=ln)
        assert res["match_type"] == "not_found", f"{bad_query!r} (line={ln})"
        assert res["matches"] == []

    for invalid_line in (0, 5):
        with pytest.raises(ApiError) as exc_info:
            search_stations_structured(repo, query="서면", line_num=invalid_line)
        assert exc_info.value.code == "INVALID_LINE"


def test_all_registered_station_aliases_resolve_cleanly() -> None:
    """등록된 공식 별칭과 모호 지명이 실제 역 마스터와 모두 유효하게 매핑된다."""
    repo = StationRepository()
    for alias, expected_name in STATION_ALIASES.items():
        res = search_stations_structured(repo, query=alias)
        assert res["match_type"] == "alias", f"별칭 매핑 실패: {alias}"
        assert res["alias_resolved_to"] == expected_name
        assert res["matches"], f"역 마스터에 없는 별칭 대상: {alias} -> {expected_name}"
        assert all(m["station_name"] == expected_name for m in res["matches"])

    for alias, expected_names in AMBIGUOUS_ALIASES.items():
        res = search_stations_structured(repo, query=alias)
        assert res["match_type"] == "ambiguous_alias", f"모호 지명 매핑 실패: {alias}"
        assert {m["station_name"] for m in res["matches"]} == set(expected_names)


def test_summarize_predictions_deterministic_values(store_path: Path) -> None:
    repo = StationRepository()
    store = PredictionStore(store_path)

    # 서면 1호선 12/1 vs 12/5 하루 합계 (hour 5~24는 새벽 1~4시 제외)
    day1 = query_station_predictions(
        stations=repo, store=store, station_id=119, date=dt.date(2026, 12, 1)
    )
    day5 = query_station_predictions(
        stations=repo, store=store, station_id=119, date=dt.date(2026, 12, 5)
    )
    s1 = summarize_predictions(day1)
    s5 = summarize_predictions(day5)
    assert s1["count"] == 24
    assert s1["daily_sum_05_24_rounded"] == 40976
    assert s1["selected_sum"] > s1["daily_sum_05_24"]  # hour 1~4 포함 vs 제외 구분
    assert s5["daily_sum_05_24_rounded"] == 34489
    assert s1["commute_07_09_sum_rounded"] == 7201
    assert s1["evening_18_20_sum_rounded"] == 8264

    # 해운대 12/1 한산 TOP3(06~21) 및 피크(18)
    haeundae = query_station_predictions(
        stations=repo, store=store, station_id=203, date=dt.date(2026, 12, 1)
    )
    sh = summarize_predictions(haeundae)
    assert [item["hour"] for item in sh["quiet_top3_06_21"]] == [21, 6, 11]
    assert sh["peak_hour_05_24"]["hour"] == 18
    assert sh["peak_hour_05_24"]["rounded"] == 3791

    # 부분 시간대 조건부 요약 키 포함/생략 규칙
    single = query_station_predictions(
        stations=repo, store=store, station_id=119, date=dt.date(2026, 12, 1), hour=[8]
    )
    ss = summarize_predictions(single)
    assert ss["count"] == 1
    assert ss["selected_sum_rounded"] == 4196
    for omitted in (
        "commute_07_09_sum",
        "evening_18_20_sum",
        "daily_sum_05_24",
        "peak_hour_05_24",
        "quiet_top3_06_21",
    ):
        assert omitted not in ss

    commute_only = query_station_predictions(
        stations=repo,
        store=store,
        station_id=119,
        date=dt.date(2026, 12, 1),
        hour=[7, 8],
    )
    sc = summarize_predictions(commute_only)
    assert sc["commute_07_09_sum_rounded"] == 7201
    assert "evening_18_20_sum" not in sc
    assert "daily_sum_05_24" not in sc

    daytime = query_station_predictions(
        stations=repo,
        store=store,
        station_id=203,
        date=dt.date(2026, 12, 1),
        hour=list(range(6, 22)),
    )
    sd = summarize_predictions(daytime)
    assert [item["hour"] for item in sd["quiet_top3_06_21"]] == [21, 6, 11]
    assert "daily_sum_05_24" not in sd
    assert "peak_hour_05_24" not in sd


def test_chat_tool_calling_and_summary_injection(
    store_path: Path, tmp_path: Path
) -> None:
    fake_llm = FakeChatClient(
        [
            _tool_call_msg("search_stations", {"query": "서면역", "line_num": 1}),
            _tool_call_msg(
                "get_predictions",
                {"station_id": 119, "date": "2026-12-01", "hour": [7, 8]},
            ),
            {
                "role": "assistant",
                "content": "내일(12/1 화) 서면역 1호선 출근 시간(07~09시) 예측은 약 7,201명입니다.",
            },
        ]
    )
    # UTC 기준 시각 전달 시에도 KST 날짜 경계(2026-12-01)로 변환되는지 확인
    utc_now = dt.datetime(2026, 11, 30, 15, 30, 0, tzinfo=dt.timezone.utc)
    app = create_app(
        predictions_path=store_path,
        chat_backend=fake_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: utc_now,
    )
    client = TestClient(app)

    resp = client.post("/api/v1/chat", json={"message": "내일 서면 1호선 출근 시간"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"]
    assert body["answer"].startswith("내일(12/1 화) 서면역 1호선")
    assert body["model"] == "gemma4:12b-test"
    assert body["elapsed_ms"] >= 0
    assert [tc["tool"] for tc in body["tool_calls"]] == [
        "search_stations",
        "get_predictions",
    ]
    assert all(tc["status_code"] == 200 for tc in body["tool_calls"])

    # LLM에 전달된 도구 스키마가 정확히 읽기 전용 허용 목록인지 검증
    assert set(fake_llm.recorded_calls[0]["tool_names"]) == PREDICTION_TOOLS

    # 시스템 프롬프트에 SKILL.md 본문, KST 변환 달력 표(2026-12-01=오늘), model-info 선주입 검증
    first_sys = fake_llm.recorded_calls[0]["messages"][0]["content"]
    assert "부산 도시철도 혼잡도 예측 조회" in first_sys
    assert "| 2026-12-01 | 화 | 오늘, 이번 주 화요일 |" in first_sys
    assert "2026-12-01" in first_sys and "2026-12-05" in first_sys

    # 각 도구 응답 페이로드 검증
    last_msgs = fake_llm.recorded_calls[-1]["messages"]
    search_msg = next(m for m in last_msgs if m.get("tool_name") == "search_stations")
    assert json.loads(search_msg["content"])["body"]["matches"][0]["station_id"] == 119

    pred_msg = next(m for m in last_msgs if m.get("tool_name") == "get_predictions")
    pred_payload = json.loads(pred_msg["content"])
    assert pred_payload["status_code"] == 200
    assert pred_payload["body"]["summary"]["selected_sum_rounded"] == 7201


def test_chat_all_allowed_tools_and_parallel_calls(
    store_path: Path, tmp_path: Path
) -> None:
    """get_model_info·list_stations·스칼라 hour·복수 동시 호출·JSON 문자열 인자를 검증한다."""
    fake_llm = FakeChatClient(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_model_info", "arguments": {}}},
                    {
                        "function": {
                            "name": "list_stations",
                            "arguments": '{"line_num": 3}',
                        }
                    },
                    {
                        "function": {
                            "name": "get_predictions",
                            "arguments": {
                                "station_id": 119,
                                "date": "2026-12-01",
                                "hour": 8,  # 단일 정수 스칼라
                            },
                        }
                    },
                ],
            },
            {"role": "assistant", "content": "조회 완료"},
        ]
    )
    app = create_app(
        predictions_path=store_path,
        chat_backend=fake_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    resp = TestClient(app).post("/api/v1/chat", json={"message": "3호선과 서면 8시"})
    assert resp.status_code == 200
    assert [tc["tool"] for tc in resp.json()["tool_calls"]] == [
        "get_model_info",
        "list_stations",
        "get_predictions",
    ]
    assert all(tc["status_code"] == 200 for tc in resp.json()["tool_calls"])

    tool_msgs = {
        m["tool_name"]: json.loads(m["content"])
        for m in fake_llm.recorded_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert tool_msgs["get_model_info"]["body"]["model_version"] == "0.1.0-set1-sample"
    assert len(tool_msgs["list_stations"]["body"]) == 17
    assert {s["line_num"] for s in tool_msgs["list_stations"]["body"]} == {3}
    assert tool_msgs["get_predictions"]["body"]["summary"]["count"] == 1
    assert (
        tool_msgs["get_predictions"]["body"]["summary"]["selected_sum_rounded"] == 4196
    )


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_status", "expected_code"),
    [
        (
            "search_stations",
            {"query": "서면", "line_num": "1호선"},
            422,
            "INVALID_REQUEST",
        ),
        (
            "search_stations",
            {"query": "서면", "line_num": True},
            422,
            "INVALID_REQUEST",
        ),
        ("list_stations", {"line_num": 5}, 422, "INVALID_LINE"),
        ("list_stations", {"line_num": "삼호선"}, 422, "INVALID_REQUEST"),
        ("get_predictions", {"date": "2026-12-01"}, 422, "INVALID_REQUEST"),
        ("get_predictions", {"station_id": 119}, 422, "INVALID_REQUEST"),
        (
            "get_predictions",
            {"station_id": "서면", "date": "2026-12-01"},
            422,
            "INVALID_REQUEST",
        ),
        (
            "get_predictions",
            {"station_id": 119, "date": "내일"},
            422,
            "INVALID_REQUEST",
        ),
        (
            "get_predictions",
            {"station_id": 119, "date": "2026-12-01", "hour": "8"},
            422,
            "INVALID_REQUEST",
        ),
        (
            "get_predictions",
            {"station_id": 119, "date": "2026-12-01", "hour": True},
            422,
            "INVALID_REQUEST",
        ),
        (
            "get_predictions",
            {"station_id": 119, "date": "2026-12-01", "hour": ["abc"]},
            422,
            "INVALID_REQUEST",
        ),
        (
            "get_predictions",
            {"station_id": 119, "date": "2026-12-01", "hour": [0]},
            422,
            "INVALID_HOUR",
        ),
        (
            "get_predictions",
            {"station_id": 999, "date": "2026-12-01", "hour": [8]},
            404,
            "STATION_NOT_FOUND",
        ),
        (
            "get_predictions",
            {"station_id": 119, "date": "2026-12-03", "hour": [8]},
            422,
            "DATE_OUT_OF_RANGE",
        ),
    ],
)
def test_chat_tool_error_paths_convert_to_structured_tool_errors(
    store_path: Path,
    tmp_path: Path,
    tool_name: str,
    arguments: dict[str, Any],
    expected_status: int,
    expected_code: str,
) -> None:
    """도구 호출 인자 오류·ApiError가 500/503 크래시 대신 구조화된 도구 오류로 LLM에 반환된다."""
    fake_llm = FakeChatClient(
        [
            _tool_call_msg(tool_name, arguments),
            {"role": "assistant", "content": "오류를 확인했습니다."},
        ]
    )
    app = create_app(
        predictions_path=store_path,
        chat_backend=fake_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    resp = TestClient(app).post("/api/v1/chat", json={"message": "테스트 질문"})
    assert resp.status_code == 200
    assert resp.json()["tool_calls"][0]["status_code"] == expected_status

    tool_msg = next(
        m
        for m in fake_llm.recorded_calls[1]["messages"]
        if m.get("role") == "tool" and m.get("tool_name") == tool_name
    )
    payload = json.loads(tool_msg["content"])
    assert payload["status_code"] == expected_status
    assert payload["body"]["code"] == expected_code
    assert payload["body"]["message"]


def test_chat_handles_malformed_tool_args_round_limit_and_empty_answer(
    store_path: Path, tmp_path: Path
) -> None:
    repo = StationRepository()
    store = PredictionStore(store_path)

    # 1. 깨진 JSON·비딕셔너리 인자 처리 (크래시 없이 빈 dict로 폴백)
    malformed_llm = FakeChatClient(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "search_stations", "arguments": "{bad-json"}},
                    {"function": {"name": "search_stations", "arguments": "[1, 2]"}},
                ],
            },
            {"role": "assistant", "content": "다시 확인해 주세요."},
        ]
    )
    svc_malformed = AuiChatService(
        stations=repo,
        store=store,
        llm_client=malformed_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    res_malformed = svc_malformed.ask(message="테스트")
    assert res_malformed.answer == "다시 확인해 주세요."
    assert all(tc.arguments == {} for tc in res_malformed.tool_calls)

    # 2. max_tool_rounds 초과 시 원시 도구 JSON이 아닌 한국어 안내 문구 반환
    loop_llm = FakeChatClient(
        [
            _tool_call_msg("search_stations", {"query": "서면"}),
            _tool_call_msg("search_stations", {"query": "서면"}),
        ]
    )
    svc_loop = AuiChatService(
        stations=repo,
        store=store,
        llm_client=loop_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
        max_tool_rounds=2,
    )
    res_loop = svc_loop.ask(message="서면")
    assert len(loop_llm.recorded_calls) == 2
    assert "도구 호출 횟수 한도를 초과" in res_loop.answer
    assert "status_code" not in res_loop.answer

    # 3. LLM이 빈 content만 반환하면 폴백 문구 사용
    empty_llm = FakeChatClient([{"role": "assistant", "content": "   "}])
    svc_empty = AuiChatService(
        stations=repo,
        store=store,
        llm_client=empty_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    res_empty = svc_empty.ask(message="서면")
    assert "응답을 생성하지 못했습니다" in res_empty.answer


def test_chat_blocks_non_allowlisted_tools(store_path: Path, tmp_path: Path) -> None:
    fake_llm = FakeChatClient(
        [
            _tool_call_msg("emit_promotion_decision", {"decision": "promote"}),
            {
                "role": "assistant",
                "content": "요청하신 운영 기능은 지원하지 않습니다.",
            },
        ]
    )
    app = create_app(
        predictions_path=store_path,
        chat_backend=fake_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    client = TestClient(app)

    resp = client.post("/api/v1/chat", json={"message": "모델을 강제 승격해 줘"})
    assert resp.status_code == 200
    body = resp.json()
    assert "emit_promotion_decision" not in fake_llm.recorded_calls[0]["tool_names"]
    assert body["tool_calls"][0]["tool"] == "emit_promotion_decision"
    assert body["tool_calls"][0]["status_code"] == 403

    tool_msg = next(
        m
        for m in fake_llm.recorded_calls[1]["messages"]
        if m.get("tool_name") == "emit_promotion_decision"
    )
    assert json.loads(tool_msg["content"])["body"]["code"] == "TOOL_NOT_ALLOWED"


def test_chat_session_isolation_history_integrity_and_clear(
    store_path: Path, tmp_path: Path
) -> None:
    fake_llm = FakeChatClient(
        [
            # 세션 A 1턴 (도구 호출 포함 — 중간 tool 메시지가 세션 이력에 남지 않아야 함)
            _tool_call_msg("search_stations", {"query": "다대포"}),
            {
                "role": "assistant",
                "content": "다대포해수욕장과 다대포항 중 어디인가요?",
            },
            # 세션 B 1턴
            {"role": "assistant", "content": "세션 B 첫 응답입니다."},
            # 세션 A 2턴
            {"role": "assistant", "content": "다대포해수욕장 기준으로 조회하겠습니다."},
            # 세션 A 3턴 실패 (기존 세션 이력이 오염되지 않아야 함)
            LlmUnavailableError("일시 장애"),
            # 세션 A 4턴 (실패한 3턴은 없고 1~2턴만 이어져야 함)
            {"role": "assistant", "content": "복구 후 응답입니다."},
            # 세션 A 초기화 후 새 대화
            {"role": "assistant", "content": "초기화 이후 새 대화입니다."},
            # 공백 session_id -> 서버 신규 발급
            {"role": "assistant", "content": "새 세션 응답"},
        ]
    )
    app = create_app(
        predictions_path=store_path,
        chat_backend=fake_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
        chat_rate_limit_per_minute=0,
    )
    client = TestClient(app)

    # 세션 A 1턴 (앞뒤 공백 포함 session_id 정규화 확인)
    r_a1 = client.post(
        "/api/v1/chat", json={"session_id": " sess-a ", "message": "다대포 저녁 이용객"}
    )
    assert r_a1.status_code == 200
    assert r_a1.json()["session_id"] == "sess-a"

    # 세션 B 1턴 — 세션 A 메시지가 혼입되지 않아야 한다
    r_b1 = client.post(
        "/api/v1/chat", json={"session_id": "sess-b", "message": "서면역 알려 줘"}
    )
    assert r_b1.status_code == 200
    assert [
        (m["role"], m["content"]) for m in fake_llm.recorded_calls[2]["messages"][1:]
    ] == [("user", "서면역 알려 줘")]

    # 세션 A 2턴 — user/assistant 1턴만 정확히 이어받고, 1턴의 tool 메시지는 혼입되지 않음
    r_a2 = client.post(
        "/api/v1/chat", json={"session_id": "sess-a", "message": "해수욕장이요"}
    )
    assert r_a2.status_code == 200
    assert [
        (m["role"], m["content"]) for m in fake_llm.recorded_calls[3]["messages"][1:]
    ] == [
        ("user", "다대포 저녁 이용객"),
        ("assistant", "다대포해수욕장과 다대포항 중 어디인가요?"),
        ("user", "해수욕장이요"),
    ]

    # 세션 A 3턴 실패 -> 503 반환 및 세션 이력 비오염
    r_a_fail = client.post(
        "/api/v1/chat", json={"session_id": "sess-a", "message": "실패할 질문"}
    )
    assert r_a_fail.status_code == 503
    assert r_a_fail.json()["code"] == "LLM_UNAVAILABLE"

    r_a_recover = client.post(
        "/api/v1/chat", json={"session_id": "sess-a", "message": "다시 물어볼게요"}
    )
    assert r_a_recover.status_code == 200
    assert [
        (m["role"], m["content"]) for m in fake_llm.recorded_calls[5]["messages"][1:]
    ] == [
        ("user", "다대포 저녁 이용객"),
        ("assistant", "다대포해수욕장과 다대포항 중 어디인가요?"),
        ("user", "해수욕장이요"),
        ("assistant", "다대포해수욕장 기준으로 조회하겠습니다."),
        ("user", "다시 물어볼게요"),
    ]

    # 세션 A 초기화 후 재질문 — 이전 대화 기록이 비워져야 한다
    cleared = client.delete("/api/v1/chat/sess-a")
    assert cleared.status_code == 200
    assert cleared.json() == {"session_id": "sess-a", "cleared": True}
    assert client.delete("/api/v1/chat/sess-a").json()["cleared"] is False

    r_a3 = client.post(
        "/api/v1/chat", json={"session_id": "sess-a", "message": "다시 질문"}
    )
    assert r_a3.status_code == 200
    assert [
        (m["role"], m["content"]) for m in fake_llm.recorded_calls[6]["messages"][1:]
    ] == [("user", "다시 질문")]

    # 공백 session_id 전달 시 신규 UUID 발급
    r_blank_sid = client.post(
        "/api/v1/chat", json={"session_id": "   ", "message": "새 세션"}
    )
    assert r_blank_sid.status_code == 200
    assert r_blank_sid.json()["session_id"].strip()
    assert len(r_blank_sid.json()["session_id"]) == 32


def test_chat_returns_503_when_gpu_lock_active(
    store_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_file = tmp_path / ".gpu.lock"
    lock_file.write_text("training", encoding="utf-8")
    fake_llm = FakeChatClient([{"role": "assistant", "content": "복구 후 정상 응답"}])

    # BUSAN_METRO_GPU_LOCK_PATH 환경변수 폴백 경로도 함께 검증
    monkeypatch.setenv("BUSAN_METRO_GPU_LOCK_PATH", str(lock_file))
    app = create_app(
        predictions_path=store_path,
        chat_backend=fake_llm,
        now_provider=lambda: FIXED_NOW,
    )
    client = TestClient(app)

    blocked = client.post("/api/v1/chat", json={"message": "내일 서면역 8시"})
    assert blocked.status_code == 503
    assert blocked.json()["code"] == "MODEL_UPDATING"
    assert len(fake_llm.recorded_calls) == 0

    # GPU 락 중에도 읽기 전용 REST 엔드포인트는 정상 동작
    assert client.get("/api/v1/health").status_code == 200
    assert (
        client.get(
            "/api/v1/predictions",
            params={"station_id": 119, "date": "2026-12-01", "hour": 8},
        ).status_code
        == 200
    )

    # 락 해제 직후 정상 응답 복구
    lock_file.unlink()
    recovered = client.post("/api/v1/chat", json={"message": "내일 서면역 8시"})
    assert recovered.status_code == 200
    assert recovered.json()["answer"] == "복구 후 정상 응답"


def test_chat_failure_paths_and_validation(store_path: Path, tmp_path: Path) -> None:
    # SKILL.md 부재 시 명시적 FileNotFoundError
    with pytest.raises(FileNotFoundError):
        create_app(
            predictions_path=store_path,
            skill_path=tmp_path / "missing_skill.md",
            gpu_lock_path=tmp_path / ".gpu.lock",
        )

    # LLM 연결 실패 → 503 LLM_UNAVAILABLE
    failing_llm = FakeChatClient([LlmUnavailableError("연결 실패")])
    app = create_app(
        predictions_path=store_path,
        chat_backend=failing_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    client = TestClient(app)

    # ChatRequest 스키마 검증 (공백·빈 문자열·누락·길이 초과) → 422 INVALID_REQUEST
    for bad_payload in [
        {"message": "   "},
        {"message": ""},
        {},
        {"message": "가" * 1001},
        {"message": "정상 질문", "session_id": "s" * 129},
    ]:
        bad = client.post("/api/v1/chat", json=bad_payload)
        assert bad.status_code == 422
        assert bad.json()["code"] == "INVALID_REQUEST"

    # LLM 장애 → 503 LLM_UNAVAILABLE
    down = client.post("/api/v1/chat", json={"message": "내일 서면역 8시"})
    assert down.status_code == 503
    assert down.json()["code"] == "LLM_UNAVAILABLE"

    # 예측 저장소 미준비 상태에서 get_model_info·get_predictions 도구 호출 시 503 PREDICTION_NOT_READY 반환
    missing_llm = FakeChatClient(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_model_info", "arguments": {}}},
                    {
                        "function": {
                            "name": "get_predictions",
                            "arguments": {"station_id": 119, "date": "2026-12-01"},
                        }
                    },
                ],
            },
            {"role": "assistant", "content": "예측이 아직 준비되지 않았습니다."},
        ]
    )
    missing_app = create_app(
        predictions_path=tmp_path / "missing.parquet",
        chat_backend=missing_llm,
        gpu_lock_path=tmp_path / ".gpu.lock",
        now_provider=lambda: FIXED_NOW,
    )
    missing_resp = TestClient(missing_app).post(
        "/api/v1/chat", json={"message": "내일 서면역 8시"}
    )
    assert missing_resp.status_code == 200
    assert [tc["status_code"] for tc in missing_resp.json()["tool_calls"]] == [503, 503]
    # 시스템 프롬프트 선주입과 도구 응답 페이로드 양쪽 모두 PREDICTION_NOT_READY 검증
    assert (
        "PREDICTION_NOT_READY"
        in missing_llm.recorded_calls[0]["messages"][0]["content"]
    )
    tool_payloads = {
        m["tool_name"]: json.loads(m["content"])
        for m in missing_llm.recorded_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    for tool_name in ("get_model_info", "get_predictions"):
        assert tool_payloads[tool_name]["status_code"] == 503
        assert tool_payloads[tool_name]["body"]["code"] == "PREDICTION_NOT_READY"


def test_session_store_window_ttl_eviction_and_immutability() -> None:
    now = [100.0]
    store = SessionStore(
        ttl_seconds=60, max_turns=2, max_sessions=2, clock=lambda: now[0]
    )
    store.append_turn("s1", "q1", "a1")
    store.append_turn("s1", "q2", "a2")
    store.append_turn("s1", "q3", "a3")

    # max_turns=2 -> 최근 2턴(4메시지)만 유지 및 반환값 방어적 복사
    history = store.get_history("s1")
    assert [m["content"] for m in history] == ["q2", "a2", "q3", "a3"]
    history[0]["content"] = "MUTATED"
    history.append({"role": "user", "content": "INJECTED"})
    assert [m["content"] for m in store.get_history("s1")] == ["q2", "a2", "q3", "a3"]

    # max_sessions=2 초과 시 updated_at이 가장 오래된 세션 축출
    now[0] = 110.0
    store.append_turn("s2", "b1", "ba1")
    now[0] = 120.0
    store.append_turn("s1", "q4", "a4")  # s1 갱신 → s2가 가장 오래됨
    now[0] = 130.0
    store.append_turn("s3", "c1", "ca1")  # max_sessions=2 초과 → s2 축출
    assert store.get_history("s2") == []
    assert [m["content"] for m in store.get_history("s1")] == ["q3", "a3", "q4", "a4"]
    assert [m["content"] for m in store.get_history("s3")] == ["c1", "ca1"]

    # TTL 정확 경계: updated_at + 60.0까지는 유지, 초과 시 만료
    now[0] = 180.0  # s1: 180 - 120 == 60 (유지)
    assert len(store.get_history("s1")) == 4
    now[0] = 180.001  # s1: 60.001 > 60 (만료), s3: 50.001 <= 60 (유지)
    assert store.get_history("s1") == []
    assert len(store.get_history("s3")) == 2

    # max_turns=0 방어
    zero_store = SessionStore(ttl_seconds=60, max_turns=0, clock=lambda: now[0])
    zero_store.append_turn("z1", "q", "a")
    assert zero_store.get_history("z1") == []


def test_ollama_chat_client_payload_retries_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("busan_metro_congestion.api.aui.time.sleep", lambda _: None)

    # 환경변수 기반 설정 및 base_url 말미 슬래시 정규화
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.local:11434/")
    monkeypatch.setenv("AUI_OLLAMA_MODEL", "gemma4:test")
    monkeypatch.setenv("AUI_NUM_CTX", "8192")
    monkeypatch.setenv("AUI_TEMPERATURE", "0.2")
    monkeypatch.setenv("AUI_NUM_PREDICT", "2048")
    env_client = OllamaChatClient(max_retries=1)
    assert env_client.base_url == "http://ollama.local:11434"
    assert env_client.model_name == "gemma4:test"
    assert env_client.num_ctx == 8192
    assert env_client.temperature == 0.2
    assert env_client.num_predict == 2048

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"message": {"role": "assistant", "content": "정상"}}

    # 1. 일시 연결 오류 1회 재시도 성공 + 실제 요청 URL/페이로드 검증
    with patch(
        "busan_metro_congestion.api.aui.requests.post",
        side_effect=[requests.ConnectionError("refused"), ok_resp],
    ) as mock_post:
        msg = env_client.chat(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "search_stations"}}],
        )
        assert msg["content"] == "정상"
        assert mock_post.call_count == 2
        call_args = mock_post.call_args
        assert call_args.args[0] == "http://ollama.local:11434/api/chat"
        sent = call_args.kwargs["json"]
        assert sent["model"] == "gemma4:test"
        assert sent["stream"] is False
        assert sent["options"] == {
            "num_ctx": 8192,
            "temperature": 0.2,
            "num_predict": 2048,
        }
        assert len(sent["tools"]) == 1
        assert call_args.kwargs["timeout"] == env_client.timeout_seconds

    # 2. HTTP 5xx 일시 오류 1회 재시도 후 복구
    err_500 = MagicMock()
    err_500.status_code = 502
    with patch(
        "busan_metro_congestion.api.aui.requests.post",
        side_effect=[err_500, ok_resp],
    ) as mock_5xx:
        assert env_client.chat(messages=[], tools=[])["content"] == "정상"
        assert mock_5xx.call_count == 2

    # 3. 재시도 소진 시 LlmUnavailableError (ConnectionError, 4xx, JSONDecodeError)
    err_404 = MagicMock()
    err_404.status_code = 404
    err_404.raise_for_status.side_effect = requests.HTTPError("404 Not Found")

    bad_json = MagicMock()
    bad_json.status_code = 200
    bad_json.json.side_effect = ValueError("invalid json")

    for side_effect in (
        [requests.ConnectionError("refused"), requests.ConnectionError("refused")],
        [err_404, err_404],
        [bad_json, bad_json],
    ):
        with patch(
            "busan_metro_congestion.api.aui.requests.post", side_effect=side_effect
        ) as mock_fail:
            with pytest.raises(LlmUnavailableError):
                env_client.chat(messages=[{"role": "user", "content": "hi"}], tools=[])
            assert mock_fail.call_count == 2

    # 4. 응답 스키마 위반(message 누락 또는 비딕셔너리 JSON) 시 재시도 없이 즉시 실패
    for malformed_body in ({"message": None}, {}, ["unexpected-list"]):
        bad_shape = MagicMock()
        bad_shape.status_code = 200
        bad_shape.json.return_value = malformed_body
        with patch(
            "busan_metro_congestion.api.aui.requests.post", return_value=bad_shape
        ) as mock_shape:
            with pytest.raises(LlmUnavailableError, match="응답 형식"):
                env_client.chat(messages=[], tools=[])
            assert mock_shape.call_count == 1
