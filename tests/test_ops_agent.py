"""MLOps Bounded AI Supervisor, Allowlist 가드레일, GPU 락 및 리포터 단위 테스트.

외부 Ollama/GitHub 네트워크 호출 없이 오프라인 모킹과 Git 추적 샘플만 사용한다.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from busan_metro_congestion.api.aui import AuiChatService
from busan_metro_congestion.api.errors import ApiError
from busan_metro_congestion.api.predictions import KST, PredictionStore
from busan_metro_congestion.api.stations import StationRepository
from busan_metro_congestion.config import SAMPLES_DIR
from busan_metro_congestion.ops.agent import (
    AgentBackendUnavailableError,
    AgentContext,
    OllamaAgentBackend,
    OpsAgentSupervisor,
    create_agent_backend,
)
from busan_metro_congestion.ops.gpu_lock import (
    GpuLockError,
    GpuTrainingLock,
    force_release_gpu_lock,
    is_gpu_lock_stale,
    read_gpu_lock_metadata,
    resolve_gpu_lock_path,
    unload_ollama_model,
)
from busan_metro_congestion.ops.reporter import OpsReporter

SAMPLE_PRED_PATH = SAMPLES_DIR / "predictions" / "predictions_sample.parquet"


class ScriptedAgentBackend:
    """오프라인 테스트용 결정론적 AgentBackend 모킹 구현체."""

    backend_name = "ollama"

    def __init__(
        self,
        responses: list[dict[str, Any] | Exception],
        model_name: str = "gemma4:12b-test",
        on_call: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._responses = list(responses)
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self._on_call is not None:
            self._on_call()
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "tool_names": [t["function"]["name"] for t in tools],
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedAgentBackend 응답이 소진되었습니다.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _tool_msg(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def test_gpu_lock_lifecycle_stale_recovery_and_aui_503_integration(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / ".gpu.lock"
    unload_calls: list[dict[str, Any]] = []

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> MagicMock:
        unload_calls.append({"url": url, "json": json})
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        return resp

    pred_copy = tmp_path / "predictions.parquet"
    shutil.copyfile(SAMPLE_PRED_PATH, pred_copy)
    aui = AuiChatService(
        stations=StationRepository(),
        store=PredictionStore(pred_copy),
        llm_client=MagicMock(model_name="gemma4:12b"),
        gpu_lock_path=lock_path,
        now_provider=lambda: dt.datetime(2026, 11, 30, 19, 0, tzinfo=KST),
    )

    # 1) 락 획득 -> 메타 JSON 기록 + Ollama keep_alive=0 언로드 + AUI 503 차단 + 중첩 락 거부
    with GpuTrainingLock(
        lock_path=lock_path,
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="gemma4:12b",
        http_post=fake_post,
    ) as lock:
        assert lock_path.exists()
        meta = read_gpu_lock_metadata(lock_path)
        assert meta is not None and meta["run_id"] == lock.run_id
        assert len(unload_calls) == 1
        assert unload_calls[0]["json"]["keep_alive"] == 0
        assert unload_calls[0]["json"]["messages"] == []

        with pytest.raises(ApiError) as exc_info:
            aui.ask(message="내일 서면역 혼잡도 알려줘")
        assert exc_info.value.status_code == 503
        assert exc_info.value.code == "MODEL_UPDATING"

        with pytest.raises(GpuLockError):
            GpuTrainingLock(lock_path=lock_path, http_post=fake_post).acquire()

    # 2) 정상 종료 후 락 해제 + 종료 시 언로드 호출
    assert not lock_path.exists()
    assert len(unload_calls) == 2

    # 3) 블록 내 예외 발생 시에도 finally로 반드시 락 해제
    with pytest.raises(RuntimeError, match="gpu_boom"):
        with GpuTrainingLock(lock_path=lock_path, http_post=fake_post):
            assert lock_path.exists()
            raise RuntimeError("gpu_boom")
    assert not lock_path.exists()

    # 4) 만료된 스테일 락 자동 정리 후 재획득
    past = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    lock_path.write_text(
        json.dumps(
            {
                "run_id": "dead-proc",
                "acquired_at": (past - timedelta(hours=3)).isoformat(),
                "expires_at": (past - timedelta(hours=1)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    assert is_gpu_lock_stale(read_gpu_lock_metadata(lock_path), now_utc=past) is True
    with GpuTrainingLock(
        lock_path=lock_path,
        http_post=fake_post,
        now_provider=lambda: past,
    ):
        assert lock_path.exists()
    assert not lock_path.exists()

    # 5) 수동 강제 해제 헬퍼
    lock_path.write_text("{}", encoding="utf-8")
    assert force_release_gpu_lock(lock_path) is True
    assert force_release_gpu_lock(lock_path) is False


def test_gpu_lock_ownership_non_fatal_unload_and_stale_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / ".gpu.lock"

    # 1) 환경변수 BUSAN_METRO_GPU_LOCK_PATH 우선순위
    monkeypatch.setenv("BUSAN_METRO_GPU_LOCK_PATH", str(lock_path))
    assert resolve_gpu_lock_path() == lock_path
    assert resolve_gpu_lock_path(tmp_path / "explicit.lock") == (
        tmp_path / "explicit.lock"
    )

    # 2) is_gpu_lock_stale 경계값 (None, 빈 dict, expires_at 누락/오류, 활성 락 -> 모두 False)
    now = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    assert is_gpu_lock_stale(None, now_utc=now) is False
    assert is_gpu_lock_stale({}, now_utc=now) is False
    assert is_gpu_lock_stale({"expires_at": "not-an-iso"}, now_utc=now) is False
    assert (
        is_gpu_lock_stale(
            {"expires_at": (now + timedelta(minutes=10)).isoformat()}, now_utc=now
        )
        is False
    )

    # 3) Ollama 언로드 네트워크 오류는 비치명적이며 락 획득/해제 정상 동작
    def broken_post(*args: Any, **kwargs: Any) -> MagicMock:
        raise requests.ConnectionError("ollama offline")

    unload_res = unload_ollama_model(
        base_url="http://127.0.0.1:11434",
        model_name="gemma4:12b",
        http_post=broken_post,
    )
    assert unload_res["ok"] is False
    assert "ollama offline" in str(unload_res["error"])

    with GpuTrainingLock(lock_path=lock_path, http_post=broken_post) as lock:
        assert lock_path.exists()
        assert lock.enter_unload_result is not None
        assert lock.enter_unload_result["ok"] is False
    assert not lock_path.exists()

    # 4) release() 소유권 보호 및 force_release_gpu_lock(expected_owner=...) 타 프로세스 보호
    ok_post = lambda *a, **kw: MagicMock(raise_for_status=lambda: None)  # noqa: E731
    lock_a = GpuTrainingLock(lock_path=lock_path, owner="job-a", http_post=ok_post)
    lock_a.acquire()
    # 외부에서 강제 해제 후 다른 프로세스(lock_b)가 새로 점유했다고 가정
    lock_path.write_text(
        json.dumps(
            {
                "owner": "job-b",
                "run_id": "other-process-run-id",
                "expires_at": (now + timedelta(hours=2)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    assert lock_a.release() is False
    assert lock_path.exists()
    assert read_gpu_lock_metadata(lock_path)["run_id"] == "other-process-run-id"

    # expected_owner 불일치 시 타 프로세스 락을 삭제하지 않음 / 일치 시 정상 해제
    assert force_release_gpu_lock(lock_path, expected_owner="job-a") is False
    assert lock_path.exists()
    assert force_release_gpu_lock(lock_path, expected_owner="job-b") is True
    assert not lock_path.exists()

    # 5) 0바이트 손상 락 파일도 mtime + TTL 경과 시 스테일로 자동 판정
    corrupt_lock = tmp_path / ".corrupt.gpu.lock"
    corrupt_lock.write_text("", encoding="utf-8")
    assert (
        is_gpu_lock_stale(
            {},
            now_utc=datetime.now(timezone.utc) + timedelta(hours=3),
            lock_path=corrupt_lock,
            fallback_ttl_seconds=3600,
        )
        is True
    )


def test_ops_reporter_local_and_github_publish_modes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    posted: list[dict[str, Any]] = []

    def ok_post(
        url: str, json: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> MagicMock:
        posted.append({"url": url, "json": json, "headers": headers})
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "number": 99,
            "html_url": "https://github.com/o/r/issues/99",
        }
        return resp

    # dry_run 또는 create_github_issue=False 또는 토큰 누락 -> 로컬 파일만 저장, HTTP 미호출
    local_only = OpsReporter(
        reports_dir=tmp_path / "reports",
        github_token="ghp_test123456",
        github_repository="owner/repo",
        publish_to_github=True,
        dry_run=True,
        http_post=ok_post,
    )
    res_dry = local_only.publish_report(
        title="월간 갱신 리포트", markdown_body="본문 내용", labels=["area:ops"]
    )
    assert Path(res_dry["local_report_path"]).exists()
    assert res_dry["github_published"] is False
    assert posted == []

    # 실발행 활성화 + 시크릿 마스킹 (로컬 파일과 GitHub API body 모두 마스킹)
    live_reporter = OpsReporter(
        reports_dir=tmp_path / "reports",
        github_token="ghp_live_secret_token_99",
        github_repository="owner/repo",
        publish_to_github=True,
        dry_run=False,
        http_post=ok_post,
    )
    # create_github_issue=False이면 publish_to_github=True여도 미발행
    res_no_issue = live_reporter.publish_report(
        title="로컬 전용 리포트",
        markdown_body="로컬만 기록",
        create_github_issue=False,
    )
    assert res_no_issue["github_published"] is False
    assert posted == []

    res_live = live_reporter.publish_report(
        title="장애 경보",
        markdown_body="원인: serviceKey=SECRET_KEY_ABC123 Authorization: Bearer my_tok_77",
        labels=["area:ops", "severity:critical"],
    )
    assert res_live["github_published"] is True
    assert res_live["issue_number"] == 99
    assert len(posted) == 1
    assert posted[0]["url"] == "https://api.github.com/repos/owner/repo/issues"
    assert "SECRET_KEY_ABC123" not in posted[0]["json"]["body"]
    assert "my_tok_77" not in posted[0]["json"]["body"]
    saved_md = Path(res_live["local_report_path"]).read_text(encoding="utf-8")
    assert "SECRET_KEY_ABC123" not in saved_md
    assert "my_tok_77" not in saved_md

    # 토큰 미설정 시 GitHub 미호출
    no_tok_reporter = OpsReporter(
        reports_dir=tmp_path / "reports",
        github_token="",
        github_repository="owner/repo",
        publish_to_github=True,
        http_post=ok_post,
    )
    res_no_tok = no_tok_reporter.publish_report(title="토큰 없음", markdown_body="본문")
    assert res_no_tok["github_published"] is False
    assert len(posted) == 1

    # GitHub API 오류 시 예외 전파 없이 로컬 리포트 보존 + 에러 메시지 내 시크릿 마스킹
    def fail_post(*args: Any, **kwargs: Any) -> MagicMock:
        raise requests.ConnectionError(
            "github unreachable with ghp_live_secret_token_99"
        )

    err_reporter = OpsReporter(
        reports_dir=tmp_path / "reports",
        github_token="ghp_live_secret_token_99",
        github_repository="owner/repo",
        publish_to_github=True,
        http_post=fail_post,
    )
    res_err = err_reporter.publish_report(
        title="네트워크 오류 테스트", markdown_body="내용"
    )
    assert Path(res_err["local_report_path"]).exists()
    assert res_err["github_published"] is False
    assert "github unreachable" in str(res_err["github_error"])
    assert "ghp_live_secret_token_99" not in str(res_err["github_error"])

    # 접두사 패턴(ghp_ 등)에 걸리지 않는 토큰도 생성자 주입값 기준으로 에러·로그에서 마스킹
    opaque_token = "opaque0token0value0xyz"

    def fail_post_opaque(*args: Any, **kwargs: Any) -> MagicMock:
        raise requests.HTTPError(f"401 Client Error: bad credentials {opaque_token}")

    opaque_reporter = OpsReporter(
        reports_dir=tmp_path / "reports",
        github_token=opaque_token,
        github_repository="owner/repo",
        publish_to_github=True,
        http_post=fail_post_opaque,
    )
    with caplog.at_level("WARNING", logger="ops_reporter"):
        res_opaque = opaque_reporter.publish_report(
            title="불투명 토큰 오류", markdown_body="내용"
        )
    assert res_opaque["github_published"] is False
    assert res_opaque["github_error"] == "401 Client Error: bad credentials [REDACTED]"
    assert "bad credentials [REDACTED]" in caplog.text
    assert opaque_token not in caplog.text


def test_agent_hard_guardrail_blocks_promote_and_unknown_tools(tmp_path: Path) -> None:
    reporter = OpsReporter(reports_dir=tmp_path / "reports", publish_to_github=False)

    # hard_guardrail_passed=False 상태에서 LLM이 promote와 미허용 셸 도구를 시도해도 코드에서 물리적 차단
    backend = ScriptedAgentBackend(
        [
            _tool_msg("run_shell", {"cmd": "rm -rf /"}),
            _tool_msg(
                "emit_promotion_decision",
                {"decision": "promote", "rationale": "강제 승격 시도"},
            ),
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "critical",
                    "diagnosis": "RMSE가 5% 악화되어 하드 게이트 탈락",
                    "suggested_actions": ["피처 분포 점검", "현행 Champion 유지"],
                },
            ),
            {"role": "assistant", "content": "하드 게이트 탈락 분석 및 이슈 등록 완료"},
        ]
    )
    supervisor = OpsAgentSupervisor(
        backend=backend, reporter=reporter, max_tool_rounds=6
    )
    outcome = supervisor.run(
        AgentContext(
            event_type="hard_reject",
            ops_state="blocked",
            hard_guardrail_passed=False,
            escalation_allowed=True,
        )
    )
    assert outcome.promotion_decision is None
    assert outcome.escalated is True
    assert outcome.tool_traces[0]["status_code"] == 403
    assert outcome.tool_traces[1]["status_code"] == 403
    assert outcome.tool_traces[2]["status_code"] == 200
    # Stateless 검증: 첫 호출 메시지는 [system, user] 2건으로만 시작
    assert [m["role"] for m in backend.calls[0]["messages"]] == ["system", "user"]


def test_agent_gray_zone_decision_and_retry_budget_and_cooldown(tmp_path: Path) -> None:
    reporter = OpsReporter(reports_dir=tmp_path / "reports", publish_to_github=False)

    # 1) gray_zone + hard_guardrail_passed=True -> promote 허용
    gz_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "emit_promotion_decision",
                {
                    "decision": "promote",
                    "rationale": "평일 RMSE 개선 및 출퇴근 Peak MAE 안정적",
                },
            ),
            _tool_msg(
                "publish_ops_report",
                {
                    "title": "[MLOps] gray_zone 승격 승인",
                    "markdown_body": "상세 분석",
                    "labels": ["area:ops"],
                },
            ),
            {"role": "assistant", "content": "승격 승인 및 리포트 발행 완료"},
        ]
    )
    gz_out = OpsAgentSupervisor(backend=gz_backend, reporter=reporter).run(
        AgentContext(
            event_type="gray_zone",
            ops_state="normal",
            hard_guardrail_passed=True,
        )
    )
    assert gz_out.promotion_decision == "promote"
    assert gz_out.used_fallback is False
    assert len(gz_out.reports) == 1

    # 2) request_retry_sync 1회 예산 제한 (2회째 호출은 409)
    retry_backend = ScriptedAgentBackend(
        [
            _tool_msg("request_retry_sync", {"reason": "odcloud 503"}),
            _tool_msg("request_retry_sync", {"reason": "중복 재시도"}),
            {"role": "assistant", "content": "1회 재시도 요청 완료"},
        ]
    )
    retry_out = OpsAgentSupervisor(backend=retry_backend, reporter=reporter).run(
        AgentContext(
            event_type="blocked",
            ops_state="blocked",
            retry_eligible=True,
        )
    )
    assert retry_out.retry_requested is True
    assert retry_out.tool_traces[0]["status_code"] == 200
    assert retry_out.tool_traces[1]["status_code"] == 409

    # 3) 쿨다운 억제(escalation_allowed=False) -> 로컬 리포트는 저장, escalated=False
    # + publish_ops_report도 쿨다운 중 GitHub 이슈를 우회 발행하지 않아야 함
    gh_posted: list[dict[str, Any]] = []
    cd_reporter = OpsReporter(
        reports_dir=tmp_path / "cd_reports",
        github_token="ghp_cd_test_token_1234",
        github_repository="owner/repo",
        publish_to_github=True,
        http_post=lambda url, json, headers, timeout: (
            gh_posted.append({"url": url, "json": json})
            or MagicMock(
                raise_for_status=lambda: None,
                json=lambda: {"number": 1, "html_url": "https://example.com/1"},
            )
        ),
    )
    cd_backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "publish_ops_report",
                {
                    "title": "[MLOps] 쿨다운 중 우회 리포트 시도",
                    "markdown_body": "우회 시도",
                },
            ),
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "warning",
                    "diagnosis": "장기 공백 지속",
                    "suggested_actions": ["포털 갱신 확인"],
                },
            ),
            {"role": "assistant", "content": "쿨다운 기간으로 이슈 발행 억제"},
        ]
    )
    cd_out = OpsAgentSupervisor(backend=cd_backend, reporter=cd_reporter).run(
        AgentContext(
            event_type="degraded",
            ops_state="degraded",
            escalation_allowed=False,
        )
    )
    assert cd_out.escalated is False
    assert cd_out.escalation_suppressed is True
    assert len(cd_out.reports) == 2
    assert gh_posted == []

    # 4) 재시도 요청 시(retry_requested=True)에는 아직 치명 장애가 확정되지 않았으므로 장애 로그·알림 미발송
    assert retry_out.incident_log_path is None

    # 5) backend=None(결정론적 폴백)에서도 blocked + retry_eligible=True면 1회 재시도 허용(오경보 없음)
    det_retry_out = OpsAgentSupervisor(backend=None, reporter=cd_reporter).run(
        AgentContext(
            event_type="blocked",
            ops_state="blocked",
            stage="sync",
            retry_eligible=True,
            escalation_allowed=True,
        )
    )
    assert det_retry_out.retry_requested is True
    assert det_retry_out.incident_log_path is None
    assert gh_posted == []


def test_agent_fail_safe_fallback_on_disabled_and_backend_error(tmp_path: Path) -> None:
    reporter = OpsReporter(reports_dir=tmp_path / "reports", publish_to_github=False)

    # 1) backend=None (disabled) -> gray_zone 시 반드시 needs_human_review로 안전 폴백
    dis_out = OpsAgentSupervisor(backend=None, reporter=reporter).run(
        AgentContext(
            event_type="gray_zone",
            ops_state="normal",
            hard_guardrail_passed=True,
        )
    )
    assert dis_out.used_fallback is True
    assert dis_out.promotion_decision == "needs_human_review"
    assert len(dis_out.reports) == 1
    assert Path(dis_out.reports[0]["local_report_path"]).exists()

    # 2) Ollama 백엔드 장애 시에도 예외를 전파하지 않고 needs_human_review 안전 폴백
    err_backend = ScriptedAgentBackend([AgentBackendUnavailableError("timeout")])
    err_out = OpsAgentSupervisor(backend=err_backend, reporter=reporter).run(
        AgentContext(
            event_type="gray_zone",
            ops_state="normal",
            hard_guardrail_passed=True,
        )
    )
    assert err_out.used_fallback is True
    assert err_out.promotion_decision == "needs_human_review"
    assert "timeout" in str(err_out.error)

    # 3) gray_zone인데 LLM이 emit_promotion_decision 없이 텍스트만 응답해 종료 -> 안전 폴백 강제
    no_tool_backend = ScriptedAgentBackend(
        [{"role": "assistant", "content": "성능이 비슷해 보입니다."}]
    )
    no_tool_out = OpsAgentSupervisor(backend=no_tool_backend, reporter=reporter).run(
        AgentContext(
            event_type="gray_zone",
            ops_state="normal",
            hard_guardrail_passed=True,
        )
    )
    assert no_tool_out.used_fallback is True
    assert no_tool_out.promotion_decision == "needs_human_review"
    assert "판정 도구 미호출" in str(no_tool_out.error)


def test_agent_tool_validation_max_rounds_json_args_and_incident_filtering(
    tmp_path: Path,
) -> None:
    reporter = OpsReporter(reports_dir=tmp_path / "reports", publish_to_github=False)

    # 1) 잘못된 decision(422), retry_eligible=False 첫 호출 차단(409), JSON 문자열 arguments 파싱
    backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "emit_promotion_decision",
                {"decision": "force_deploy", "rationale": "비표준 값"},
            ),
            _tool_msg("request_retry_sync", {"reason": "권한 없는 재시도"}),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "emit_promotion_decision",
                            "arguments": '{"decision": "hold", "rationale": "문자열 JSON 인자 파싱"}',
                        }
                    }
                ],
            },
            {"role": "assistant", "content": "보류 판정 완료"},
        ]
    )
    out = OpsAgentSupervisor(backend=backend, reporter=reporter, max_tool_rounds=6).run(
        AgentContext(
            event_type="gray_zone",
            ops_state="normal",
            hard_guardrail_passed=True,
            retry_eligible=False,
        )
    )
    assert out.tool_traces[0]["status_code"] == 422
    assert out.tool_traces[1]["status_code"] == 409
    assert out.tool_traces[2]["status_code"] == 200
    assert out.promotion_decision == "hold"
    assert out.promotion_rationale == "문자열 JSON 인자 파싱"
    assert out.retry_requested is False
    # 비장애 이벤트(gray_zone)에서는 장애 로그(agent_incident.log)가 생성되지 않아야 함
    assert out.incident_log_path is None
    assert not reporter.incident_log_path.exists()
    # 리포트 도구를 호출하지 않아도 보완 로컬 리포트가 1건 생성됨
    assert len(out.reports) == 1
    assert Path(out.reports[0]["local_report_path"]).exists()

    # 2) max_tool_rounds 상한: LLM이 계속 도구 호출만 반환해도 지정 라운드에서 정확히 중단
    loop_backend = ScriptedAgentBackend(
        [
            _tool_msg("run_shell", {"cmd": "echo 1"}),
            _tool_msg("run_shell", {"cmd": "echo 2"}),
            _tool_msg("run_shell", {"cmd": "echo 3"}),
        ]
    )
    loop_out = OpsAgentSupervisor(
        backend=loop_backend, reporter=reporter, max_tool_rounds=2
    ).run(
        AgentContext(
            event_type="auto_promote",
            ops_state="normal",
            hard_guardrail_passed=True,
        )
    )
    assert len(loop_backend.calls) == 2
    assert len(loop_out.tool_traces) == 2
    assert loop_out.incident_log_path is None


def test_ollama_agent_backend_retry_and_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert create_agent_backend("disabled") is None
    monkeypatch.setenv("AGENT_BACKEND", "disabled")
    assert create_agent_backend() is None
    monkeypatch.setenv("AGENT_BACKEND", "ollama")
    env_backend = create_agent_backend()
    assert isinstance(env_backend, OllamaAgentBackend)

    backend = create_agent_backend("ollama", ollama_model="gemma4:12b")
    assert isinstance(backend, OllamaAgentBackend)
    assert backend.model_name == "gemma4:12b"
    assert backend.temperature == 0.0

    with pytest.raises(ValueError, match="지원하지 않는 AGENT_BACKEND"):
        create_agent_backend("unknown_backend")

    # 5xx 일시 오류는 1회 재시도 후 복구
    resp_503 = MagicMock(status_code=503)
    resp_ok = MagicMock(status_code=200)
    resp_ok.raise_for_status.return_value = None
    resp_ok.json.return_value = {"message": {"role": "assistant", "content": "완료"}}

    with patch("requests.post", side_effect=[resp_503, resp_ok]) as mock_post:
        msg = backend.chat(messages=[{"role": "user", "content": "hi"}], tools=[])
        assert msg["content"] == "완료"
        assert mock_post.call_count == 2
        sent_payload = mock_post.call_args.kwargs["json"]
        assert sent_payload["options"]["temperature"] == 0.0
        assert sent_payload["stream"] is False

    # 4xx 클라이언트 오류는 재시도 없이 즉시 실패 (call_count == 1)
    resp_400 = MagicMock(status_code=400)
    with patch("requests.post", return_value=resp_400) as mock_400:
        with pytest.raises(AgentBackendUnavailableError, match="400"):
            backend.chat(messages=[{"role": "user", "content": "hi"}], tools=[])
        assert mock_400.call_count == 1

    # 응답 JSON에 'message' 객체 누락 시 즉시 AgentBackendUnavailableError
    resp_malformed = MagicMock(status_code=200)
    resp_malformed.raise_for_status.return_value = None
    resp_malformed.json.return_value = {"done": True}
    with patch("requests.post", return_value=resp_malformed) as mock_mal:
        with pytest.raises(AgentBackendUnavailableError, match="message"):
            backend.chat(messages=[{"role": "user", "content": "hi"}], tools=[])
        assert mock_mal.call_count == 1

    # ConnectionError는 max_retries=1만큼 재시도(총 2회 호출) 후 실패
    with patch(
        "requests.post", side_effect=requests.ConnectionError("down")
    ) as mock_err:
        with pytest.raises(AgentBackendUnavailableError):
            backend.chat(messages=[{"role": "user", "content": "hi"}], tools=[])
        assert mock_err.call_count == 2


def test_secret_redaction_and_unexpected_error_natural_language_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from busan_metro_congestion.ops.reporter import redact_secrets

    monkeypatch.setenv("PUBLIC_DATA_PORTAL_KEY", "SUPER_SECRET_PORTAL_12345")
    raw = (
        "Authorization: Bearer tok_abc123 "
        "url=?serviceKey=SUPER_SECRET_PORTAL_12345 "
        "token=ghp_1234567890abcdef"
    )
    masked = redact_secrets(raw)
    assert "SUPER_SECRET_PORTAL_12345" not in masked
    assert "tok_abc123" not in masked
    assert "ghp_1234567890abcdef" not in masked
    assert masked.count("[REDACTED]") >= 3

    reporter = OpsReporter(reports_dir=tmp_path / "reports", publish_to_github=False)

    # 1) LLM 정상 응답 시 자연어 진단이 agent_incident.log에 시크릿 마스킹되어 누적 기록됨
    backend = ScriptedAgentBackend(
        [
            _tool_msg(
                "escalate_human_issue",
                {
                    "severity": "critical",
                    "diagnosis": "Parquet 파일 손상으로 건강검진 단계가 중단되었습니다.",
                    "suggested_actions": ["원천 Parquet 재생성", "디스크 무결성 확인"],
                },
            ),
            {
                "role": "assistant",
                "content": "건강검진 단계에서 손상된 Parquet 파일로 규격 외 ComputeError가 발생해 작업을 격리했습니다.",
            },
        ]
    )
    out_llm = OpsAgentSupervisor(backend=backend, reporter=reporter).run(
        AgentContext(
            event_type="unexpected_error",
            ops_state="blocked",
            stage="health_and_drift",
            error_type="ComputeError",
            error_tail="ComputeError: corrupted parquet with serviceKey=SUPER_SECRET_PORTAL_12345",
        )
    )
    assert out_llm.incident_log_path is not None
    log_text = Path(out_llm.incident_log_path).read_text(encoding="utf-8")
    assert "[UNEXPECTED_ERROR]" in log_text
    assert "stage=health_and_drift" in log_text
    assert "손상된 Parquet 파일로 규격 외 ComputeError가 발생" in log_text
    assert "SUPER_SECRET_PORTAL_12345" not in log_text

    # 2) LLM 장애(Fail-Safe)에서도 한국어 자연어 폴백 로그가 누적 기록됨
    err_backend = ScriptedAgentBackend([AgentBackendUnavailableError("ollama down")])
    out_fb = OpsAgentSupervisor(backend=err_backend, reporter=reporter).run(
        AgentContext(
            event_type="unexpected_error",
            ops_state="blocked",
            stage="gpu_lock",
            error_type="GpuLockError",
            error_tail="GpuLockError: lock already held",
        )
    )
    assert out_fb.used_fallback is True
    assert out_fb.incident_log_path == out_llm.incident_log_path
    appended_text = Path(out_fb.incident_log_path).read_text(encoding="utf-8")
    assert "stage=gpu_lock" in appended_text
    assert "agent=Fallback" in appended_text
    assert (
        "현행 Champion 체크포인트와 예측 산출물을 보존한 채 작업을 중단했습니다"
        in appended_text
    )
    # 구조화 JSONL 로그 병행 기록 검증 (2건 누적)
    assert out_fb.incident_jsonl_path is not None
    jsonl_lines = (
        Path(out_fb.incident_jsonl_path).read_text(encoding="utf-8").splitlines()
    )
    assert len(jsonl_lines) == 2
    rec1 = json.loads(jsonl_lines[0])
    rec2 = json.loads(jsonl_lines[1])
    assert rec1["event_type"] == "unexpected_error"
    assert rec1["severity"] == "critical"
    assert rec1["stage"] == "health_and_drift"
    assert rec1["suggested_actions"] == ["원천 Parquet 재생성", "디스크 무결성 확인"]
    assert "SUPER_SECRET_PORTAL_12345" not in jsonl_lines[0]
    assert rec2["stage"] == "gpu_lock"
    assert rec2["used_fallback"] is True


def test_webhook_notification_channel_dispatch_cooldown_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from busan_metro_congestion.ops.reporter import WebhookNotificationChannel

    monkeypatch.setenv("OPS_NOTIFY_WEBHOOK_TOKEN", "WEBHOOK_SECRET_99999")
    sent_requests: list[dict[str, Any]] = []

    def ok_post(
        url: str, json: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> MagicMock:
        sent_requests.append({"url": url, "json": json, "headers": headers})
        resp = MagicMock(status_code=200)
        resp.raise_for_status.return_value = None
        return resp

    # 1) URL 미설정 시 비활성(skipped=True)
    disabled_ch = WebhookNotificationChannel(webhook_url="", http_post=ok_post)
    assert disabled_ch.enabled is False
    skip_res = disabled_ch.notify({"event_type": "unexpected_error"})
    assert skip_res["skipped"] is True and skip_res["sent"] is False
    assert sent_requests == []

    # 2) Webhook 활성화 + 커스텀 장애 채널 공존 -> 장애 격리 및 시크릿 마스킹 전송 검증
    class _BrokenChannel:
        channel_name = "broken_internal_messenger"

        def notify(self, event: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("internal messenger 500")

    webhook = WebhookNotificationChannel(
        webhook_url="https://notify.internal.example/hook",
        bearer_token="WEBHOOK_SECRET_99999",
        http_post=ok_post,
    )
    reporter = OpsReporter(
        reports_dir=tmp_path / "reports",
        notification_channels=[webhook, _BrokenChannel()],
        publish_to_github=False,
        dry_run=False,
    )
    out = OpsAgentSupervisor(backend=None, reporter=reporter).run(
        AgentContext(
            event_type="unexpected_error",
            ops_state="blocked",
            stage="promotion",
            error_type="ValueError",
            escalation_allowed=True,
            error_tail="ValueError: bad token=WEBHOOK_SECRET_99999",
        )
    )
    assert len(sent_requests) == 1
    assert sent_requests[0]["url"] == "https://notify.internal.example/hook"
    assert sent_requests[0]["headers"]["Authorization"] == "Bearer WEBHOOK_SECRET_99999"
    assert "WEBHOOK_SECRET_99999" not in json.dumps(
        sent_requests[0]["json"], ensure_ascii=False
    )
    assert out.notifications[0]["sent"] is True
    assert out.notifications[1]["sent"] is False
    assert "internal messenger 500" in str(out.notifications[1]["error"])

    # 3) 쿨다운 억제(escalation_allowed=False) 시 외부 Webhook 미발송 + JSONL은 정상 누적
    sent_requests.clear()
    out_suppressed = OpsAgentSupervisor(backend=None, reporter=reporter).run(
        AgentContext(
            event_type="degraded",
            ops_state="degraded",
            stage="state_routing",
            escalation_allowed=False,
        )
    )
    assert sent_requests == []
    assert out_suppressed.notifications == []
    assert (
        len(
            Path(out_suppressed.incident_jsonl_path)
            .read_text(encoding="utf-8")
            .splitlines()
        )
        == 2
    )

    # 4) 실제 WebhookNotificationChannel HTTP 예외 포착 + 환경변수 미등록 생성자 토큰 마스킹
    monkeypatch.delenv("OPS_NOTIFY_WEBHOOK_TOKEN", raising=False)

    def failing_webhook_post(*args: Any, **kwargs: Any) -> MagicMock:
        raise requests.Timeout(
            "webhook timeout to https://hooks.slack.com/services/T00/B00/SECRET_URL_XYZ "
            "using DIRECT_BEARER_SECRET_77"
        )

    failing_wh = WebhookNotificationChannel(
        webhook_url="https://hooks.slack.com/services/T00/B00/SECRET_URL_XYZ",
        bearer_token="DIRECT_BEARER_SECRET_77",
        http_post=failing_webhook_post,
    )
    fail_res = failing_wh.notify(
        {
            "event_type": "unexpected_error",
            "severity": "critical",
            "narrative": "오류 발생",
            "error_summary": "leak DIRECT_BEARER_SECRET_77",
        }
    )
    assert fail_res["sent"] is False
    assert fail_res["skipped"] is False
    assert "webhook timeout" in str(fail_res["error"])
    assert "DIRECT_BEARER_SECRET_77" not in str(fail_res["error"])
    assert "SECRET_URL_XYZ" not in str(fail_res["error"])

    # 5) OpsReporter(dry_run=True)에서는 로컬 로그는 남기되 외부 Webhook 발송은 억제
    dry_sent: list[dict[str, Any]] = []
    dry_wh = WebhookNotificationChannel(
        webhook_url="https://notify.internal.example/hook",
        bearer_token="DIRECT_BEARER_SECRET_77",
        http_post=lambda url, json, headers, timeout: (
            dry_sent.append({"url": url, "json": json})
            or MagicMock(status_code=200, raise_for_status=lambda: None)
        ),
    )
    dry_reporter = OpsReporter(
        reports_dir=tmp_path / "dry_reports",
        notification_channels=[dry_wh],
        dry_run=True,
    )
    dry_logged = dry_reporter.append_incident_log(
        event_type="unexpected_error",
        narrative="드라이런 장애 기록",
        dispatch_notifications=True,
    )
    assert Path(dry_logged["incident_jsonl_path"]).exists()
    assert dry_logged["notifications"] == []
    assert dry_sent == []

    # 6) 환경변수에 없는 생성자 주입 토큰이 정상 전송 payload의 모든 서술 필드에서 마스킹됨
    #    (Authorization 헤더에는 원문 토큰이 유지되어야 인증이 성립)
    sent_requests.clear()
    direct_token = "DIRECT_PAYLOAD_TOKEN_88"
    direct_wh = WebhookNotificationChannel(
        webhook_url="https://notify.internal.example/hook",
        bearer_token=direct_token,
        http_post=ok_post,
    )
    direct_res = direct_wh.notify(
        {
            "event_type": "unexpected_error",
            "severity": "critical",
            "narrative": f"인증 실패: token {direct_token} 거부",
            "error_summary": f"401 for {direct_token}",
            "suggested_actions": [f"{direct_token} 재발급", "설정 점검"],
        }
    )
    assert direct_res["sent"] is True
    assert len(sent_requests) == 1
    sent_payload = sent_requests[0]["json"]
    assert sent_requests[0]["headers"]["Authorization"] == f"Bearer {direct_token}"
    assert direct_token not in json.dumps(sent_payload, ensure_ascii=False)
    assert sent_payload["narrative"] == "인증 실패: token [REDACTED] 거부"
    assert sent_payload["error_summary"] == "401 for [REDACTED]"
    assert sent_payload["suggested_actions"] == ["[REDACTED] 재발급", "설정 점검"]
