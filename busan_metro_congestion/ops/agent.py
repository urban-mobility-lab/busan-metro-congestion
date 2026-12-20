"""제한된 도구 사용(Bounded Tool-Use) 기반 MLOps AI Supervisor 모듈.

설계 불변식:
1. 매 호출마다 빈 `messages` 배열로 시작하는 완전 무상태(Stateless) LLM 호출만 사용한다.
2. 사전에 허용된 4개 운영 도구(`emit_promotion_decision`, `request_retry_sync`,
   `publish_ops_report`, `escalate_human_issue`) 외 호출은 403으로 차단한다.
3. 코드 하드 가드레일(`hard_guardrail_passed=False`) 실패 시 LLM이 `promote`를
   호출하더라도 코드 레벨에서 물리적으로 차단한다.
4. LLM 백엔드 장애·타임아웃·비활성 상태에서는 결정론적 Fail-Safe 폴백으로
   `gray_zone -> needs_human_review`를 강제하고 템플릿 리포트를 영속화한다.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests

from busan_metro_congestion.ops.gpu_lock import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
)
from busan_metro_congestion.ops.reporter import OpsReporter, redact_secrets

logger = logging.getLogger("ops_agent")

DEFAULT_OPS_NUM_CTX = 16384
DEFAULT_OPS_TEMPERATURE = 0.0
DEFAULT_OPS_NUM_PREDICT = 2048
DEFAULT_MAX_TOOL_ROUNDS = 4

OPS_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "emit_promotion_decision",
        "request_retry_sync",
        "publish_ops_report",
        "escalate_human_issue",
    }
)

VALID_PROMOTION_DECISIONS: frozenset[str] = frozenset(
    {"promote", "hold", "needs_human_review"}
)
VALID_SEVERITIES: frozenset[str] = frozenset({"warning", "critical"})

OPS_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "emit_promotion_decision",
            "description": (
                "회색 지대(gray_zone) 평가 결과를 종합해 승격 여부를 기록한다. "
                "hard_guardrail_passed가 true인 경우에만 'promote'가 허용된다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "decision": {
                        "type": "string",
                        "enum": ["promote", "hold", "needs_human_review"],
                        "description": "최종 승격 판정",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "평일/공휴일 오차 및 상위 오차 역·날짜 기반 근거",
                    },
                },
                "required": ["decision", "rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_retry_sync",
            "description": (
                "일시적 네트워크/5xx 오류로 판별된 경우 1회 지연 재시도 플래그를 설정한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "일시적 장애로 판단한 근거",
                    }
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "publish_ops_report",
            "description": (
                "월간 모델 갱신 요약 또는 운영 유지보수 리포트를 Markdown으로 발행한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "리포트 제목"},
                    "markdown_body": {
                        "type": "string",
                        "description": "구조화된 Markdown 본문",
                    },
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "이슈 라벨 목록",
                    },
                },
                "required": ["title", "markdown_body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_human_issue",
            "description": (
                "API 스펙 변경, 특정 역 0값 폭증, 장기 공백(실적 공백 728일 초과), 하드 게이트 탈락 등 "
                "담당자 조치가 필요한 장애·경고 이슈를 발행한다."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["warning", "critical"],
                        "description": "심각도",
                    },
                    "diagnosis": {
                        "type": "string",
                        "description": "근본 원인 분석 요약",
                    },
                    "suggested_actions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "담당자 권고 조치 목록",
                    },
                },
                "required": ["severity", "diagnosis", "suggested_actions"],
            },
        },
    },
]

OPS_SYSTEM_PROMPT = """당신은 부산 도시철도 1~4호선 혼잡도 예측 MLOps 파이프라인의 운영 보조 AI Supervisor다.
반드시 아래 규칙을 준수한다.
1. 제공된 JSON 컨텍스트의 수치와 로그만 근거로 판단하며, 없는 수치나 원인을 추측·창작하지 않는다.
2. 허용된 4개 도구(emit_promotion_decision, request_retry_sync, publish_ops_report, escalate_human_issue)만 호출한다.
3. event_type별 필수 행동:
   - gray_zone: Champion vs Challenger의 6개 지표, 평일/공휴일 분해 오차, 상위 오차 날짜/역을 종합 분석해 반드시 emit_promotion_decision을 1회 호출하고 publish_ops_report로 판정 근거를 기록한다.
   - auto_promote: publish_ops_report로 월간 갱신 요약 리포트를 작성한다.
   - hard_reject: 승격을 시도하지 말고 escalate_human_issue(severity="critical")로 성능 하락 원인과 조치안을 발행한다.
   - degraded: 장기 공백(실적 공백 728일 초과) 또는 높은 Tier 0 폴백 원인을 분석해 escalate_human_issue(severity="warning")를 호출한다.
   - blocked: 에러 로그가 일시적 네트워크/타임아웃/5xx 오류이고 retry_eligible=true이면 request_retry_sync를 호출하고, 그 외 스키마 위반·영구 장애이면 escalate_human_issue(severity="critical")를 호출한다.
   - unexpected_error: 사전에 분류되지 않은 규격 외 예외가 발생했다. 발생 단계(stage), 예외 유형(error_type), 스택트레이스를 바탕으로 운영자가 즉시 이해할 수 있는 자연어 한국어 원인 진단·영향 범위·복구 절차를 작성하고 escalate_human_issue(severity="critical")를 호출한다.
4. 모든 텍스트는 간결하고 명확한 한국어 Markdown으로 작성한다.
"""

INCIDENT_LOG_EVENTS: frozenset[str] = frozenset(
    {"blocked", "hard_reject", "degraded", "predict_warning", "unexpected_error"}
)


class AgentBackendUnavailableError(RuntimeError):
    """AI Agent LLM 백엔드 호출 실패 또는 응답 파싱 오류."""


class AgentBackend(Protocol):
    """교체 가능한 MLOps AI Agent 백엔드 프로토콜 (Ollama 및 외부 API 백엔드 추상화)."""

    backend_name: str
    model_name: str

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """단일 Stateless 채팅 요청을 수행하고 표준 message dict를 반환한다."""


class OllamaAgentBackend:
    """로컬 Ollama Stateless `/api/chat` 기반 MLOps 에이전트 백엔드 (`gemma4:12b`)."""

    backend_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_name: str | None = None,
        num_ctx: int | None = None,
        temperature: float = DEFAULT_OPS_TEMPERATURE,
        num_predict: int = DEFAULT_OPS_NUM_PREDICT,
        keep_alive: str = "5m",
        timeout_seconds: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        ).rstrip("/")
        self.model_name = (
            model_name
            or os.getenv("OPS_OLLAMA_MODEL")
            or os.getenv("AUI_OLLAMA_MODEL")
            or DEFAULT_OLLAMA_MODEL
        )
        self.num_ctx = (
            num_ctx
            if num_ctx is not None
            else int(os.getenv("OPS_NUM_CTX", str(DEFAULT_OPS_NUM_CTX)))
        )
        self.temperature = float(temperature)
        self.num_predict = int(num_predict)
        self.keep_alive = keep_alive
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(int(max_retries), 0)

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
            "messages": messages,
            "tools": tools,
        }
        url = f"{self.base_url}/api/chat"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
                if resp.status_code >= 500:
                    raise requests.HTTPError(
                        f"Ollama server error: HTTP {resp.status_code}",
                        response=resp,
                    )
                if 400 <= resp.status_code < 500:
                    raise AgentBackendUnavailableError(
                        f"Ollama client error: HTTP {resp.status_code}"
                    )
                resp.raise_for_status()
                body = resp.json()
                message = body.get("message") if isinstance(body, dict) else None
                if not isinstance(message, dict):
                    raise AgentBackendUnavailableError(
                        "Ollama 응답에 유효한 'message' 객체가 없습니다."
                    )
                return message
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.2)
                    continue
                break
        raise AgentBackendUnavailableError(
            f"Ollama MLOps Agent 호출 실패: {last_exc}"
        ) from last_exc


def create_agent_backend(
    backend_name: str | None = None,
    *,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
) -> AgentBackend | None:
    """환경변수(`AGENT_BACKEND`) 또는 인자에 따라 AgentBackend를 생성한다."""
    eff = (backend_name or os.getenv("AGENT_BACKEND") or "ollama").strip().lower()
    if eff in ("disabled", "none", "off", "deterministic"):
        return None
    if eff == "ollama":
        return OllamaAgentBackend(
            base_url=ollama_base_url,
            model_name=ollama_model,
        )
    raise ValueError(
        f"지원하지 않는 AGENT_BACKEND입니다: '{eff}'. ('ollama', 'disabled' 중 선택)"
    )


@dataclass(frozen=True)
class AgentContext:
    """AI Supervisor에 전달되는 Read-Only 경량 JSON 컨텍스트 및 코드 가드레일 토큰."""

    event_type: str  # auto_promote | gray_zone | hard_reject | degraded | blocked | predict_warning | unexpected_error
    ops_state: str  # normal | degraded | blocked
    stage: str | None = None
    error_type: str | None = None
    hard_guardrail_passed: bool = False
    retry_eligible: bool = False
    escalation_allowed: bool = True
    sync_manifest: dict[str, Any] | None = None
    health_drift_report: dict[str, Any] | None = None
    eval_comparison: dict[str, Any] | None = None
    inference_manifest: dict[str, Any] | None = None
    error_tail: str | None = None

    def to_prompt_payload(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "ops_state": self.ops_state,
            "stage": self.stage,
            "error_type": self.error_type,
            "guardrails": {
                "hard_guardrail_passed": self.hard_guardrail_passed,
                "retry_eligible": self.retry_eligible,
                "escalation_allowed": self.escalation_allowed,
            },
            "sync_manifest": self.sync_manifest,
            "health_drift_report": self.health_drift_report,
            "eval_comparison": self.eval_comparison,
            "inference_manifest": self.inference_manifest,
            "error_tail": redact_secrets(self.error_tail)
            if self.error_tail is not None
            else None,
        }


@dataclass
class AgentOutcome:
    """AI Supervisor 단일 호출의 구조화 실행 결과."""

    event_type: str
    backend: str
    model: str
    used_fallback: bool = False
    promotion_decision: str | None = None
    promotion_rationale: str | None = None
    retry_requested: bool = False
    retry_reason: str | None = None
    escalated: bool = False
    escalation_suppressed: bool = False
    reports: list[dict[str, Any]] = field(default_factory=list)
    tool_traces: list[dict[str, Any]] = field(default_factory=list)
    incident_log_path: str | None = None
    incident_jsonl_path: str | None = None
    notifications: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "backend": self.backend,
            "model": self.model,
            "used_fallback": self.used_fallback,
            "promotion_decision": self.promotion_decision,
            "promotion_rationale": self.promotion_rationale,
            "retry_requested": self.retry_requested,
            "retry_reason": self.retry_reason,
            "escalated": self.escalated,
            "escalation_suppressed": self.escalation_suppressed,
            "reports": self.reports,
            "tool_traces": self.tool_traces,
            "incident_log_path": self.incident_log_path,
            "incident_jsonl_path": self.incident_jsonl_path,
            "notifications": self.notifications,
            "summary": self.summary,
            "error": self.error,
        }


class AllowlistedToolExecutor:
    """Allowlisted 운영 도구 4종 실행기 및 코드 하드 가드레일 강제기."""

    def __init__(
        self,
        *,
        context: AgentContext,
        reporter: OpsReporter,
        outcome: AgentOutcome,
    ) -> None:
        self._ctx = context
        self._reporter = reporter
        self._outcome = outcome

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in OPS_ALLOWED_TOOLS:
            res = {
                "status_code": 403,
                "code": "TOOL_NOT_ALLOWED",
                "message": f"허용되지 않은 운영 도구 호출입니다: {tool_name}",
            }
            self._outcome.tool_traces.append(
                {"tool": tool_name, "arguments": arguments, "status_code": 403}
            )
            return res

        if tool_name == "emit_promotion_decision":
            return self._handle_promotion_decision(arguments)
        if tool_name == "request_retry_sync":
            return self._handle_retry_sync(arguments)
        if tool_name == "publish_ops_report":
            return self._handle_publish_report(arguments)
        if tool_name == "escalate_human_issue":
            return self._handle_escalate(arguments)

        raise AssertionError(f"Unhandled tool: {tool_name}")

    def _handle_promotion_decision(self, arguments: dict[str, Any]) -> dict[str, Any]:
        decision = str(arguments.get("decision") or "").strip().lower()
        rationale = str(arguments.get("rationale") or "").strip()

        if decision not in VALID_PROMOTION_DECISIONS:
            res = {
                "status_code": 422,
                "code": "INVALID_DECISION",
                "message": f"유효하지 않은 승격 판정입니다: '{decision}'",
            }
            self._outcome.tool_traces.append(
                {
                    "tool": "emit_promotion_decision",
                    "arguments": arguments,
                    "status_code": 422,
                }
            )
            return res

        if not rationale:
            rationale = "근거 미기재"

        # 하드 가드레일 강제: 코드 통과 토큰이 없으면 promote 물리적 차단
        if decision == "promote" and not self._ctx.hard_guardrail_passed:
            res = {
                "status_code": 403,
                "code": "HARD_GUARDRAIL_BLOCKED",
                "message": (
                    "코드 하드 가드레일(hard_guardrail_passed=True)을 통과하지 못해 "
                    "'promote' 판정이 차단되었습니다. 현행 Champion을 유지합니다."
                ),
            }
            self._outcome.tool_traces.append(
                {
                    "tool": "emit_promotion_decision",
                    "arguments": arguments,
                    "status_code": 403,
                }
            )
            return res

        self._outcome.promotion_decision = decision
        self._outcome.promotion_rationale = rationale
        res = {
            "status_code": 200,
            "decision": decision,
            "rationale": rationale,
        }
        self._outcome.tool_traces.append(
            {
                "tool": "emit_promotion_decision",
                "arguments": {"decision": decision, "rationale": rationale},
                "status_code": 200,
            }
        )
        return res

    def _handle_retry_sync(self, arguments: dict[str, Any]) -> dict[str, Any]:
        reason = (
            str(arguments.get("reason") or "").strip() or "일시적 API/네트워크 오류"
        )
        if not self._ctx.retry_eligible or self._outcome.retry_requested:
            res = {
                "status_code": 409,
                "code": "RETRY_BUDGET_EXHAUSTED",
                "message": "1회 지연 재시도 권한이 없거나 이미 사용되었습니다.",
            }
            self._outcome.tool_traces.append(
                {
                    "tool": "request_retry_sync",
                    "arguments": {"reason": reason},
                    "status_code": 409,
                }
            )
            return res

        self._outcome.retry_requested = True
        self._outcome.retry_reason = reason
        res = {"status_code": 200, "retry_scheduled": True, "reason": reason}
        self._outcome.tool_traces.append(
            {
                "tool": "request_retry_sync",
                "arguments": {"reason": reason},
                "status_code": 200,
            }
        )
        return res

    def _handle_publish_report(self, arguments: dict[str, Any]) -> dict[str, Any]:
        title = str(arguments.get("title") or "").strip() or (
            f"[MLOps] 운영 리포트 ({self._ctx.event_type})"
        )
        markdown_body = str(arguments.get("markdown_body") or "").strip()
        if not markdown_body:
            markdown_body = _build_deterministic_report_body(self._ctx)
        raw_labels = arguments.get("labels")
        labels = (
            [str(lb) for lb in raw_labels]
            if isinstance(raw_labels, list)
            else ["area:ops"]
        )
        create_issue = self._ctx.escalation_allowed or self._ctx.event_type in (
            "auto_promote",
            "gray_zone",
        )
        report = self._reporter.publish_report(
            title=title,
            markdown_body=markdown_body,
            labels=labels,
            create_github_issue=create_issue,
        )
        self._outcome.reports.append(report)
        self._outcome.tool_traces.append(
            {
                "tool": "publish_ops_report",
                "arguments": {"title": title, "labels": labels},
                "status_code": 200,
            }
        )
        return {"status_code": 200, **report}

    def _handle_escalate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        severity = str(arguments.get("severity") or "warning").strip().lower()
        if severity not in VALID_SEVERITIES:
            severity = "warning"
        diagnosis = str(arguments.get("diagnosis") or "").strip() or "원인 요약 없음"
        raw_actions = arguments.get("suggested_actions")
        actions = (
            [str(a).strip() for a in raw_actions if str(a).strip()]
            if isinstance(raw_actions, list)
            else ["운영 로그 및 매니페스트를 점검하세요."]
        )

        title = (
            f"[MLOps][{severity.upper()}] {self._ctx.event_type} 이상 감지 및 조치 요청"
        )
        action_lines = "\n".join(f"- {act}" for act in actions)
        body = (
            f"## 진단 요약\n{diagnosis}\n\n"
            f"## 권고 조치\n{action_lines}\n\n"
            f"## 컨텍스트 요약\n- Event: `{self._ctx.event_type}`\n"
            f"- State: `{self._ctx.ops_state}`\n"
        )
        suppressed = not self._ctx.escalation_allowed
        report = self._reporter.publish_report(
            title=title,
            markdown_body=body,
            labels=["area:ops", f"severity:{severity}"],
            create_github_issue=not suppressed,
        )
        self._outcome.reports.append(report)
        self._outcome.escalated = not suppressed
        self._outcome.escalation_suppressed = suppressed
        self._outcome.tool_traces.append(
            {
                "tool": "escalate_human_issue",
                "arguments": {
                    "severity": severity,
                    "diagnosis": diagnosis,
                    "suggested_actions": actions,
                },
                "status_code": 200,
            }
        )
        return {
            "status_code": 200,
            "suppressed_by_cooldown": suppressed,
            **report,
        }


def _build_deterministic_report_body(ctx: AgentContext) -> str:
    """LLM 미사용 또는 장애 시 결정론적 템플릿 Markdown 리포트 본문을 생성한다."""
    lines = [
        "## 결정론적 운영 진단 리포트 (Fail-Safe)",
        f"- 이벤트: `{ctx.event_type}`",
        f"- 상태: `{ctx.ops_state}`",
        f"- 하드 가드레일 통과 여부: `{ctx.hard_guardrail_passed}`",
        "",
    ]
    if ctx.sync_manifest:
        lines.extend(
            [
                "### 동기화 요약",
                f"- `max_actual_date`: `{ctx.sync_manifest.get('max_actual_date')}`",
                f"- `gap_days`: `{ctx.sync_manifest.get('gap_days')}`",
                f"- `subway_changed`: `{ctx.sync_manifest.get('subway_changed')}`",
                "",
            ]
        )
    if ctx.eval_comparison:
        gate = ctx.eval_comparison.get("promotion_gate") or {}
        lines.extend(
            [
                "### 승격 게이트 평가",
                f"- `model_version`: `{ctx.eval_comparison.get('model_version')}`",
                f"- `comparison_mode`: `{ctx.eval_comparison.get('comparison_mode')}`",
                f"- `decision`: `{gate.get('decision')}`",
                f"- `deltas`: `{json.dumps(gate.get('deltas', {}), ensure_ascii=False)}`",
                "",
            ]
        )
    if ctx.health_drift_report:
        lines.extend(
            [
                "### 데이터 건강검진 및 드리프트 요약",
                "```json",
                json.dumps(ctx.health_drift_report, ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )
    if ctx.inference_manifest:
        lines.extend(
            [
                "### 배치 추론 요약",
                f"- `row_count`: `{ctx.inference_manifest.get('row_count')}`",
                f"- `fallback_ratio`: `{ctx.inference_manifest.get('fallback_ratio')}`",
                f"- `max_gap_days`: `{ctx.inference_manifest.get('max_gap_days')}`",
                "",
            ]
        )
    if ctx.error_tail:
        lines.extend(
            [
                "### 오류 로그 발췌",
                "```text",
                redact_secrets(ctx.error_tail).strip(),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def _extract_error_headline(error_tail: str | None) -> str:
    if not error_tail:
        return ""
    lines = [ln.strip() for ln in redact_secrets(error_tail).splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _build_natural_language_narrative(
    ctx: AgentContext,
    outcome: AgentOutcome,
) -> str:
    """AI Supervisor 응답·도구 호출 결과 또는 Fail-Safe 정보로 자연어 장애 로그 문장을 구성한다."""
    if outcome.summary and not outcome.used_fallback:
        return outcome.summary

    for trace in reversed(outcome.tool_traces):
        if (
            trace.get("tool") == "escalate_human_issue"
            and trace.get("status_code") == 200
        ):
            args = trace.get("arguments") or {}
            diag = str(args.get("diagnosis") or "").strip()
            actions = args.get("suggested_actions") or []
            if diag:
                parts = [f"진단: {diag}"]
                if actions:
                    parts.append("권고 조치: " + " / ".join(str(a) for a in actions))
                return "\n".join(parts)

    stage_label = ctx.stage or "미지정 단계"
    err_type = ctx.error_type or "UnknownError"
    err_line = _extract_error_headline(ctx.error_tail)
    fallback_note = (
        f" (AI 폴백 사유: {outcome.error})"
        if outcome.used_fallback and outcome.error
        else ""
    )
    base = (
        f"'{stage_label}' 단계에서 {ctx.event_type}({err_type}) 장애가 감지되어 "
        f"현행 Champion 체크포인트와 예측 산출물을 보존한 채 작업을 중단했습니다.{fallback_note}"
    )
    if err_line:
        return (
            f"{base}\n원인 단서: {err_line}\n"
            "권고 조치: 상세 리포트와 스택트레이스를 확인해 원인을 해소한 뒤 재실행하세요."
        )
    return f"{base}\n권고 조치: 운영 리포트와 데이터/설정 상태를 점검하세요."


class OpsAgentSupervisor:
    """Stateless Bounded Tool-Use MLOps AI Supervisor."""

    def __init__(
        self,
        *,
        backend: AgentBackend | None,
        reporter: OpsReporter,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    ) -> None:
        self._backend = backend
        self._reporter = reporter
        self._max_tool_rounds = max(int(max_tool_rounds), 1)

    def _apply_deterministic_fallback(
        self,
        ctx: AgentContext,
        outcome: AgentOutcome,
        reason: str,
    ) -> AgentOutcome:
        outcome.used_fallback = True
        if not outcome.error:
            outcome.error = reason
        if (
            ctx.event_type == "blocked"
            and ctx.retry_eligible
            and not outcome.retry_requested
        ):
            outcome.retry_requested = True
            outcome.retry_reason = f"일시적 오류 감지 및 AI 백엔드 폴백({reason})으로 1회 지연 재시도를 실행합니다."
            outcome.summary = outcome.retry_reason
            return outcome

        if ctx.event_type == "gray_zone" and outcome.promotion_decision is None:
            outcome.promotion_decision = "needs_human_review"
            outcome.promotion_rationale = f"AI Agent 응답 불가({reason})로 안전 폴백: 현행 Champion 유지 및 수동 검토 요청"
        if not outcome.reports:
            severity = (
                "critical"
                if ctx.event_type in ("hard_reject", "blocked", "unexpected_error")
                else "warning"
            )
            create_issue = ctx.event_type in (
                "hard_reject",
                "blocked",
                "degraded",
                "predict_warning",
                "gray_zone",
                "unexpected_error",
            ) and (ctx.escalation_allowed or ctx.event_type == "gray_zone")
            report = self._reporter.publish_report(
                title=f"[MLOps][Fallback] {ctx.event_type} 운영 리포트",
                markdown_body=_build_deterministic_report_body(ctx),
                labels=["area:ops", f"severity:{severity}"],
                create_github_issue=create_issue,
            )
            outcome.reports.append(report)
            if ctx.event_type in (
                "hard_reject",
                "blocked",
                "degraded",
                "predict_warning",
                "unexpected_error",
            ):
                outcome.escalated = create_issue
                outcome.escalation_suppressed = not ctx.escalation_allowed
        outcome.summary = outcome.summary or _build_natural_language_narrative(
            ctx, outcome
        )
        self._record_incident_log_if_needed(ctx, outcome)
        return outcome

    def _record_incident_log_if_needed(
        self, ctx: AgentContext, outcome: AgentOutcome
    ) -> None:
        if ctx.event_type not in INCIDENT_LOG_EVENTS:
            return
        if outcome.retry_requested:
            return
        if outcome.incident_log_path is not None:
            return
        narrative = _build_natural_language_narrative(ctx, outcome)
        report_path = (
            str(outcome.reports[-1].get("local_report_path"))
            if outcome.reports
            else None
        )
        severity = (
            "critical"
            if ctx.event_type in ("hard_reject", "blocked", "unexpected_error")
            else "warning"
        )
        suggested_actions: list[str] = []
        for trace in reversed(outcome.tool_traces):
            if (
                trace.get("tool") == "escalate_human_issue"
                and trace.get("status_code") == 200
            ):
                args = trace.get("arguments") or {}
                if args.get("severity") in VALID_SEVERITIES:
                    severity = str(args["severity"])
                raw_acts = args.get("suggested_actions")
                if isinstance(raw_acts, list):
                    suggested_actions = [
                        str(a).strip() for a in raw_acts if str(a).strip()
                    ]
                break

        logged = self._reporter.append_incident_log(
            event_type=ctx.event_type,
            narrative=narrative,
            severity=severity,
            stage=ctx.stage,
            error_type=ctx.error_type,
            error_summary=_extract_error_headline(ctx.error_tail),
            suggested_actions=suggested_actions,
            backend=outcome.backend,
            model=outcome.model,
            used_fallback=outcome.used_fallback,
            report_path=report_path,
            dispatch_notifications=ctx.escalation_allowed,
        )
        outcome.incident_log_path = logged["incident_log_path"]
        outcome.incident_jsonl_path = logged["incident_jsonl_path"]
        outcome.notifications.extend(logged["notifications"])

    def run(self, context: AgentContext) -> AgentOutcome:
        """Read-Only JSON 컨텍스트로 Stateless AI Supervisor를 1회 실행한다."""
        outcome = AgentOutcome(
            event_type=context.event_type,
            backend=self._backend.backend_name if self._backend else "disabled",
            model=self._backend.model_name if self._backend else "deterministic",
        )
        if self._backend is None:
            return self._apply_deterministic_fallback(
                context, outcome, "AGENT_BACKEND=disabled"
            )

        executor = AllowlistedToolExecutor(
            context=context,
            reporter=self._reporter,
            outcome=outcome,
        )
        # 완전 무상태(Stateless): 항상 빈 messages에서 system + 단일 user 컨텍스트로 시작
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": OPS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    context.to_prompt_payload(), ensure_ascii=False, indent=2
                ),
            },
        ]

        try:
            for _ in range(self._max_tool_rounds):
                assistant_msg = self._backend.chat(
                    messages=messages,
                    tools=OPS_TOOL_DEFINITIONS,
                )
                messages.append(assistant_msg)
                tool_calls = assistant_msg.get("tool_calls") or []
                if not tool_calls:
                    outcome.summary = str(assistant_msg.get("content") or "").strip()
                    break

                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    fn_args = fn.get("arguments") or {}
                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except json.JSONDecodeError:
                            fn_args = {}
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                    tool_result = executor.execute(fn_name, fn_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": fn_name,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        }
                    )
        except AgentBackendUnavailableError as exc:
            logger.warning("AI Supervisor 호출 실패(Fail-Safe 전환): %s", exc)
            return self._apply_deterministic_fallback(context, outcome, str(exc))

        # 회색 지대인데 LLM이 판정 도구를 호출하지 않고 종료한 경우 안전 폴백
        if context.event_type == "gray_zone" and outcome.promotion_decision is None:
            return self._apply_deterministic_fallback(
                context, outcome, "gray_zone 판정 도구 미호출"
            )

        # 리포트/에스컬레이션 기록이 없으면 결정론적 로컬 리포트 보완 저장
        if not outcome.reports:
            report = self._reporter.publish_report(
                title=f"[MLOps] {context.event_type} 운영 요약",
                markdown_body=outcome.summary
                or _build_deterministic_report_body(context),
                labels=["area:ops"],
                create_github_issue=False,
            )
            outcome.reports.append(report)

        self._record_incident_log_if_needed(context, outcome)
        return outcome
