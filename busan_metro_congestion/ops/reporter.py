"""운영 리포트, 구조화 자연어 장애 로그 및 알림 채널 발행 모듈.

모든 운영 리포트와 장애·규격 외 오류 기록은 로컬 아티팩트(`artifacts/ops/reports/`,
`agent_incident.log`, `agent_incidents.jsonl`)에 영속화되며, 설정에 따라
GitHub Issues REST API 및 교체 가능한 `NotificationChannel`(사내 Webhook 등)로 전달한다.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import requests

from busan_metro_congestion.config import ARTIFACTS_DIR

logger = logging.getLogger("ops_reporter")

DEFAULT_REPORTS_DIR = ARTIFACTS_DIR / "ops" / "reports"
DEFAULT_INCIDENT_LOG_PATH = ARTIFACTS_DIR / "ops" / "agent_incident.log"
DEFAULT_INCIDENT_JSONL_PATH = ARTIFACTS_DIR / "ops" / "agent_incidents.jsonl"
GITHUB_API_BASE = "https://api.github.com"
_SLUG_RE = re.compile(r"[^a-zA-Z0-9가-힣_-]+")
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(
            r"((?:serviceKey|PUBLIC_DATA_PORTAL_KEY|GITHUB_TOKEN|OPS_NOTIFY_WEBHOOK_TOKEN|api_key)\s*[=:]\s*)[^\s&\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]+\b"), "[REDACTED]"),
)


def redact_secrets(text: str) -> str:
    """로그·알림 및 AI 프롬프트에 API 키·인증 토큰이 노출되지 않도록 마스킹한다."""
    masked = text
    for env_key in (
        "PUBLIC_DATA_PORTAL_KEY",
        "GITHUB_TOKEN",
        "OPS_NOTIFY_WEBHOOK_TOKEN",
        "OPS_NOTIFY_WEBHOOK_URL",
    ):
        secret_val = os.getenv(env_key, "").strip()
        if secret_val and len(secret_val) >= 6:
            masked = masked.replace(secret_val, "[REDACTED]")
    for pattern, repl in _SECRET_PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked


class NotificationChannel(Protocol):
    """사내 알림 서비스(Webhook·Slack·Teams 등) 연동을 위한 교체 가능한 채널 프로토콜."""

    channel_name: str

    def notify(self, event: dict[str, Any]) -> dict[str, Any]:
        """구조화 장애·운영 이벤트를 외부 알림 채널로 전송하고 결과를 반환한다."""


class WebhookNotificationChannel:
    """범용 JSON POST 기반 사내 알림 Webhook 채널 (`OPS_NOTIFY_WEBHOOK_URL`)."""

    channel_name = "webhook"

    def __init__(
        self,
        *,
        webhook_url: str | None = None,
        bearer_token: str | None = None,
        timeout_seconds: float = 10.0,
        http_post: Callable[..., Any] | None = None,
    ) -> None:
        self.webhook_url = (
            webhook_url
            if webhook_url is not None
            else os.getenv("OPS_NOTIFY_WEBHOOK_URL", "").strip()
        )
        self._bearer_token = (
            bearer_token
            if bearer_token is not None
            else os.getenv("OPS_NOTIFY_WEBHOOK_TOKEN", "").strip()
        )
        self.timeout_seconds = float(timeout_seconds)
        self._http_post = http_post or requests.post

    @property
    def enabled(self) -> bool:
        return bool(self.webhook_url)

    def notify(self, event: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {
                "channel": self.channel_name,
                "sent": False,
                "skipped": True,
                "error": None,
            }

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._bearer_token:
            headers["Authorization"] = f"Bearer {self._bearer_token}"

        def _scrub(val: str) -> str:
            out = redact_secrets(val)
            if self._bearer_token and len(self._bearer_token) >= 6:
                out = out.replace(self._bearer_token, "[REDACTED]")
            if self.webhook_url and len(self.webhook_url) >= 8:
                out = out.replace(self.webhook_url, "[REDACTED]")
            return out

        payload: dict[str, Any] = {
            "service": "busan-metro-congestion",
            "timestamp": event.get("timestamp"),
            "event_type": event.get("event_type"),
            "severity": event.get("severity"),
            "stage": event.get("stage"),
            "error_type": event.get("error_type"),
            "narrative": _scrub(str(event.get("narrative") or "")),
            "error_summary": _scrub(str(event.get("error_summary") or "")) or None,
            "suggested_actions": [
                _scrub(str(a)) for a in (event.get("suggested_actions") or [])
            ],
            "report_path": event.get("report_path"),
            "incident_log_path": event.get("incident_log_path"),
        }
        try:
            resp = self._http_post(
                self.webhook_url,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            logger.info(
                "Webhook 알림 전송 완료: event=%s, severity=%s",
                payload["event_type"],
                payload["severity"],
            )
            return {
                "channel": self.channel_name,
                "sent": True,
                "skipped": False,
                "status_code": getattr(resp, "status_code", 200),
                "error": None,
            }
        except Exception as exc:
            err_msg = _scrub(str(exc))
            logger.warning("Webhook 알림 전송 실패(비치명적): %s", err_msg)
            return {
                "channel": self.channel_name,
                "sent": False,
                "skipped": False,
                "error": err_msg,
            }


def _slugify(text: str, max_len: int = 48) -> str:
    cleaned = _SLUG_RE.sub("_", text.strip()).strip("_")
    return (cleaned[:max_len] or "ops_report").lower()


def _atomic_write_text(content: str, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent,
        prefix=f".{target_path.stem}_",
        suffix=f".tmp{target_path.suffix}",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


class OpsReporter:
    """로컬 Markdown·JSONL 장애 로그 저장, GitHub Issue 발행 및 외부 알림 디스패처."""

    def __init__(
        self,
        *,
        reports_dir: Path | str | None = None,
        incident_log_path: Path | str | None = None,
        incident_jsonl_path: Path | str | None = None,
        notification_channels: list[NotificationChannel] | None = None,
        github_token: str | None = None,
        github_repository: str | None = None,
        publish_to_github: bool = False,
        dry_run: bool = False,
        timeout_seconds: float = 20.0,
        http_post: Callable[..., Any] | None = None,
        now_provider: Callable[[], datetime] | None = None,
    ) -> None:
        self.reports_dir = (
            Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
        )
        self.incident_log_path = (
            Path(incident_log_path)
            if incident_log_path is not None
            else (self.reports_dir.parent / "agent_incident.log")
        )
        self.incident_jsonl_path = (
            Path(incident_jsonl_path)
            if incident_jsonl_path is not None
            else (self.reports_dir.parent / "agent_incidents.jsonl")
        )
        if notification_channels is not None:
            self.notification_channels: list[NotificationChannel] = list(
                notification_channels
            )
        else:
            default_webhook = WebhookNotificationChannel(http_post=http_post)
            self.notification_channels = (
                [default_webhook] if default_webhook.enabled else []
            )
        self._github_token = (
            github_token
            if github_token is not None
            else os.getenv("GITHUB_TOKEN", "").strip()
        )
        self._github_repository = (
            github_repository
            if github_repository is not None
            else os.getenv("GITHUB_REPOSITORY", "").strip()
        )
        self.publish_to_github = publish_to_github
        self.dry_run = dry_run
        self.timeout_seconds = timeout_seconds
        self._http_post = http_post or requests.post
        self._now_provider = now_provider or (lambda: datetime.now(timezone.utc))

    def publish_report(
        self,
        *,
        title: str,
        markdown_body: str,
        labels: list[str] | None = None,
        create_github_issue: bool = True,
    ) -> dict[str, Any]:
        """리포트를 로컬 Markdown으로 저장하고 조건 충족 시 GitHub Issue를 발행한다."""
        now = self._now_provider()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        ts = now.strftime("%Y%m%dT%H%M%SZ")
        safe_labels = [str(lb).strip() for lb in (labels or []) if str(lb).strip()]
        filename = f"{ts}_{_slugify(title)}.md"
        local_path = self.reports_dir / filename

        header_lines = [
            f"# {title}",
            "",
            f"- Generated At (UTC): `{now.isoformat()}`",
            f"- Labels: `{', '.join(safe_labels) if safe_labels else 'none'}`",
            "",
            "---",
            "",
        ]
        full_markdown = (
            "\n".join(header_lines) + redact_secrets(markdown_body.strip()) + "\n"
        )
        saved_path = _atomic_write_text(full_markdown, local_path)

        result: dict[str, Any] = {
            "title": title,
            "labels": safe_labels,
            "local_report_path": str(saved_path),
            "github_published": False,
            "issue_number": None,
            "issue_url": None,
            "github_error": None,
        }

        should_post = (
            create_github_issue
            and self.publish_to_github
            and not self.dry_run
            and bool(self._github_token)
            and bool(self._github_repository)
        )
        if not should_post:
            return result

        url = f"{GITHUB_API_BASE}/repos/{self._github_repository}/issues"
        headers = {
            "Authorization": f"Bearer {self._github_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        payload: dict[str, Any] = {
            "title": title,
            "body": redact_secrets(markdown_body),
        }
        if safe_labels:
            payload["labels"] = safe_labels

        try:
            resp = self._http_post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            body = resp.json() if hasattr(resp, "json") else {}
            result["github_published"] = True
            result["issue_number"] = body.get("number")
            result["issue_url"] = body.get("html_url")
            logger.info(
                "GitHub 이슈 발행 완료: #%s (%s)",
                result["issue_number"],
                result["title"],
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc))
            if self._github_token and len(self._github_token) >= 6:
                safe_err = safe_err.replace(self._github_token, "[REDACTED]")
            logger.warning("GitHub 이슈 발행 실패(로컬 리포트는 보존됨): %s", safe_err)
            result["github_error"] = safe_err

        return result

    def append_incident_log(
        self,
        *,
        event_type: str,
        narrative: str,
        severity: str = "warning",
        stage: str | None = None,
        error_type: str | None = None,
        error_summary: str | None = None,
        suggested_actions: list[str] | None = None,
        backend: str = "ollama",
        model: str = "gemma4:12b",
        used_fallback: bool = False,
        report_path: str | None = None,
        dispatch_notifications: bool = True,
    ) -> dict[str, Any]:
        """장애·규격 외 오류의 자연어 로그(`agent_incident.log`)와 구조화 JSONL(`agent_incidents.jsonl`)을 기록하고 알림 채널로 전달한다."""
        now = self._now_provider()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        self.incident_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.incident_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        mode_tag = "Fallback" if used_fallback else f"{backend}/{model}"
        safe_narrative = redact_secrets(narrative.strip())
        safe_err = redact_secrets((error_summary or "").strip())
        safe_actions = [
            redact_secrets(str(a).strip())
            for a in (suggested_actions or [])
            if str(a).strip()
        ]

        lines = [
            "=" * 80,
            (
                f"[{now.isoformat()}] [{event_type.upper()}] "
                f"severity={severity} | stage={stage or 'unknown'} | "
                f"error={error_type or 'none'} | agent={mode_tag}"
            ),
            safe_narrative,
        ]
        if safe_err:
            lines.append(f"- 원시 오류 요약: {safe_err}")
        if report_path:
            lines.append(f"- 상세 리포트: {report_path}")
        lines.append("=" * 80)
        entry = "\n".join(lines) + "\n"

        with open(self.incident_log_path, "a", encoding="utf-8") as fh:
            fh.write(entry)

        event_record: dict[str, Any] = {
            "timestamp": now.isoformat(),
            "event_type": event_type,
            "severity": severity,
            "stage": stage or "unknown",
            "error_type": error_type,
            "backend": backend,
            "model": model,
            "used_fallback": used_fallback,
            "narrative": safe_narrative,
            "error_summary": safe_err or None,
            "suggested_actions": safe_actions,
            "report_path": report_path,
            "incident_log_path": str(self.incident_log_path),
        }
        with open(self.incident_jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event_record, ensure_ascii=False) + "\n")

        notifications: list[dict[str, Any]] = []
        if dispatch_notifications and not self.dry_run:
            for channel in self.notification_channels:
                try:
                    notifications.append(channel.notify(event_record))
                except Exception as exc:
                    err_msg = redact_secrets(str(exc))
                    logger.warning(
                        "알림 채널(%s) 전송 중 예외 발생(비치명적): %s",
                        getattr(channel, "channel_name", type(channel).__name__),
                        err_msg,
                    )
                    notifications.append(
                        {
                            "channel": getattr(
                                channel, "channel_name", type(channel).__name__
                            ),
                            "sent": False,
                            "skipped": False,
                            "error": err_msg,
                        }
                    )

        logger.info(
            "AI Agent 자연어 장애 로그 기록 완료: log=%s, jsonl=%s, notifications=%d",
            self.incident_log_path,
            self.incident_jsonl_path,
            len(notifications),
        )
        return {
            "incident_log_path": str(self.incident_log_path),
            "incident_jsonl_path": str(self.incident_jsonl_path),
            "notifications": notifications,
        }
