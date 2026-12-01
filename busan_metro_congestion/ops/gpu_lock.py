"""GPU 학습 락(`artifacts/.gpu.lock`) 및 Ollama VRAM 언로드 프로토콜 모듈.

대외 AUI 서비스(`busan_metro_congestion/api/aui.py`)와 GPU 정기 학습 간의
VRAM 경합을 차단하기 위해 파일 기반 상호 배제 락과 `keep_alive: 0` 언로드를 수행한다.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from busan_metro_congestion.config import ARTIFACTS_DIR

logger = logging.getLogger("ops_gpu_lock")

DEFAULT_GPU_LOCK_PATH = ARTIFACTS_DIR / ".gpu.lock"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:12b"
DEFAULT_LOCK_TTL_SECONDS = 7200


class GpuLockError(RuntimeError):
    """활성 GPU 학습 락이 이미 점유되어 획득에 실패한 경우 발생."""


def resolve_gpu_lock_path(lock_path: Path | str | None = None) -> Path:
    """환경변수 또는 기본 경로 기준으로 GPU 락 파일 경로를 반환한다."""
    if lock_path is not None:
        return Path(lock_path)
    env_lock = os.getenv("BUSAN_METRO_GPU_LOCK_PATH", "").strip()
    if env_lock:
        return Path(env_lock)
    return DEFAULT_GPU_LOCK_PATH


def unload_ollama_model(
    *,
    base_url: str | None = None,
    model_name: str | None = None,
    timeout_seconds: float = 15.0,
    http_post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Ollama `/api/chat`에 `keep_alive: 0` 빈 요청을 보내 VRAM 모델을 즉시 언로드한다."""
    eff_base = (
        base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
    ).rstrip("/")
    eff_model = (
        model_name
        or os.getenv("OPS_OLLAMA_MODEL")
        or os.getenv("AUI_OLLAMA_MODEL")
        or DEFAULT_OLLAMA_MODEL
    )
    post_fn = http_post or requests.post
    url = f"{eff_base}/api/chat"
    payload: dict[str, Any] = {
        "model": eff_model,
        "keep_alive": 0,
        "stream": False,
        "messages": [],
    }
    try:
        resp = post_fn(url, json=payload, timeout=timeout_seconds)
        resp.raise_for_status()
        logger.info("Ollama VRAM 언로드 완료: model=%s", eff_model)
        return {"ok": True, "model": eff_model, "base_url": eff_base, "error": None}
    except Exception as exc:
        logger.warning("Ollama VRAM 언로드 스킵/실패(비치명적): %s", exc)
        return {
            "ok": False,
            "model": eff_model,
            "base_url": eff_base,
            "error": str(exc),
        }


def read_gpu_lock_metadata(lock_path: Path | str) -> dict[str, Any] | None:
    """락 파일에 기록된 JSON 메타데이터를 읽는다(비어 있거나 비JSON이면 빈 dict)."""
    target = Path(lock_path)
    if not target.exists():
        return None
    try:
        raw = target.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError):
        return {}


def is_gpu_lock_stale(
    metadata: dict[str, Any] | None,
    *,
    now_utc: datetime | None = None,
) -> bool:
    """락 메타데이터의 `expires_at`이 현재 UTC 시각을 지났는지 판별한다."""
    if not metadata:
        return False
    expires_raw = metadata.get("expires_at")
    if not isinstance(expires_raw, str) or not expires_raw.strip():
        return False
    try:
        expires_at = datetime.fromisoformat(expires_raw)
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    now = now_utc or datetime.now(timezone.utc)
    return now >= expires_at


def force_release_gpu_lock(lock_path: Path | str | None = None) -> bool:
    """수동 복구 또는 CI `if: always()` 정리용으로 GPU 락 파일을 제거한다."""
    target = resolve_gpu_lock_path(lock_path)
    try:
        target.unlink()
        logger.info("GPU 락 파일 강제 해제 완료: %s", target)
        return True
    except FileNotFoundError:
        return False


class GpuTrainingLock:
    """원자적 `O_EXCL` GPU 학습 락 및 전후 Ollama VRAM 언로드 컨텍스트 매니저."""

    def __init__(
        self,
        lock_path: Path | str | None = None,
        *,
        owner: str = "ops_orchestrator",
        ttl_seconds: int = DEFAULT_LOCK_TTL_SECONDS,
        unload_ollama_on_enter: bool = True,
        unload_ollama_on_exit: bool = True,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        http_post: Callable[..., Any] | None = None,
        now_provider: Callable[[], datetime] | None = None,
    ) -> None:
        self.lock_path = resolve_gpu_lock_path(lock_path)
        self.owner = owner
        self.ttl_seconds = max(int(ttl_seconds), 60)
        self.unload_ollama_on_enter = unload_ollama_on_enter
        self.unload_ollama_on_exit = unload_ollama_on_exit
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self._http_post = http_post
        self._now_provider = now_provider or (lambda: datetime.now(timezone.utc))
        self.run_id = uuid.uuid4().hex
        self.acquired = False
        self.enter_unload_result: dict[str, Any] | None = None
        self.exit_unload_result: dict[str, Any] | None = None

    def acquire(self) -> dict[str, Any]:
        """`O_CREAT | O_EXCL`로 락을 원자 획득하고 필요 시 Ollama VRAM을 언로드한다."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        now = self._now_provider()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        payload: dict[str, Any] = {
            "pid": os.getpid(),
            "run_id": self.run_id,
            "owner": self.owner,
            "host": socket.gethostname(),
            "acquired_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=self.ttl_seconds)).isoformat(),
        }
        encoded = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")

        for attempt in range(2):
            try:
                fd = os.open(
                    str(self.lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o644,
                )
                try:
                    os.write(fd, encoded)
                finally:
                    os.close(fd)
                self.acquired = True
                logger.info(
                    "GPU 학습 락 획득 완료: %s (run_id=%s)",
                    self.lock_path,
                    self.run_id,
                )
                break
            except FileExistsError as exc:
                existing = read_gpu_lock_metadata(self.lock_path)
                if attempt == 0 and is_gpu_lock_stale(existing, now_utc=now):
                    logger.warning(
                        "만료된 스테일 GPU 락을 감지해 정리 후 재시도합니다: %s",
                        existing,
                    )
                    self.lock_path.unlink(missing_ok=True)
                    continue
                raise GpuLockError(
                    f"GPU 학습 락이 이미 점유되어 있습니다: {self.lock_path} ({existing})"
                ) from exc

        if self.unload_ollama_on_enter:
            self.enter_unload_result = unload_ollama_model(
                base_url=self.ollama_base_url,
                model_name=self.ollama_model,
                http_post=self._http_post,
            )
        return payload

    def release(self) -> bool:
        """필요 시 Ollama VRAM을 언로드하고 자신이 점유한 GPU 락을 안전하게 해제한다."""
        if self.unload_ollama_on_exit:
            self.exit_unload_result = unload_ollama_model(
                base_url=self.ollama_base_url,
                model_name=self.ollama_model,
                http_post=self._http_post,
            )
        if not self.acquired:
            return False
        released = False
        try:
            existing = read_gpu_lock_metadata(self.lock_path)
            if existing is None or existing.get("run_id") in (None, self.run_id):
                self.lock_path.unlink(missing_ok=True)
                released = True
                logger.info(
                    "GPU 학습 락 해제 완료: %s (run_id=%s)",
                    self.lock_path,
                    self.run_id,
                )
        finally:
            self.acquired = False
        return released

    def __enter__(self) -> GpuTrainingLock:
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
