"""클라이언트 IP별 슬라이딩 윈도 요청 제한 (자연어 AUI의 로컬 GPU 독점 방지)."""

from __future__ import annotations

import ipaddress
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable

DEFAULT_MAX_TRACKED_CLIENTS = 10_000

IpNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


def parse_exempt_networks(entries: Iterable[str]) -> list[IpNetwork]:
    """IP 또는 CIDR 목록을 네트워크로 변환한다. 형식이 틀리면 기동 시점에 ValueError."""
    networks: list[IpNetwork] = []
    for raw in entries:
        entry = raw.strip()
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError as exc:
            raise ValueError(
                f"요청 제한 예외 IP/CIDR 형식이 올바르지 않습니다: {entry!r}"
            ) from exc
    return networks


class SlidingWindowRateLimiter:
    """`window_seconds` 동안 키(클라이언트 IP)별 최대 `limit`회까지 허용한다.

    `limit`이 0 이하면 제한하지 않는다. `exempt_networks`에 속한 IP(예: 발표용 기기의
    Tailscale IP)는 제한 없이 허용하며 기록도 남기지 않는다.
    """

    def __init__(
        self,
        *,
        limit: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        max_tracked_clients: int = DEFAULT_MAX_TRACKED_CLIENTS,
        exempt_networks: Iterable[IpNetwork] = (),
    ) -> None:
        self.limit = int(limit)
        self.exempt_networks = tuple(exempt_networks)
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._max_tracked = max_tracked_clients
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_seconds
        stale = [key for key, hits in self._hits.items() if hits[-1] <= cutoff]
        for key in stale:
            del self._hits[key]
        if len(self._hits) > self._max_tracked:
            oldest = sorted(self._hits.items(), key=lambda item: item[1][-1])
            for key, _ in oldest[: len(self._hits) - self._max_tracked]:
                del self._hits[key]

    def is_exempt(self, key: str) -> bool:
        if not self.exempt_networks:
            return False
        try:
            address = ipaddress.ip_address(key)
        except ValueError:
            return False
        return any(address in network for network in self.exempt_networks)

    def acquire(self, key: str) -> int | None:
        """허용되면 `None`, 초과면 다시 시도할 수 있을 때까지의 초(올림)를 돌려준다."""
        if self.limit <= 0 or self.is_exempt(key):
            return None
        now = self._clock()
        with self._lock:
            hits = self._hits.get(key)
            if hits is not None:
                cutoff = now - self.window_seconds
                while hits and hits[0] <= cutoff:
                    hits.popleft()
            if hits and len(hits) >= self.limit:
                return max(1, math.ceil(hits[0] + self.window_seconds - now))
            if hits is None:
                hits = deque()
                self._hits[key] = hits
            hits.append(now)
            if len(self._hits) > self._max_tracked:
                self._prune_locked(now)
            return None
