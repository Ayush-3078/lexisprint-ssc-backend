"""Circuit breaker, per-model cooldown, token-bucket RPM limiter, and DB daily caps."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from django.conf import settings
from django.db.models import Sum
from django.utils import timezone

from llm_gateway.models import LLMProviderUsageLog
from llm_gateway.types import RateLimited


@dataclass
class _BucketState:
    tokens: float
    last_refill: float


class TokenBucketLimiter:
    """In-process per-provider RPM token bucket.

    Single-process assumption: tokens are tracked in memory for this Python process. Suitable for
    single-worker/management-command pipelines in Phase 1; multi-worker deployments should swap
    to a shared Redis-backed rate limiter.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_wait_s: float = 2.0,
    ) -> None:
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._max_wait_s = max_wait_s
        self._lock = threading.Lock()
        self._buckets: dict[str, _BucketState] = {}

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def acquire(self, provider: str, rpm: int, *, wait: bool = True) -> None:
        if rpm <= 0:
            raise RateLimited(
                f"Provider '{provider}' RPM limit is {rpm} (disabled for requests).",
                retry_after=60.0,
                provider=provider,
            )
        refill_per_sec = float(rpm) / 60.0
        capacity = float(rpm)
        wait_needed = 0.0

        with self._lock:
            now = self._clock()
            state = self._buckets.get(provider)
            if state is None:
                state = _BucketState(tokens=capacity, last_refill=now)
                self._buckets[provider] = state
            elapsed = max(0.0, now - state.last_refill)
            state.tokens = min(capacity, state.tokens + elapsed * refill_per_sec)
            state.last_refill = now

            if state.tokens >= 1.0:
                state.tokens -= 1.0
                return

            needed = 1.0 - state.tokens
            wait_needed = needed / refill_per_sec
            if not wait or wait_needed > self._max_wait_s:
                raise RateLimited(
                    f"Local RPM limit reached for provider '{provider}'; wait {wait_needed:.2f}s.",
                    retry_after=wait_needed,
                    provider=provider,
                )
            state.tokens = 0.0
            state.last_refill = now + wait_needed

        if wait_needed > 0:
            self._sleep_fn(wait_needed)


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    open_until: float | None = None
    half_open_probe_in_flight: bool = False


class CircuitBreakerRegistry:
    """Thread-safe per-provider circuit breaker with half-open probe."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._circuits: dict[str, _CircuitState] = {}

    def reset(self) -> None:
        with self._lock:
            self._circuits.clear()

    def allow_request(self, provider: str) -> bool:
        with self._lock:
            state = self._circuits.get(provider)
            if state is None or state.open_until is None:
                return True
            now = self._clock()
            if now < state.open_until:
                return False
            if state.half_open_probe_in_flight:
                return False
            state.half_open_probe_in_flight = True
            return True

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._circuits[provider] = _CircuitState()

    def record_failure(
        self,
        provider: str,
        *,
        immediate_open: bool = False,
        failure_threshold: int | None = None,
        open_seconds: float | None = None,
    ) -> None:
        threshold = (
            failure_threshold
            if failure_threshold is not None
            else int(getattr(settings, "LLM_CIRCUIT_FAILURE_THRESHOLD", 5))
        )
        cooldown = (
            open_seconds
            if open_seconds is not None
            else float(getattr(settings, "LLM_CIRCUIT_OPEN_SECONDS", 60))
        )
        with self._lock:
            state = self._circuits.setdefault(provider, _CircuitState())
            state.half_open_probe_in_flight = False
            if state.open_until is not None and self._clock() >= state.open_until:
                # Half-open probe failed: re-open immediately
                state.open_until = self._clock() + cooldown
                state.consecutive_failures = threshold
                return
            state.consecutive_failures += 1
            if immediate_open or state.consecutive_failures >= threshold:
                state.open_until = self._clock() + cooldown

    def is_open(self, provider: str) -> bool:
        with self._lock:
            state = self._circuits.get(provider)
            if state is None or state.open_until is None:
                return False
            return self._clock() < state.open_until


class ModelCooldownRegistry:
    """Tracks temporary unavailability per (provider, model) after ModelNotFound."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._until: dict[tuple[str, str], float] = {}

    def reset(self) -> None:
        with self._lock:
            self._until.clear()

    def mark_unavailable(self, provider: str, model: str, cooldown_s: float | None = None) -> None:
        ttl = (
            cooldown_s
            if cooldown_s is not None
            else float(getattr(settings, "LLM_MODEL_UNAVAILABLE_COOLDOWN_S", 300))
        )
        with self._lock:
            self._until[(provider, model)] = self._clock() + ttl

    def is_unavailable(self, provider: str, model: str) -> bool:
        key = (provider, model)
        with self._lock:
            until = self._until.get(key)
            if until is None:
                return False
            if self._clock() >= until:
                del self._until[key]
                return False
            return True


def check_daily_budget() -> tuple[int, int]:
    """Verify DB-backed daily request and token caps have not been reached."""
    req_cap = int(getattr(settings, "LLM_DAILY_REQUEST_CAP", 200))
    tok_cap = int(getattr(settings, "LLM_DAILY_TOKEN_CAP", 500000))
    today = timezone.localdate()

    qs = LLMProviderUsageLog.objects.filter(created_at__date=today)
    used_requests = qs.count()
    agg = qs.aggregate(in_sum=Sum("input_tokens"), out_sum=Sum("output_tokens"))
    used_tokens = int(agg.get("in_sum") or 0) + int(agg.get("out_sum") or 0)

    if req_cap > 0 and used_requests >= req_cap:
        raise RateLimited(
            f"Daily LLM request cap reached ({used_requests}/{req_cap}).",
            retry_after=3600.0,
            provider="daily_cap",
        )
    if tok_cap > 0 and used_tokens >= tok_cap:
        raise RateLimited(
            f"Daily LLM token cap reached ({used_tokens}/{tok_cap}).",
            retry_after=3600.0,
            provider="daily_cap",
        )
    return used_requests, used_tokens
