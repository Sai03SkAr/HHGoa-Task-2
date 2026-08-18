"""Retry and circuit-breaker primitives (requirement #5).

Latency-aware by design: a retry policy that ignores the deadline turns a 200ms
budget into a 3-second stall. `Retry` therefore takes a deadline and refuses to
start an attempt it cannot finish in time.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")


class CircuitOpenError(RuntimeError):
    """Raised when a breaker is open and the call is rejected without trying."""


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_ms: float = 20.0
    max_delay_ms: float = 200.0
    jitter: bool = True
    retry_on: tuple[type[BaseException], ...] = (Exception,)

    def delay_for(self, attempt: int) -> float:
        """Exponential backoff with full jitter, in milliseconds."""
        d = min(self.base_delay_ms * (2 ** max(0, attempt - 1)), self.max_delay_ms)
        return random.uniform(0, d) if self.jitter else d


def call_with_retry(
    fn: Callable[[], T],
    policy: RetryPolicy | None = None,
    deadline_ms: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException], None] | None = None,
) -> T:
    policy = policy or RetryPolicy()
    started = time.perf_counter()
    last: BaseException | None = None

    for attempt in range(1, policy.max_attempts + 1):
        if deadline_ms is not None:
            elapsed = (time.perf_counter() - started) * 1000
            if elapsed >= deadline_ms:
                break
        try:
            return fn()
        except policy.retry_on as e:
            last = e
            if on_retry:
                on_retry(attempt, e)
            if attempt >= policy.max_attempts:
                break
            delay = policy.delay_for(attempt)
            if deadline_ms is not None:
                remaining = deadline_ms - (time.perf_counter() - started) * 1000
                # Don't sleep into the deadline for an attempt we can't afford.
                if remaining <= delay:
                    break
            sleep(delay / 1000.0)
    raise last if last else RuntimeError("retry failed without an exception")


@dataclass
class CircuitBreaker:
    """Fail fast when a provider is already known to be down.

    Without this, a dead provider costs every request its full timeout before the
    fallback runs, which is exactly when latency percentiles explode.
    """

    failure_threshold: int = 3
    recovery_time_s: float = 10.0
    name: str = "breaker"
    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if (time.time() - self._opened_at) >= self.recovery_time_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        return self.state in ("closed", "half_open")

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = time.time()

    def call(self, fn: Callable[[], T]) -> T:
        if not self.allow():
            raise CircuitOpenError(f"circuit '{self.name}' is open")
        try:
            out = fn()
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return out


def first_working(
    candidates: Iterable[tuple[str, Callable[[], T]]],
    breakers: dict[str, CircuitBreaker] | None = None,
    on_error: Callable[[str, BaseException], None] | None = None,
) -> tuple[str, T]:
    """Try providers in order, returning the first success and its name.

    This is the fallback chain: Groq -> Cerebras -> local extractive. A request
    never returns a hard error while any tier is still alive.
    """
    errors: list[str] = []
    for name, fn in candidates:
        breaker = (breakers or {}).get(name)
        try:
            return name, (breaker.call(fn) if breaker else fn())
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}")
            if on_error:
                on_error(name, e)
    raise RuntimeError(f"all providers failed -> {'; '.join(errors)}")
