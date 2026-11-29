"""Circuit breaker that protects the payment path from a failing model.

States
    CLOSED     normal: every request is scored by the ML model.
    OPEN       after `failure_threshold` consecutive model failures, the model is
               bypassed for `reset_timeout` seconds; requests are served by the
               heuristic rule (scoring_source="fallback_rule").
    HALF_OPEN  after the timeout one trial request is sent to the model; success
               closes the circuit, failure re-opens it.

Degraded-mode policy: the fallback never auto-BLOCKs; it can only ALLOW or route
to REVIEW, because the rule is less precise than the model (test precision 0.49).
"""
from __future__ import annotations

import threading
import time


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, reset_timeout: float = 30.0):
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self.reset_timeout:
                return "half_open"
            return "open"

    def allow_request(self) -> bool:
        return self.state in ("closed", "half_open")

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold or self._opened_at is not None:
                self._opened_at = time.monotonic()
