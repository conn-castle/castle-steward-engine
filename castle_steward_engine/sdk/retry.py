"""Public interruptible backoff and retry scoping for external operations."""

from __future__ import annotations

import contextlib
import errno
import http.client
import logging
import re
import socket
import ssl
import time
import urllib.error
from collections.abc import Callable, Iterator
from contextvars import ContextVar

from castle_steward_engine.errors import TransientExternalError
from castle_steward_engine.sdk.job import ExecutionControl

DEFAULT_ATTEMPTS = 17
_current_control: ContextVar[ExecutionControl | None] = ContextVar(
    "external_retry_control", default=None
)
_stop_check: ContextVar[Callable[[], None] | None] = ContextVar("external_retry_stop", default=None)
_attempt_limit: ContextVar[int] = ContextVar(
    "external_retry_attempt_limit", default=DEFAULT_ATTEMPTS
)
_deadline: ContextVar[float] = ContextVar("external_retry_deadline", default=float("inf"))
logger = logging.getLogger(__name__)
_RATE_LIMIT = re.compile(
    r"\b(?:rate[- ]limit(?:s)? (?:exceeded|reached)|exceeded [^.\n]*rate[- ]limit|"
    r"secondary rate[- ]limit|rate[_ -]limited)\b",
    re.IGNORECASE,
)

__all__ = [
    "DEFAULT_ATTEMPTS",
    "TransientExternalError",
    "current_deadline",
    "interruptible_sleep",
    "is_rate_limit",
    "is_transient_http",
    "is_transient_network_error",
    "remaining_seconds",
    "retry_external",
    "scope",
]


def is_rate_limit(message: str) -> bool:
    return _RATE_LIMIT.search(message) is not None


def is_transient_http(status: int, *, rate_limited: bool = False) -> bool:
    return status in (429, 500, 502, 503, 504) or (status == 403 and rate_limited)


def is_transient_network_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.URLError):
        return isinstance(exc.reason, BaseException) and is_transient_network_error(exc.reason)
    if isinstance(exc, socket.gaierror):
        return exc.errno in (socket.EAI_AGAIN, socket.EAI_NONAME)
    if isinstance(
        exc,
        (ConnectionError, TimeoutError, EOFError, ssl.SSLEOFError, http.client.IncompleteRead),
    ):
        return True
    return isinstance(exc, OSError) and exc.errno in (
        errno.EHOSTUNREACH,
        errno.ENETRESET,
        errno.ENETUNREACH,
    )


def current_deadline() -> float:
    """Return the active monotonic retry deadline (`inf` when unbounded)."""
    return _deadline.get()


def remaining_seconds(cap: float | None = None) -> float:
    """Return non-negative seconds remaining before the active retry deadline."""
    remaining = max(0.0, current_deadline() - time.monotonic())
    return remaining if cap is None else min(cap, remaining)


@contextlib.contextmanager
def scope(
    *,
    stop_check: Callable[[], None] | None = None,
    max_attempts: int | None = None,
    deadline: float | None = None,
    timeout: float | None = None,
) -> Iterator[None]:
    """Scope retries to a stop callback, attempt cap, and monotonic deadline or timeout.

    Nested scopes inherit the callback unless replaced and can only tighten limits.
    """
    if deadline is not None and timeout is not None:
        raise ValueError("Pass either deadline or timeout, not both")
    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    with contextlib.ExitStack() as stack:
        if stop_check is not None:
            stack.enter_context(_stop_check.set(stop_check))
        if max_attempts is not None:
            stack.enter_context(_attempt_limit.set(min(_attempt_limit.get(), max_attempts)))
        if timeout is not None:
            deadline = time.monotonic() + timeout
        if deadline is not None:
            stack.enter_context(_deadline.set(min(current_deadline(), deadline)))
        yield


def interruptible_sleep(delay: float, check_stop: Callable[[], None] | None = None) -> None:
    stop = check_stop or _stop_check.get()
    if stop is None:
        time.sleep(delay)
        return
    deadline = time.monotonic() + delay
    while True:
        stop()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.2))


def _report_retry(
    control: ExecutionControl | None, operation: str, attempt: int, wait: float
) -> None:
    message = f"Temporary failure in {operation}. Retrying in {wait:g}s."
    if control is None:
        logger.warning("%s", message)
    else:
        control.warn(
            "external_retry",
            message,
            details={"operation": operation, "attempt": attempt, "delay_seconds": wait},
        )


def retry_external[T](
    operation: str,
    run: Callable[[], T],
    *,
    check_stop: Callable[[], None] | None = None,
    reconcile: Callable[[], T | None] | None = None,
    attempts: int = DEFAULT_ATTEMPTS,
    initial_delay: float = 5.0,
    max_delay: float = 600.0,
) -> T:
    """Retry transient failures, optionally checking a write's outcome before replay."""
    control = _current_control.get()
    check_stop = (
        check_stop or _stop_check.get() or (control.check_stop if control is not None else None)
    )
    attempts = min(attempts, _attempt_limit.get())
    delay = min(initial_delay, max_delay)
    pending_reconciliation = False
    for attempt in range(1, attempts + 1):
        if check_stop is not None:
            check_stop()
        try:
            if pending_reconciliation and reconcile is not None:
                with scope(max_attempts=1):
                    result = reconcile()
                if result is not None:
                    return result
                pending_reconciliation = False
            return run()
        except TransientExternalError as exc:
            remaining = remaining_seconds()
            if remaining <= 0:
                raise
            if attempt == attempts:
                if not pending_reconciliation and reconcile is not None:
                    with scope(max_attempts=1):
                        result = reconcile()
                    if result is not None:
                        return result
                raise
            pending_reconciliation = reconcile is not None
            wait = min(max(delay, exc.retry_after), remaining)
            _report_retry(control, operation, attempt + 1, wait)
            interruptible_sleep(wait, check_stop)
            if time.monotonic() >= current_deadline():
                raise
            delay = min(delay * 2, max_delay)
    raise ValueError("attempts must be positive")
