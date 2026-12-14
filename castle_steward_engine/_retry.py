"""Interruptible backoff for external operations."""

from __future__ import annotations

import errno
import http.client
import logging
import re
import socket
import ssl
import time
import urllib.error
from collections.abc import Callable
from contextvars import ContextVar

from castle_steward_engine.errors import TransientExternalError
from castle_steward_engine.workflow import JobInfo

DEFAULT_ATTEMPTS = 17
current_job: ContextVar[JobInfo | None] = ContextVar("external_retry_job", default=None)
stop_check: ContextVar[Callable[[], None] | None] = ContextVar("external_retry_stop", default=None)
attempt_limit: ContextVar[int] = ContextVar(
    "external_retry_attempt_limit", default=DEFAULT_ATTEMPTS
)
deadline: ContextVar[float] = ContextVar("external_retry_deadline", default=float("inf"))
logger = logging.getLogger(__name__)
_RATE_LIMIT = re.compile(
    r"\b(?:rate[- ]limit(?:s)? (?:exceeded|reached)|exceeded [^.\n]*rate[- ]limit|"
    r"secondary rate[- ]limit|rate[_ -]limited)\b",
    re.IGNORECASE,
)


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


def interruptible_sleep(delay: float, check_stop: Callable[[], None] | None) -> None:
    if check_stop is None:
        time.sleep(delay)
        return
    deadline = time.monotonic() + delay
    while True:
        check_stop()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.2))


def _report_retry(job: JobInfo | None, operation: str, attempt: int, wait: float) -> None:
    message = f"Temporary failure in {operation}. Retrying in {wait:g}s."
    if job is None:
        logger.warning("%s", message)
    else:
        job.warn(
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
    job = current_job.get()
    check_stop = check_stop or stop_check.get() or (job.check_stop if job is not None else None)
    attempts = min(attempts, attempt_limit.get())
    delay = min(initial_delay, max_delay)
    pending_reconciliation = False
    for attempt in range(1, attempts + 1):
        if check_stop is not None:
            check_stop()
        try:
            if pending_reconciliation and reconcile is not None:
                with attempt_limit.set(1):
                    result = reconcile()
                if result is not None:
                    return result
                pending_reconciliation = False
            return run()
        except TransientExternalError as exc:
            remaining = deadline.get() - time.monotonic()
            if remaining <= 0:
                raise
            if attempt == attempts:
                if not pending_reconciliation and reconcile is not None:
                    with attempt_limit.set(1):
                        result = reconcile()
                    if result is not None:
                        return result
                raise
            pending_reconciliation = reconcile is not None
            wait = min(max(delay, exc.retry_after), remaining)
            _report_retry(job, operation, attempt + 1, wait)
            interruptible_sleep(wait, check_stop)
            if time.monotonic() >= deadline.get():
                raise
            delay = min(delay * 2, max_delay)
    raise ValueError("attempts must be positive")
