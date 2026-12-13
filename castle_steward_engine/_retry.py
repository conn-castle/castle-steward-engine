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
    delay = min(initial_delay, max_delay)
    for attempt in range(1, attempts + 1):
        if check_stop is not None:
            check_stop()
        try:
            return run()
        except TransientExternalError:
            last_attempt = attempt == attempts
            if not last_attempt:
                message = f"Temporary failure in {operation}. Retrying in {delay:g}s."
                if job is None:
                    logger.warning("%s", message)
                else:
                    job.warn(
                        "external_retry",
                        message,
                        details={
                            "operation": operation,
                            "attempt": attempt + 1,
                            "delay_seconds": delay,
                        },
                    )
                interruptible_sleep(delay, check_stop)
                delay = min(delay * 2, max_delay)
            if reconcile is not None and (result := reconcile()) is not None:
                return result
            if last_attempt:
                raise
    raise ValueError("attempts must be positive")
