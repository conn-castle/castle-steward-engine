"""Interruptible backoff for external operations."""

from __future__ import annotations

import errno
import http.client
import re
import socket
import ssl
import time
import urllib.error
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from castle_steward_engine.errors import TransientExternalError
from castle_steward_engine.workflow import JobInfo

_STOP_CHECK_INTERVAL = 0.2
_DEFAULT_ATTEMPTS = 17
_AGENT_CHECK_JOB: ContextVar[JobInfo | None] = ContextVar("agent_check_job", default=None)
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_NETWORK_ERRNOS = frozenset(
    {
        errno.ECONNABORTED,
        errno.ECONNREFUSED,
        errno.ECONNRESET,
        errno.EHOSTUNREACH,
        errno.ENETRESET,
        errno.ENETUNREACH,
        errno.EPIPE,
        errno.ETIMEDOUT,
    }
)
_RATE_LIMIT = re.compile(
    r"\b(?:rate[- ]limit(?:s)? (?:exceeded|reached)|exceeded [^.\n]*rate[- ]limit|"
    r"secondary rate[- ]limit|rate[_ -]limited)\b",
    re.IGNORECASE,
)


def is_rate_limit(message: str) -> bool:
    return _RATE_LIMIT.search(message) is not None


def is_transient_http(status: int, *, rate_limited: bool = False) -> bool:
    return status in _TRANSIENT_HTTP_STATUSES or (status == 403 and rate_limited)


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
    return isinstance(exc, OSError) and exc.errno in _NETWORK_ERRNOS


@contextmanager
def agent_check_job(job: JobInfo) -> Iterator[None]:
    """Supply runner callbacks to live checks without changing the role check signature."""
    token = _AGENT_CHECK_JOB.set(job)
    try:
        yield
    finally:
        _AGENT_CHECK_JOB.reset(token)


def current_agent_check_job() -> JobInfo | None:
    return _AGENT_CHECK_JOB.get()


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
        time.sleep(min(remaining, _STOP_CHECK_INTERVAL))


def retry_external[T](
    run: Callable[[], T],
    *,
    check_stop: Callable[[], None] | None = None,
    on_retry: Callable[[int, float], None] | None = None,
    reconcile: Callable[[], T | None] | None = None,
    attempts: int = _DEFAULT_ATTEMPTS,
    initial_delay: float = 5.0,
    max_delay: float = 600.0,
) -> T:
    """Retry transient failures, optionally checking a write's outcome before replay."""
    if attempts < 1 or min(initial_delay, max_delay) < 0:
        raise ValueError("Retry requires at least one attempt and non-negative delays")
    delay = min(initial_delay, max_delay)
    for attempt in range(1, attempts + 1):
        if check_stop is not None:
            check_stop()
        try:
            return run()
        except TransientExternalError:
            last_attempt = attempt == attempts
            if not last_attempt:
                if on_retry is not None:
                    on_retry(attempt + 1, delay)
                interruptible_sleep(delay, check_stop)
                delay = min(delay * 2, max_delay)
            if reconcile is not None and (result := reconcile()) is not None:
                return result
            if last_attempt:
                raise
    raise AssertionError("Retry loop exhausted without returning or raising")
