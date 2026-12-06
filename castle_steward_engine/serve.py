"""Starlette HTTP/SSE daemon (`stew-engine serve`) backed directly by `engine.db`."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import signal
import threading
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import anyio
import uvicorn
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from castle_steward_engine.errors import EngineError
from castle_steward_engine.status import Phase
from castle_steward_engine.supervisor import Supervisor
from castle_steward_engine.waits import NonBlankStr
from castle_steward_engine.workflow import load_workflows

_SSE_REPLAY_BATCH_SIZE = 500
_SSE_PING_INTERVAL_SECONDS = 15
_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 1
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

_ERROR_NAME_TO_STATUS: dict[str, int] = {
    "JobNotFoundError": 404,
    "WorkflowNotFoundError": 404,
    "UnknownWaitError": 404,
    "JobStateError": 409,
    "JobBusyError": 409,
    "StaleWaitError": 409,
    "SupervisorBusyError": 409,
    "ValidationError": 422,
    "ValueError": 422,
    "JSONDecodeError": 422,
    "UnicodeDecodeError": 422,
}


class ServeSettings(BaseSettings):
    """Environment-backed daemon settings (`STEW_ENGINE_SERVE_*`), read only in the CLI layer."""

    model_config = SettingsConfigDict(env_prefix="STEW_ENGINE_SERVE_", extra="forbid", frozen=True)

    host: str = "127.0.0.1"
    port: int = Field(default=8420, ge=0, le=65535)
    max_runners: int = Field(default=16, ge=1)
    poll_interval_seconds: float = Field(default=0.25, gt=0)
    allowed_hosts: tuple[str, ...] = ()
    allow_non_loopback: bool = False


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow: NonBlankStr
    input: dict[str, Any]
    job_id: UUID | None = None


class ReplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: dict[str, Any]
    version: str | None = None


class _JobsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    phase: Phase | None = None
    group: str | None = None
    workflow: str | None = None
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class _WaitsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str | None = None
    workflow: str | None = None


class _JobEventsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    after_seq: int = Field(default=0, ge=0)
    limit: int = Field(default=500, ge=1, le=2000)


async def _run_blocking[T](func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    return await anyio.to_thread.run_sync(partial(func, *args, **kwargs))


def is_loopback_host(host: str) -> bool:
    """Return True iff `host` is `localhost` or a loopback IPv4/IPv6 literal."""
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    with suppress(ValueError):
        return ipaddress.ip_address(cleaned).is_loopback
    return False


def validate_bind_host(host: str, *, allow_non_loopback: bool) -> None:
    """Refuse non-loopback bind addresses unless explicitly authorized."""
    if not allow_non_loopback and not is_loopback_host(host):
        raise ValueError(
            f"Refusing to bind to non-loopback host {host!r} without --allow-non-loopback"
        )


def build_allowed_hosts(host: str, extra_hosts: Sequence[str] = ()) -> list[str]:
    """Build deduplicated TrustedHost allowlist containing loopback entries and explicit hosts."""
    cleaned = host.strip()
    bound = f"[{cleaned}]" if ":" in cleaned and not cleaned.startswith("[") else cleaned
    candidates = ["127.0.0.1", "localhost", "[::1]", bound, *(item.strip() for item in extra_hosts)]
    return list(dict.fromkeys(item for item in candidates if item))


def _status_for_exception(exc: Exception) -> tuple[int, str]:
    for cls in type(exc).__mro__:
        if cls.__name__ in _ERROR_NAME_TO_STATUS:
            return _ERROR_NAME_TO_STATUS[cls.__name__], type(exc).__name__
    return 500, type(exc).__name__


async def _handle_error(_request: Request, exc: Exception) -> Response:
    status_code, error_name = _status_for_exception(exc)
    return JSONResponse({"error": error_name, "message": str(exc)}, status_code=status_code)


class _JsonContentTypeMiddleware:
    """Reject non-JSON mutating requests with HTTP 415 as CSRF protection."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("method", "").upper() in _MUTATING_METHODS:
            headers = {key.lower(): value for key, value in scope.get("headers", ())}
            media = headers.get(b"content-type", b"").decode("latin-1").split(";", 1)[0].strip()
            if media.lower() != "application/json":
                payload = {
                    "error": "UnsupportedMediaType",
                    "message": "Mutating requests require Content-Type: application/json",
                }
                await JSONResponse(payload, status_code=415)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _initial_sse_frame(latest: int, last_event_id: str | None) -> tuple[int, dict[str, str] | None]:
    if last_event_id is None:
        return latest, {
            "event": "ready",
            "id": str(latest),
            "data": json.dumps({"latest_id": latest}),
        }
    cleaned = last_event_id.strip()
    if not cleaned.isascii() or not cleaned.isdigit():
        reason = "malformed_last_event_id"
    elif int(cleaned) > latest:
        reason = "id_out_of_range"
    else:
        return int(cleaned), None
    return latest, {
        "event": "reset",
        "id": str(latest),
        "data": json.dumps({"latest_id": latest, "reason": reason}),
    }


class _ApiHandlers:
    """HTTP and wake-only SSE handlers reading directly from `engine.db`."""

    def __init__(self, supervisor: Supervisor, *, batch_size: int) -> None:
        self._supervisor = supervisor
        self._batch_size = batch_size
        self._shutdown = threading.Event()

    def shutdown_sse(self) -> None:
        self._shutdown.set()
        self._supervisor.notify_subscribers()

    async def get_health(self, _request: Request) -> Response:
        latest = await _run_blocking(self._supervisor.store.latest_event_id)
        return JSONResponse({"status": "ok", "latest_event_id": latest})

    async def get_workflows(self, _request: Request) -> Response:
        workflows = [
            workflow.describe().model_dump(mode="json")
            for _, workflow in sorted(load_workflows().items())
        ]
        return JSONResponse({"workflows": workflows})

    async def get_jobs(self, request: Request) -> Response:
        query = _JobsQuery.model_validate(dict(request.query_params))
        jobs = await _run_blocking(
            self._supervisor.store.list_jobs,
            phase=query.phase,
            group=query.group,
            workflow=query.workflow,
            limit=query.limit,
            offset=query.offset,
        )
        return JSONResponse(
            {
                "jobs": [job.model_dump(mode="json") for job in jobs],
                "limit": query.limit,
                "offset": query.offset,
            }
        )

    async def post_jobs(self, request: Request) -> Response:
        payload = CreateJobRequest.model_validate_json(await request.body())
        created = await _run_blocking(
            self._supervisor.create_job, payload.workflow, payload.input, job_id=payload.job_id
        )
        return JSONResponse(created.model_dump(mode="json"), status_code=201)

    async def get_job(self, request: Request) -> Response:
        job_id = UUID(request.path_params["job_id"])
        status = await _run_blocking(self._supervisor.engine.inspect, job_id)
        return JSONResponse(status.model_dump(mode="json"))

    async def get_job_events(self, request: Request) -> Response:
        job_id = UUID(request.path_params["job_id"])
        query = _JobEventsQuery.model_validate(dict(request.query_params))
        await _run_blocking(self._supervisor.store.get_job, job_id)
        rows = await _run_blocking(
            self._supervisor.store.list_job_events,
            job_id,
            after_seq=query.after_seq,
            limit=query.limit,
        )
        return JSONResponse(
            {
                "events": [json.loads(row.payload_json) for row in rows],
                "after_seq": query.after_seq,
                "limit": query.limit,
            }
        )

    async def post_reply(self, request: Request) -> Response:
        job_id, wait_id = UUID(request.path_params["job_id"]), request.path_params["wait_id"]
        payload = ReplyRequest.model_validate_json(await request.body())
        updated = await _run_blocking(
            self._supervisor.reply, job_id, wait_id, payload.value, version=payload.version
        )
        return JSONResponse(updated.model_dump(mode="json"))

    async def post_control(self, request: Request, *, action: str) -> Response:
        job_id = UUID(request.path_params["job_id"])
        updated = await _run_blocking(getattr(self._supervisor, action), job_id)
        return JSONResponse(updated.model_dump(mode="json"))

    async def get_waits(self, request: Request) -> Response:
        query = _WaitsQuery.model_validate(dict(request.query_params))
        waits = await _run_blocking(
            self._supervisor.store.list_open_waits,
            group=query.group,
            workflow=query.workflow,
        )
        return JSONResponse({"waits": [wait.model_dump(mode="json") for wait in waits]})

    async def _stream_events(self, request: Request) -> AsyncIterator[dict[str, str]]:
        loop, wake_event = asyncio.get_running_loop(), asyncio.Event()

        def _wake() -> None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(wake_event.set)

        unsubscribe = self._supervisor.subscribe(_wake)
        try:
            latest = await _run_blocking(self._supervisor.store.latest_event_id)
            cursor, initial = _initial_sse_frame(latest, request.headers.get("last-event-id"))
            if initial is not None:
                yield initial
            while not self._shutdown.is_set():
                wake_event.clear()
                async for frame, next_cursor in self._drain_batches(cursor):
                    yield frame
                    cursor = next_cursor
                if self._shutdown.is_set():
                    break
                await wake_event.wait()
        finally:
            unsubscribe()

    async def _drain_batches(self, cursor: int) -> AsyncIterator[tuple[dict[str, str], int]]:
        while not self._shutdown.is_set():
            batch = await _run_blocking(
                self._supervisor.store.list_events_after,
                after_id=cursor,
                limit=self._batch_size,
            )
            for row in batch:
                assert row.id is not None
                cursor = row.id
                yield ({"event": row.type, "id": str(row.id), "data": row.payload_json}, cursor)
            if len(batch) < self._batch_size:
                return

    async def get_events(self, request: Request) -> Response:
        return EventSourceResponse(self._stream_events(request), ping=_SSE_PING_INTERVAL_SECONDS)


def create_app(
    supervisor: Supervisor,
    *,
    settings: ServeSettings,
    manage_supervisor: bool = False,
    sse_replay_batch_size: int = _SSE_REPLAY_BATCH_SIZE,
) -> tuple[Starlette, Callable[[], None]]:
    """Construct the Starlette ASGI app and a thread-safe SSE shutdown trigger."""
    handlers = _ApiHandlers(supervisor, batch_size=sse_replay_batch_size)

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        if manage_supervisor:
            supervisor.start()
        try:
            yield
        finally:
            handlers.shutdown_sse()
            if manage_supervisor:
                supervisor.stop()

    routes = [
        Route("/api/health", handlers.get_health, methods=["GET"]),
        Route("/api/workflows", handlers.get_workflows, methods=["GET"]),
        Route("/api/jobs", handlers.get_jobs, methods=["GET"]),
        Route("/api/jobs", handlers.post_jobs, methods=["POST"]),
        Route("/api/jobs/{job_id}", handlers.get_job, methods=["GET"]),
        Route("/api/jobs/{job_id}/events", handlers.get_job_events, methods=["GET"]),
        Route("/api/jobs/{job_id}/waits/{wait_id}/reply", handlers.post_reply, methods=["POST"]),
        *(
            Route(
                f"/api/jobs/{{job_id}}/{action}",
                partial(handlers.post_control, action=action),
                methods=["POST"],
            )
            for action in ("pause", "resume", "abandon")
        ),
        Route("/api/waits", handlers.get_waits, methods=["GET"]),
        Route("/api/events", handlers.get_events, methods=["GET"]),
    ]
    app = Starlette(
        routes=routes,
        middleware=[
            Middleware(
                TrustedHostMiddleware,
                allowed_hosts=build_allowed_hosts(settings.host, settings.allowed_hosts),
                www_redirect=False,
            ),
            Middleware(_JsonContentTypeMiddleware),
        ],
        exception_handlers={
            exc_type: _handle_error
            for exc_type in (
                EngineError,
                ValidationError,
                ValueError,
                UnicodeDecodeError,
                Exception,
            )
        },
        lifespan=lifespan,
    )
    return app, handlers.shutdown_sse


class _GracefulServer(uvicorn.Server):
    """Uvicorn server that closes open SSE streams immediately and exits 0 on SIGTERM/SIGINT."""

    def __init__(self, config: uvicorn.Config, shutdown_sse: Callable[[], None]) -> None:
        super().__init__(config)
        self._shutdown_sse = shutdown_sse

    def handle_exit(self, sig: int, frame: Any) -> None:
        self._shutdown_sse()
        if sig == signal.SIGTERM:
            self.should_exit = True
            return
        super().handle_exit(sig, frame)


def serve(
    state_dir: Path,
    *,
    settings: ServeSettings,
    agent_layer_executable: str | None = None,
) -> None:
    """Start the HTTP/SSE daemon and supervisor until SIGTERM/SIGINT."""
    validate_bind_host(settings.host, allow_non_loopback=settings.allow_non_loopback)
    supervisor = Supervisor(
        state_dir,
        max_runners=settings.max_runners,
        poll_interval_seconds=settings.poll_interval_seconds,
        agent_layer_executable=agent_layer_executable,
    )
    try:
        app, shutdown_sse = create_app(supervisor, settings=settings, manage_supervisor=True)
        config = uvicorn.Config(
            app,
            host=settings.host,
            port=settings.port,
            timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
            log_level="warning",
        )
        _GracefulServer(config, shutdown_sse).run()
    finally:
        supervisor.stop()
