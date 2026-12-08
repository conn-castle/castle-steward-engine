"""Starlette HTTP/SSE daemon (`stew-engine serve`) backed directly by `engine.db`."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import shutil
import signal
import socket
import subprocess
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import uvicorn
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from castle_steward_engine.errors import (
    DuplicateDeviceError,
    EngineError,
    JobBusyError,
    JobNotFoundError,
    JobStateError,
    StaleWaitError,
    UnknownWaitError,
    WorkflowNotFoundError,
)
from castle_steward_engine.review_bridge import ReviewBridge
from castle_steward_engine.status import Phase
from castle_steward_engine.store import normalize_device_url
from castle_steward_engine.supervisor import Supervisor
from castle_steward_engine.waits import NonBlankStr, is_safe_artifact_name

logger = logging.getLogger(__name__)

_SSE_REPLAY_BATCH_SIZE = 500
_SSE_PING_INTERVAL_SECONDS = 15
_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 1
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_UI_DIR = Path(__file__).resolve().parent / "ui"


class ServeSettings(BaseSettings):
    """Environment-backed daemon settings (`STEW_ENGINE_SERVE_*`), read only in the CLI layer."""

    model_config = SettingsConfigDict(env_prefix="STEW_ENGINE_SERVE_", extra="forbid", frozen=True)

    host: str = "127.0.0.1"
    port: int = Field(default=8420, ge=0, le=65535)
    max_runners: int = Field(default=16, ge=1)
    poll_interval_seconds: float = Field(default=0.25, gt=0)
    allowed_hosts: tuple[str, ...] = ()
    allow_non_loopback: bool = False
    skills_dir: Path | None = None
    device_name: str | None = None
    allowed_origins: tuple[str, ...] = ()
    allowed_origin_regex: str | None = None


class AddDeviceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonBlankStr
    url: NonBlankStr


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


def _normalize_host_entry(raw: str, *, skip_unspecified: bool = False) -> str | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    unbracketed = cleaned.strip("[]")
    with suppress(ValueError):
        addr = ipaddress.ip_address(unbracketed)
        if skip_unspecified and addr.is_unspecified:
            return None
        return f"[{addr}]" if addr.version == 6 else str(addr)
    return cleaned


def build_allowed_hosts(host: str, extra_hosts: Sequence[str] = ()) -> list[str]:
    """Build deduplicated TrustedHost allowlist containing loopback entries and explicit hosts."""
    candidates = [
        "127.0.0.1",
        "localhost",
        "[::1]",
        _normalize_host_entry(host, skip_unspecified=True),
        *(_normalize_host_entry(item) for item in extra_hosts),
    ]
    return list(dict.fromkeys(item for item in candidates if item))


def _validate_query[M: BaseModel](model_cls: type[M], request: Request) -> M:
    try:
        return model_cls.model_validate(dict(request.query_params))
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _validate_body[M: BaseModel](model_cls: type[M], request: Request) -> M:
    try:
        return model_cls.model_validate_json(await request.body())
    except (ValidationError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


_MAX_ARTIFACT_VIEW_BYTES = 512 * 1024


def _read_job_artifact(store: Any, job_id: UUID, name: str) -> str:
    """Read a plain non-symlink file from `job_id`'s canonical artifacts directory."""
    store.get_job(job_id)
    if not is_safe_artifact_name(name):
        raise HTTPException(status_code=400, detail="Invalid artifact filename")
    artifacts_dir = store.job_dir.artifacts_root / str(job_id)
    target = artifacts_dir / name
    if (
        not artifacts_dir.is_dir()
        or target.is_symlink()
        or target.resolve().parent != artifacts_dir.resolve()
        or not target.is_file()
    ):
        raise HTTPException(status_code=404, detail=f"Artifact not found: {name}")
    with target.open("rb") as fh:
        raw = fh.read(_MAX_ARTIFACT_VIEW_BYTES + 1)
    truncated = len(raw) > _MAX_ARTIFACT_VIEW_BYTES
    text = raw[:_MAX_ARTIFACT_VIEW_BYTES].decode("utf-8", errors="replace")
    return f"{text}\n\n[Truncated at {_MAX_ARTIFACT_VIEW_BYTES // 1024} KiB]" if truncated else text


def _json_error_handler(status_code: int) -> Any:
    async def _handler(_request: Request, exc: Exception) -> Response:
        return JSONResponse(
            {"error": type(exc).__name__, "message": str(exc)}, status_code=status_code
        )

    return _handler


async def _http_exception_handler(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, HTTPException)
    error_name = "ValidationError" if exc.status_code == 422 else "HTTPException"
    return JSONResponse({"error": error_name, "message": exc.detail}, status_code=exc.status_code)


class _HttpSecurityMiddleware:
    """Enforce JSON-only mutations (CSRF) and frame-denial headers (clickjacking)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def _send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("x-frame-options", "DENY")
                headers.setdefault("content-security-policy", "frame-ancestors 'none'")
            await send(message)

        if scope.get("method", "").upper() in _MUTATING_METHODS:
            media = Headers(scope=scope).get("content-type", "").split(";", 1)[0].strip()
            if media.lower() != "application/json":
                payload = {
                    "error": "UnsupportedMediaType",
                    "message": "Mutating requests require Content-Type: application/json",
                }
                await JSONResponse(payload, status_code=415)(scope, receive, _send_with_headers)
                return
        await self.app(scope, receive, _send_with_headers)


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


def _parse_tailscale_peer(peer: Any, existing_urls: set[str]) -> dict[str, Any] | None:
    if not isinstance(peer, dict) or str(peer.get("OS") or "").lower() in ("ios", "android"):
        return None
    dns = str(peer.get("DNSName") or "").rstrip(".").lower()
    if not dns:
        return None
    url = f"https://{dns}"
    if url in existing_urls:
        return None
    name = str(peer.get("HostName") or dns.split(".", 1)[0]).strip() or dns
    return {"name": name, "url": url, "online": bool(peer.get("Online"))}


def _discover_tailscale_peers(existing_urls: set[str]) -> list[dict[str, Any]]:
    """Best-effort Tailscale peer discovery via `tailscale status --json`."""
    ts = shutil.which("tailscale")
    if ts is None:
        return []
    try:
        proc = subprocess.run(
            [ts, "status", "--json"], capture_output=True, text=True, timeout=3.0, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Tailscale peer discovery failed: %s", exc)
        return []
    if proc.returncode != 0:
        logger.warning("tailscale status exited with code %s", proc.returncode)
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON from tailscale status: %s", exc)
        return []
    raw_peers = data.get("Peer") if isinstance(data, dict) else None
    if not isinstance(raw_peers, dict):
        return []
    peers = [
        entry
        for peer in raw_peers.values()
        if (entry := _parse_tailscale_peer(peer, existing_urls)) is not None
    ]
    return sorted(peers, key=lambda item: (not item["online"], item["name"].lower()))


def _validate_cors_settings(settings: ServeSettings) -> tuple[list[str], str | None]:
    """Validate and normalize opt-in CORS origins and regex; reject wildcard origins."""
    normalized: list[str] = []
    for raw in settings.allowed_origins:
        stripped = raw.strip()
        if stripped == "*":
            raise EngineError("Wildcard '*' is not allowed in --allow-origin")
        try:
            normalized.append(normalize_device_url(stripped))
        except ValueError as exc:
            raise EngineError(f"Invalid --allow-origin {raw!r}: {exc}") from exc
    regex = settings.allowed_origin_regex
    if regex is not None:
        try:
            re.compile(regex)
        except re.error as exc:
            raise EngineError(f"Invalid --allow-origin-regex {regex!r}: {exc}") from exc
    return normalized, regex


class _ApiHandlers:
    """HTTP and wake-only SSE handlers reading directly from `engine.db`."""

    def __init__(
        self, supervisor: Supervisor, bridge: ReviewBridge, *, batch_size: int, device_name: str
    ) -> None:
        self._supervisor = supervisor
        self._bridge = bridge
        self._batch_size = batch_size
        self._device_name = device_name

    async def get_health(self, _request: Request) -> Response:
        latest = await run_in_threadpool(self._supervisor.store.latest_event_id)
        return JSONResponse({"status": "ok", "latest_event_id": latest})

    async def get_devices(self, _request: Request) -> Response:
        rows = await run_in_threadpool(self._supervisor.store.list_devices)
        return JSONResponse(
            {
                "self": {"name": self._device_name},
                "devices": [
                    {
                        "device_id": str(r.device_id),
                        "name": r.name,
                        "url": r.url,
                        "created_at": r.created_at,
                        "updated_at": r.updated_at,
                    }
                    for r in rows
                ],
            }
        )

    async def post_devices(self, request: Request) -> Response:
        payload = await _validate_body(AddDeviceRequest, request)
        try:
            row = await run_in_threadpool(
                self._supervisor.store.add_device, payload.name, payload.url
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(
            {
                "device_id": str(row.device_id),
                "name": row.name,
                "url": row.url,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
            },
            status_code=201,
        )

    async def delete_device(self, request: Request) -> Response:
        device_id: UUID = request.path_params["device_id"]
        removed = await run_in_threadpool(self._supervisor.store.remove_device, device_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Unknown device: {device_id}")
        return JSONResponse({"deleted": True, "device_id": str(device_id)})

    async def get_discover_devices(self, _request: Request) -> Response:
        existing = {row.url for row in await run_in_threadpool(self._supervisor.store.list_devices)}
        peers = await run_in_threadpool(_discover_tailscale_peers, existing)
        return JSONResponse({"peers": peers})

    async def get_workflows(self, _request: Request) -> Response:
        workflows = [
            wf.describe().model_dump(mode="json") for wf in self._supervisor.engine.list_workflows()
        ]
        return JSONResponse({"workflows": workflows})

    async def get_jobs(self, request: Request) -> Response:
        query = _validate_query(_JobsQuery, request)
        jobs = await run_in_threadpool(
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
        payload = await _validate_body(CreateJobRequest, request)
        try:
            created = await run_in_threadpool(
                self._supervisor.create_job, payload.workflow, payload.input, job_id=payload.job_id
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(created.model_dump(mode="json"), status_code=201)

    async def get_job(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        status = await run_in_threadpool(self._supervisor.engine.inspect, job_id)
        return JSONResponse(status.model_dump(mode="json"))

    async def get_job_events(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        query = _validate_query(_JobEventsQuery, request)
        await run_in_threadpool(self._supervisor.store.get_job, job_id)
        rows = await run_in_threadpool(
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

    async def get_job_artifact(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        name: str = request.path_params["name"]
        text = await run_in_threadpool(_read_job_artifact, self._supervisor.store, job_id, name)
        return PlainTextResponse(text, media_type="text/plain; charset=utf-8")

    async def post_reply(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        wait_id: str = request.path_params["wait_id"]
        payload = await _validate_body(ReplyRequest, request)
        try:
            updated = await run_in_threadpool(
                self._supervisor.reply, job_id, wait_id, payload.value, version=payload.version
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(updated.model_dump(mode="json"))

    def _review_launch_options(self, request: Request, job_id: UUID) -> tuple[str | None, bool]:
        origin = request.headers.get("origin")
        return_url: str | None = None
        if origin:
            parsed = urlsplit(origin)
            if parsed.scheme in ("http", "https") and parsed.netloc:
                return_url = f"{parsed.scheme}://{parsed.netloc}/#job={job_id}"
        host_only = request.url.hostname or "127.0.0.1"
        return return_url, not is_loopback_host(host_only)

    async def post_open_review(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        wait_id: str = request.path_params["wait_id"]
        return_url, use_tailscale = self._review_launch_options(request, job_id)
        try:
            url = await run_in_threadpool(
                self._bridge.open_review,
                job_id,
                wait_id,
                return_url=return_url,
                tailscale=use_tailscale,
            )
        except EngineError:
            raise
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return JSONResponse({"url": url})

    async def post_open_diff(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        return_url, use_tailscale = self._review_launch_options(request, job_id)
        try:
            diff = await run_in_threadpool(self._supervisor.engine.resolve_job_diff, job_id)
            if diff is None:
                raise ValueError("Job has no diff to display")
            url = await run_in_threadpool(
                self._bridge.open_diff,
                job_id,
                diff,
                return_url=return_url,
                tailscale=use_tailscale,
            )
        except EngineError:
            raise
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return JSONResponse({"url": url})

    async def post_control(self, request: Request, *, action: str) -> Response:
        job_id: UUID = request.path_params["job_id"]
        updated = await run_in_threadpool(getattr(self._supervisor, action), job_id)
        return JSONResponse(updated.model_dump(mode="json"))

    async def get_waits(self, request: Request) -> Response:
        query = _validate_query(_WaitsQuery, request)
        waits = await run_in_threadpool(
            self._supervisor.store.list_open_waits, group=query.group, workflow=query.workflow
        )
        return JSONResponse({"waits": [wait.model_dump(mode="json") for wait in waits]})

    async def _stream_events(self, request: Request) -> AsyncIterator[dict[str, str]]:
        loop, wake_event = asyncio.get_running_loop(), asyncio.Event()

        def _wake() -> None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(wake_event.set)

        unsubscribe = self._supervisor.subscribe(_wake)
        try:
            latest = await run_in_threadpool(self._supervisor.store.latest_event_id)
            cursor, initial = _initial_sse_frame(latest, request.headers.get("last-event-id"))
            if initial is not None:
                yield initial
            while True:
                wake_event.clear()
                while True:
                    batch = await run_in_threadpool(
                        self._supervisor.store.list_events_after,
                        after_id=cursor,
                        limit=self._batch_size,
                    )
                    for row in batch:
                        assert row.id is not None
                        cursor = row.id
                        yield {"event": row.type, "id": str(row.id), "data": row.payload_json}
                    if len(batch) < self._batch_size:
                        break
                await wake_event.wait()
        finally:
            unsubscribe()

    async def get_events(self, request: Request) -> Response:
        return EventSourceResponse(self._stream_events(request), ping=_SSE_PING_INTERVAL_SECONDS)


class _RevalidatingStaticFiles(StaticFiles):
    """Serve UI assets with `Cache-Control: no-cache` so deploys revalidate via ETag."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code in (200, 304):
            response.headers["cache-control"] = "no-cache"
        return response


def _require_built_ui() -> None:
    if not (_UI_DIR / "index.html").is_file():
        raise EngineError(
            f"Dashboard UI assets not built in {_UI_DIR}; run 'make ui-build' "
            "(or 'pnpm --dir web build')"
        )


def create_app(
    supervisor: Supervisor,
    *,
    settings: ServeSettings,
    sse_replay_batch_size: int = _SSE_REPLAY_BATCH_SIZE,
) -> Starlette:
    """Construct the Starlette ASGI app backed by a running `Supervisor`."""
    _require_built_ui()
    bridge = ReviewBridge(supervisor, skills_dir=settings.skills_dir)
    device_name = (settings.device_name or "").strip() or socket.gethostname().split(".", 1)[0]
    handlers = _ApiHandlers(
        supervisor, bridge, batch_size=sse_replay_batch_size, device_name=device_name
    )
    routes = [
        Route("/api/health", handlers.get_health, methods=["GET"]),
        Route("/api/devices", handlers.get_devices, methods=["GET"]),
        Route("/api/devices", handlers.post_devices, methods=["POST"]),
        Route("/api/devices/discover", handlers.get_discover_devices, methods=["GET"]),
        Route("/api/devices/{device_id:uuid}", handlers.delete_device, methods=["DELETE"]),
        Route("/api/workflows", handlers.get_workflows, methods=["GET"]),
        Route("/api/jobs", handlers.get_jobs, methods=["GET"]),
        Route("/api/jobs", handlers.post_jobs, methods=["POST"]),
        Route("/api/jobs/{job_id:uuid}", handlers.get_job, methods=["GET"]),
        Route("/api/jobs/{job_id:uuid}/events", handlers.get_job_events, methods=["GET"]),
        Route(
            "/api/jobs/{job_id:uuid}/artifacts/{name}", handlers.get_job_artifact, methods=["GET"]
        ),
        Route(
            "/api/jobs/{job_id:uuid}/waits/{wait_id}/reply", handlers.post_reply, methods=["POST"]
        ),
        Route(
            "/api/jobs/{job_id:uuid}/waits/{wait_id}/open-review",
            handlers.post_open_review,
            methods=["POST"],
        ),
        Route(
            "/api/jobs/{job_id:uuid}/open-diff",
            handlers.post_open_diff,
            methods=["POST"],
        ),
        *(
            Route(
                f"/api/jobs/{{job_id:uuid}}/{action}",
                partial(handlers.post_control, action=action),
                methods=["POST"],
            )
            for action in ("pause", "resume", "abandon")
        ),
        Route("/api/waits", handlers.get_waits, methods=["GET"]),
        Route("/api/events", handlers.get_events, methods=["GET"]),
        Mount("/", app=_RevalidatingStaticFiles(directory=_UI_DIR, html=True)),
    ]

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            bridge.close()

    middlewares = [
        Middleware(
            TrustedHostMiddleware,
            allowed_hosts=build_allowed_hosts(settings.host, settings.allowed_hosts),
            www_redirect=False,
        ),
    ]
    allowed_origins, allowed_origin_regex = _validate_cors_settings(settings)
    if allowed_origins or allowed_origin_regex:
        middlewares.append(
            Middleware(
                CORSMiddleware,
                allow_origins=allowed_origins,
                allow_origin_regex=allowed_origin_regex,
                allow_methods=["GET", "POST", "DELETE"],
                allow_headers=["Content-Type", "Last-Event-ID"],
                allow_credentials=False,
            )
        )
    middlewares.append(Middleware(_HttpSecurityMiddleware))

    return Starlette(
        routes=routes,
        lifespan=_lifespan,
        middleware=middlewares,
        exception_handlers={
            HTTPException: _http_exception_handler,
            JobNotFoundError: _json_error_handler(404),
            WorkflowNotFoundError: _json_error_handler(404),
            UnknownWaitError: _json_error_handler(404),
            DuplicateDeviceError: _json_error_handler(409),
            JobStateError: _json_error_handler(409),
            JobBusyError: _json_error_handler(409),
            StaleWaitError: _json_error_handler(409),
        },
    )


class _GracefulServer(uvicorn.Server):
    """Uvicorn server that exits cleanly (code 0) on SIGTERM without touching detached runners."""

    def handle_exit(self, sig: int, frame: Any) -> None:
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
    """Start the supervisor and HTTP/SSE daemon until SIGTERM/SIGINT."""
    from castle_steward_engine.engine import configure_engine_logging

    configure_engine_logging()
    validate_bind_host(settings.host, allow_non_loopback=settings.allow_non_loopback)
    _require_built_ui()
    with Supervisor(
        state_dir,
        max_runners=settings.max_runners,
        poll_interval_seconds=settings.poll_interval_seconds,
        agent_layer_executable=agent_layer_executable,
    ) as supervisor:
        app = create_app(supervisor, settings=settings)
        config = uvicorn.Config(
            app,
            host=settings.host,
            port=settings.port,
            timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
            log_level="warning",
        )
        _GracefulServer(config).run()
