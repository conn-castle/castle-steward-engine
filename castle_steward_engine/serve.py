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
import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit
from uuid import UUID

import uvicorn
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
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
from starlette.responses import PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from castle_steward_engine.agent_layer import (
    DEFAULT_AGENT_LAYER_EXECUTABLE,
    AgentLayer,
    AgentLayerClient,
)
from castle_steward_engine.dispatch_api import (
    DispatchOriginGuardMiddleware,
    dispatch_routes,
)
from castle_steward_engine.errors import (
    AgentLayerError,
    DuplicateDeviceError,
    EngineDrainingError,
    EngineError,
    InvalidDeviceError,
    JobBusyError,
    JobNotFoundError,
    JobStateError,
    ReviewLaunchError,
    ReviewRequestError,
    ReviewUnavailableError,
    StaleWaitError,
    StartRejectedError,
    UnknownWaitError,
    WorkflowNotFoundError,
)
from castle_steward_engine.review_bridge import ReviewBridge
from castle_steward_engine.sdk.graph import WorkflowDescription
from castle_steward_engine.sdk.waits import NonBlankStr, is_safe_artifact_name
from castle_steward_engine.stats import JobStats, UnfinishedStats
from castle_steward_engine.status import (
    GroupSummary,
    JobFilters,
    JobSort,
    JobSummary,
    OpenWait,
    Phase,
)
from castle_steward_engine.supervisor import Supervisor
from castle_steward_engine.update import (
    DEFAULT_RELEASE_URL,
    DEFAULT_UPDATE_INTERVAL_SECONDS,
    UPDATE_RESTART_EXIT_CODE,
    GitHubAppAuth,
    Updater,
    read_app_private_key,
)
from castle_steward_engine.urls import is_loopback_host, normalize_device_url, validate_release_url

logger = logging.getLogger(__name__)

_SSE_REPLAY_BATCH_SIZE = 500
_SSE_PING_INTERVAL_SECONDS = 15
_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 1
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_UI_DIR = Path(__file__).resolve().parent / "ui"

_ReleaseUrl = Annotated[str, AfterValidator(validate_release_url)]


class ServeSettings(BaseSettings):
    """Environment-backed daemon settings (`STEW_ENGINE_SERVE_*`), read only in the CLI layer."""

    model_config = SettingsConfigDict(
        env_prefix="STEW_ENGINE_SERVE_", extra="forbid", frozen=True, populate_by_name=True
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8420, ge=0, le=65535)
    max_runners: int = Field(default=16, ge=1)
    poll_interval_seconds: float = Field(default=0.25, gt=0)
    allowed_hosts: tuple[str, ...] = ()
    allow_non_loopback: bool = False
    device_name: str | None = None
    allowed_origins: tuple[str, ...] = ()
    allowed_origin_regex: str | None = None
    auto_update: bool = True
    release_url: _ReleaseUrl = DEFAULT_RELEASE_URL
    update_interval_seconds: float = Field(default=DEFAULT_UPDATE_INTERVAL_SECONDS, gt=0)
    extra_wheel_release_url: _ReleaseUrl | None = Field(
        default=None, validation_alias="STEW_ENGINE_EXTRA_WHEEL_RELEASE_URL"
    )
    extra_wheel_github_app_id: NonBlankStr | None = Field(
        default=None, validation_alias="STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_ID"
    )
    extra_wheel_github_app_private_key_file: Path | None = Field(
        default=None, validation_alias="STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_PRIVATE_KEY_FILE"
    )

    def model_post_init(self, context: Any) -> None:
        """Fail at startup instead of at the first update check."""
        app = GitHubAppAuth.from_config(
            self.extra_wheel_release_url,
            self.extra_wheel_github_app_id,
            self.extra_wheel_github_app_private_key_file,
        )
        if app is not None:
            read_app_private_key(app.private_key_file)


class _Response(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )


class HealthResponse(_Response):
    status: Literal["ok"] = "ok"
    latest_event_id: int
    version: str
    draining_for: str | None = None


class AddDeviceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonBlankStr
    url: NonBlankStr


class DiscoveredPeer(_Response):
    name: str
    url: str
    online: bool


class DeviceSummary(_Response):
    device_id: UUID
    name: str
    url: str
    created_at: str
    updated_at: str


class LocalDevice(_Response):
    name: str


class DevicesResponse(_Response):
    self: LocalDevice
    devices: list[DeviceSummary]


class DeleteDeviceResponse(_Response):
    deleted: Literal[True] = True
    device_id: UUID


class DiscoverResponse(_Response):
    peers: list[DiscoveredPeer]


class WorkflowsResponse(_Response):
    workflows: list[WorkflowDescription]


class JobsResponse(_Response):
    jobs: list[JobSummary]
    total: int | None  # every matching job, or `None` when filtering by phase
    as_of: datetime  # send it back for the next pages, so later changes do not shift them
    limit: int
    offset: int


class GroupsResponse(_Response):
    groups: list[GroupSummary]


class JobEventsResponse(_Response):
    """Replay stored JSON verbatim, including events from other engine versions."""

    events: list[dict[str, Any]]
    after_seq: int
    limit: int


class WaitsResponse(_Response):
    waits: list[OpenWait]


class StatsResponse(_Response):
    stats: list[JobStats]
    total: int  # every matching job
    as_of: datetime  # send it back for the next pages, so later changes do not shift them


class UnfinishedStatsResponse(_Response):
    """Every match at once, since these values keep changing and pages would not agree."""

    jobs: list[UnfinishedStats]
    as_of: datetime


class LauncherResponse(_Response):
    url: str


class UpdateCheckResponse(_Response):
    status: Literal["scheduled"] = "scheduled"
    delay_seconds: float


class ErrorResponse(_Response):
    error: str
    message: str


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow: NonBlankStr
    input: dict[str, Any]
    job_id: UUID | None = None
    force: bool = False


class ReplyRequest[T = dict[str, Any]](BaseModel):
    """The HTTP handler validates the reply value against the persisted wait."""

    model_config = ConfigDict(extra="forbid", frozen=True, title="ReplyRequest")

    value: T
    version: str | None = None


class OpenReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    alternate: bool = False


class UpdateCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


_SearchText = Annotated[str, Field(max_length=200)]
# Separated by commas, because a repeated query parameter keeps only its last value.
_JobIds = Annotated[list[UUID], BeforeValidator(lambda raw: raw.split(",")), Field(max_length=500)]


class _JobsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    phase: Phase | None = None
    group: str | None = None
    workflow: str | None = None
    search: _SearchText | None = None
    ended: bool | None = None
    as_of: AwareDatetime | None = None
    related_to: UUID | None = None
    # The other orders need activity that this endpoint does not derive.
    sort: Literal[JobSort.CREATED, JobSort.UPDATED, JobSort.COST] = JobSort.CREATED
    descending: bool = True
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class _WaitsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str | None = None
    workflow: str | None = None


class _UnfinishedStatsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str | None = None
    since: AwareDatetime | None = None
    rating_kind: str  # the evaluations to average


class _StatsSummaryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str | None = None
    workflow: str | None = None
    search: _SearchText | None = None
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    as_of: AwareDatetime | None = None


class _StatsQuery(_StatsSummaryQuery):
    job_ids: _JobIds | None = None
    ended: bool | None = None
    sort: JobSort = JobSort.CREATED
    descending: bool = True
    rating_kind: str | None = None  # the evaluations that `sort=rating` averages
    limit: int | None = Field(default=None, ge=1, le=500)
    offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _sort_final_values(self) -> Self:
        if self.sort != JobSort.CREATED and not self.ended:
            raise ValueError(f"sort={self.sort} needs ended=true, since unfinished jobs change")
        return self


class _JobEventsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    after_seq: int = Field(default=0, ge=0)
    limit: int = Field(default=500, ge=1, le=2000)


class _TailscalePeer(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    OS: str | None = None
    DNSName: str | None = None
    HostName: str | None = None
    Online: bool = False


class _TailscaleStatus(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    Peer: dict[str, Any] | None = None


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


async def _validate_body[M: BaseModel](
    model_cls: type[M], request: Request, *, allow_empty: bool = False
) -> M:
    raw = await request.body()
    try:
        if allow_empty and not raw.strip():
            return model_cls()
        return model_cls.model_validate_json(raw)
    except (ValidationError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


_MAX_ARTIFACT_VIEW_BYTES = 512 * 1024


def _read_job_artifact(supervisor: Supervisor, job_id: UUID, name: str) -> str:
    """Read a plain non-symlink file from `job_id`'s canonical artifacts directory."""
    artifacts_dir = supervisor.job_artifacts_dir(job_id)
    if not is_safe_artifact_name(name):
        raise HTTPException(status_code=400, detail="Invalid artifact filename")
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


def _json(payload: BaseModel, status_code: int = 200) -> Response:
    # Encoding in Pydantic is several times faster than `JSONResponse`, which blocks the event loop.
    return Response(
        payload.model_dump_json(), status_code=status_code, media_type="application/json"
    )


def _json_error_handler(status_code: int) -> Any:
    async def _handler(_request: Request, exc: Exception) -> Response:
        return _json(
            ErrorResponse(error=type(exc).__name__, message=str(exc)), status_code=status_code
        )

    return _handler


async def _http_exception_handler(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, HTTPException)
    error_name = "ValidationError" if exc.status_code == 422 else "HTTPException"
    return _json(ErrorResponse(error=error_name, message=exc.detail), status_code=exc.status_code)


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
                payload = ErrorResponse(
                    error="UnsupportedMediaType",
                    message="Mutating requests require Content-Type: application/json",
                )
                await _json(payload, status_code=415)(scope, receive, _send_with_headers)
                return
        await self.app(scope, receive, _send_with_headers)


def _initial_sse_frame(latest: int, last_event_id: str | None) -> tuple[int, dict[str, str] | None]:
    if last_event_id is None:
        return latest, {
            "event": "ready",
            "id": str(latest),
            "data": json.dumps({"latest_event_id": latest}),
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


def _discover_tailscale_peers(existing_urls: set[str]) -> list[DiscoveredPeer]:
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
        status = _TailscaleStatus.model_validate_json(proc.stdout)
    except ValidationError as exc:
        logger.warning("Invalid tailscale status payload: %s", exc)
        return []
    peers: list[DiscoveredPeer] = []
    for raw_peer in (status.Peer or {}).values():
        try:
            peer = _TailscalePeer.model_validate(raw_peer)
        except ValidationError:
            continue
        if (peer.OS or "").lower() in ("ios", "android"):
            continue
        dns = (peer.DNSName or "").rstrip(".").lower()
        if not dns:
            continue
        url = f"https://{dns}"
        if url in existing_urls:
            continue
        name = ((peer.HostName or "") or dns.split(".", 1)[0]).strip() or dns
        peers.append(DiscoveredPeer(name=name, url=url, online=peer.Online))
    return sorted(peers, key=lambda item: (not item.online, item.name.lower()))


def _validate_cors_settings(settings: ServeSettings) -> tuple[list[str], str | None]:
    """Validate and normalize opt-in CORS origins and regex; reject wildcard origins."""
    normalized: list[str] = []
    for raw in settings.allowed_origins:
        stripped = raw.strip()
        if stripped == "*":
            raise EngineError("Wildcard '*' is not allowed in --allow-origin")
        try:
            normalized.append(normalize_device_url(stripped))
        except InvalidDeviceError as exc:
            raise EngineError(f"Invalid --allow-origin {raw!r}: {exc}") from exc
    regex = settings.allowed_origin_regex
    if regex is not None:
        try:
            re.compile(regex)
        except re.error as exc:
            raise EngineError(f"Invalid --allow-origin-regex {regex!r}: {exc}") from exc
    return normalized, regex


class _ApiHandlers:
    """HTTP and wake-only SSE handlers routed through `Supervisor`."""

    def __init__(
        self,
        supervisor: Supervisor,
        bridge: ReviewBridge,
        updater: Updater | None,
        *,
        batch_size: int,
        device_name: str,
    ) -> None:
        self._supervisor = supervisor
        self._bridge = bridge
        self._updater = updater
        self._batch_size = batch_size
        self._device_name = device_name

    async def get_health(self, _request: Request) -> Response:
        latest = await run_in_threadpool(self._supervisor.latest_event_id)
        payload = HealthResponse(
            latest_event_id=latest,
            version=self._supervisor.running_version,
            draining_for=self._supervisor.draining_for,
        )
        return _json(payload)

    async def post_update_check(self, request: Request) -> Response:
        await _validate_body(UpdateCheckRequest, request, allow_empty=True)
        if self._updater is None:
            raise HTTPException(
                status_code=503,
                detail="Auto-update needs a versioned install with auto_update enabled",
            )
        delay = self._updater.check_now()
        return _json(UpdateCheckResponse(delay_seconds=delay), status_code=202)

    async def get_devices(self, _request: Request) -> Response:
        rows = await run_in_threadpool(self._supervisor.list_devices)
        return _json(
            DevicesResponse(
                self=LocalDevice(name=self._device_name),
                devices=[DeviceSummary.model_validate(row, from_attributes=True) for row in rows],
            )
        )

    async def post_devices(self, request: Request) -> Response:
        payload = await _validate_body(AddDeviceRequest, request)
        row = await run_in_threadpool(self._supervisor.add_device, payload.name, payload.url)
        return _json(DeviceSummary.model_validate(row, from_attributes=True), status_code=201)

    async def delete_device(self, request: Request) -> Response:
        device_id: UUID = request.path_params["device_id"]
        removed = await run_in_threadpool(self._supervisor.remove_device, device_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Unknown device: {device_id}")
        return _json(DeleteDeviceResponse(device_id=device_id))

    async def get_discover_devices(self, _request: Request) -> Response:
        existing = {row.url for row in await run_in_threadpool(self._supervisor.list_devices)}
        peers = await run_in_threadpool(_discover_tailscale_peers, existing)
        return _json(DiscoverResponse(peers=peers))

    async def get_workflows(self, _request: Request) -> Response:
        workflows = [wf.describe() for wf in self._supervisor.list_workflows()]
        return _json(WorkflowsResponse(workflows=workflows))

    async def get_jobs(self, request: Request) -> Response:
        query = _validate_query(_JobsQuery, request)
        as_of = query.as_of or datetime.now(UTC)
        params = {**dict(query), "as_of": as_of}
        jobs = await run_in_threadpool(self._supervisor.list_jobs, **params)
        # Only per-job locks can tell some phases apart, so counting them would read every open job.
        total = await self._count_jobs(params) if query.phase is None else None
        return _json(
            JobsResponse(
                jobs=jobs, total=total, as_of=as_of, limit=query.limit, offset=query.offset
            )
        )

    async def _count_jobs(self, params: dict[str, Any]) -> int:
        filters = {key: params[key] for key in JobFilters.__annotations__ if key in params}
        return await run_in_threadpool(self._supervisor.count_jobs, **filters)

    async def get_groups(self, _request: Request) -> Response:
        groups = await run_in_threadpool(self._supervisor.list_groups)
        return _json(GroupsResponse(groups=groups))

    async def post_jobs(self, request: Request) -> Response:
        payload = await _validate_body(CreateJobRequest, request)
        try:
            created = await run_in_threadpool(
                self._supervisor.create_job,
                payload.workflow,
                payload.input,
                job_id=payload.job_id,
                force=payload.force,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _json(created, status_code=201)

    async def get_job(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        status = await run_in_threadpool(self._supervisor.inspect, job_id)
        return _json(status)

    async def get_job_events(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        query = _validate_query(_JobEventsQuery, request)
        payloads = await run_in_threadpool(
            self._supervisor.job_event_payloads,
            job_id,
            after_seq=query.after_seq,
            limit=query.limit,
        )
        return _json(
            JobEventsResponse(
                events=[json.loads(payload) for payload in payloads],
                after_seq=query.after_seq,
                limit=query.limit,
            )
        )

    async def get_job_artifact(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        name: str = request.path_params["name"]
        text = await run_in_threadpool(_read_job_artifact, self._supervisor, job_id, name)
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
        await run_in_threadpool(self._bridge.close_wait, job_id, wait_id)
        return _json(updated)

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
        payload = await _validate_body(OpenReviewRequest, request, allow_empty=True)
        return_url, use_tailscale = self._review_launch_options(request, job_id)
        url = await run_in_threadpool(
            self._bridge.open_review,
            job_id,
            wait_id,
            alternate=payload.alternate,
            return_url=return_url,
            tailscale=use_tailscale,
        )
        return _json(LauncherResponse(url=url))

    async def post_open_diff(self, request: Request) -> Response:
        job_id: UUID = request.path_params["job_id"]
        return_url, use_tailscale = self._review_launch_options(request, job_id)
        diff = await run_in_threadpool(self._supervisor.resolve_job_diff, job_id)
        if diff is None:
            raise ReviewRequestError("Job has no diff to display")
        url = await run_in_threadpool(
            self._bridge.open_diff,
            job_id,
            diff,
            return_url=return_url,
            tailscale=use_tailscale,
        )
        return _json(LauncherResponse(url=url))

    async def post_control(self, request: Request, *, action: str) -> Response:
        job_id: UUID = request.path_params["job_id"]
        try:
            updated = await run_in_threadpool(getattr(self._supervisor, action), job_id)
        except AgentLayerError as exc:
            return _json(ErrorResponse(error=type(exc).__name__, message=str(exc)), status_code=502)
        return _json(updated)

    async def get_waits(self, request: Request) -> Response:
        query = _validate_query(_WaitsQuery, request)
        waits = await run_in_threadpool(
            self._supervisor.list_open_waits, group=query.group, workflow=query.workflow
        )
        return _json(WaitsResponse(waits=waits))

    async def get_stats(self, request: Request) -> Response:
        query = _validate_query(_StatsQuery, request)
        as_of = query.as_of or datetime.now(UTC)
        params = {**dict(query), "as_of": as_of}
        rows = await run_in_threadpool(self._supervisor.stats, **params)
        total = await self._count_jobs(params)
        return _json(StatsResponse(stats=rows, total=total, as_of=as_of))

    async def get_unfinished_stats(self, request: Request) -> Response:
        query = _validate_query(_UnfinishedStatsQuery, request)
        as_of = datetime.now(UTC)
        jobs = await run_in_threadpool(
            self._supervisor.unfinished_stats, **dict(query), as_of=as_of
        )
        return _json(UnfinishedStatsResponse(jobs=jobs, as_of=as_of))

    async def get_stats_summary(self, request: Request) -> Response:
        query = _validate_query(_StatsSummaryQuery, request)
        return _json(await run_in_threadpool(self._supervisor.stats_summary, **dict(query)))

    async def _stream_events(self, request: Request) -> AsyncIterator[dict[str, str]]:
        loop, wake_event = asyncio.get_running_loop(), asyncio.Event()

        def _wake() -> None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(wake_event.set)

        unsubscribe = self._supervisor.subscribe(_wake)
        try:
            latest = await run_in_threadpool(self._supervisor.latest_event_id)
            last_draining = self._supervisor.draining_for
            cursor, initial = _initial_sse_frame(latest, request.headers.get("last-event-id"))
            if initial is not None:
                yield initial
            while True:
                wake_event.clear()
                while True:
                    batch = await run_in_threadpool(
                        self._supervisor.events_after,
                        after_id=cursor,
                        limit=self._batch_size,
                    )
                    for cursor, event_type, payload_json in batch:
                        yield {"event": event_type, "id": str(cursor), "data": payload_json}
                    if len(batch) < self._batch_size:
                        break
                current_draining = self._supervisor.draining_for
                if current_draining != last_draining:
                    last_draining = current_draining
                    yield {"event": "ready", "data": json.dumps({"latest_event_id": cursor})}
                await wake_event.wait()
        finally:
            unsubscribe()

    async def get_events(self, request: Request) -> Response:
        return EventSourceResponse(self._stream_events(request), ping=_SSE_PING_INTERVAL_SECONDS)


class _RevalidatingStaticFiles(StaticFiles):
    """Serve fresh dashboard HTML and revalidate static assets via ETag."""

    def is_not_modified(self, response_headers: Headers, request_headers: Headers) -> bool:
        if response_headers.get("content-type", "").startswith("text/html"):
            return False
        return super().is_not_modified(response_headers, request_headers)

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["cache-control"] = "no-store"
        elif response.status_code in (200, 304):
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
    review_bridge: ReviewBridge | None = None,
    dispatch_client: AgentLayerClient | None = None,
    updater: Updater | None = None,
    sse_replay_batch_size: int = _SSE_REPLAY_BATCH_SIZE,
) -> Starlette:
    """Construct the Starlette ASGI app backed by a running `Supervisor`."""
    _require_built_ui()
    bridge = review_bridge if review_bridge is not None else ReviewBridge(supervisor)
    al_dispatch = (
        dispatch_client
        if dispatch_client is not None
        else AgentLayer(supervisor.agent_layer_executable or DEFAULT_AGENT_LAYER_EXECUTABLE)
    )
    device_name = (settings.device_name or "").strip() or socket.gethostname().split(".", 1)[0]
    handlers = _ApiHandlers(
        supervisor, bridge, updater, batch_size=sse_replay_batch_size, device_name=device_name
    )
    routes = [
        Route("/api/health", handlers.get_health, methods=["GET"]),
        Route("/api/updates/check", handlers.post_update_check, methods=["POST"]),
        *dispatch_routes(al_dispatch),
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
        Route("/api/groups", handlers.get_groups, methods=["GET"]),
        Route("/api/waits", handlers.get_waits, methods=["GET"]),
        Route("/api/stats", handlers.get_stats, methods=["GET"]),
        Route("/api/stats/unfinished", handlers.get_unfinished_stats, methods=["GET"]),
        Route("/api/stats/summary", handlers.get_stats_summary, methods=["GET"]),
        Route("/api/events", handlers.get_events, methods=["GET"]),
        Mount("/", app=_RevalidatingStaticFiles(directory=_UI_DIR, html=True)),
    ]

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            al_dispatch.detach()
            bridge.close()

    middlewares = [
        Middleware(
            TrustedHostMiddleware,
            allowed_hosts=build_allowed_hosts(settings.host, settings.allowed_hosts),
            www_redirect=False,
        ),
        Middleware(DispatchOriginGuardMiddleware),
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
            InvalidDeviceError: _json_error_handler(422),
            StartRejectedError: _json_error_handler(422),
            ReviewRequestError: _json_error_handler(400),
            JobNotFoundError: _json_error_handler(404),
            WorkflowNotFoundError: _json_error_handler(404),
            UnknownWaitError: _json_error_handler(404),
            DuplicateDeviceError: _json_error_handler(409),
            EngineDrainingError: _json_error_handler(409),
            JobStateError: _json_error_handler(409),
            JobBusyError: _json_error_handler(409),
            StaleWaitError: _json_error_handler(409),
            ReviewLaunchError: _json_error_handler(502),
            ReviewUnavailableError: _json_error_handler(503),
        },
    )


class _GracefulServer(uvicorn.Server):
    """Uvicorn server that exits cleanly (code 0) on SIGTERM without touching detached runners."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.signal_exit = False

    def handle_exit(self, sig: int, frame: Any) -> None:
        self.signal_exit = True
        if sig == signal.SIGTERM:
            self.should_exit = True
            return
        super().handle_exit(sig, frame)


def serve(
    state_dir: Path,
    *,
    settings: ServeSettings,
    agent_layer_executable: str | None = None,
    installed_version: str | None = None,
    install_root: Path | None = None,
) -> int:
    """Start the supervisor and HTTP/SSE daemon; return 75 for update restart or 0 on shutdown."""
    from castle_steward_engine.engine import configure_engine_logging

    configure_engine_logging()
    validate_bind_host(settings.host, allow_non_loopback=settings.allow_non_loopback)
    _require_built_ui()
    restart_requested = threading.Event()
    with Supervisor(
        state_dir,
        max_runners=settings.max_runners,
        poll_interval_seconds=settings.poll_interval_seconds,
        agent_layer_executable=agent_layer_executable,
        installed_version=installed_version,
        install_root=install_root,
    ) as supervisor:
        bridge = ReviewBridge(supervisor)

        def _request_restart() -> None:
            restart_requested.set()
            server.should_exit = True

        updater: Updater | None = None
        if install_root is not None and settings.auto_update:
            updater = Updater(
                install_root=install_root,
                running_version=supervisor.running_version,
                supervisor=supervisor,
                review_bridge=bridge,
                release_url=settings.release_url,
                extra_wheel_release_url=settings.extra_wheel_release_url,
                extra_wheel_github_app_id=settings.extra_wheel_github_app_id,
                extra_wheel_github_app_private_key_file=(
                    settings.extra_wheel_github_app_private_key_file
                ),
                interval_seconds=settings.update_interval_seconds,
                on_restart=_request_restart,
            )
        app = create_app(supervisor, settings=settings, review_bridge=bridge, updater=updater)
        config = uvicorn.Config(
            app,
            host=settings.host,
            port=settings.port,
            timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
            log_level="warning",
        )
        server = _GracefulServer(config)
        if updater is not None:
            updater.start()
        try:
            server.run()
        finally:
            if updater is not None:
                updater.stop()
    return UPDATE_RESTART_EXIT_CODE if restart_requested.is_set() and not server.signal_exit else 0
