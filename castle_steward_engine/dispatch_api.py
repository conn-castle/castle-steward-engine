"""Stateless HTTP routes for Agent Layer dispatch."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any

from anyio import CapacityLimiter, to_thread
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
)
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send

from castle_steward_engine.agent_layer.client import (
    AgentLayerClient,
    DispatchOutput,
    DispatchResult,
    OutputArtifact,
    WaitCondition,
)
from castle_steward_engine.agent_layer.workspace import AGENT_LAYER_DIR
from castle_steward_engine.errors import (
    AgentLayerError,
    NoProviderConversationError,
    WaitDetachedError,
)
from castle_steward_engine.sdk.providers import AgentSpec, SandboxMode, validate_allowed_skills
from castle_steward_engine.sdk.waits import NonBlankStr

_PREFIX = "/api/dispatch"
# Isolate blocking long-poll waits from Starlette's default threadpool and cap concurrency.
_MAX_CONCURRENT_WAITS = 16


def _validate_cli_token(value: str) -> str:
    if "\x00" in value:
        raise ValueError("Value must not contain NUL bytes")
    if value.startswith("-"):
        raise ValueError("Value must not start with '-'")
    return value


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must not be empty or blank")
    return value


_CliToken = Annotated[NonBlankStr, AfterValidator(_validate_cli_token)]
_PromptStr = Annotated[str, AfterValidator(_require_non_blank)]


class _WorkdirRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workdir: Path

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, path: Path) -> Path:
        if "\x00" in str(path):
            raise ValueError("workdir must not contain NUL bytes")
        if not path.is_absolute():
            raise ValueError("workdir must be an absolute path")
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Cannot resolve workdir: {path}") from exc
        if not (resolved / AGENT_LAYER_DIR).is_dir(follow_symlinks=False):
            raise ValueError(f"workdir must contain a real {AGENT_LAYER_DIR}/ directory")
        return resolved


class DispatchReserveRequest(_WorkdirRequest):
    handle: _CliToken | None = None


class DispatchInvocationRequest(_WorkdirRequest):
    invocation_id: _CliToken


class DispatchStartRequest(DispatchInvocationRequest):
    reservation_handle: _CliToken
    agent: AgentSpec
    prompt: _PromptStr
    role: _CliToken = "dispatch"
    allowed_skills: Annotated[tuple[str, ...] | None, AfterValidator(validate_allowed_skills)] = (
        None
    )
    sandbox: SandboxMode = SandboxMode.HOST

    @field_validator("agent")
    @classmethod
    def _validate_agent(cls, spec: AgentSpec) -> AgentSpec:
        for value in (spec.agent, spec.model, spec.reasoning_effort):
            if value is not None:
                _validate_cli_token(value)
        return spec


class DispatchContinueRequest(_WorkdirRequest):
    handle: _CliToken
    reservation_id: _CliToken
    prompt: _PromptStr


class DispatchWaitRequest(DispatchInvocationRequest):
    condition: WaitCondition = "termination_confirmed"
    timeout_seconds: StrictInt = Field(default=30, ge=1, le=60)


class DispatchOutputRequest(DispatchInvocationRequest):
    artifact: OutputArtifact = "final_answer"
    offset: StrictInt = Field(default=0, ge=0)


class DispatchOriginGuardMiddleware:
    """Reject browser requests, including preflight, before dashboard CORS runs."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = get_route_path(scope) if scope["type"] == "http" else ""
        if (path == _PREFIX or path.startswith(f"{_PREFIX}/")) and "origin" in Headers(scope=scope):
            response = JSONResponse(
                {"error": "DispatchOriginError", "message": "Browser dispatch is forbidden"},
                status_code=403,
                headers={
                    "x-frame-options": "DENY",
                    "content-security-policy": "frame-ancestors 'none'",
                },
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _dispatch_error_response(exc: AgentLayerError) -> JSONResponse:
    message = exc.stderr.strip() or str(exc)
    payload: dict[str, Any] = {
        "error": type(exc).__name__,
        "message": message,
        "returncode": exc.returncode,
    }
    if isinstance(exc, NoProviderConversationError):
        payload["provider_acceptance_unknown"] = exc.provider_acceptance_unknown
        return JSONResponse(payload, status_code=409)
    return JSONResponse(payload, status_code=502)


@contextmanager
def _prompt_file(prompt: str) -> Iterator[Path]:
    # NamedTemporaryFile creates a private file (0600) and unlinks it on context exit.
    with NamedTemporaryFile(mode="w", encoding="utf-8", delete_on_close=False) as file:
        file.write(prompt)
        file.close()
        yield Path(file.name)


def _post[M: _WorkdirRequest](
    name: str,
    model: type[M],
    call: Callable[[M], BaseModel],
    *,
    limiter: CapacityLimiter | None = None,
) -> Route:
    def dispatch(body: bytes) -> JSONResponse:
        try:
            payload = model.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        try:
            result = call(payload)
        except AgentLayerError as exc:
            return _dispatch_error_response(exc)
        except WaitDetachedError as exc:
            return JSONResponse({"error": type(exc).__name__, "message": str(exc)}, status_code=503)
        # raw_usage and usage_warning are engine-internal DispatchResult telemetry.
        return JSONResponse(result.model_dump(mode="json", exclude={"raw_usage", "usage_warning"}))

    async def endpoint(request: Request) -> JSONResponse:
        body = await request.body()
        if limiter is not None:
            return await to_thread.run_sync(dispatch, body, limiter=limiter)
        return await run_in_threadpool(dispatch, body)

    return Route(f"{_PREFIX}/{name}", endpoint, methods=["POST"], name=f"dispatch_{name}")


def dispatch_routes(
    client: AgentLayerClient, *, max_concurrent_waits: int = _MAX_CONCURRENT_WAITS
) -> list[Route]:
    wait_limiter = CapacityLimiter(max_concurrent_waits)

    def reserve(req: DispatchReserveRequest) -> DispatchResult:
        if req.handle is None:
            return client.reserve_start(req.workdir)
        return client.reserve_continue(req.workdir, req.handle)

    def start(req: DispatchStartRequest) -> DispatchResult:
        with _prompt_file(req.prompt) as path:
            return client.start(
                req.workdir,
                reservation_handle=req.reservation_handle,
                invocation_id=req.invocation_id,
                agent=req.agent,
                prompt_file=path,
                role=req.role,
                allowed_skills=req.allowed_skills,
                sandbox=req.sandbox,
            )

    def resume(req: DispatchContinueRequest) -> DispatchResult:
        with _prompt_file(req.prompt) as path:
            return client.continue_session(
                req.workdir, handle=req.handle, reservation_id=req.reservation_id, prompt_file=path
            )

    def wait(req: DispatchWaitRequest) -> DispatchResult:
        return client.wait(
            req.workdir,
            req.invocation_id,
            condition=req.condition,
            timeout_seconds=req.timeout_seconds,
        )

    def output(req: DispatchOutputRequest) -> DispatchOutput:
        return client.output(
            req.workdir, req.invocation_id, artifact=req.artifact, offset=req.offset
        )

    return [
        _post("options", _WorkdirRequest, lambda r: client.options(r.workdir)),
        _post("quota", _WorkdirRequest, lambda r: client.quota(r.workdir)),
        _post("reserve", DispatchReserveRequest, reserve),
        _post("start", DispatchStartRequest, start),
        _post("continue", DispatchContinueRequest, resume),
        _post(
            "inspect",
            DispatchInvocationRequest,
            lambda r: client.inspect(r.workdir, r.invocation_id),
        ),
        _post("wait", DispatchWaitRequest, wait, limiter=wait_limiter),
        _post("output", DispatchOutputRequest, output),
        _post(
            "cancel", DispatchInvocationRequest, lambda r: client.cancel(r.workdir, r.invocation_id)
        ),
    ]
