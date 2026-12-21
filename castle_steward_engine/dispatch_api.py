"""Stateless HTTP routes for Agent Layer dispatch."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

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

from castle_steward_engine.agent_layer import (
    AgentLayerClient,
    DispatchOutput,
    DispatchResult,
    OutputArtifact,
    WaitCondition,
)
from castle_steward_engine.errors import AgentLayerError, NoProviderConversationError
from castle_steward_engine.waits import NonBlankStr
from castle_steward_engine.workflow import (
    AgentSpec,
    AvailableAgent,
    SandboxMode,
    validate_allowed_skills,
)

_PREFIX = "/api/dispatch"


class _WorkdirRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workdir: Path

    @field_validator("workdir")
    @classmethod
    def _validate_workdir(cls, path: Path) -> Path:
        if not path.is_absolute():
            raise ValueError("workdir must be an absolute path")
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Cannot resolve workdir: {path}") from exc
        if not (resolved / ".agent-layer").is_dir(follow_symlinks=False):
            raise ValueError("workdir must contain a real .agent-layer/ directory")
        return resolved


class DispatchReserveRequest(_WorkdirRequest):
    handle: NonBlankStr | None = None


class DispatchInvocationRequest(_WorkdirRequest):
    invocation_id: NonBlankStr


class DispatchStartRequest(DispatchInvocationRequest):
    reservation_handle: NonBlankStr
    agent: AgentSpec
    prompt: NonBlankStr
    role: NonBlankStr = "dispatch"
    allowed_skills: Annotated[
        tuple[NonBlankStr, ...] | None, AfterValidator(validate_allowed_skills)
    ] = None
    sandbox: SandboxMode = SandboxMode.HOST


class DispatchContinueRequest(_WorkdirRequest):
    handle: NonBlankStr
    reservation_id: NonBlankStr
    prompt: NonBlankStr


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


async def dispatch_error(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AgentLayerError)
    payload = {"error": type(exc).__name__, "message": str(exc), "returncode": exc.returncode}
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
    name: str, model: type[M], call: Callable[[M], BaseModel | dict[str, AvailableAgent]]
) -> Route:
    def dispatch(body: bytes) -> JSONResponse:
        try:
            payload = model.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        result = call(payload)
        if isinstance(result, dict):
            return JSONResponse({k: v.model_dump(mode="json") for k, v in result.items()})
        return JSONResponse(result.model_dump(mode="json"))

    async def endpoint(request: Request) -> JSONResponse:
        return await run_in_threadpool(dispatch, await request.body())

    return Route(f"{_PREFIX}/{name}", endpoint, methods=["POST"], name=f"dispatch_{name}")


def dispatch_routes(client: AgentLayerClient) -> list[Route]:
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
        _post("wait", DispatchWaitRequest, wait),
        _post("output", DispatchOutputRequest, output),
        _post(
            "cancel", DispatchInvocationRequest, lambda r: client.cancel(r.workdir, r.invocation_id)
        ),
    ]
