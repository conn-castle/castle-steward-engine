"""Stateless HTTP routes wrapping `al dispatch` directly with zero DB/Supervisor coupling."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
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
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from castle_steward_engine.agent_layer import (
    AgentLayerClient,
    DispatchOutput,
    DispatchResult,
    OutputArtifact,
    WaitCondition,
)
from castle_steward_engine.errors import (
    AgentLayerError,
    DispatchOriginError,
    NoProviderConversationError,
    WaitDetachedError,
)
from castle_steward_engine.waits import NonBlankStr
from castle_steward_engine.workflow import AgentSpec, SandboxMode, validate_allowed_skills

_DISPATCH_PREFIX = "/api/dispatch"
_ORIGIN_FORBIDDEN_MESSAGE = "Browser-originated requests are not allowed on /api/dispatch/*"
_PROMPT_FILE_MODE = 0o600
_SECURITY_HEADERS = {
    "x-frame-options": "DENY",
    "content-security-policy": "frame-ancestors 'none'",
}

__all__ = [
    "DispatchContinueRequest",
    "DispatchInvocationRequest",
    "DispatchOriginGuardMiddleware",
    "DispatchOutput",
    "DispatchOutputRequest",
    "DispatchReserveRequest",
    "DispatchStartRequest",
    "DispatchWaitRequest",
    "dispatch_exception_handlers",
    "dispatch_routes",
]


def _reject_blank_or_nul_path(value: Any) -> Any:
    if isinstance(value, str) and (not value.strip() or "\x00" in value):
        raise ValueError("workdir must be a non-empty absolute path")
    if isinstance(value, Path) and "\x00" in str(value):
        raise ValueError("workdir must not contain NUL bytes")
    return value


def _validate_workdir(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError(f"workdir must be an absolute path: {path}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"workdir does not exist: {path}") from exc
    if not resolved.is_dir():
        raise ValueError(f"workdir must be an existing directory: {path}")
    agent_layer_dir = resolved / ".agent-layer"
    try:
        is_real_dir = not agent_layer_dir.is_symlink() and agent_layer_dir.is_dir()
    except OSError as exc:
        raise ValueError(f"workdir .agent-layer/ directory is not accessible: {path}") from exc
    if not is_real_dir:
        raise ValueError(f"workdir must contain a real .agent-layer/ directory: {path}")
    return resolved


_WorkdirPath = Annotated[
    Path, BeforeValidator(_reject_blank_or_nul_path), AfterValidator(_validate_workdir)
]


class _WorkdirRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workdir: _WorkdirPath


class DispatchReserveRequest(_WorkdirRequest):
    handle: NonBlankStr | None = None


class DispatchStartRequest(_WorkdirRequest):
    reservation_handle: NonBlankStr
    invocation_id: NonBlankStr
    agent: AgentSpec
    prompt: NonBlankStr
    role: NonBlankStr = "dispatch"
    allowed_skills: tuple[NonBlankStr, ...] | None = None
    sandbox: SandboxMode = SandboxMode.HOST

    @field_validator("allowed_skills")
    @classmethod
    def _validate_skills(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        return validate_allowed_skills(value)


class DispatchContinueRequest(_WorkdirRequest):
    handle: NonBlankStr
    reservation_id: NonBlankStr
    prompt: NonBlankStr


class DispatchInvocationRequest(_WorkdirRequest):
    invocation_id: NonBlankStr


class DispatchWaitRequest(_WorkdirRequest):
    invocation_id: NonBlankStr
    condition: WaitCondition = "termination_confirmed"
    timeout_seconds: StrictInt = Field(default=30, ge=1, le=60)


class DispatchOutputRequest(_WorkdirRequest):
    invocation_id: NonBlankStr
    artifact: OutputArtifact = "final_answer"
    offset: StrictInt = Field(default=0, ge=0)


def _is_dispatch_path(path: str) -> bool:
    return path == _DISPATCH_PREFIX or path.startswith(f"{_DISPATCH_PREFIX}/")


class DispatchOriginGuardMiddleware:
    """Reject any `/api/dispatch/*` request carrying an `Origin` header before CORS runs."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and _is_dispatch_path(scope.get("path", ""))
            and "origin" in Headers(scope=scope)
        ):
            payload = {
                "error": DispatchOriginError.__name__,
                "message": _ORIGIN_FORBIDDEN_MESSAGE,
            }
            await JSONResponse(payload, status_code=403, headers=_SECURITY_HEADERS)(
                scope, receive, send
            )
            return
        await self.app(scope, receive, send)


@contextmanager
def _private_prompt_file(prompt: str) -> Iterator[Path]:
    """Write `prompt` to a private 0600 temp file and remove it reliably on exit."""
    fd, raw_path = tempfile.mkstemp(prefix="stew-dispatch-prompt-", suffix=".md")
    path = Path(raw_path)
    try:
        try:
            os.fchmod(fd, _PROMPT_FILE_MODE)
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            fh.write(prompt)
            fh.flush()
        yield path
    finally:
        with suppress(FileNotFoundError):
            path.unlink()


async def _parse_request[M: BaseModel](model_cls: type[M], request: Request) -> M:
    if "origin" in request.headers:
        raise DispatchOriginError(_ORIGIN_FORBIDDEN_MESSAGE)
    raw = await request.body()
    try:
        return model_cls.model_validate_json(raw)
    except (ValidationError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class _DispatchHandlers:
    """HTTP handlers delegating `/api/dispatch/*` calls directly to `AgentLayerClient`."""

    def __init__(self, client: AgentLayerClient) -> None:
        self._client = client

    async def post_options(self, request: Request) -> Response:
        payload = await _parse_request(_WorkdirRequest, request)
        options = await run_in_threadpool(self._client.options, payload.workdir)
        return JSONResponse(
            {name: agent.model_dump(mode="json") for name, agent in options.items()}
        )

    async def post_quota(self, request: Request) -> Response:
        payload = await _parse_request(_WorkdirRequest, request)
        snapshot = await run_in_threadpool(self._client.quota, payload.workdir)
        return JSONResponse(snapshot.model_dump(mode="json"))

    async def post_reserve(self, request: Request) -> Response:
        payload = await _parse_request(DispatchReserveRequest, request)
        if payload.handle is None:
            result = await run_in_threadpool(self._client.reserve_start, payload.workdir)
        else:
            result = await run_in_threadpool(
                self._client.reserve_continue, payload.workdir, payload.handle
            )
        return JSONResponse(result.model_dump(mode="json"))

    def _start_sync(self, payload: DispatchStartRequest) -> DispatchResult:
        with _private_prompt_file(payload.prompt) as prompt_file:
            return self._client.start(
                payload.workdir,
                reservation_handle=payload.reservation_handle,
                invocation_id=payload.invocation_id,
                agent=payload.agent,
                prompt_file=prompt_file,
                mcp_config=None,
                role=payload.role,
                allowed_skills=payload.allowed_skills,
                sandbox=payload.sandbox,
            )

    async def post_start(self, request: Request) -> Response:
        payload = await _parse_request(DispatchStartRequest, request)
        result = await run_in_threadpool(self._start_sync, payload)
        return JSONResponse(result.model_dump(mode="json"))

    def _continue_sync(self, payload: DispatchContinueRequest) -> DispatchResult:
        with _private_prompt_file(payload.prompt) as prompt_file:
            return self._client.continue_session(
                payload.workdir,
                handle=payload.handle,
                reservation_id=payload.reservation_id,
                prompt_file=prompt_file,
            )

    async def post_continue(self, request: Request) -> Response:
        payload = await _parse_request(DispatchContinueRequest, request)
        result = await run_in_threadpool(self._continue_sync, payload)
        return JSONResponse(result.model_dump(mode="json"))

    async def post_inspect(self, request: Request) -> Response:
        payload = await _parse_request(DispatchInvocationRequest, request)
        result = await run_in_threadpool(
            self._client.inspect, payload.workdir, payload.invocation_id
        )
        return JSONResponse(result.model_dump(mode="json"))

    async def post_wait(self, request: Request) -> Response:
        payload = await _parse_request(DispatchWaitRequest, request)
        result = await run_in_threadpool(
            self._client.wait,
            payload.workdir,
            payload.invocation_id,
            condition=payload.condition,
            timeout_seconds=payload.timeout_seconds,
        )
        return JSONResponse(result.model_dump(mode="json"))

    async def post_output(self, request: Request) -> Response:
        payload = await _parse_request(DispatchOutputRequest, request)
        result = await run_in_threadpool(
            self._client.output,
            payload.workdir,
            payload.invocation_id,
            artifact=payload.artifact,
            offset=payload.offset,
        )
        return JSONResponse(result.model_dump(mode="json"))

    async def post_cancel(self, request: Request) -> Response:
        payload = await _parse_request(DispatchInvocationRequest, request)
        result = await run_in_threadpool(
            self._client.cancel, payload.workdir, payload.invocation_id
        )
        return JSONResponse(result.model_dump(mode="json"))


async def _dispatch_origin_handler(_request: Request, exc: Exception) -> Response:
    return JSONResponse({"error": type(exc).__name__, "message": str(exc)}, status_code=403)


async def _no_provider_conversation_handler(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, NoProviderConversationError)
    return JSONResponse(
        {
            "error": type(exc).__name__,
            "message": str(exc),
            "returncode": exc.returncode,
            "provider_acceptance_unknown": exc.provider_acceptance_unknown,
        },
        status_code=409,
    )


async def _agent_layer_error_handler(_request: Request, exc: Exception) -> Response:
    assert isinstance(exc, AgentLayerError)
    return JSONResponse(
        {
            "error": type(exc).__name__,
            "message": str(exc),
            "returncode": exc.returncode,
        },
        status_code=502,
    )


async def _wait_detached_handler(_request: Request, exc: Exception) -> Response:
    return JSONResponse({"error": type(exc).__name__, "message": str(exc)}, status_code=503)


def dispatch_exception_handlers() -> dict[type[Exception], Any]:
    """Return Starlette exception handlers mapping dispatch errors to structured JSON."""
    return {
        DispatchOriginError: _dispatch_origin_handler,
        NoProviderConversationError: _no_provider_conversation_handler,
        AgentLayerError: _agent_layer_error_handler,
        WaitDetachedError: _wait_detached_handler,
    }


def dispatch_routes(client: AgentLayerClient) -> list[Route]:
    """Build the `/api/dispatch/*` Starlette route table backed by `client`."""
    handlers = _DispatchHandlers(client)
    return [
        Route(f"{_DISPATCH_PREFIX}/options", handlers.post_options, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/quota", handlers.post_quota, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/reserve", handlers.post_reserve, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/start", handlers.post_start, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/continue", handlers.post_continue, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/inspect", handlers.post_inspect, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/wait", handlers.post_wait, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/output", handlers.post_output, methods=["POST"]),
        Route(f"{_DISPATCH_PREFIX}/cancel", handlers.post_cancel, methods=["POST"]),
    ]
