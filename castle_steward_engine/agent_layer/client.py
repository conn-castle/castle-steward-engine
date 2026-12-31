"""Thin subprocess client for Agent Layer."""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from castle_steward_engine.agent_layer.wire import DispatchOptions, parse_quota_snapshot
from castle_steward_engine.agent_layer.workspace import agent_layer_lock
from castle_steward_engine.errors import (
    AgentLayerError,
    NoProviderConversationError,
    WaitDetachedError,
)
from castle_steward_engine.sdk.events import TurnUsage
from castle_steward_engine.sdk.providers import (
    AgentDiscovery,
    AgentLayerInspect,
    AgentSpec,
    AvailableAgent,
    QuotaSnapshot,
    SandboxMode,
)
from castle_steward_engine.sdk.waits import NonBlankStr

DEFAULT_AGENT_LAYER_EXECUTABLE = "al"
DEFAULT_DISPATCH_MAX_DEPTH = 2
# First version whose `al dispatch options` accepts `--no-live-models`.
MIN_AGENT_LAYER_VERSION: Final[tuple[int, int, int]] = (1, 14, 3)
_DEV_VERSION = "dev"  # Printed by source builds, which have no version number to compare.
EXIT_RESERVATION_EXPIRED = 81
EXIT_RESERVATION_ALREADY_STARTED = 82
EXIT_RESERVATION_CANCELLED = 83
EXIT_QUOTA_PARTIAL = 84
EXIT_QUOTA_NONE = 85
EXIT_RESERVATION_NEVER_STARTED = 86
EXIT_CONTINUATION_ACCEPTANCE_UNKNOWN = 87
_NO_PROVIDER_CONVERSATION_EXIT_CODES: Final[frozenset[int]] = frozenset(
    {
        EXIT_RESERVATION_EXPIRED,
        EXIT_RESERVATION_CANCELLED,
        EXIT_RESERVATION_NEVER_STARTED,
    }
)
TERMINAL_DISPATCH_STATES: Final[frozenset[str]] = frozenset({"completed", "failed", "cancelled"})
WaitCondition = Literal["terminal", "termination_confirmed"]
OutputArtifact = Literal["final_answer", "events"]
# Bounded timeout for Agent Layer commands other than blocking `dispatch wait`.
_COMMAND_TIMEOUT_SECONDS = 60.0
# Short timeout for non-blocking `inspect` probes performed inside bounded `wait()`.
_WAIT_INSPECT_TIMEOUT_SECONDS = 5.0
# Retry transient local `al dispatch wait` crashes (e.g., brief CLI glitch) before failing;
# each retry inspects the remote dispatch first so already-terminated runs return immediately.
_MAX_UNEXPECTED_WAITER_DEATHS = 10
_UNEXPECTED_WAITER_BACKOFF_SECONDS = 0.05
# Grace period after SIGTERM before escalating to SIGKILL on local `al dispatch wait` subprocesses.
_DETACH_TERMINATE_GRACE_SECONDS = 1.0


def is_reservation_expired(exc: AgentLayerError) -> bool:
    """Whether `al` refused to launch because the reservation expired before it started."""
    return exc.returncode == EXIT_RESERVATION_EXPIRED


class DispatchResult(BaseModel):
    """JSON Result payload returned by `al dispatch` commands (`agentdispatch.Result`).

    Uses `extra="ignore"` so additive fields from newer `agent-layer` CLI versions remain
    forward-compatible while the required fields the engine reads stay strictly validated.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    handle: NonBlankStr
    invocation_id: NonBlankStr
    state: NonBlankStr
    error: str | None = None
    auth_required: bool = False
    termination_confirmed: bool = False
    condition_met: bool | None = None
    usage: TurnUsage | None = None
    raw_usage: dict[str, Any] | None = None
    usage_warning: str | None = None

    @property
    def is_confirmed_terminal(self) -> bool:
        """True iff this dispatch reached a terminal state with confirmed termination."""
        return self.state in TERMINAL_DISPATCH_STATES and self.termination_confirmed


class DispatchOutput(BaseModel):
    """Bounded UTF-8 output page returned by `al dispatch output`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    offset: int = Field(ge=0)
    next_offset: int = Field(ge=0)
    size_bytes: int = Field(ge=0)


class AgentLayerClient(Protocol):
    """Protocol implemented by `AgentLayer` and in-process test doubles."""

    def sync_if_unsynced(self, workdir: Path) -> None: ...

    def inspect_config(self, workdir: Path) -> AgentLayerInspect: ...

    def options(self, workdir: Path | None = None) -> DispatchOptions: ...

    def discover(self, workdir: Path | None = None) -> AgentDiscovery: ...

    def quota(self, workdir: Path | None = None) -> QuotaSnapshot: ...

    def reserve_start(self, workdir: Path) -> DispatchResult: ...

    def start(
        self,
        workdir: Path,
        *,
        reservation_handle: str,
        invocation_id: str,
        agent: AgentSpec,
        prompt_file: Path,
        mcp_config: Path | None = None,
        role: str,
        allowed_skills: tuple[str, ...] | None = None,
        sandbox: SandboxMode = SandboxMode.HOST,
    ) -> DispatchResult: ...

    def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult: ...

    def continue_session(
        self,
        workdir: Path,
        *,
        handle: str,
        reservation_id: str,
        prompt_file: Path,
    ) -> DispatchResult: ...

    def wait(
        self,
        workdir: Path,
        invocation_id: str,
        *,
        condition: WaitCondition = "termination_confirmed",
        timeout_seconds: float | None = None,
    ) -> DispatchResult: ...

    def output(
        self,
        workdir: Path,
        invocation_id: str,
        *,
        artifact: OutputArtifact = "final_answer",
        offset: int = 0,
    ) -> DispatchOutput: ...

    def cancel(self, workdir: Path, invocation_id: str) -> DispatchResult: ...

    def inspect(
        self, workdir: Path, invocation_id: str, *, timeout: float = _COMMAND_TIMEOUT_SECONDS
    ) -> DispatchResult: ...

    def detach(self) -> None: ...

    def is_detaching(self) -> bool: ...


@dataclass(frozen=True)
class StartAgentLayerAdapter:
    """`StartAgentLayerAccess` over a client. By default there is no job to stop."""

    _client: AgentLayerClient
    check_stop: Callable[[], None] = lambda: None

    def inspect(self, workdir: Path) -> AgentLayerInspect:
        with agent_layer_lock(workdir, self.check_stop, inspect=True):
            return self._client.inspect_config(workdir)

    def discover(self, workdir: Path | None = None) -> AgentDiscovery:
        return self._client.discover(workdir)

    def available_agents(self, workdir: Path | None = None) -> dict[str, AvailableAgent]:
        return self.discover(workdir).agents


@dataclass(frozen=True)
class AgentLayerAdapter(StartAgentLayerAdapter):
    """`AgentLayerAccess` for a running job."""

    on_quota: Callable[[QuotaSnapshot, Path | None], None] = field(kw_only=True)

    def quota(self, workdir: Path | None = None) -> QuotaSnapshot:
        snapshot = self._client.quota(workdir)
        self.on_quota(snapshot, workdir)
        return snapshot

    def sync(self, workdir: Path) -> None:
        with agent_layer_lock(workdir, self.check_stop):
            self._client.sync_if_unsynced(workdir)


_USAGE_KEYS = (
    "model",
    "input_tokens",
    "output_tokens",
    "cached_input_tokens",
    "cache_creation_tokens",
    "cost_usd",
    "cost_kind",
)


class _DispatchResultWire(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    handle: NonBlankStr
    invocation_id: NonBlankStr
    state: NonBlankStr
    error: str | None = None
    failure_kind: str | None = None
    termination_confirmed: bool = False
    condition_met: bool | None = None
    usage: Any = None


def resolve_turn_usage(
    raw: Mapping[str, Any], *, fallback_model: str | None = None
) -> tuple[TurnUsage | None, str | None]:
    """Validate an `al dispatch` wire `usage` dict into a normalized `TurnUsage`.

    Returns `(usage, None)` on success, or `(None, warning_message)` when the payload is
    incomplete or malformed so telemetry defects never break a finished turn.
    """
    filtered = {k: raw[k] for k in _USAGE_KEYS if k in raw and raw[k] is not None}
    raw_model = filtered.get("model")
    if isinstance(raw_model, str) and not raw_model.strip():
        filtered.pop("model", None)
    if "model" not in filtered and fallback_model is not None:
        filtered["model"] = fallback_model
    try:
        return TurnUsage.model_validate(filtered), None
    except ValidationError as exc:
        dropped_cost = raw.get("cost_usd")
        cost_note = (
            f" (dropped cost_usd={dropped_cost!r})"
            if dropped_cost is not None
            else " (no cost_usd present)"
        )
        return None, f"Ignoring malformed al dispatch usage payload{cost_note}: {exc}"


def _parse_dispatch_result(
    stdout: str, *, returncode: int | None = None, stderr: str = ""
) -> DispatchResult:
    try:
        wire = _DispatchResultWire.model_validate_json(stdout)
    except ValidationError as exc:
        raise AgentLayerError(
            f"Invalid al dispatch result payload: {exc}",
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
        ) from exc
    usage: TurnUsage | None = None
    raw_usage: dict[str, Any] | None = None
    usage_warning: str | None = None
    if wire.usage is not None:
        if isinstance(wire.usage, dict):
            parsed, _ = resolve_turn_usage(wire.usage)
            if parsed is not None:
                usage = parsed
            else:
                raw_usage = dict(wire.usage)
        else:
            usage_warning = (
                f"Ignoring non-object al dispatch usage payload ({type(wire.usage).__name__})"
            )
    return DispatchResult(
        handle=wire.handle,
        invocation_id=wire.invocation_id,
        state=wire.state,
        error=wire.error,
        auth_required=wire.failure_kind == "auth_required",
        termination_confirmed=wire.termination_confirmed,
        condition_met=wire.condition_met,
        usage=usage,
        raw_usage=raw_usage,
        usage_warning=usage_warning,
    )


def _signal_wait_group(process: subprocess.Popen[str], sig: signal.Signals) -> None:
    """Signal the isolated `start_new_session=True` wait process group (never remote workers)."""
    pid = getattr(process, "pid", None)
    if isinstance(pid, int) and pid > 0:
        with contextlib.suppress(OSError):
            os.killpg(pid, sig)
    with contextlib.suppress(OSError):
        if sig == signal.SIGKILL:
            process.kill()
        else:
            process.terminate()


class AgentLayer:
    """Agent Layer CLI wrapper with instance-scoped tracking for local wait subprocesses."""

    def __init__(self, executable: str = DEFAULT_AGENT_LAYER_EXECUTABLE) -> None:
        self._executable = executable
        self._wait_lock = threading.Lock()
        self._detaching = False
        self._active_waits: set[subprocess.Popen[str]] = set()

    def detach(self) -> None:
        """Terminate only tracked local wait subprocesses (leaving remote workers untouched)."""
        with self._wait_lock:
            self._detaching = True
            processes = list(self._active_waits)
        for process in processes:
            _signal_wait_group(process, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=_DETACH_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                _signal_wait_group(process, signal.SIGKILL)
                with contextlib.suppress(OSError):
                    process.wait()
            except OSError:
                pass

    def is_detaching(self) -> bool:
        """True once `detach()` has been called on this client instance."""
        with self._wait_lock:
            return self._detaching

    def _check_not_detaching(self, invocation_id: str) -> None:
        if self.is_detaching():
            raise WaitDetachedError(f"Detached while waiting for {invocation_id}")

    def _run_wait_subprocess(
        self, cmd: list[str], *, cwd: Path, invocation_id: str, timeout: float | None
    ) -> tuple[int, str, str] | None:
        with self._wait_lock:
            if self._detaching:
                raise WaitDetachedError(f"Detached while waiting for {invocation_id}")
            try:
                process = subprocess.Popen(
                    cmd,
                    cwd=str(cwd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
            except OSError as exc:
                raise AgentLayerError(f"Failed to execute `{self._executable}`: {exc}") from exc
            self._active_waits.add(process)
        timed_out = False
        stdout, stderr = "", ""
        try:
            stdout, stderr = (
                process.communicate() if timeout is None else process.communicate(timeout=timeout)
            )
        except subprocess.TimeoutExpired:
            timed_out = True
            # Kill the isolated wait process group, then close pipes and reap cleanly.
            with process:
                _signal_wait_group(process, signal.SIGKILL)
        finally:
            with self._wait_lock:
                self._active_waits.discard(process)
        self._check_not_detaching(invocation_id)
        if timed_out:
            return None
        return process.returncode, stdout, stderr

    def _run(
        self,
        args: list[str],
        *,
        workdir: Path | None,
        allow_exit_codes: tuple[int, ...] = (),
        timeout: float = _COMMAND_TIMEOUT_SECONDS,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self._executable, "-q", *args]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workdir) if workdir is not None else None,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise AgentLayerError(f"`{' '.join(cmd)}` timed out after {timeout:.0f}s") from exc
        except OSError as exc:
            raise AgentLayerError(f"Failed to execute `{self._executable}`: {exc}") from exc
        if proc.returncode != 0 and proc.returncode not in allow_exit_codes:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise AgentLayerError(
                f"`{' '.join(cmd)}` failed: {detail}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        return proc

    def sync_if_unsynced(self, workdir: Path) -> None:
        self._run(["sync", "--if-unsynced"], workdir=workdir)

    def _require_min_version(self, workdir: Path | None) -> None:
        """Check the version `al` runs in `workdir`, which the repository can pin."""
        checkout = workdir or Path.cwd()
        reported = self._run(["--version"], workdir=workdir).stdout.strip()
        if reported == _DEV_VERSION:
            return
        match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", reported)
        if match is None:
            raise AgentLayerError(
                f"`{self._executable} --version` in {checkout} printed {reported!r}, "
                "which is not a version number."
            )
        if tuple(map(int, match.groups())) < MIN_AGENT_LAYER_VERSION:
            required = ".".join(map(str, MIN_AGENT_LAYER_VERSION))
            raise AgentLayerError(
                f"{checkout} uses Agent Layer v{reported.removeprefix('v')}, but v{required} or "
                "newer is required. Run `al upgrade` in the repository's main checkout."
            )

    def inspect_config(self, workdir: Path) -> AgentLayerInspect:
        self._require_min_version(workdir)
        hint = f"Check Agent Layer configuration in {workdir}."
        try:
            proc = self._run(["inspect", "--json"], workdir=workdir)
        except AgentLayerError as exc:
            raise AgentLayerError(
                f"{exc} {hint}", returncode=exc.returncode, stdout=exc.stdout, stderr=exc.stderr
            ) from exc
        try:
            return AgentLayerInspect.model_validate_json(proc.stdout, strict=True)
        except ValidationError as exc:
            raise AgentLayerError(
                f"Invalid al inspect --json payload: {exc}. {hint}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            ) from exc

    def options(self, workdir: Path | None = None) -> DispatchOptions:
        self._require_min_version(workdir)
        proc = self._run(["dispatch", "options", "--no-live-models"], workdir=workdir)
        try:
            return DispatchOptions.model_validate_json(proc.stdout, strict=True, extra="ignore")
        except ValidationError as exc:
            raise AgentLayerError(
                f"Invalid al dispatch options payload: {exc}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            ) from exc

    def discover(self, workdir: Path | None = None) -> AgentDiscovery:
        return self.options(workdir).to_discovery()

    def quota(self, workdir: Path | None = None) -> QuotaSnapshot:
        """Parse `al -q dispatch quota` JSON telemetry into a `QuotaSnapshot`."""
        proc = self._run(
            ["dispatch", "quota", "--timeout", "45s"],
            workdir=workdir,
            allow_exit_codes=(EXIT_QUOTA_PARTIAL, EXIT_QUOTA_NONE),
        )
        try:
            return parse_quota_snapshot(proc.stdout)
        except ValidationError as exc:
            raise AgentLayerError(
                f"Invalid al dispatch quota payload: {exc}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            ) from exc

    def reserve_start(self, workdir: Path) -> DispatchResult:
        proc = self._run(["dispatch", "reserve"], workdir=workdir)
        return _parse_dispatch_result(proc.stdout, returncode=proc.returncode, stderr=proc.stderr)

    def start(
        self,
        workdir: Path,
        *,
        reservation_handle: str,
        invocation_id: str,
        agent: AgentSpec,
        prompt_file: Path,
        mcp_config: Path | None = None,
        role: str,
        allowed_skills: tuple[str, ...] | None = None,
        sandbox: SandboxMode = SandboxMode.HOST,
    ) -> DispatchResult:
        args = [
            "dispatch",
            "start",
            "--reservation",
            reservation_handle,
            "--agent",
            agent.agent,
            "--prompt-file",
            str(prompt_file),
            "--role",
            role,
            "--max-depth",
            str(DEFAULT_DISPATCH_MAX_DEPTH),
        ]
        if mcp_config is not None:
            args.extend(["--mcp-config", str(mcp_config)])
        if agent.model:
            args.extend(["--model", agent.model])
        if agent.reasoning_effort:
            args.extend(["--reasoning-effort", agent.reasoning_effort])
        if allowed_skills is not None:
            if not allowed_skills:
                args.append("--no-skills")
            else:
                for skill in allowed_skills:
                    args.extend(["--allow-skill", skill])
        if sandbox != SandboxMode.HOST:
            args.extend(["--sandbox", sandbox])
        proc = self._run(
            args, workdir=workdir, allow_exit_codes=(EXIT_RESERVATION_ALREADY_STARTED,)
        )
        if proc.returncode == EXIT_RESERVATION_ALREADY_STARTED:
            inspected = self.inspect(workdir, invocation_id)
            if inspected.handle != reservation_handle:
                raise AgentLayerError(
                    f"Reservation {reservation_handle!r} does not match invocation "
                    f"{invocation_id!r} (handle {inspected.handle!r})",
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                )
            return inspected
        return _parse_dispatch_result(proc.stdout, returncode=proc.returncode, stderr=proc.stderr)

    def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult:
        try:
            proc = self._run(["dispatch", "reserve", "--continue", handle], workdir=workdir)
        except AgentLayerError as exc:
            if exc.returncode == EXIT_CONTINUATION_ACCEPTANCE_UNKNOWN:
                raise NoProviderConversationError(
                    str(exc),
                    returncode=exc.returncode,
                    stdout=exc.stdout,
                    stderr=exc.stderr,
                    provider_acceptance_unknown=True,
                ) from exc
            if exc.returncode in _NO_PROVIDER_CONVERSATION_EXIT_CODES:
                raise NoProviderConversationError(
                    str(exc),
                    returncode=exc.returncode,
                    stdout=exc.stdout,
                    stderr=exc.stderr,
                ) from exc
            raise
        return _parse_dispatch_result(proc.stdout, returncode=proc.returncode, stderr=proc.stderr)

    def continue_session(
        self,
        workdir: Path,
        *,
        handle: str,
        reservation_id: str,
        prompt_file: Path,
    ) -> DispatchResult:
        args = [
            "dispatch",
            "continue",
            handle,
            "--reservation",
            reservation_id,
            "--prompt-file",
            str(prompt_file),
        ]
        proc = self._run(
            args, workdir=workdir, allow_exit_codes=(EXIT_RESERVATION_ALREADY_STARTED,)
        )
        if proc.returncode == EXIT_RESERVATION_ALREADY_STARTED:
            inspected = self.inspect(workdir, reservation_id)
            if inspected.handle != handle:
                raise AgentLayerError(
                    f"Handle {handle!r} does not match reservation "
                    f"{reservation_id!r} (handle {inspected.handle!r})",
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                )
            return inspected
        return _parse_dispatch_result(proc.stdout, returncode=proc.returncode, stderr=proc.stderr)

    def _recover_wait(
        self,
        workdir: Path,
        invocation_id: str,
        condition: WaitCondition,
        stdout: str,
        *,
        inspect_timeout: float,
    ) -> DispatchResult | None:
        # A failed turn can produce a valid terminal result and a nonzero CLI exit.
        if condition == "terminal" and stdout:
            with contextlib.suppress(AgentLayerError):
                result = _parse_dispatch_result(stdout)
                if result.state in TERMINAL_DISPATCH_STATES and result.condition_met is not False:
                    return result
        self._check_not_detaching(invocation_id)
        result = self.inspect(workdir, invocation_id, timeout=inspect_timeout)
        if result.is_confirmed_terminal or (
            condition == "terminal" and result.state in TERMINAL_DISPATCH_STATES
        ):
            return result.model_copy(update={"condition_met": True})
        return None

    def _sleep_wait_backoff(self, invocation_id: str, deadline: float | None) -> bool:
        delay = _UNEXPECTED_WAITER_BACKOFF_SECONDS
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            delay = min(delay, left)
        time.sleep(delay)
        self._check_not_detaching(invocation_id)
        return True

    def wait(
        self,
        workdir: Path,
        invocation_id: str,
        *,
        condition: WaitCondition = "termination_confirmed",
        timeout_seconds: float | None = None,
    ) -> DispatchResult:
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        cmd = [self._executable, "-q", "dispatch", "wait", invocation_id, "--condition", condition]
        deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        inspect_timeout = (
            _WAIT_INSPECT_TIMEOUT_SECONDS if deadline is not None else _COMMAND_TIMEOUT_SECONDS
        )
        unexpected_deaths = 0
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                break
            response = self._run_wait_subprocess(
                cmd, cwd=workdir, invocation_id=invocation_id, timeout=remaining
            )
            if response is None:
                break
            returncode, stdout, stderr = response
            if returncode == 0:
                unexpected_deaths = 0
                outcome = _parse_dispatch_result(stdout, returncode=returncode, stderr=stderr)
                if outcome.condition_met is not False or not self._sleep_wait_backoff(
                    invocation_id, deadline
                ):
                    return outcome
                continue

            recovered = self._recover_wait(
                workdir, invocation_id, condition, stdout, inspect_timeout=inspect_timeout
            )
            if recovered is not None:
                return recovered
            unexpected_deaths += 1
            if unexpected_deaths <= _MAX_UNEXPECTED_WAITER_DEATHS:
                if not self._sleep_wait_backoff(invocation_id, deadline):
                    break
                continue
            detail = (stderr or stdout).strip() or f"exit code {returncode}"
            raise AgentLayerError(
                f"`{' '.join(cmd)}` failed: {detail}",
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
            )
        self._check_not_detaching(invocation_id)
        return self.inspect(workdir, invocation_id, timeout=inspect_timeout).model_copy(
            update={"condition_met": False}
        )

    def output(
        self,
        workdir: Path,
        invocation_id: str,
        *,
        artifact: OutputArtifact = "final_answer",
        offset: int = 0,
    ) -> DispatchOutput:
        if offset < 0:
            raise ValueError("offset must be >= 0")
        proc = self._run(
            ["dispatch", "output", invocation_id, "--artifact", artifact, "--offset", str(offset)],
            workdir=workdir,
        )
        try:
            return DispatchOutput.model_validate_json(proc.stdout, strict=True, extra="ignore")
        except ValidationError as exc:
            raise AgentLayerError(
                f"Invalid al dispatch output payload: {exc}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            ) from exc

    def cancel(self, workdir: Path, invocation_id: str) -> DispatchResult:
        proc = self._run(["dispatch", "cancel", invocation_id], workdir=workdir)
        return _parse_dispatch_result(proc.stdout, returncode=proc.returncode, stderr=proc.stderr)

    def inspect(
        self, workdir: Path, invocation_id: str, *, timeout: float = _COMMAND_TIMEOUT_SECONDS
    ) -> DispatchResult:
        proc = self._run(["dispatch", "inspect", invocation_id], workdir=workdir, timeout=timeout)
        return _parse_dispatch_result(proc.stdout, returncode=proc.returncode, stderr=proc.stderr)
