"""Thin subprocess client over `al -q dispatch`."""

from __future__ import annotations

import contextlib
import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Final, Protocol

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from castle_steward_engine.errors import (
    AgentLayerError,
    NoProviderConversationError,
    WaitDetachedError,
)
from castle_steward_engine.waits import NonBlankStr
from castle_steward_engine.workflow import AgentSpec, AvailableAgent, QuotaReading, QuotaSnapshot

DEFAULT_AGENT_LAYER_EXECUTABLE = "al"
DEFAULT_DISPATCH_MAX_DEPTH = 1
ALREADY_STARTED_EXIT_CODE = 82
EXIT_QUOTA_PARTIAL = 84
EXIT_QUOTA_NONE = 85
TERMINAL_DISPATCH_STATES: Final[frozenset[str]] = frozenset({"completed", "failed", "cancelled"})
# Matches `agent-layer` `checkContinuationEligible` messages (`reservation.go`) until dedicated
# exit codes exist: a reservation that never launched can always be fresh-started, while an
# interrupted or acceptance-unknown launch recovers only after a cancelled first turn.
_NO_PROVIDER_CONVERSATION_PATTERNS = ("is a reservation that never started",)
_PROVIDER_ACCEPTANCE_UNKNOWN_PATTERNS = (
    "no provider session id was recorded",
    "provider acceptance is unknown",
    "was interrupted before the conversation was recorded",
)
# Bounded timeout for short `al dispatch` control commands (never applied to blocking `wait`).
_DISPATCH_COMMAND_TIMEOUT_SECONDS = 60.0
# Retry transient local `al dispatch wait` crashes (e.g., brief CLI glitch) before failing;
# each retry inspects the remote dispatch first so already-terminated runs return immediately.
_MAX_UNEXPECTED_WAITER_DEATHS = 10
_UNEXPECTED_WAITER_BACKOFF_SECONDS = 0.05
# Grace period after SIGTERM before escalating to SIGKILL on local `al dispatch wait` subprocesses.
_DETACH_TERMINATE_GRACE_SECONDS = 1.0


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
    termination_confirmed: bool = False
    condition_met: bool | None = None

    @property
    def is_confirmed_terminal(self) -> bool:
        """True iff this dispatch reached a terminal state with confirmed termination."""
        return self.state in TERMINAL_DISPATCH_STATES and self.termination_confirmed


class AgentLayerClient(Protocol):
    """Protocol implemented by `AgentLayer` and in-process test doubles."""

    def options(self, workdir: Path | None = None) -> dict[str, AvailableAgent]: ...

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
        mcp_config: Path,
        role: str,
        allowed_skills: tuple[str, ...] | None = None,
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

    def wait(self, workdir: Path, invocation_id: str) -> DispatchResult: ...

    def cancel(self, workdir: Path, invocation_id: str) -> DispatchResult: ...

    def inspect(self, workdir: Path, invocation_id: str) -> DispatchResult: ...

    def detach(self) -> None: ...

    def is_detaching(self) -> bool: ...


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)


class _QuotaWindow(_WireModel):
    used_percent: float | int | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    duration_seconds: int | None = Field(default=None, ge=0)
    starts_at: AwareDatetime | None = None
    resets_at: AwareDatetime | None = None
    state: str = ""
    disabled: bool | None = None
    blocked: bool | None = None


class _QuotaPool(_WireModel):
    id: str = ""
    scope: str = ""
    blocked: bool | None = None
    windows: list[_QuotaWindow] | None = None


class _QuotaModel(_WireModel):
    id: NonBlankStr
    pools: list[str] | None = None
    blocked: bool | None = None


class _QuotaResult(_WireModel):
    agent: NonBlankStr
    status: NonBlankStr
    reason: str = ""
    attempted_at: AwareDatetime | None = None
    observed_at: AwareDatetime | None = None
    blocked: bool | None = None
    pools: list[_QuotaPool] | None = None
    models: list[_QuotaModel] | None = None


class _QuotaResponse(_WireModel):
    schema_version: int = Field(ge=1, le=1)
    results: list[_QuotaResult]


def _configured_opt(cfg: object) -> object:
    if not isinstance(cfg, dict):
        return None
    raw = cfg.get("configured")
    return (raw.strip() or None) if isinstance(raw, str) else raw


def _looks_like_no_provider_conversation(text: str) -> bool:
    lower = text.lower()
    return any(needle in lower for needle in _NO_PROVIDER_CONVERSATION_PATTERNS)


def _looks_like_provider_acceptance_unknown(text: str) -> bool:
    lower = text.lower()
    return any(needle in lower for needle in _PROVIDER_ACCEPTANCE_UNKNOWN_PATTERNS)


def _window_pace(w: _QuotaWindow, now: datetime | None) -> float | None:
    if w.used_percent is None or w.duration_seconds is None or w.duration_seconds <= 0:
        return None
    if w.state == "rolling":
        return w.used_percent / 100.0
    if w.state != "fixed":
        return None
    elapsed: float | None = None
    if now is not None:
        if w.starts_at is not None:
            elapsed = (now - w.starts_at).total_seconds()
        elif w.resets_at is not None:
            elapsed = w.duration_seconds - (w.resets_at - now).total_seconds()
    if elapsed is not None and elapsed <= 0.0:
        return None
    if w.used_percent == 0.0:
        return 0.0
    if elapsed is None:
        return None
    return (w.used_percent / 100.0) / max(1 / 7, min(1.0, elapsed / w.duration_seconds))


def _pool_pace(pool: _QuotaPool, now: datetime | None) -> float | None:
    active = [
        (w.duration_seconds, _window_pace(w, now))
        for w in (pool.windows or [])
        if w.disabled is not True
        and w.state != "not_started"
        and w.used_percent is not None
        and w.duration_seconds is not None
        and w.duration_seconds > 0
    ]
    eligible = [c for c in active if c[0] >= 86_400] or active
    if not eligible:
        return None
    return max(
        eligible, key=lambda c: (c[0], c[1] is not None, c[1] if c[1] is not None else -1.0)
    )[1]


def _window_blocked(w: _QuotaWindow) -> bool:
    if w.disabled is True or w.state == "not_started":
        return False
    if w.blocked is not None:
        return w.blocked
    return w.used_percent is not None and w.used_percent >= 100.0


def _pool_blocked(pool: _QuotaPool) -> bool:
    if pool.blocked is not None:
        return pool.blocked
    return any(_window_blocked(w) for w in (pool.windows or []))


def _to_quota_snapshot(response: _QuotaResponse) -> QuotaSnapshot:
    by_agent: dict[str, QuotaReading] = {}
    by_model: dict[str, dict[str, QuotaReading]] = {}
    for res in response.results:
        obs = res.observed_at.isoformat() if res.observed_at is not None else None
        reason = res.reason or None
        if res.status != "ok":
            by_agent[res.agent] = QuotaReading(
                status=res.status,
                reason=reason,
                blocked=res.blocked is True,
                observed_at=obs,
            )
            continue
        now = res.observed_at or res.attempted_at
        pools = [p for p in (res.pools or []) if p.scope != "other_surface"]
        paces = [(p, _pool_pace(p, now)) for p in pools]
        by_id = {p.id: pace for p, pace in paces if p.id and pace is not None}
        blocked_by_id = {p.id: _pool_blocked(p) for p in pools if p.id}
        all_paces = [pace for p, pace in paces if p.scope == "all" and pace is not None]
        agent_blocked = (
            res.blocked
            if res.blocked is not None
            else any(_pool_blocked(p) for p in pools if p.scope == "all")
        )
        by_agent[res.agent] = QuotaReading(
            status=res.status,
            reason=reason,
            blocked=agent_blocked,
            pace_ratio=max(all_paces) if all_paces else None,
            observed_at=obs,
        )
        models: dict[str, QuotaReading] = {}
        for m in res.models or []:
            m_paces = [by_id[pid] for pid in (m.pools or []) if pid in by_id]
            m_blocked = (
                m.blocked
                if m.blocked is not None
                else agent_blocked or any(blocked_by_id.get(pid, False) for pid in (m.pools or []))
            )
            models[m.id] = QuotaReading(
                blocked=m_blocked,
                pace_ratio=max(m_paces) if m_paces else None,
                observed_at=obs,
            )
        if models:
            by_model[res.agent] = models
    return QuotaSnapshot(by_agent=by_agent, by_model=by_model)


class AgentLayer:
    """Thin `al -q dispatch` wrapper with instance-scoped tracking for local wait subprocesses."""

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
            with contextlib.suppress(OSError):
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=_DETACH_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    process.kill()
                    process.wait()
            except OSError:
                pass

    def is_detaching(self) -> bool:
        """True once `detach()` has been called on this client instance."""
        with self._wait_lock:
            return self._detaching

    def _run_wait_subprocess(
        self, cmd: list[str], *, cwd: Path, invocation_id: str
    ) -> tuple[int, str, str]:
        with self._wait_lock:
            if self._detaching:
                raise WaitDetachedError(f"Detached while waiting for {invocation_id}")
            process = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            self._active_waits.add(process)
        try:
            stdout, stderr = process.communicate()
        finally:
            with self._wait_lock:
                self._active_waits.discard(process)
        if self.is_detaching():
            raise WaitDetachedError(f"Detached while waiting for {invocation_id}")
        return process.returncode, stdout, stderr

    def _run(
        self,
        args: list[str],
        *,
        workdir: Path | None,
        allow_exit_codes: tuple[int, ...] = (),
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self._executable, "-q", "dispatch", *args]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workdir) if workdir is not None else None,
                capture_output=True,
                text=True,
                check=False,
                timeout=_DISPATCH_COMMAND_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise AgentLayerError(
                f"`{' '.join(cmd)}` timed out after {_DISPATCH_COMMAND_TIMEOUT_SECONDS:.0f}s"
            ) from exc
        if proc.returncode != 0 and proc.returncode not in allow_exit_codes:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise AgentLayerError(
                f"`{' '.join(cmd)}` failed: {detail}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        return proc

    def options(self, workdir: Path | None = None) -> dict[str, AvailableAgent]:
        proc = self._run(["options"], workdir=workdir)
        data = json.loads(proc.stdout)
        if not isinstance(data, dict):
            raise AgentLayerError("Expected JSON object from al dispatch options")
        result: dict[str, AvailableAgent] = {}
        for entry in data.get("agents", []):
            if not isinstance(entry, dict) or not entry.get("available"):
                continue
            mcp_cfg = entry.get("session_mcp_servers")
            session_mcp = bool(isinstance(mcp_cfg, dict) and mcp_cfg.get("supported"))
            skills_cfg = entry.get("session_skills")
            session_skills = bool(isinstance(skills_cfg, dict) and skills_cfg.get("supported"))
            agent = AvailableAgent.model_validate(
                {
                    "agent": str(entry["agent"]),
                    "default_model": _configured_opt(entry.get("model")),
                    "default_reasoning_effort": _configured_opt(entry.get("reasoning_effort")),
                    "session_mcp": session_mcp,
                    "session_skills": session_skills,
                }
            )
            result[agent.agent] = agent
        return result

    def quota(self, workdir: Path | None = None) -> QuotaSnapshot:
        """Parse `al -q dispatch quota` JSON telemetry into a `QuotaSnapshot`."""
        proc = self._run(
            ["quota"],
            workdir=workdir,
            allow_exit_codes=(EXIT_QUOTA_PARTIAL, EXIT_QUOTA_NONE),
        )
        try:
            response = _QuotaResponse.model_validate_json(proc.stdout)
        except ValidationError as exc:
            raise AgentLayerError(
                f"Invalid al dispatch quota payload: {exc}",
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            ) from exc
        return _to_quota_snapshot(response)

    def reserve_start(self, workdir: Path) -> DispatchResult:
        return DispatchResult.model_validate_json(self._run(["reserve"], workdir=workdir).stdout)

    def start(
        self,
        workdir: Path,
        *,
        reservation_handle: str,
        invocation_id: str,
        agent: AgentSpec,
        prompt_file: Path,
        mcp_config: Path,
        role: str,
        allowed_skills: tuple[str, ...] | None = None,
    ) -> DispatchResult:
        args = [
            "start",
            "--reservation",
            reservation_handle,
            "--agent",
            agent.agent,
            "--prompt-file",
            str(prompt_file),
            "--mcp-config",
            str(mcp_config),
            "--role",
            role,
            "--max-depth",
            str(DEFAULT_DISPATCH_MAX_DEPTH),
        ]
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
        proc = self._run(args, workdir=workdir, allow_exit_codes=(ALREADY_STARTED_EXIT_CODE,))
        if proc.returncode == ALREADY_STARTED_EXIT_CODE:
            return self.inspect(workdir, invocation_id)
        return DispatchResult.model_validate_json(proc.stdout)

    def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult:
        try:
            proc = self._run(["reserve", "--continue", handle], workdir=workdir)
        except AgentLayerError as exc:
            combined = f"{exc} {exc.stderr} {exc.stdout}"
            if _looks_like_provider_acceptance_unknown(combined):
                raise NoProviderConversationError(
                    str(exc),
                    returncode=exc.returncode,
                    stdout=exc.stdout,
                    stderr=exc.stderr,
                    provider_acceptance_unknown=True,
                ) from exc
            if _looks_like_no_provider_conversation(combined):
                raise NoProviderConversationError(
                    str(exc), returncode=exc.returncode, stdout=exc.stdout, stderr=exc.stderr
                ) from exc
            raise
        return DispatchResult.model_validate_json(proc.stdout)

    def continue_session(
        self,
        workdir: Path,
        *,
        handle: str,
        reservation_id: str,
        prompt_file: Path,
    ) -> DispatchResult:
        args = [
            "continue",
            handle,
            "--reservation",
            reservation_id,
            "--prompt-file",
            str(prompt_file),
        ]
        proc = self._run(args, workdir=workdir, allow_exit_codes=(ALREADY_STARTED_EXIT_CODE,))
        if proc.returncode == ALREADY_STARTED_EXIT_CODE:
            return self.inspect(workdir, reservation_id)
        return DispatchResult.model_validate_json(proc.stdout)

    def wait(self, workdir: Path, invocation_id: str) -> DispatchResult:
        cmd = [
            self._executable,
            "-q",
            "dispatch",
            "wait",
            invocation_id,
            "--condition",
            "termination_confirmed",
        ]
        unexpected_deaths = 0
        while True:
            returncode, stdout, stderr = self._run_wait_subprocess(
                cmd, cwd=workdir, invocation_id=invocation_id
            )
            if returncode == 0:
                unexpected_deaths = 0
                outcome = DispatchResult.model_validate_json(stdout)
                if outcome.condition_met is not False:
                    return outcome
                continue

            inspected = self.inspect(workdir, invocation_id)
            if inspected.is_confirmed_terminal:
                return inspected
            unexpected_deaths += 1
            if unexpected_deaths <= _MAX_UNEXPECTED_WAITER_DEATHS:
                time.sleep(_UNEXPECTED_WAITER_BACKOFF_SECONDS)
                continue
            detail = (stderr or stdout).strip() or f"exit code {returncode}"
            raise AgentLayerError(
                f"`{' '.join(cmd)}` failed: {detail}",
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
            )

    def cancel(self, workdir: Path, invocation_id: str) -> DispatchResult:
        proc = self._run(["cancel", invocation_id], workdir=workdir)
        return DispatchResult.model_validate_json(proc.stdout)

    def inspect(self, workdir: Path, invocation_id: str) -> DispatchResult:
        proc = self._run(["inspect", invocation_id], workdir=workdir)
        return DispatchResult.model_validate_json(proc.stdout)
