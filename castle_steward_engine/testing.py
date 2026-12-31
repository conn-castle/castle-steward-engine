"""Public in-process test harness for workflows built on `castle_steward_engine`.

Analogous to `django.test` or `click.testing`, this module lives inside the
`castle_steward_engine` package so external downstream workflow packages installed
against `castle-steward-engine` can test their workflows deterministically through
the real MCP `SessionToolHost` without real LLMs or `al` subprocesses.

Import `castle_steward_engine.testing` explicitly from test suites; it is kept
separate from `castle_steward_engine.__init__` so production runtime never imports
test helpers.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from castle_steward_engine.agent_layer.client import (
    _COMMAND_TIMEOUT_SECONDS,
    TERMINAL_DISPATCH_STATES,
    DispatchOutput,
    DispatchResult,
    OutputArtifact,
    WaitCondition,
)
from castle_steward_engine.agent_layer.wire import (
    CapabilityOption,
    DispatchAgentOption,
    DispatchOptions,
    FieldOption,
)
from castle_steward_engine.errors import (
    AgentLayerError,
    NoProviderConversationError,
    WaitDetachedError,
)
from castle_steward_engine.mcp_server import SessionToolHost, ToolCallResult
from castle_steward_engine.runtime.session_files import ActiveTurn, SessionDir
from castle_steward_engine.sdk.events import TurnUsage
from castle_steward_engine.sdk.providers import (
    AgentDiscovery,
    AgentLayerInspect,
    AgentPricing,
    AgentSpec,
    AvailableAgent,
    QuotaSnapshot,
    ReadinessOption,
    SandboxMode,
)
from castle_steward_engine.sdk.workflow import Workflow


class SimulatedCrash(RuntimeError):
    """Test-injected crash to exercise reservation/running recovery paths."""


@dataclass(frozen=True)
class FakeTurnOutcome:
    state: str = "completed"
    provider_started: bool = True
    provider_acceptance_unknown: bool = False
    error: str | None = None
    usage: TurnUsage | None = None
    auth_required: bool = False


@dataclass(frozen=True)
class FakeCallRecord:
    """Stateless calls have no workflow turn, so turn_key and attempt are None."""

    handle: str
    invocation_id: str
    role: str
    agent: AgentSpec
    expects_tool: str | None
    turn_key: str | None
    attempt: int | None
    is_continue: bool
    prompt: str
    expects_check: str | None = None
    allowed_skills: tuple[str, ...] | None = None
    sandbox: SandboxMode = SandboxMode.HOST


@dataclass
class FakeTurnContext:
    handle: str
    invocation_id: str
    role: str
    agent: AgentSpec
    workdir: Path
    prompt: str
    _session_dir: Path | None
    _active_turn: ActiveTurn | None
    is_continue: bool
    _host: SessionToolHost | None = field(repr=False)

    def __init__(
        self,
        handle: str,
        invocation_id: str,
        role: str,
        agent: AgentSpec,
        workdir: Path,
        prompt: str,
        session_dir: Path | None,
        active_turn: ActiveTurn | None,
        is_continue: bool,
        _host: SessionToolHost | None,
    ) -> None:
        self.handle = handle
        self.invocation_id = invocation_id
        self.role = role
        self.agent = agent
        self.workdir = workdir
        self.prompt = prompt
        self._session_dir = session_dir
        self._active_turn = active_turn
        self.is_continue = is_continue
        self._host = _host

    @property
    def session_dir(self) -> Path:
        if self._session_dir is None:
            raise AssertionError("Stateless dispatch has no session directory")
        return self._session_dir

    @property
    def active_turn(self) -> ActiveTurn:
        if self._active_turn is None:
            raise AssertionError("Stateless dispatch has no active turn")
        return self._active_turn

    def list_tools(self) -> list[str]:
        return [tool.name for tool in self._host.list_tools()] if self._host else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolCallResult:
        if self._host is None:
            raise AssertionError("Stateless dispatch has no MCP tools")
        return self._host.call_tool(name, arguments)


@dataclass
class _SessionInfo:
    session_dir: Path | None
    role: str
    agent: AgentSpec
    allowed_skills: tuple[str, ...] | None = None
    sandbox: SandboxMode = SandboxMode.HOST
    provider_started: bool = False
    provider_acceptance_unknown: bool = False


def fake_options(
    agents: dict[str, AvailableAgent],
    *,
    approvals_mode: str | None = "yolo",
    codex_trust: ReadinessOption | None = None,
) -> AgentDiscovery:
    """Build discovery data from routing fixtures."""
    return AgentDiscovery(
        approvals_mode=approvals_mode,
        agents=agents,
        linked_worktree_trust={"codex": codex_trust} if codex_trust else {},
    )


def _dispatch_options(discovery: AgentDiscovery) -> DispatchOptions:
    """Render fixture discovery as the CLI payload that the real client parses."""
    trust = discovery.linked_worktree_trust
    return DispatchOptions(
        approvals_mode=discovery.approvals_mode,
        agents=tuple(
            DispatchAgentOption(
                agent=a.agent,
                available=True,
                pricing=a.pricing,
                linked_worktree_trust=trust.get(a.agent),
                model=FieldOption(configured=a.default_model or ""),
                reasoning_effort=FieldOption(
                    configured=a.default_reasoning_effort or "",
                    supported=a.reasoning_effort_supported,
                ),
                session_mcp_servers=CapabilityOption(supported=a.session_mcp),
                session_skills=CapabilityOption(supported=a.session_skills),
            )
            for a in discovery.agents.values()
        )
        + tuple(
            DispatchAgentOption(agent=name, linked_worktree_trust=readiness)
            for name, readiness in trust.items()
            if name not in discovery.agents
        ),
    )


class FakeAgentLayer:
    """Thread-safe fake AgentLayer executing turns through real MCP validation and files."""

    def __init__(
        self,
        workflows: dict[str, Workflow],
        handler: Callable[[FakeTurnContext], FakeTurnOutcome | str | None],
        *,
        inspect: AgentLayerInspect | Callable[[Path], AgentLayerInspect] | None = None,
        available_agents: dict[str, AvailableAgent] | None = None,
        quota: QuotaSnapshot | Callable[[Path | None], QuotaSnapshot] | None = None,
        crash_before_launch: Callable[[str, bool], bool] | None = None,
        crash_after_launch: Callable[[FakeTurnContext], bool] | None = None,
        crash_on_wait: Callable[[str], bool] | None = None,
        on_wait: Callable[[str], DispatchResult | None] | None = None,
        on_cancel: Callable[[str], DispatchResult | None] | None = None,
    ) -> None:
        self._workflows = workflows
        self._handler = handler
        self.discovery = fake_options(
            available_agents
            if available_agents is not None
            else {
                name: AvailableAgent(
                    agent=name,
                    default_model=model,
                    pricing=AgentPricing(kind="provider_reported", provider_reported=True),
                    session_mcp=True,
                    session_skills=True,
                )
                for name, model in (("codex", "gpt-test"), ("claude", "opus-test"))
            }
        )
        self._inspect = inspect
        self._quota = quota
        self._crash_before_launch = crash_before_launch
        self._crash_after_launch = crash_after_launch
        self._crash_on_wait = crash_on_wait
        self._on_wait = on_wait
        self._on_cancel = on_cancel
        self._lock = threading.Lock()
        self._detached = threading.Event()
        self._counter = 0
        self._sessions: dict[str, _SessionInfo] = {}
        self._reservations: dict[str, str] = {}
        self._outcomes: dict[str, DispatchResult] = {}
        self._launched: dict[str, DispatchResult] = {}
        self.calls: list[FakeCallRecord] = []
        self.adopted: list[str] = []
        self.cancelled: list[str] = []
        self.synced_workdirs: list[Path] = []

    def detach(self) -> None:
        self._detached.set()

    def is_detaching(self) -> bool:
        return self._detached.is_set()

    def _next_id(self, prefix: str) -> str:
        with self._lock:
            self._counter += 1
            return f"{prefix}-{self._counter}"

    def sync_if_unsynced(self, workdir: Path) -> None:
        with self._lock:
            self.synced_workdirs.append(workdir)

    def inspect_config(self, workdir: Path) -> AgentLayerInspect:
        if self._inspect is None:
            raise AssertionError("Configure an inspection report with inspect=")
        return self._inspect(workdir) if callable(self._inspect) else self._inspect

    def discover(self, workdir: Path | None = None) -> AgentDiscovery:
        return self.options(workdir).to_discovery()

    def options(self, workdir: Path | None = None) -> DispatchOptions:
        return _dispatch_options(self.discovery)

    def quota(self, workdir: Path | None = None) -> QuotaSnapshot:
        if self._quota is None:
            return QuotaSnapshot()
        if callable(self._quota):
            return self._quota(workdir)
        return self._quota

    def reserve_start(self, workdir: Path) -> DispatchResult:
        handle = self._next_id("h")
        invocation_id = self._next_id("inv")
        with self._lock:
            self._reservations[invocation_id] = handle
        return DispatchResult(handle=handle, invocation_id=invocation_id, state="reserved")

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
        with self._lock:
            if invocation_id in self._launched:
                self.adopted.append(invocation_id)
                return self._outcomes[invocation_id]
        if self._crash_before_launch is not None and self._crash_before_launch(
            invocation_id, False
        ):
            raise SimulatedCrash(f"Simulated crash before launching {invocation_id}")

        info = _SessionInfo(
            session_dir=mcp_config.parent if mcp_config is not None else None,
            role=role,
            agent=agent,
            allowed_skills=allowed_skills,
            sandbox=sandbox,
        )
        with self._lock:
            self._sessions[reservation_handle] = info
        return self._execute_turn(
            handle=reservation_handle,
            invocation_id=invocation_id,
            info=info,
            workdir=workdir,
            prompt_file=prompt_file,
            is_continue=False,
        )

    def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult:
        with self._lock:
            info = self._sessions.get(handle)
        if info is None or not info.provider_started:
            acceptance_unknown = info is not None and info.provider_acceptance_unknown
            message = (
                f"Handle {handle!r}: provider acceptance is unknown and no provider session ID "
                "was recorded"
                if acceptance_unknown
                else f"Handle {handle!r} has no provider conversation to continue"
            )
            raise NoProviderConversationError(
                message, provider_acceptance_unknown=acceptance_unknown
            )
        invocation_id = self._next_id("inv")
        with self._lock:
            self._reservations[invocation_id] = handle
        return DispatchResult(handle=handle, invocation_id=invocation_id, state="reserved")

    def continue_session(
        self,
        workdir: Path,
        *,
        handle: str,
        reservation_id: str,
        prompt_file: Path,
    ) -> DispatchResult:
        with self._lock:
            if reservation_id in self._launched:
                self.adopted.append(reservation_id)
                return self._outcomes[reservation_id]
            info = self._sessions.get(handle)
        if info is None:
            raise AgentLayerError(f"Unknown session handle: {handle!r}")
        if self._crash_before_launch is not None and self._crash_before_launch(
            reservation_id, True
        ):
            raise SimulatedCrash(f"Simulated crash before continuing {reservation_id}")
        return self._execute_turn(
            handle=handle,
            invocation_id=reservation_id,
            info=info,
            workdir=workdir,
            prompt_file=prompt_file,
            is_continue=True,
        )

    def _execute_turn(
        self,
        *,
        handle: str,
        invocation_id: str,
        info: _SessionInfo,
        workdir: Path,
        prompt_file: Path,
        is_continue: bool,
    ) -> DispatchResult:
        host = None
        active_turn = None
        if info.session_dir is not None:
            session_dir = SessionDir(info.session_dir)
            meta = session_dir.read_meta()
            role = self._workflows[meta.workflow].roles[meta.role]
            host = SessionToolHost(info.session_dir, role)
            active_turn = session_dir.read_active_turn()
        prompt = prompt_file.read_text(encoding="utf-8")
        turn_context = FakeTurnContext(
            handle=handle,
            invocation_id=invocation_id,
            role=info.role,
            agent=info.agent,
            workdir=workdir,
            prompt=prompt,
            session_dir=info.session_dir,
            active_turn=active_turn,
            is_continue=is_continue,
            _host=host,
        )
        launched = DispatchResult(handle=handle, invocation_id=invocation_id, state="running")
        with self._lock:
            self._launched[invocation_id] = launched
            self.calls.append(
                FakeCallRecord(
                    handle=handle,
                    invocation_id=invocation_id,
                    role=info.role,
                    agent=info.agent,
                    expects_tool=active_turn.expects_tool if active_turn else None,
                    expects_check=active_turn.expects_check if active_turn else None,
                    turn_key=active_turn.turn_key if active_turn else None,
                    attempt=active_turn.attempt if active_turn else None,
                    is_continue=is_continue,
                    prompt=prompt,
                    allowed_skills=None if is_continue else info.allowed_skills,
                    sandbox=info.sandbox,
                )
            )

        raw = self._handler(turn_context)
        spec = (
            FakeTurnOutcome()
            if raw is None
            else (FakeTurnOutcome(state=raw) if isinstance(raw, str) else raw)
        )
        with self._lock:
            if spec.provider_started:
                info.provider_started = True
                info.provider_acceptance_unknown = False
            elif spec.provider_acceptance_unknown:
                info.provider_acceptance_unknown = True
            self._outcomes[invocation_id] = DispatchResult(
                handle=handle,
                invocation_id=invocation_id,
                state=spec.state,
                condition_met=True,
                termination_confirmed=True,
                error=spec.error,
                auth_required=spec.auth_required,
                usage=spec.usage,
            )

        if self._crash_after_launch is not None and self._crash_after_launch(turn_context):
            raise SimulatedCrash(f"Simulated crash after launching {invocation_id}")
        return launched

    def wait(
        self,
        workdir: Path,
        invocation_id: str,
        *,
        condition: WaitCondition = "termination_confirmed",
        timeout_seconds: float | None = None,
    ) -> DispatchResult:
        if self._detached.is_set():
            raise WaitDetachedError(f"Detached while waiting for {invocation_id}")
        if self._crash_on_wait is not None and self._crash_on_wait(invocation_id):
            raise SimulatedCrash(f"Simulated crash while waiting on {invocation_id}")
        if self._on_wait is not None:
            override = self._on_wait(invocation_id)
            if self._detached.is_set():
                raise WaitDetachedError(f"Detached while waiting for {invocation_id}")
            if override is not None:
                return override
        return self.inspect(workdir, invocation_id)

    def output(
        self,
        workdir: Path,
        invocation_id: str,
        *,
        artifact: OutputArtifact = "final_answer",
        offset: int = 0,
    ) -> DispatchOutput:
        self.inspect(workdir, invocation_id)
        return DispatchOutput(content="", offset=offset, next_offset=offset, size_bytes=offset)

    def cancel(self, workdir: Path, invocation_id: str) -> DispatchResult:
        del workdir
        with self._lock:
            self.cancelled.append(invocation_id)
        if self._on_cancel is not None:
            override = self._on_cancel(invocation_id)
            if override is not None:
                return override
        with self._lock:
            outcome = self._outcomes.get(invocation_id)
            if outcome is not None and outcome.state in TERMINAL_DISPATCH_STATES:
                return outcome
            handle = (
                outcome.handle if outcome is not None else self._reservations.get(invocation_id)
            )
            if handle is None:
                raise AgentLayerError(f"Unknown invocation: {invocation_id!r}")
            cancelled = DispatchResult(
                handle=handle,
                invocation_id=invocation_id,
                state="cancelled",
                termination_confirmed=True,
                condition_met=True,
            )
            self._outcomes[invocation_id] = cancelled
            return cancelled

    def inspect(
        self, workdir: Path, invocation_id: str, *, timeout: float = _COMMAND_TIMEOUT_SECONDS
    ) -> DispatchResult:
        del workdir, timeout
        with self._lock:
            outcome = self._outcomes.get(invocation_id)
            if outcome is not None:
                return outcome
            handle = self._reservations.get(invocation_id)
            if handle is not None:
                return DispatchResult(handle=handle, invocation_id=invocation_id, state="reserved")
        raise AgentLayerError(f"Unknown invocation: {invocation_id!r}")
