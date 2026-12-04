"""Workflow engine, private LangGraph compiler, and step/agent/wait runners."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from uuid import UUID, uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained, GraphInterrupt
from langgraph.graph import END as LG_END
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import RunControl, Runtime
from langgraph.types import Command, Interrupt, Send, interrupt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
)

from castle_steward_engine.agent_layer import (
    AgentLayer,
    AgentLayerClient,
    NoProviderConversationError,
)
from castle_steward_engine.events import (
    AgentWaitOpenedEvent,
    JobEvent,
    JobFailedEvent,
    ReplyRecordedEvent,
    RunEvent,
    StepEvent,
    TurnCompletedEvent,
    TurnOutcome,
    TurnStartedEvent,
    TurnTerminalStatus,
    WaitOpenedEvent,
    append_event,
    read_events,
)
from castle_steward_engine.mcp_server import (
    INVALID_OUTCOME_FILENAME,
    SUBMISSION_FILENAME,
    SessionDir,
    atomic_write_text,
    format_validation_error,
)
from castle_steward_engine.store import (
    SQLITE_BUSY_TIMEOUT_SECONDS,
    SessionRecord,
    Store,
    TurnRecord,
    TurnStatus,
)
from castle_steward_engine.waits import (
    NonBlankStr,
    TextReply,
    Wait,
    WaitReply,
    is_wait,
    validate_wait_reply,
)
from castle_steward_engine.workflow import (
    CHECK_DONE_TOOL_NAME,
    END,
    AgentNode,
    BranchEdge,
    JobInfo,
    StepNode,
    Turn,
    WaitNode,
    Workflow,
    load_workflow,
)

Phase = Literal["pending", "running", "paused", "stopping", "stopped", "completed", "failed"]
_END_JOB_EVENT_TYPE: dict[Phase, Literal["job_completed", "job_stopped", "job_paused"]] = {
    "completed": "job_completed",
    "stopped": "job_stopped",
    "paused": "job_paused",
}
_JSON_ADAPTER: TypeAdapter[Any] = TypeAdapter(Any)


class EngineError(RuntimeError):
    """Base error for workflow execution issues."""


class WorkflowVersionMismatchError(EngineError):
    """Raised when a job's recorded workflow version differs from the installed workflow."""


class TurnFailed(EngineError):
    """Raised when an agent turn terminates with status other than 'completed'."""


class IncompleteWork(EngineError):
    """Raised when an agent finishes without calling its expected submission tool after a nudge."""


class UnknownWaitError(EngineError):
    """Raised when replying to a wait ID that is not currently pending."""


class StaleWaitError(EngineError):
    """Raised when a reply's expected version does not match the current pending wait."""


class PendingWait(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    wait_id: str
    node: NonBlankStr
    answered: bool = False
    wait: Wait


class ActiveTurnInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_key: str
    attempt: int
    node: str
    session_name: str
    al_handle: str
    al_invocation_id: str
    status: TurnStatus


class JobStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    workflow: str
    workflow_version: str
    phase: Phase
    last_error: str | None = None
    next_nodes: list[str] = Field(default_factory=list)
    pending_waits: list[PendingWait] = Field(default_factory=list)
    active_turns: list[ActiveTurnInfo] = Field(default_factory=list)
    state: dict[str, JsonValue] | None = None


@dataclass(frozen=True)
class _RunContext:
    engine: Engine
    workflow: Workflow
    job_id: UUID
    artifacts_dir: Path
    existing_wait_ids: frozenset[str] = frozenset()


class _StoreRunControl(RunControl):
    """Cooperative drain signal backed by `jobs.stop_seq > jobs.ack_seq` in SQLite."""

    def __init__(self, store: Store, job_id: UUID) -> None:
        super().__init__()
        self._store = store
        self._job_id = job_id

    @property
    def drain_requested(self) -> bool:
        return super().drain_requested or self._store.is_stop_pending(self._job_id)

    @property
    def drain_reason(self) -> str | None:
        if self._store.is_stop_pending(self._job_id):
            return "stop_requested"
        return super().drain_reason


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _check_drain(runtime: Runtime[_RunContext]) -> None:
    if runtime.drain_requested:
        raise GraphDrained(runtime.drain_reason or "stop_requested")


class _InterruptPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    node: NonBlankStr
    wait: Wait


def _parse_pending_wait(intr: Interrupt, *, answered: bool) -> PendingWait:
    try:
        payload = _InterruptPayload.model_validate(intr.value)
        return PendingWait(
            wait_id=intr.id,
            node=payload.node,
            answered=answered,
            wait=payload.wait,
        )
    except ValidationError as exc:
        raise EngineError(f"Malformed interrupt payload for wait {intr.id!r}: {exc}") from exc


def _dump_json_state(values: Any) -> dict[str, JsonValue] | None:
    if not values:
        return None
    dumped = _JSON_ADAPTER.dump_python(values, mode="json")
    return dumped if isinstance(dumped, dict) else None


def _require_session(store: Store, job_id: UUID, session_name: str, turn_key: str) -> SessionRecord:
    session = store.get_session(job_id, session_name)
    if session is None:
        raise EngineError(f"Missing session row {session_name!r} for turn {turn_key}")
    return session


def _check_session_match(session: SessionRecord, node: AgentNode, turn: Turn) -> None:
    if turn.agent is not None and turn.agent != session.agent:
        raise EngineError(
            f"Session {session.session_name!r} uses {session.agent}, cannot switch to {turn.agent}"
        )
    if turn.allowed_skills is not None and (
        session.allowed_skills is None or set(turn.allowed_skills) != set(session.allowed_skills)
    ):
        raise EngineError(
            f"Session {session.session_name!r} uses allowed_skills={session.allowed_skills!r}, "
            f"cannot switch to {turn.allowed_skills!r}"
        )
    if session.role_name != node.role.name:
        raise EngineError(
            f"Session {session.session_name!r} has role {session.role_name!r}, "
            f"cannot run node {node.name!r} with role {node.role.name!r}"
        )


def _node_turn_expectations(node: AgentNode) -> tuple[str | None, str | None]:
    if node.check is not None:
        return None, node.check
    return node.role.tool_name(node.expects), None


def _missing_outcome_nudge(expects_tool: str | None) -> str:
    if expects_tool is not None:
        return (
            f"Your turn ended without calling {expects_tool}. "
            f"Continue until you are done, as verified by {CHECK_DONE_TOOL_NAME}."
        )
    return (
        f"Your turn ended without verifying completion with {CHECK_DONE_TOOL_NAME}. "
        f"Continue until you are done, as verified by {CHECK_DONE_TOOL_NAME}."
    )


def _invalid_outcome_nudge(expects_tool: str | None, detail: str) -> str:
    if expects_tool is not None:
        return (
            f"Your turn ended with an invalid {expects_tool} submission:\n{detail}\n"
            f"Fix this, re-call {expects_tool}, and confirm with {CHECK_DONE_TOOL_NAME}."
        )
    return (
        f"Your turn ended with an invalid state after {CHECK_DONE_TOOL_NAME}: {detail}\n"
        f"Fix this and confirm with {CHECK_DONE_TOOL_NAME}."
    )


def _prepare_reserved_turn(
    ctx: _RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    session_dir: SessionDir,
    turn_key: str,
    attempt: int,
    prompt: str,
    al_handle: str,
    al_invocation_id: str,
    created_at: str | None = None,
) -> TurnRecord:
    expects_tool, expects_check = _node_turn_expectations(node)
    _, prompt_path = session_dir.prepare_turn(
        turn_key=turn_key,
        attempt=attempt,
        expects_tool=expects_tool,
        expects_check=expects_check,
        context=turn.context,
        prompt=prompt,
    )
    return TurnRecord(
        job_id=ctx.job_id,
        turn_key=turn_key,
        attempt=attempt,
        node=node.name,
        session_name=turn.session,
        al_handle=al_handle,
        al_invocation_id=al_invocation_id,
        status="reserved",
        prompt_path=str(prompt_path),
        created_at=created_at or _utc_now(),
    )


def _reserve_new_session(
    ctx: _RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    turn_key: str,
    prompt: str,
) -> tuple[SessionRecord, TurnRecord]:
    if turn.agent is None:
        raise EngineError(
            f"New session {turn.session!r} on node {node.name!r} requires an AgentSpec"
        )
    assert turn.workdir is not None
    store = ctx.engine.store
    res = ctx.engine.agent_layer.reserve_start(turn.workdir)
    session_id = str(uuid4())
    session_dir = SessionDir(store.session_dir(session_id))
    session_dir.init(workflow=ctx.workflow.name, role=node.role.name)
    now = _utc_now()
    session_rec = SessionRecord(
        job_id=ctx.job_id,
        session_name=turn.session,
        session_id=session_id,
        role_name=node.role.name,
        al_handle=res.handle,
        agent_json=turn.agent.model_dump_json(),
        workdir=str(turn.workdir),
        allowed_skills_json=SessionRecord.encode_allowed_skills(turn.allowed_skills),
        created_at=now,
    )
    turn_rec = _prepare_reserved_turn(
        ctx,
        node,
        turn,
        session_dir=session_dir,
        turn_key=turn_key,
        attempt=1,
        prompt=prompt,
        al_handle=res.handle,
        al_invocation_id=res.invocation_id,
        created_at=now,
    )
    store.create_session_and_turn(session_rec, turn_rec)
    return session_rec, turn_rec


def _reserve_existing_session(
    ctx: _RunContext,
    node: AgentNode,
    turn: Turn,
    session: SessionRecord,
    *,
    turn_key: str,
    prompt: str,
    prev: TurnRecord | None,
) -> tuple[SessionRecord, TurnRecord]:
    _check_session_match(session, node, turn)
    store = ctx.engine.store
    al = ctx.engine.agent_layer
    if prev is None:
        attempt, turn_prompt = 1, prompt
    else:
        attempt, turn_prompt = prev.attempt + 1, prev.prompt_file.read_text(encoding="utf-8")
    replaced_handle = False
    try:
        res = al.reserve_continue(session.workdir_path, session.al_handle)
    except NoProviderConversationError:
        if prev is None or not store.is_first_turn_of_session(ctx.job_id, turn.session, turn_key):
            raise
        # Keep immutable session_id/session.json/mcp-config.json; replace only al_handle.
        res = al.reserve_start(session.workdir_path)
        replaced_handle = True
    session_dir = SessionDir(store.session_dir(session.session_id))
    turn_rec = _prepare_reserved_turn(
        ctx,
        node,
        turn,
        session_dir=session_dir,
        turn_key=turn_key,
        attempt=attempt,
        prompt=turn_prompt,
        al_handle=res.handle,
        al_invocation_id=res.invocation_id,
    )
    if replaced_handle:
        updated = store.update_session_handle_and_create_turn(
            ctx.job_id, turn.session, res.handle, turn_rec
        )
        return updated, turn_rec
    store.create_turn(turn_rec)
    return session, turn_rec


def _reserve_turn(
    ctx: _RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    turn_key: str,
    prompt: str,
    prev: TurnRecord | None,
) -> tuple[SessionRecord, TurnRecord]:
    """Reserve a new, continued, or retried turn and persist its files + SQLite row."""
    existing = ctx.engine.store.get_session(ctx.job_id, turn.session)
    if existing is None:
        if prev is not None:
            raise EngineError(f"Missing session row {turn.session!r} for turn {turn_key}")
        return _reserve_new_session(ctx, node, turn, turn_key=turn_key, prompt=prompt)
    return _reserve_existing_session(
        ctx, node, turn, existing, turn_key=turn_key, prompt=prompt, prev=prev
    )


def _emit_turn_completed(
    ctx: _RunContext,
    node_name: str,
    executed: tuple[SessionRecord, TurnRecord] | None,
    *,
    status: TurnTerminalStatus,
    outcome: TurnOutcome,
) -> None:
    if executed is None:
        return
    session, turn = executed
    ctx.engine._emit(
        ctx.job_id,
        TurnCompletedEvent,
        node=node_name,
        session_name=turn.session_name,
        turn_key=turn.turn_key,
        attempt=turn.attempt,
        agent=session.agent,
        prompt_path=turn.prompt_file,
        status=status,
        outcome=outcome,
    )


def _wait_and_finalize(
    ctx: _RunContext,
    session: SessionRecord,
    node_name: str,
    turn: TurnRecord,
) -> Path:
    outcome = ctx.engine.agent_layer.wait(session.workdir_path, turn.al_invocation_id)
    final_status: TurnTerminalStatus = (
        "completed"
        if outcome.state == "completed"
        else ("cancelled" if outcome.state == "cancelled" else "failed")
    )
    ctx.engine.store.update_turn_status(
        turn.job_id, turn.turn_key, turn.attempt, final_status, completed=True
    )
    if final_status != "completed":
        _emit_turn_completed(
            ctx, node_name, (session, turn), status=final_status, outcome=final_status
        )
        detail = f": {outcome.error}" if outcome.error else ""
        raise TurnFailed(
            f"Turn {turn.turn_key} on node {node_name!r} ended with status {final_status!r}{detail}"
        )
    return turn.prompt_file.parent


def _execute_turn(
    ctx: _RunContext,
    node: AgentNode,
    initial_turn: Turn,
    *,
    turn_key: str,
    prompt: str,
) -> tuple[Path, tuple[SessionRecord, TurnRecord] | None]:
    """Drive `(job_id, turn_key)` to `completed`; return `(turn_dir, (session, turn) | None)`."""
    store = ctx.engine.store
    al = ctx.engine.agent_layer
    job_id = ctx.job_id
    session_name = initial_turn.session
    prev = store.get_latest_turn(job_id, turn_key)

    if prev is not None and prev.status == "completed":
        return prev.prompt_file.parent, None
    if prev is not None and prev.status == "running":
        session = _require_session(store, job_id, session_name, turn_key)
        return _wait_and_finalize(ctx, session, node.name, prev), (session, prev)

    if prev is not None and prev.status == "reserved":
        session = _require_session(store, job_id, session_name, turn_key)
        turn = prev
        expects_tool, expects_check = _node_turn_expectations(node)
        SessionDir(store.session_dir(session.session_id)).activate_turn(
            turn_key=turn_key,
            attempt=turn.attempt,
            expects_tool=expects_tool,
            expects_check=expects_check,
            context=initial_turn.context,
            turn_dir=turn.prompt_file.parent,
        )
    elif prev is None or prev.status in ("failed", "cancelled"):
        session, turn = _reserve_turn(
            ctx, node, initial_turn, turn_key=turn_key, prompt=prompt, prev=prev
        )
    else:
        raise EngineError(f"Unexpected turn status {prev.status!r} for {turn_key}")

    if store.is_initial_session_turn(job_id, turn.al_handle, turn.turn_key, turn.attempt):
        inv = al.start(
            session.workdir_path,
            reservation_handle=turn.al_handle,
            invocation_id=turn.al_invocation_id,
            agent=session.agent,
            prompt_file=turn.prompt_file,
            mcp_config=SessionDir(store.session_dir(session.session_id)).mcp_config_path,
            role=node.role.name,
            allowed_skills=session.allowed_skills,
        )
    else:
        inv = al.continue_session(
            session.workdir_path,
            handle=turn.al_handle,
            reservation_id=turn.al_invocation_id,
            prompt_file=turn.prompt_file,
        )
    running_turn = store.update_turn_status(
        job_id,
        turn.turn_key,
        turn.attempt,
        "running",
        al_handle=inv.handle,
        al_invocation_id=inv.invocation_id,
    )
    ctx.engine._emit(
        job_id,
        TurnStartedEvent,
        node=node.name,
        session_name=running_turn.session_name,
        turn_key=running_turn.turn_key,
        attempt=running_turn.attempt,
        agent=session.agent,
        prompt_path=running_turn.prompt_file,
    )
    return _wait_and_finalize(ctx, session, node.name, running_turn), (session, running_turn)


def _mark_turn_failed(ctx: _RunContext, turn_key: str) -> None:
    latest = ctx.engine.store.get_latest_turn(ctx.job_id, turn_key)
    if latest is not None:
        ctx.engine.store.update_turn_status(ctx.job_id, turn_key, latest.attempt, "failed")


def _attach_session_context(wait: Wait, session: str) -> Wait:
    session_tag = f"Session: {session}"
    context = session_tag if wait.context is None else f"{session_tag}\n\n{wait.context}"
    return wait.model_copy(update={"context": context})


def _format_wait_reply_prompt(reply: WaitReply) -> str:
    body = (
        reply.text
        if isinstance(reply, TextReply)
        else reply.model_dump_json(indent=2, exclude_none=True)
    )
    return f"Human reply to your question:\n\n{body}"


def _interrupt_wait(
    ctx: _RunContext,
    node_name: str,
    wait_spec: Wait,
    *,
    session: SessionRecord | None = None,
) -> Any:
    try:
        return interrupt({"node": node_name, "wait": wait_spec.model_dump(mode="json")})
    except GraphInterrupt as exc:
        interrupts: Sequence[Interrupt] = exc.args[0]
        if interrupts and (wait_id := interrupts[0].id) not in ctx.existing_wait_ids:
            if session is None:
                ctx.engine._emit(
                    ctx.job_id, WaitOpenedEvent, wait_id=wait_id, node=node_name, wait=wait_spec
                )
            else:
                ctx.engine._emit(
                    ctx.job_id,
                    AgentWaitOpenedEvent,
                    wait_id=wait_id,
                    node=node_name,
                    session_name=session.session_name,
                    agent=session.agent,
                    wait=wait_spec,
                )
        raise


def _run_agent_node(node: AgentNode, state: Any, runtime: Runtime[_RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    assert runtime.execution_info is not None
    task_id = runtime.execution_info.task_id

    raw_turn = node.ask(state)
    raw_workdir = raw_turn.workdir or ctx.engine.default_workdir
    if raw_workdir is None:
        raise EngineError(
            f"Node {node.name!r} requires Turn.workdir or Engine(default_workdir=...)"
        )
    initial_turn = replace(raw_turn, workdir=raw_workdir.resolve())
    expects_tool, expects_check = _node_turn_expectations(node)
    check_fn = node.role.check_fn(expects_check) if expects_check is not None else None

    round_index = 0
    prompt = initial_turn.prompt
    nudged = False

    while True:
        _check_drain(runtime)
        turn_key = f"{task_id}:{round_index}"
        turn_dir, executed = _execute_turn(
            ctx, node, initial_turn, turn_key=turn_key, prompt=prompt
        )

        try:
            kind, payload = SessionDir.read_outcome(
                turn_dir, expects=node.expects, context=initial_turn.context, check_fn=check_fn
            )
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            atomic_write_text(turn_dir / INVALID_OUTCOME_FILENAME, detail)
            (turn_dir / SUBMISSION_FILENAME).unlink(missing_ok=True)
            if not nudged:
                _emit_turn_completed(
                    ctx, node.name, executed, status="completed", outcome="invalid"
                )
                nudged = True
                prompt = _invalid_outcome_nudge(expects_tool, detail)
                round_index += 1
                continue
            _mark_turn_failed(ctx, turn_key)
            _emit_turn_completed(ctx, node.name, executed, status="failed", outcome="invalid")
            target = expects_tool or CHECK_DONE_TOOL_NAME
            raise IncompleteWork(
                f"Node {node.name!r} ended with invalid state after {target} nudge: {detail}"
            ) from exc

        if kind == "question":
            assert is_wait(payload)
            _emit_turn_completed(ctx, node.name, executed, status="completed", outcome="question")
            wait_spec = _attach_session_context(payload, initial_turn.session)
            session = (
                executed[0]
                if executed is not None
                else _require_session(ctx.engine.store, ctx.job_id, initial_turn.session, turn_key)
            )
            raw_answer = _interrupt_wait(ctx, node.name, wait_spec, session=session)
            reply = validate_wait_reply(wait_spec, raw_answer)
            prompt = _format_wait_reply_prompt(reply)
            round_index += 1
            continue
        if kind == "submission":
            _emit_turn_completed(ctx, node.name, executed, status="completed", outcome="submission")
            return node.then(state, payload)

        if not nudged:
            _emit_turn_completed(ctx, node.name, executed, status="completed", outcome="missing")
            nudged = True
            prompt = _missing_outcome_nudge(expects_tool)
            round_index += 1
            continue
        _mark_turn_failed(ctx, turn_key)
        _emit_turn_completed(ctx, node.name, executed, status="failed", outcome="missing")
        target = expects_tool or CHECK_DONE_TOOL_NAME
        raise IncompleteWork(f"Node {node.name!r} ended without calling {target} after nudge.")


def _build_field_validators(state_cls: type[BaseModel]) -> dict[str, TypeAdapter[Any]]:
    return {
        name: TypeAdapter(cast(Any, Annotated)[field.annotation, field])
        for name, field in state_cls.model_fields.items()
    }


def _validate_state_update(
    node_name: str, validators: dict[str, TypeAdapter[Any]], update: Any
) -> dict[str, Any]:
    """Validate each returned field against its `FieldInfo`.

    Nested models that configure `revalidate_instances="always"` are also revalidated.
    """
    if not isinstance(update, dict):
        raise EngineError(
            f"Node {node_name!r} must return a dict state update, got {type(update).__name__}"
        )
    if unknown := sorted(str(k) for k in set(update) - set(validators)):
        raise EngineError(f"Node {node_name!r} returned unknown state key(s): {', '.join(unknown)}")
    validated: dict[str, Any] = {}
    for key, value in update.items():
        try:
            validated[key] = validators[key].validate_python(value)
        except ValidationError as exc:
            raise EngineError(
                f"Node {node_name!r} returned invalid value for state key {key!r}: {exc}"
            ) from exc
    return validated


def _compile_workflow(
    workflow: Workflow, checkpointer: SqliteSaver
) -> CompiledStateGraph[Any, _RunContext, Any, Any]:
    graph = workflow.graph
    builder: StateGraph[Any, _RunContext, Any, Any] = StateGraph(
        workflow.state, context_schema=_RunContext
    )
    fan_out_inputs = {fo.dst: fo.item_type for fo in graph.fan_outs}
    validators = _build_field_validators(workflow.state)

    for node in graph.nodes.values():
        input_schema = fan_out_inputs.get(node.name)
        if isinstance(node, StepNode):
            fn = _make_step_runner(node, validators)
        elif isinstance(node, WaitNode):
            fn = _make_wait_runner(node, validators)
        else:
            fn = _make_agent_runner(node, validators)
        if input_schema is not None:
            builder.add_node(node.name, cast(Any, fn), input_schema=cast(Any, input_schema))
        else:
            builder.add_node(node.name, cast(Any, fn))

    assert graph.entry_node is not None
    builder.add_edge(START, graph.entry_node)

    for src, dst in graph.edges:
        builder.add_edge(src, LG_END if dst == END else dst)

    for branch in graph.branches:
        path_map = {
            key: (LG_END if target == END else target) for key, target in branch.targets.items()
        }
        builder.add_conditional_edges(branch.src, _make_branch_router(branch), cast(Any, path_map))

    for fo in graph.fan_outs:
        builder.add_conditional_edges(
            fo.src, _make_fan_out_router(fo.src, fo.dst, fo.items), [fo.dst]
        )

    return builder.compile(checkpointer=checkpointer)


def _make_step_runner(
    node: StepNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[_RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[_RunContext]) -> dict[str, Any]:
        _check_drain(runtime)
        ctx = runtime.context
        ctx.engine._emit(ctx.job_id, StepEvent, type="step_started", node=node.name)
        job_info = JobInfo(
            job_id=ctx.job_id,
            artifacts_dir=ctx.artifacts_dir,
            _options_fn=ctx.engine.agent_layer.options,
            _quota_fn=ctx.engine.agent_layer.quota,
            _check_stop_fn=lambda: _check_drain(runtime),
        )
        update = _validate_state_update(node.name, validators, node.fn(state, job_info))
        ctx.engine._emit(ctx.job_id, StepEvent, type="step_completed", node=node.name)
        return update

    return _run


def _make_wait_runner(
    node: WaitNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[_RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[_RunContext]) -> dict[str, Any]:
        _check_drain(runtime)
        wait_spec = node.ask(state)
        if not is_wait(wait_spec):
            raise EngineError(
                f"Wait node {node.name!r} ask() must return a Wait variant, "
                f"got {type(wait_spec).__name__}"
            )
        raw_reply = _interrupt_wait(runtime.context, node.name, wait_spec)
        reply = validate_wait_reply(wait_spec, raw_reply)
        return _validate_state_update(node.name, validators, node.then(state, reply))

    return _run


def _make_agent_runner(
    node: AgentNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[_RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[_RunContext]) -> dict[str, Any]:
        _check_drain(runtime)
        return _validate_state_update(node.name, validators, _run_agent_node(node, state, runtime))

    return _run


def _make_branch_router(branch: BranchEdge) -> Callable[[Any], str]:
    # Engine owns the concrete workflow.state schema; avoid exposing branch.route's annotations.
    def _route(state: Any) -> str:
        key = branch.route(state)
        if key not in branch.targets:
            valid = ", ".join(sorted(branch.targets))
            raise EngineError(
                f"Branch on {branch.src!r} returned unknown route key {key!r} "
                f"(valid targets: {valid})"
            )
        return key

    return _route


def _make_fan_out_router(
    src: str, dst: str, items_fn: Callable[[Any], Sequence[Any]]
) -> Callable[[Any], list[Send]]:
    def _route(state: Any) -> list[Send]:
        items = list(items_fn(state))
        if not items:
            raise EngineError(f"Fan-out from {src!r} to {dst!r} produced no items")
        return [Send(dst, item) for item in items]

    return _route


def open_checkpointer_conn(db_path: Path) -> sqlite3.Connection:
    """Open a dedicated SQLite connection for LangGraph's SqliteSaver."""
    conn = sqlite3.connect(
        str(db_path),
        timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
        check_same_thread=False,
        isolation_level="DEFERRED",
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


class Engine:
    """Durable workflow runner backed by SQLite + LangGraph checkpointing."""

    def __init__(
        self,
        *,
        state_dir: Path | None = None,
        agent_layer: AgentLayerClient | None = None,
        workflows: dict[str, Workflow] | None = None,
        default_workdir: Path | None = None,
    ) -> None:
        self.store = Store(state_dir)
        self.agent_layer: AgentLayerClient = agent_layer or AgentLayer()
        self.default_workdir = default_workdir.resolve() if default_workdir is not None else None
        self._workflows: dict[str, Workflow] = dict(workflows) if workflows is not None else {}
        self._allow_entry_points = workflows is None
        self._cp_conn = open_checkpointer_conn(self.store.db_path)
        self._checkpointer = SqliteSaver(self._cp_conn)
        self._compiled: dict[str, CompiledStateGraph[Any, _RunContext, Any, Any]] = {}

    def close(self) -> None:
        self._cp_conn.close()
        self.store.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get_workflow(self, name: str) -> Workflow:
        wf = self._workflows.get(name)
        if wf is None:
            if not self._allow_entry_points:
                raise KeyError(f"Unknown workflow: {name!r}")
            wf = load_workflow(name)
            self._workflows[name] = wf
        return wf

    def _get_compiled(self, wf: Workflow) -> CompiledStateGraph[Any, _RunContext, Any, Any]:
        compiled = self._compiled.get(wf.name)
        if compiled is None:
            compiled = _compile_workflow(wf, self._checkpointer)
            self._compiled[wf.name] = compiled
        return compiled

    def _thread_config(self, job_id: UUID) -> dict[str, dict[str, str]]:
        return {"configurable": {"thread_id": str(job_id)}}

    def _emit(self, job_id: UUID, event_cls: type[Any], **fields: Any) -> None:
        append_event(self.store.events_path(job_id), event_cls, job_id=job_id, **fields)

    def _snapshot_status(self, job_id: UUID, *, running: bool) -> JobStatus:
        job = self.store.get_job(job_id)
        wf = self._get_workflow(job.workflow)
        snap = self._get_compiled(wf).get_state(cast(Any, self._thread_config(job_id)))
        active_turns = [
            ActiveTurnInfo.model_validate(t, from_attributes=True)
            for t in self.store.list_active_turns(job_id)
        ]
        answered_ids = set(
            self.store.get_replies(job_id, [intr.id for intr in snap.interrupts]).keys()
        )
        pending_waits = [
            _parse_pending_wait(intr, answered=intr.id in answered_ids) for intr in snap.interrupts
        ]
        phase = _derive_phase(
            running=running,
            stop_pending=job.stop_pending,
            last_error=job.last_error,
            has_checkpoint=snap.created_at is not None,
            has_next=bool(snap.next),
            has_interrupts=bool(snap.interrupts),
        )
        return JobStatus(
            job_id=job.job_id,
            workflow=job.workflow,
            workflow_version=job.workflow_version,
            phase=phase,
            last_error=job.last_error,
            next_nodes=list(snap.next),
            pending_waits=pending_waits,
            active_turns=active_turns,
            state=_dump_json_state(snap.values),
        )

    def start(self, workflow: str, raw_input: BaseModel | dict[str, Any]) -> UUID:
        """Validate input and record a pending job without executing it."""
        wf = self._get_workflow(workflow)
        validated = (
            raw_input if isinstance(raw_input, wf.input) else wf.input.model_validate(raw_input)
        )
        job_id = uuid4()
        self.store.create_job(
            job_id,
            workflow=wf.name,
            workflow_version=wf.version,
            input_json=validated.model_dump_json(),
        )
        return job_id

    def reply(
        self,
        job_id: UUID,
        wait_id: str,
        value: WaitReply | Mapping[str, Any],
        *,
        version: str | None = None,
    ) -> None:
        """Validate and record a reply for a currently pending wait/ask interrupt."""
        job = self.store.get_job(job_id)
        wf = self._get_workflow(job.workflow)
        if wf.version != job.workflow_version:
            raise WorkflowVersionMismatchError(
                f"Job {job_id} was created with {wf.name}@{job.workflow_version}, "
                f"cannot reply with {wf.name}@{wf.version}"
            )
        snap = self._get_compiled(wf).get_state(cast(Any, self._thread_config(job_id)))

        target = next((intr for intr in snap.interrupts if intr.id == wait_id), None)
        if target is None:
            raise UnknownWaitError(f"Wait {wait_id!r} is not pending on job {job_id}")

        pending = _parse_pending_wait(target, answered=False)
        if pending.node not in wf.graph.nodes:
            raise EngineError(f"Interrupt {wait_id!r} references unknown node {pending.node!r}")
        if version is not None and pending.wait.version != version:
            raise StaleWaitError(
                f"Wait {wait_id!r} version mismatch: "
                f"expected {version!r}, current is {pending.wait.version!r}"
            )

        node = wf.graph.nodes[pending.node]
        if not isinstance(node, (WaitNode, AgentNode)):
            raise EngineError(f"Node {pending.node!r} does not accept replies")

        validated = validate_wait_reply(pending.wait, value)
        self.store.record_reply(job_id, wait_id, validated.model_dump_json())
        self._emit(job_id, ReplyRecordedEvent, wait_id=wait_id, node=pending.node, reply=validated)

    def stop(self, job_id: UUID) -> None:
        """Request cooperative stop for `job_id`."""
        self.store.request_stop(job_id)

    def run(self, job_id: UUID) -> JobStatus:
        """Start or resume a job until completion, pause, cooperative stop, or error."""
        job = self.store.get_job(job_id)
        wf = self._get_workflow(job.workflow)
        if wf.version != job.workflow_version:
            raise WorkflowVersionMismatchError(
                f"Job {job_id} was created with {wf.name}@{job.workflow_version}, "
                f"cannot run with {wf.name}@{wf.version}"
            )
        compiled = self._get_compiled(wf)
        config = cast(Any, self._thread_config(job_id))

        with self.store.job_lock(job_id):
            snap = compiled.get_state(config)
            graph_input: Any = None
            should_invoke = True
            if snap.created_at is None:
                graph_input = wf.initial_state(json.loads(job.input_json))
            elif snap.interrupts:
                answered = self.store.get_replies(job_id, [intr.id for intr in snap.interrupts])
                if not answered:
                    should_invoke = False
                else:
                    graph_input = Command(
                        resume={wid: json.loads(raw) for wid, raw in answered.items()}
                    )
            elif not snap.next:
                should_invoke = False

            if should_invoke:
                self.store.ack_stop(job_id)
                self.store.set_last_error(job_id, None)
                self._emit(job_id, JobEvent, type="job_started")
                ctx = _RunContext(
                    engine=self,
                    workflow=wf,
                    job_id=job_id,
                    artifacts_dir=self.store.artifacts_dir(job_id),
                    existing_wait_ids=frozenset(intr.id for intr in snap.interrupts),
                )
                control = _StoreRunControl(self.store, job_id)
                try:
                    compiled.invoke(
                        graph_input, config, context=ctx, durability="sync", control=control
                    )
                except GraphDrained:
                    pass
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    self.store.set_last_error(job_id, err)
                    try:
                        self._emit(job_id, JobFailedEvent, error=err)
                    except Exception as emit_exc:
                        exc.add_note(f"Failed to append JobFailedEvent: {emit_exc}")
                    raise
                status = self._snapshot_status(job_id, running=False)
                if (end_type := _END_JOB_EVENT_TYPE.get(status.phase)) is not None:
                    self._emit(job_id, JobEvent, type=end_type)
                return status

            return self._snapshot_status(job_id, running=False)

    def events(
        self,
        job_id: UUID,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[RunEvent]:
        """Read validated append-only run events for `job_id` with `seq > after_seq`."""
        self.store.get_job(job_id)
        return read_events(self.store.events_path(job_id), after_seq=after_seq, limit=limit)

    def inspect(self, job_id: UUID) -> JobStatus:
        """Non-blocking snapshot of job phase, pending waits, active turns, and state."""
        return self._snapshot_status(job_id, running=self.store.is_running(job_id))


def _derive_phase(
    *,
    running: bool,
    stop_pending: bool,
    last_error: str | None,
    has_checkpoint: bool,
    has_next: bool,
    has_interrupts: bool,
) -> Phase:
    if running:
        return "stopping" if stop_pending else "running"
    if last_error is not None:
        return "failed"
    if has_checkpoint and not has_next and not has_interrupts:
        return "completed"
    if stop_pending:
        return "stopped"
    if has_interrupts:
        return "paused"
    return "pending"
