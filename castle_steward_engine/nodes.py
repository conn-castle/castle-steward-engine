"""Node runners for every node kind plus state-update validation and canonical wait replay."""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any, cast
from uuid import UUID, uuid5

from langgraph.errors import GraphDrained, GraphInterrupt
from langgraph.runtime import Runtime
from langgraph.types import Interrupt, interrupt
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from castle_steward_engine.agent_layer import AgentLayerClient
from castle_steward_engine.errors import (
    EngineError,
    ErrorKind,
    IncompleteWorkError,
    TurnFailedError,
    TurnTerminalStatus,
)
from castle_steward_engine.fsutil import atomic_write_text, hold_flock
from castle_steward_engine.mcp_server import (
    INVALID_OUTCOME_FILENAME,
    MISSING_OUTCOME_FILENAME,
    SUBMISSION_FILENAME,
    SessionDir,
    format_validation_error,
)
from castle_steward_engine.sdk.events import (
    AgentWaitOpenedEvent,
    JobWarningEvent,
    NodeSummary,
    StepEvent,
    TurnCompletedEvent,
    TurnOutcome,
    WaitOpenedEvent,
)
from castle_steward_engine.sdk.graph import AgentNode, GraphNode, JobsNode, StepNode, WaitNode
from castle_steward_engine.sdk.job import (
    AnsweredQuestion,
    ChildJob,
    ChildResult,
    JobInfo,
    StartInfo,
)
from castle_steward_engine.sdk.providers import AgentLayerInspect, DispatchOptions, QuotaSnapshot
from castle_steward_engine.sdk.retry import _current_job
from castle_steward_engine.sdk.roles import (
    CHECK_DONE_TOOL_NAME,
    WAIT_GATEKEEPER_ROLE,
    Turn,
    WaitGatekeeper,
    WaitGateVerdict,
)
from castle_steward_engine.sdk.waits import (
    NonBlankStr,
    QuestionsReply,
    QuestionsWait,
    Wait,
    WaitReply,
    format_answer,
    is_wait,
    parse_wait,
    validate_wait_reply,
)
from castle_steward_engine.status import DesiredState, DrainReason, parse_checkpoint_summary
from castle_steward_engine.store import JobRecord, SessionRecord
from castle_steward_engine.turns import (
    ExecutedTurn,
    QuotaWarningState,
    RunContext,
    emit_turn_completed,
    execute_turn,
    expected_turn_outcome,
    make_turn_key,
    mark_turn_failed,
    primary_checkout,
    require_session,
    sign_in_guidance,
)

logger = logging.getLogger(__name__)
_STEP_KEY = TypeAdapter(NonBlankStr)
_AGENT_LAYER_LOCK_SECONDS = 30.0  # Agent Layer's writers wait this long for `sync.lock`.
_SIGN_IN_STATUSES = ("credentials_unavailable", "login_expired")


def _emit_job_warning(
    context: RunContext,
    *,
    code: str,
    message: str,
    node: str | None = None,
    provider: str | None = None,
    details: Mapping[str, JsonValue] | None = None,
) -> None:
    context.emit(
        JobWarningEvent,
        code=code,
        message=message,
        node=node,
        provider=provider,
        details=dict(details) if details else {},
    )
    logger.warning(
        "Job %s warning [%s] node=%s provider=%s: %s",
        context.job_id,
        code,
        node or "-",
        provider or "-",
        message,
    )


def _emit_quota_warnings(
    context: RunContext, job: JobInfo, workdir: Path | None, snapshot: QuotaSnapshot
) -> None:
    target_dir = workdir or context.default_workdir
    needs_sign_in = any(r.status in _SIGN_IN_STATUSES for r in snapshot.by_agent.values())
    # Run Git before taking the lock so parallel nodes do not wait on it.
    sign_in_dir = primary_checkout(target_dir) if target_dir and needs_sign_in else target_dir
    with context.quota_warning_lock:
        states = context.quota_warning_states
        for agent, reading in sorted(snapshot.by_agent.items()):
            state: QuotaWarningState
            if reading.status is not None and reading.status != "ok":
                state = ("unavailable", reading.status, reading.reason)
            else:
                state = ("blocked",) if reading.blocked else ("ok",)
            if states.get(agent) == state:
                continue

            if state[0] == "unavailable":
                _, status, reason = state
                reason_suffix = f" ({reason})" if reason else ""
                if status in _SIGN_IN_STATUSES:
                    hint = f" — {sign_in_guidance(agent, sign_in_dir)}"
                else:
                    hint = ""
                job.warn(
                    code="quota_unavailable",
                    message=f"{agent} quota {status}{reason_suffix}{hint}",
                    provider=agent,
                    details={
                        "status": status,
                        **({"reason": reason} if reason else {}),
                        **({"workdir": str(target_dir)} if target_dir is not None else {}),
                    },
                )
            elif state[0] == "blocked":
                job.warn(
                    code="quota_blocked",
                    message=(
                        f"{agent} subscription quota reports blocked "
                        "(model-specific overrides may still be eligible)"
                    ),
                    provider=agent,
                    details={"blocked": True},
                )
            states[agent] = state


def _node_summary(
    context: RunContext,
    node_name: str,
    summary_fn: Callable[[Any, Any], NodeSummary | None] | None,
    state: Any,
    result: Any,
) -> NodeSummary | None:
    """Resolve a node's event summary; a failing callback warns instead of failing the run."""
    if summary_fn is None:
        return None
    try:
        summary = summary_fn(state, result)
        if summary is not None and not isinstance(summary, NodeSummary):
            raise TypeError(f"expected NodeSummary or None, got {type(summary).__name__}")
    except Exception as exc:
        logger.exception("Node %r summary omitted for job %s", node_name, context.job_id)
        _emit_job_warning(
            context,
            code="node_summary_failed",
            message=f"Summary omitted for {node_name}: {str(exc).strip() or type(exc).__name__}",
            node=node_name,
        )
        return None
    return summary if summary != NodeSummary() else None


def _raise_if_draining(runtime: Runtime[RunContext]) -> None:
    if runtime.drain_requested:
        raise GraphDrained(runtime.drain_reason or DrainReason.PAUSE_REQUESTED)


def _job_info(runtime: Runtime[RunContext], node: str) -> _JobInfo:
    context = runtime.context
    return _JobInfo(context.job_id, context.artifacts_dir, runtime, node)


@contextlib.contextmanager
def _agent_layer_lock(
    workdir: Path, check_stop: Callable[[], None], *, inspect: bool = False
) -> Iterator[None]:
    """Queue syncs here so jobs can stop before `al sync` starts its own wait."""
    config = primary_checkout(workdir) / ".agent-layer"
    with contextlib.ExitStack() as locks:
        # If locking fails, run `al` anyway: it uses the same files and reports any problem.
        with contextlib.suppress(OSError):
            locks.enter_context(hold_flock(config, check_stop, shared=inspect))
            if inspect:
                # `al inspect` never waits. Exclude other writers such as `al dispatch`.
                lock = hold_flock(
                    config / "sync.lock",
                    check_stop,
                    shared=True,
                    timeout=_AGENT_LAYER_LOCK_SECONDS,
                )
                locks.enter_context(lock)
        yield


@dataclass(frozen=True)
class AdmissionInfo(StartInfo):
    """`StartInfo` for `Engine.start()`, where no job exists yet to pause or stop."""

    _agent_layer: AgentLayerClient = field(repr=False, compare=False)

    def agent_layer_inspect(self, workdir: Path) -> AgentLayerInspect:
        with _agent_layer_lock(workdir, lambda: None, inspect=True):
            return self._agent_layer.inspect_config(workdir)

    def dispatch_options(self, workdir: Path | None = None) -> DispatchOptions:
        return self._agent_layer.options(workdir)


@dataclass(frozen=True)
class _JobInfo(JobInfo):
    _runtime: Runtime[RunContext] = field(repr=False, compare=False)
    _node: str = field(repr=False, compare=False)

    def agent_layer_inspect(self, workdir: Path) -> AgentLayerInspect:
        with _agent_layer_lock(workdir, self.check_stop, inspect=True):
            return self._runtime.context.agent_layer.inspect_config(workdir)

    def dispatch_options(self, workdir: Path | None = None) -> DispatchOptions:
        return self._runtime.context.agent_layer.options(workdir)

    def agent_quota(self, workdir: Path | None = None) -> QuotaSnapshot:
        snapshot = self._runtime.context.agent_layer.quota(workdir)
        _emit_quota_warnings(self._runtime.context, self, workdir, snapshot)
        return snapshot

    def check_stop(self) -> None:
        _raise_if_draining(self._runtime)

    def warn(
        self,
        code: str,
        message: str,
        *,
        provider: str | None = None,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None:
        _emit_job_warning(
            self._runtime.context,
            code=code,
            message=message,
            node=self._node,
            provider=provider,
            details=details,
        )

    def claim_target_path(self, path: Path) -> None:
        self._runtime.context.store.claim_target_path(self.job_id, path)

    def claimed_target_path(self) -> Path | None:
        return self._runtime.context.store.claimed_target_path(self.job_id)

    def sync_worktree_if_unsynced(self, workdir: Path) -> None:
        with _agent_layer_lock(workdir, self.check_stop):
            self._runtime.context.agent_layer.sync_if_unsynced(workdir)

    def failed_agents_since_resume(self, node: str) -> frozenset[str]:
        context = self._runtime.context
        agents: set[str] = set()
        for row in context.store.list_job_events(
            context.job_id, types=("job_resumed", "turn_completed")
        ):
            if row.type == "job_resumed":
                agents.clear()
                continue
            ev = TurnCompletedEvent.model_validate_json(
                row.payload_json, extra="ignore", context={"stored": True}
            )
            if ev.node == node and ev.outcome in (TurnOutcome.FAILED, TurnOutcome.CANCELLED):
                agents.add(ev.agent.agent)
        return frozenset(agents)

    def start_jobs(self, jobs: Sequence[ChildJob]) -> tuple[UUID, ...]:
        """Start one atomic batch per step. Replays must supply the same ordered jobs."""
        context = self._runtime.context
        assert self._runtime.execution_info is not None
        task_id = self._runtime.execution_info.task_id
        records = _build_child_records(context, task_id, jobs, blocking=False)
        ids = tuple(record.job_id for record in records)
        # Committed batches are contiguous. Probe one past the end for shorter replays.
        next_id = uuid5(context.job_id, f"{task_id}:{len(records)}")
        existing = context.store.get_jobs_by_ids((*ids, next_id))
        if existing:
            if len(existing) != len(records) or any(
                (prev := existing[rec.job_id]).workflow != rec.workflow
                or prev.input_json != rec.input_json
                for rec in records
            ):
                raise EngineError(
                    f"Inconsistent start_jobs replay for node {self._node!r} task {task_id!r}"
                )
            return ids
        if records:
            context.store.create_jobs(records)
        return ids

    def answered_agent_questions(self) -> tuple[AnsweredQuestion, ...]:
        answered: list[AnsweredQuestion] = []
        for row in self._runtime.context.store.list_waits(self.job_id):
            if row.session_name is None or row.reply_json is None:
                continue
            wait = parse_wait(row.wait_json)
            if not isinstance(wait, QuestionsWait):
                continue
            reply = validate_wait_reply(wait, json.loads(row.reply_json), tolerant=True)
            assert isinstance(reply, QuestionsReply)
            answered.append(AnsweredQuestion(node=row.node, wait=wait, reply=reply))
        return tuple(answered)


def _missing_outcome_nudge(expects_tool: str | None) -> str:
    missing = (
        f"a valid {expects_tool} submission"
        if expects_tool is not None
        else f"successful confirmation from {CHECK_DONE_TOOL_NAME}"
    )
    return (
        f"Your turn ended without {missing}. "
        f"Before you end your turn, you must call {CHECK_DONE_TOOL_NAME} "
        "and it must confirm that you are done."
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


def _format_questions_reply(wait: QuestionsWait, reply: QuestionsReply) -> str:
    parts = [format_answer(q, a) for q, a in zip(wait.questions, reply.answers, strict=True)]
    if len(parts) == 1:
        return f"Human reply to your question:\n\n{parts[0]}"
    numbered = "\n\n".join(f"{idx}. {part}" for idx, part in enumerate(parts, 1))
    return f"Human replies to your questions:\n\n{numbered}"


def _format_wait_reply_prompt(wait: Wait, reply: WaitReply) -> str:
    if isinstance(wait, QuestionsWait) and isinstance(reply, QuestionsReply):
        return _format_questions_reply(wait, reply)
    body = reply.model_dump_json(indent=2, exclude_none=True)
    return f"Human reply to your question:\n\n{body}"


def _emit_wait_opened(
    context: RunContext,
    *,
    wait_id: str,
    node_name: str,
    wait: Wait,
    session: SessionRecord | None = None,
) -> None:
    if session is None:
        context.emit(WaitOpenedEvent, wait_id=wait_id, node=node_name, wait=wait)
        return
    context.emit(
        AgentWaitOpenedEvent,
        wait_id=wait_id,
        node=node_name,
        session_name=session.session_name,
        agent=session.agent,
        wait=wait,
    )


def _interrupt_wait(
    context: RunContext,
    node_name: str,
    wait: Wait,
    *,
    task_id: str,
    ordinal: int,
    turn_key: str | None = None,
    session: SessionRecord | None = None,
) -> Any:
    try:
        return interrupt({"node": node_name, "ordinal": ordinal})
    except GraphInterrupt as exc:
        interrupts: Sequence[Interrupt] = exc.args[0]
        if interrupts:
            wait_id = interrupts[0].id
            inserted = context.store.record_wait(
                job_id=context.job_id,
                wait_id=wait_id,
                node=node_name,
                task_id=task_id,
                ordinal=ordinal,
                wait_json=wait.model_dump_json(),
                turn_key=turn_key,
                session_name=session.session_name if session is not None else None,
            )
            if inserted:
                _emit_wait_opened(
                    context, wait_id=wait_id, node_name=node_name, wait=wait, session=session
                )
        raise


def _resolve_initial_turn(context: RunContext, node: AgentNode, state: Any, task_id: str) -> Turn:
    """Resolve persisted turn/session context on resume; call `node.ask(state)` only once."""
    first_turn = context.store.get_latest_turn(context.job_id, make_turn_key(task_id, 0))
    if first_turn is not None:
        session = require_session(
            context.store, context.job_id, first_turn.session_name, first_turn.turn_key
        )
        return Turn(
            session=session.session_name,
            prompt=first_turn.prompt_file.read_text(encoding="utf-8"),
            context=SessionDir.read_turn_context(first_turn.prompt_file.parent),
            agent=session.agent,
            workdir=session.workdir_path,
            allowed_skills=session.allowed_skills,
            sandbox=session.sandbox,
        )

    raw_turn = node.ask(state)
    raw_workdir = raw_turn.workdir or context.default_workdir
    if raw_workdir is None:
        raise EngineError(
            f"Node {node.name!r} requires Turn.workdir or Engine(default_workdir=...)"
        )
    return replace(raw_turn, workdir=raw_workdir.resolve())


def _interrupt_agent_wait(
    context: RunContext,
    node_name: str,
    wait_spec: Wait,
    *,
    session_name: str,
    session: SessionRecord | None = None,
    task_id: str,
    turn_key: str,
    ordinal: int,
) -> str:
    resolved_session = (
        session
        if session is not None
        else require_session(context.store, context.job_id, session_name, turn_key)
    )
    raw_reply = _interrupt_wait(
        context,
        node_name,
        wait_spec,
        task_id=task_id,
        ordinal=ordinal,
        session=resolved_session,
        turn_key=turn_key,
    )
    return _format_wait_reply_prompt(
        wait_spec, validate_wait_reply(wait_spec, raw_reply, tolerant=True)
    )


def _has_non_question_outcome(turn_dir: Path) -> bool:
    return any(
        (turn_dir / marker).exists()
        for marker in (INVALID_OUTCOME_FILENAME, MISSING_OUTCOME_FILENAME, SUBMISSION_FILENAME)
    )


def _handle_incomplete_outcome(
    context: RunContext,
    *,
    node_name: str,
    turn_key: str,
    executed_turn: ExecutedTurn | None,
    nudged: bool,
    outcome: TurnOutcome,
    event_error: str,
    warning_message: str,
    failure_message: str,
    nudge_prompt: str,
    cause: Exception | None = None,
) -> str:
    """Emit nudge warning and return retry prompt on first miss, or fail turn after nudge."""
    if not nudged:
        emit_turn_completed(
            context,
            node_name,
            executed_turn,
            status=TurnTerminalStatus.COMPLETED,
            outcome=outcome,
            error=event_error,
            error_kind=ErrorKind.INCOMPLETE,
        )
        if executed_turn is not None:
            _emit_job_warning(
                context,
                code="turn_nudge",
                message=warning_message,
                node=node_name,
                provider=executed_turn.session.agent.agent,
                details={"outcome": outcome.value},
            )
        return nudge_prompt
    mark_turn_failed(context, turn_key)
    emit_turn_completed(
        context,
        node_name,
        executed_turn,
        status=TurnTerminalStatus.FAILED,
        outcome=outcome,
        error=failure_message,
        error_kind=ErrorKind.INCOMPLETE,
    )
    if cause is not None:
        raise IncompleteWorkError(failure_message) from cause
    raise IncompleteWorkError(failure_message)


def _format_gatekeeper_findings(findings: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in findings)


def _format_gatekeeper_feedback(verdict: WaitGateVerdict) -> str:
    return (
        "Before sending your request to the human, a fresh-eyes gatekeeper flagged issues "
        "to fix:\n\n"
        f"{_format_gatekeeper_findings(verdict.findings)}\n\n"
        "Revise your request to address every finding above and re-call the human-request tool "
        "(or continue your task directly if human input is no longer needed), then confirm with "
        f"{CHECK_DONE_TOOL_NAME}."
    )


def _gatekeeper_summary(verdict: WaitGateVerdict) -> NodeSummary:
    if verdict.approved:
        return NodeSummary(summary="Gatekeeper approved")
    return NodeSummary(
        summary="Gatekeeper requested revision",
        body=_format_gatekeeper_findings(verdict.findings),
    )


def _run_wait_gatekeeper(
    runtime: Runtime[RunContext],
    node_name: str,
    gatekeeper: WaitGatekeeper,
    state: Any,
    wait: Wait,
    caller_session: SessionRecord,
    caller_turn_key: str,
) -> WaitGateVerdict:
    """Run one fresh-context gatekeeper check through the standard agent-turn loop."""

    def _ask(current_state: Any) -> Turn:
        raw = gatekeeper.ask(
            current_state, wait, caller_session.agent, _job_info(runtime, node_name)
        )
        return replace(
            raw,
            session=f"gatekeeper:{caller_turn_key}",
            workdir=raw.workdir or caller_session.workdir_path,
        )

    gate_node = AgentNode(
        name=node_name,
        role=WAIT_GATEKEEPER_ROLE,
        expects=WaitGateVerdict,
        ask=_ask,
        then=lambda _s, verdict: verdict,
        summary=lambda _s, verdict: _gatekeeper_summary(verdict),
    )
    try:
        verdict = _run_agent_turns(gate_node, state, runtime, f"{caller_turn_key}:gatekeeper")
    except (TurnFailedError, IncompleteWorkError) as exc:
        # Caller recovery policies apply only to the caller's own turns.
        raise EngineError(f"Wait gatekeeper failed for {node_name!r}: {exc}") from exc
    assert isinstance(verdict, WaitGateVerdict)
    return verdict


def _review_or_open_agent_wait(
    context: RunContext,
    runtime: Runtime[RunContext],
    node_name: str,
    state: Any,
    wait: Wait,
    *,
    caller_session: SessionRecord,
    task_id: str,
    turn_key: str,
    wait_ordinal: int,
    gate_rejections: int,
) -> tuple[bool, str]:
    """Gatekeep `wait` when required; return `(opened_to_human, next_prompt)`."""
    gatekeeper = context.workflow.wait_gatekeeper
    if (
        gatekeeper is not None
        and wait.review_before_human
        and gate_rejections < gatekeeper.max_revisions
    ):
        verdict = _run_wait_gatekeeper(
            runtime, node_name, gatekeeper, state, wait, caller_session, turn_key
        )
        if not verdict.approved:
            return False, _format_gatekeeper_feedback(verdict)
    elif gatekeeper is not None and wait.review_before_human:
        _emit_job_warning(
            context,
            code="wait_gatekeeper_bypassed",
            node=node_name,
            message=f"Opening {wait.type} without review after {gate_rejections} rejected drafts.",
        )
    reply_prompt = _interrupt_agent_wait(
        context,
        node_name,
        wait,
        session_name=caller_session.session_name,
        session=caller_session,
        task_id=task_id,
        turn_key=turn_key,
        ordinal=wait_ordinal,
    )
    return True, reply_prompt


def _run_agent_turns(
    node: AgentNode, state: Any, runtime: Runtime[RunContext], task_id: str
) -> Any:
    context = runtime.context

    initial_turn = _resolve_initial_turn(context, node, state, task_id)
    expects_tool, expects_check = expected_turn_outcome(node)
    check_fn = node.role.check_fn(expects_check) if expects_check is not None else None
    target = expects_tool or CHECK_DONE_TOOL_NAME

    round_index = 0
    wait_ordinal = 0
    prompt = initial_turn.prompt
    nudged = False
    gate_rejections = 0

    while True:
        _raise_if_draining(runtime)
        turn_key = make_turn_key(task_id, round_index)
        turn_dir, executed_turn = execute_turn(
            context, node, initial_turn, turn_key=turn_key, turn_index=round_index, prompt=prompt
        )

        if executed_turn is None and not _has_non_question_outcome(turn_dir):
            existing = context.store.get_wait_by_task(context.job_id, task_id, wait_ordinal)
            if existing is not None:
                # Earlier drafts were rejected. Only the recorded turn consumes the reply.
                # Waits predating gatekeeping have no turn key and no rejected drafts.
                if existing.turn_key is not None and existing.turn_key != turn_key:
                    round_index += 1
                    continue
                prompt = _interrupt_agent_wait(
                    context,
                    node.name,
                    parse_wait(existing.wait_json),
                    session_name=initial_turn.session,
                    task_id=task_id,
                    turn_key=turn_key,
                    ordinal=wait_ordinal,
                )
                gate_rejections = 0
                wait_ordinal += 1
                round_index += 1
                continue

        try:
            with _current_job.set(_job_info(runtime, node.name)):
                kind, payload = SessionDir.read_outcome(
                    turn_dir, expects=node.expects, context=initial_turn.context, check_fn=check_fn
                )
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            atomic_write_text(turn_dir / INVALID_OUTCOME_FILENAME, detail)
            (turn_dir / SUBMISSION_FILENAME).unlink(missing_ok=True)
            prompt = _handle_incomplete_outcome(
                context,
                node_name=node.name,
                turn_key=turn_key,
                executed_turn=executed_turn,
                nudged=nudged,
                outcome=TurnOutcome.INVALID,
                event_error=detail,
                warning_message=(
                    f"Agent submission on {node.name} was invalid; nudging to retry ({detail})"
                ),
                failure_message=(
                    f"Node {node.name!r} ended with invalid state after {target} nudge: {detail}"
                ),
                nudge_prompt=_invalid_outcome_nudge(expects_tool, detail),
                cause=exc,
            )
            nudged = True
            round_index += 1
            continue

        if kind == "question":
            assert is_wait(payload)
            emit_turn_completed(
                context,
                node.name,
                executed_turn,
                status=TurnTerminalStatus.COMPLETED,
                outcome=TurnOutcome.QUESTION,
            )
            caller_session = (
                executed_turn.session
                if executed_turn is not None
                else require_session(context.store, context.job_id, initial_turn.session, turn_key)
            )
            opened, prompt = _review_or_open_agent_wait(
                context,
                runtime,
                node.name,
                state,
                payload,
                caller_session=caller_session,
                task_id=task_id,
                turn_key=turn_key,
                wait_ordinal=wait_ordinal,
                gate_rejections=gate_rejections,
            )
            if opened:
                gate_rejections = 0
                wait_ordinal += 1
            else:
                gate_rejections += 1
            round_index += 1
            continue
        if kind == "submission":
            # Emitted before `then` so a crash there never loses the turn's cost record.
            emit_turn_completed(
                context,
                node.name,
                executed_turn,
                status=TurnTerminalStatus.COMPLETED,
                outcome=TurnOutcome.SUBMISSION,
                summary=(
                    _node_summary(context, node.name, node.summary, state, payload)
                    if executed_turn is not None
                    else None
                ),
            )
            return node.then(state, payload)

        if not nudged:
            atomic_write_text(turn_dir / MISSING_OUTCOME_FILENAME, "")
        prompt = _handle_incomplete_outcome(
            context,
            node_name=node.name,
            turn_key=turn_key,
            executed_turn=executed_turn,
            nudged=nudged,
            outcome=TurnOutcome.MISSING,
            event_error=f"Turn ended without calling {target}",
            warning_message=(
                f"Agent finished {node.name} without calling {target}; nudging to complete"
            ),
            failure_message=f"Node {node.name!r} ended without calling {target} after nudge.",
            nudge_prompt=_missing_outcome_nudge(expects_tool),
        )
        nudged = True
        round_index += 1


def _run_agent_node(node: AgentNode, state: Any, runtime: Runtime[RunContext]) -> Mapping[str, Any]:
    assert runtime.execution_info is not None
    return cast(
        Mapping[str, Any], _run_agent_turns(node, state, runtime, runtime.execution_info.task_id)
    )


def build_field_validators(state_cls: type[BaseModel]) -> dict[str, TypeAdapter[Any]]:
    return {
        name: TypeAdapter(cast(Any, Annotated)[field.annotation, field])
        for name, field in state_cls.model_fields.items()
    }


def _validate_state_update(
    node_name: str, validators: dict[str, TypeAdapter[Any]], update: Any
) -> dict[str, Any]:
    """Validate each returned field against its `FieldInfo`."""
    if not isinstance(update, Mapping):
        raise EngineError(
            f"Node {node_name!r} must return a mapping state update, got {type(update).__name__}"
        )
    if unknown := sorted(str(key) for key in set(update) - set(validators)):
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


def make_step_runner(
    node: StepNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        context = runtime.context
        job = _job_info(runtime, node.name)
        if node.serialize_by is not None:
            assert runtime.execution_info is not None
            started_at = context.store.start_queue_turn(
                context.job_id,
                runtime.execution_info.task_id,
                _STEP_KEY.validate_python(node.serialize_by(state), strict=True),
            )
            if started_at is None:
                raise GraphDrained(DrainReason.QUEUED)
            job = replace(job, step_started_at=started_at)
            _raise_if_draining(runtime)
        context.emit(StepEvent, type="step_started", node=node.name)
        with _current_job.set(job):
            update = _validate_state_update(node.name, validators, node.fn(state, job))
        summary = _node_summary(context, node.name, node.summary, state, update)
        context.emit(StepEvent, type="step_completed", node=node.name, summary=summary)
        return update

    return _run


def make_wait_runner(
    node: WaitNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        context = runtime.context
        assert runtime.execution_info is not None
        task_id = runtime.execution_info.task_id
        existing = context.store.get_wait_by_task(context.job_id, task_id, 0)
        if existing is not None:
            wait = parse_wait(existing.wait_json)
        else:
            wait = node.ask(state)
            if not is_wait(wait):
                raise EngineError(
                    f"Wait node {node.name!r} ask() must return a Wait variant, "
                    f"got {type(wait).__name__}"
                )
        raw_reply = _interrupt_wait(context, node.name, wait, task_id=task_id, ordinal=0)
        reply = validate_wait_reply(wait, raw_reply, tolerant=True)
        return _validate_state_update(node.name, validators, node.then(state, reply))

    return _run


def _child_result(child: JobRecord) -> ChildResult:
    raw = child.checkpoint_summary_json
    return ChildResult(
        job_id=child.job_id,
        phase="abandoned" if child.desired_state == DesiredState.ABANDONED else "completed",
        workflow_stats=parse_checkpoint_summary(raw).workflow_stats if raw is not None else None,
    )


def _build_child_records(
    context: RunContext,
    task_id: str,
    specs: Sequence[ChildJob],
    *,
    blocking: bool,
) -> list[JobRecord]:
    records: list[JobRecord] = []
    for index, spec in enumerate(specs):
        job_id = uuid5(context.job_id, f"{task_id}:{index}")
        child = context.new_job(job_id, spec.workflow, spec.input)
        child.parent_job_id = context.job_id
        child.parent_task_id = task_id if blocking else None
        child.child_index = index if blocking else None
        records.append(child)
    return records


def make_jobs_runner(
    node: JobsNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        context = runtime.context
        assert runtime.execution_info is not None
        task_id = runtime.execution_info.task_id
        children = context.store.list_child_jobs(context.job_id, task_id)
        if not children:
            try:
                children = _build_child_records(context, task_id, node.ask(state), blocking=True)
                if children:
                    context.store.create_jobs(children)
            except Exception as exc:
                # Attribute the failure to this node; a successful spawn starts when it wakes.
                try:
                    context.emit(StepEvent, type="step_started", node=node.name)
                except Exception as emit_exc:
                    exc.add_note(f"Failed to append StepEvent: {emit_exc}")
                raise
        if any(child.ended_at is None for child in children):
            raise GraphDrained(DrainReason.QUEUED)
        context.emit(StepEvent, type="step_started", node=node.name)
        results = tuple(_child_result(child) for child in children)
        update = _validate_state_update(node.name, validators, node.then(state, results))
        summary = _node_summary(context, node.name, node.summary, state, results)
        context.emit(StepEvent, type="step_completed", node=node.name, summary=summary)
        return update

    return _run


def make_agent_runner(
    node: AgentNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        update: Mapping[str, Any]
        try:
            update = _run_agent_node(node, state, runtime)
        except (TurnFailedError, IncompleteWorkError) as exc:
            if node.best_effort:
                _emit_job_warning(
                    runtime.context,
                    code="best_effort_failed",
                    message=f"Best-effort node {node.name!r} failed: {exc}",
                    node=node.name,
                    provider=exc.provider if isinstance(exc, TurnFailedError) else None,
                )
                update = {}
            elif isinstance(exc, TurnFailedError) and node.on_failed is not None:
                update = node.on_failed(state, exc)
            else:
                raise
        return _validate_state_update(node.name, validators, update)

    return _run


def make_node_runner(
    node: GraphNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    """Build the LangGraph callable for any kind of workflow node."""
    if isinstance(node, StepNode):
        return make_step_runner(node, validators)
    if isinstance(node, WaitNode):
        return make_wait_runner(node, validators)
    if isinstance(node, JobsNode):
        return make_jobs_runner(node, validators)
    return make_agent_runner(node, validators)
