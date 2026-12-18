"""Turn lifecycle, launch fence, cancellation, and Agent Layer invocation helpers."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import Any, Literal, NoReturn
from uuid import UUID, uuid4

from langgraph.errors import GraphDrained

from castle_steward_engine.agent_layer import (
    EXIT_RESERVATION_EXPIRED,
    AgentLayerClient,
    DispatchResult,
    resolve_turn_usage,
)
from castle_steward_engine.errors import (
    AgentLayerError,
    EngineError,
    ErrorKind,
    IncompleteWorkError,
    JobStateError,
    NoProviderConversationError,
    TurnFailedError,
    TurnTerminalStatus,
    WaitDetachedError,
)
from castle_steward_engine.events import (
    JobWarningEvent,
    TurnCompletedEvent,
    TurnOutcome,
    TurnStartedEvent,
    TurnUsage,
)
from castle_steward_engine.mcp_server import (
    QUESTION_FILENAME,
    SUBMISSION_FILENAME,
    PersistedRerouteUpdate,
    SessionDir,
)
from castle_steward_engine.status import (
    DesiredState,
    DrainReason,
    TurnStatus,
)
from castle_steward_engine.store import JobRecord, SessionRecord, Store, TurnRecord, utc_now
from castle_steward_engine.workflow import AgentNode, AgentSpec, NodeSummary, Turn, Workflow

logger = logging.getLogger(__name__)


def make_turn_key(task_id: str, turn_index: int) -> str:
    """Build the canonical per-task turn key for `(task_id, turn_index)`."""
    return f"{task_id}:{turn_index}"


def error_kind_for(exc: BaseException) -> ErrorKind:
    """Map an engine or workflow exception directly to its canonical `ErrorKind`."""
    if isinstance(exc, IncompleteWorkError):
        return ErrorKind.INCOMPLETE
    if isinstance(exc, (TurnFailedError, AgentLayerError)):
        return ErrorKind.TURN_FAILED
    return ErrorKind.WORKFLOW_ERROR


@dataclass(frozen=True)
class ExecutedTurn:
    """Completed turn metadata carried from `execute_turn` to `emit_turn_completed`."""

    session: SessionRecord
    turn: TurnRecord
    usage: TurnUsage | None = None


type QuotaWarningState = (
    tuple[Literal["unavailable"], str, str | None, bool]
    | tuple[Literal["blocked"], bool]
    | tuple[Literal["ok"]]
)


@dataclass(frozen=True)
class RunContext:
    store: Store
    agent_layer: AgentLayerClient
    default_workdir: Path | None
    workflow: Workflow
    job_id: UUID
    artifacts_dir: Path
    quota_warning_lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    @cached_property
    def quota_warning_states(self) -> dict[str, QuotaWarningState]:
        """Seed from the latest recorded warning per provider on the first quota check."""
        states: dict[str, QuotaWarningState] = {}
        for row in self.store.list_job_events(self.job_id, types=("job_warning",)):
            warning = JobWarningEvent.model_validate_json(row.payload_json)
            if warning.provider is None:
                continue
            reauth = bool(warning.details.get("reauth_required", False))
            if warning.code == "quota_blocked":
                states[warning.provider] = ("blocked", reauth)
            elif warning.code == "quota_unavailable":
                status, reason = warning.details.get("status"), warning.details.get("reason")
                if isinstance(status, str) and (reason is None or isinstance(reason, str)):
                    needs_signin = status in ("credentials_unavailable", "login_expired") or reauth
                    states[warning.provider] = ("unavailable", status, reason, needs_signin)
        return states

    def emit(self, event_cls: type[Any], **fields: Any) -> None:
        self.store.append_event(self.job_id, event_cls, **fields)


def _terminal_status(state: str) -> TurnTerminalStatus | None:
    try:
        return TurnTerminalStatus(state)
    except ValueError:
        return None


def drain_reason_for_desired_state(desired_state: DesiredState) -> DrainReason:
    """Return the cooperative `GraphDrained` reason for a non-active `desired_state`."""
    return (
        DrainReason.ABANDON_REQUESTED
        if desired_state == DesiredState.ABANDONED
        else DrainReason.PAUSE_REQUESTED
    )


def require_session(store: Store, job_id: UUID, session_name: str, turn_key: str) -> SessionRecord:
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


def expected_turn_outcome(node: AgentNode) -> tuple[str | None, str | None]:
    if node.check is not None:
        return None, node.check
    return node.role.tool_name(node.expects), None


def _emit_turn_event(
    store: Store,
    job_id: UUID,
    session: SessionRecord,
    turn: TurnRecord,
    *,
    node_name: str,
    status: TurnTerminalStatus,
    outcome: TurnOutcome,
    error: str | None = None,
    error_kind: ErrorKind | None = None,
    usage: TurnUsage | None = None,
    summary: NodeSummary | None = None,
) -> None:
    store.append_event(
        job_id,
        TurnCompletedEvent,
        node=node_name,
        session_name=turn.session_name,
        turn_key=turn.turn_key,
        turn_index=turn.turn_index,
        attempt=turn.attempt,
        agent=session.agent,
        status=status,
        outcome=outcome,
        error=error or None,
        error_kind=error_kind,
        al_invocation_id=turn.al_invocation_id or None,
        usage=usage,
        summary=summary,
    )


def emit_turn_completed(
    context: RunContext,
    node_name: str,
    executed_turn: ExecutedTurn | None,
    *,
    status: TurnTerminalStatus,
    outcome: TurnOutcome,
    error: str | None = None,
    error_kind: ErrorKind | None = None,
    summary: NodeSummary | None = None,
) -> None:
    if executed_turn is None:
        return
    _emit_turn_event(
        context.store,
        context.job_id,
        executed_turn.session,
        executed_turn.turn,
        node_name=node_name,
        status=status,
        outcome=outcome,
        error=error,
        error_kind=error_kind,
        usage=executed_turn.usage,
        summary=summary,
    )


def _signal_cancel(
    agent_layer: AgentLayerClient,
    workdir: Path,
    invocation_id: str,
) -> DispatchResult:
    try:
        return agent_layer.cancel(workdir, invocation_id)
    except AgentLayerError:
        inspected = agent_layer.inspect(workdir, invocation_id)
        if _terminal_status(inspected.state) is not None:
            return inspected
        raise


def _completed_turn_outcome(turn_dir: Path) -> TurnOutcome:
    if (turn_dir / QUESTION_FILENAME).exists():
        return TurnOutcome.QUESTION
    if (turn_dir / SUBMISSION_FILENAME).exists():
        return TurnOutcome.SUBMISSION
    return TurnOutcome.MISSING


def _resolve_outcome_usage(
    session: SessionRecord,
    outcome: DispatchResult,
) -> tuple[TurnUsage | None, str | None]:
    if outcome.usage is not None:
        return outcome.usage, None
    if outcome.raw_usage is not None:
        return resolve_turn_usage(outcome.raw_usage, fallback_model=session.agent.model)
    return None, outcome.usage_warning


def _emit_usage_warning(
    store: Store,
    job_id: UUID,
    *,
    node_name: str,
    session: SessionRecord,
    invocation_id: str,
    warning: str | None,
) -> None:
    if warning is None:
        return
    store.append_event(
        job_id,
        JobWarningEvent,
        code="invalid_turn_usage",
        message=warning,
        node=node_name,
        provider=session.agent.agent,
        details={"al_invocation_id": invocation_id},
    )


def cancel_turn(
    store: Store,
    agent_layer: AgentLayerClient,
    job_id: UUID,
    turn: TurnRecord,
    session: SessionRecord,
    *,
    holds_lock: bool = False,
    invocation_id: str | None = None,
) -> TurnTerminalStatus:
    """Cancel one active turn, confirm termination, finalize SQLite, and emit terminal event."""
    target_id = invocation_id or turn.al_invocation_id
    signalled = _signal_cancel(agent_layer, session.workdir_path, target_id)
    outcome = (
        signalled
        if signalled.is_confirmed_terminal
        else agent_layer.wait(session.workdir_path, target_id)
    )
    final_status = _terminal_status(outcome.state)
    if final_status is None or not outcome.termination_confirmed:
        raise EngineError(f"Turn {turn.turn_key} ({target_id}) did not confirm termination")
    usage, usage_warning = _resolve_outcome_usage(session, outcome)
    transitioned = store.finalize_turn(
        job_id, turn.turn_key, turn.attempt, final_status, usage=usage
    )
    if transitioned:
        _emit_usage_warning(
            store,
            job_id,
            node_name=turn.node,
            session=session,
            invocation_id=target_id,
            warning=usage_warning,
        )
    if transitioned and (final_status != TurnTerminalStatus.COMPLETED or holds_lock):
        turn_outcome = (
            _completed_turn_outcome(turn.prompt_file.parent)
            if final_status == TurnTerminalStatus.COMPLETED
            else TurnOutcome(final_status)
        )
        _emit_turn_event(
            store,
            job_id,
            session,
            turn,
            node_name=turn.node,
            status=final_status,
            outcome=turn_outcome,
            usage=usage,
        )
    return final_status


def cancel_active_turns(
    store: Store,
    agent_layer: AgentLayerClient,
    job_id: UUID,
    *,
    holds_lock: bool = False,
) -> None:
    """Cancel and confirm termination for every active turn on `job_id` in parallel."""
    targets = [
        (turn, require_session(store, job_id, turn.session_name, turn.turn_key))
        for turn in store.list_active_turns(job_id)
    ]
    if not targets:
        return
    if len(targets) == 1:
        turn, session = targets[0]
        cancel_turn(store, agent_layer, job_id, turn, session, holds_lock=holds_lock)
        return
    first_error: Exception | None = None
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futures = [
            pool.submit(
                cancel_turn,
                store,
                agent_layer,
                job_id,
                turn,
                session,
                holds_lock=holds_lock,
            )
            for turn, session in targets
        ]
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def cancel_untracked_reservation(
    agent_layer: AgentLayerClient,
    workdir: Path,
    invocation_id: str,
    *,
    job_id: UUID,
    session_name: str,
) -> None:
    """Best-effort cancel and confirm termination for a reservation not persisted in SQLite."""
    try:
        signalled = _signal_cancel(agent_layer, workdir, invocation_id)
        if not signalled.is_confirmed_terminal:
            agent_layer.wait(workdir, invocation_id)
    except AgentLayerError, WaitDetachedError:
        logger.warning(
            "Job %s: failed to cancel reservation %s for session %r",
            job_id,
            invocation_id,
            session_name,
        )


def _fresh_retry_target(
    store: Store,
    job: JobRecord,
    *,
    next_nodes: Sequence[str],
    session_name: str | None = None,
) -> tuple[SessionRecord, TurnRecord]:
    """Resolve the single failed or cancelled first turn eligible for a fresh retry."""
    job_id = job.job_id
    failure = store.latest_job_failure(job_id)
    invocation_id = (
        None
        if session_name is not None
        else (failure.al_invocation_id if failure is not None else None)
    )
    # Failures recorded without an invocation (pre-upgrade or paused jobs) fall back to the
    # pending nodes and fail closed when more than one stopped turn is present.
    stopped = [
        (session, turn)
        for session, turn in store.list_latest_session_turns(job_id)
        if turn.status in (TurnStatus.FAILED, TurnStatus.CANCELLED)
        and turn.al_handle == session.al_handle
        and (session_name is None or session.session_name == session_name)
        and (
            turn.al_invocation_id == invocation_id
            if invocation_id is not None
            else not next_nodes or turn.node in next_nodes
        )
    ]
    if len(stopped) > 1:
        names = ", ".join(sorted({session.session_name for session, _ in stopped}))
        raise JobStateError(
            f"Cannot fresh-retry job {job_id}: multiple failed or cancelled turns are "
            f"eligible ({names}); pass --session <name> or run a normal resume first"
        )
    if not stopped:
        detail = (
            f"session {session_name!r} has no failed or cancelled turn eligible"
            if session_name is not None
            else "no failed or cancelled first turn is eligible"
        )
        raise JobStateError(f"Cannot fresh-retry job {job_id}: {detail}")
    session, turn = stopped[0]
    if not store.is_first_turn_of_session(job_id, session.session_name, turn.turn_key):
        raise JobStateError(
            f"Cannot fresh-retry job {job_id}: fresh retry is only allowed on the first turn "
            f"of a session (session {session.session_name!r} already has earlier turns)"
        )
    return session, turn


def reserve_fresh_retry_turn(
    store: Store,
    agent_layer: AgentLayerClient,
    job: JobRecord,
    *,
    next_nodes: Sequence[str],
    session_name: str | None = None,
) -> tuple[Path, TurnRecord]:
    """Reserve a replacement first-turn handle so any runner version adopts it on resume."""
    job_id = job.job_id
    if (
        job.ended_at is not None
        or job.desired_state == DesiredState.ABANDONED
        or (job.desired_state != DesiredState.PAUSED and job.last_error is None)
    ):
        raise JobStateError(f"Cannot fresh-retry job {job_id}: job is not failed or paused")
    session, failed_turn = _fresh_retry_target(
        store, job, next_nodes=next_nodes, session_name=session_name
    )
    # Read local prompt/context before touching external reservations.
    turn_context = SessionDir.read_turn_context(failed_turn.prompt_file.parent)
    prompt = failed_turn.prompt_file.read_text(encoding="utf-8")
    try:
        probe = agent_layer.reserve_continue(session.workdir_path, session.al_handle)
    except NoProviderConversationError:
        pass
    else:
        cancel_untracked_reservation(
            agent_layer,
            session.workdir_path,
            probe.invocation_id,
            job_id=job_id,
            session_name=session.session_name,
        )
        raise JobStateError(
            f"Cannot fresh-retry job {job_id}: session {session.session_name!r} can still "
            "be continued normally; use plain resume instead"
        )
    if failed_turn.al_invocation_id:
        prior = agent_layer.inspect(session.workdir_path, failed_turn.al_invocation_id)
        if prior.state == "reserved":
            cancel_untracked_reservation(
                agent_layer,
                session.workdir_path,
                failed_turn.al_invocation_id,
                job_id=job_id,
                session_name=session.session_name,
            )
        elif prior.state != "expired" and not prior.is_confirmed_terminal:
            raise JobStateError(
                f"Cannot fresh-retry job {job_id}: previous invocation "
                f"{failed_turn.al_invocation_id} for session {session.session_name!r} "
                "has not confirmed termination"
            )
    reservation = agent_layer.reserve_start(session.workdir_path)
    attempt = failed_turn.attempt + 1
    try:
        _, prompt_path = SessionDir(store.session_dir(session.session_id)).prepare_turn(
            turn_key=failed_turn.turn_key,
            attempt=attempt,
            context=turn_context,
            prompt=prompt,
            activate=False,
        )
    except Exception:
        cancel_untracked_reservation(
            agent_layer,
            session.workdir_path,
            reservation.invocation_id,
            job_id=job_id,
            session_name=session.session_name,
        )
        raise
    logger.warning(
        "Job %s: confirmed fresh retry reserved a replacement handle for session %r "
        "(turn %s attempt %d)",
        job_id,
        session.session_name,
        failed_turn.turn_key,
        attempt,
    )
    return session.workdir_path, TurnRecord(
        job_id=job_id,
        turn_key=failed_turn.turn_key,
        attempt=attempt,
        turn_index=failed_turn.turn_index,
        node=failed_turn.node,
        session_name=session.session_name,
        al_handle=reservation.handle,
        al_invocation_id=reservation.invocation_id,
        status=TurnStatus.RESERVED,
        prompt_path=str(prompt_path),
        created_at=utc_now(),
    )


def _prepare_reserved_turn(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    session_dir: SessionDir,
    turn_key: str,
    turn_index: int,
    attempt: int,
    prompt: str,
    al_handle: str,
    al_invocation_id: str,
    created_at: str | None = None,
) -> TurnRecord:
    expects_tool, expects_check = expected_turn_outcome(node)
    _, prompt_path = session_dir.prepare_turn(
        turn_key=turn_key,
        attempt=attempt,
        expects_tool=expects_tool,
        expects_check=expects_check,
        context=turn.context,
        prompt=prompt,
    )
    return TurnRecord(
        job_id=context.job_id,
        turn_key=turn_key,
        attempt=attempt,
        turn_index=turn_index,
        node=node.name,
        session_name=turn.session,
        al_handle=al_handle,
        al_invocation_id=al_invocation_id,
        status=TurnStatus.RESERVED,
        prompt_path=str(prompt_path),
        created_at=created_at or utc_now(),
    )


def _reserve_new_session(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    turn_key: str,
    turn_index: int,
    prompt: str,
) -> tuple[SessionRecord, TurnRecord]:
    if turn.agent is None:
        raise EngineError(
            f"New session {turn.session!r} on node {node.name!r} requires an AgentSpec"
        )
    if turn.agent.model is None:
        raise EngineError(
            f"New session {turn.session!r} on node {node.name!r} requires AgentSpec.model"
        )
    assert turn.workdir is not None
    store = context.store
    reservation = context.agent_layer.reserve_start(turn.workdir)
    session_id = str(uuid4())
    session_dir = SessionDir(store.session_dir(session_id))
    session_dir.init(workflow=context.workflow.name, role=node.role.name)
    now = utc_now()
    session = SessionRecord(
        job_id=context.job_id,
        session_name=turn.session,
        session_id=session_id,
        role_name=node.role.name,
        al_handle=reservation.handle,
        agent_json=turn.agent.model_dump_json(),
        workdir=str(turn.workdir),
        allowed_skills_json=SessionRecord.encode_allowed_skills(turn.allowed_skills),
        created_at=now,
    )
    turn_record = _prepare_reserved_turn(
        context,
        node,
        turn,
        session_dir=session_dir,
        turn_key=turn_key,
        turn_index=turn_index,
        attempt=1,
        prompt=prompt,
        al_handle=reservation.handle,
        al_invocation_id=reservation.invocation_id,
        created_at=now,
    )
    store.create_session_and_turn(session, turn_record)
    return session, turn_record


def _reserve_existing_session(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    session: SessionRecord,
    *,
    turn_key: str,
    turn_index: int,
    prompt: str,
    latest_turn: TurnRecord | None,
) -> tuple[SessionRecord, TurnRecord]:
    _check_session_match(session, node, turn)
    store = context.store
    agent_layer = context.agent_layer
    if latest_turn is None:
        attempt, turn_prompt = 1, prompt
    else:
        attempt = latest_turn.attempt + 1
        turn_prompt = latest_turn.prompt_file.read_text(encoding="utf-8")
    replaced_handle = False
    try:
        reservation = agent_layer.reserve_continue(session.workdir_path, session.al_handle)
    except NoProviderConversationError as exc:
        can_fresh_start = (
            latest_turn is not None
            and not exc.provider_acceptance_unknown
            and store.is_first_turn_of_session(context.job_id, turn.session, turn_key)
        )
        if not can_fresh_start:
            exc.provider = session.agent.agent
            exc.al_invocation_id = latest_turn.al_invocation_id if latest_turn else None
            raise
        reservation = agent_layer.reserve_start(session.workdir_path)
        replaced_handle = True
    session_dir = SessionDir(store.session_dir(session.session_id))
    turn_record = _prepare_reserved_turn(
        context,
        node,
        turn,
        session_dir=session_dir,
        turn_key=turn_key,
        turn_index=turn_index,
        attempt=attempt,
        prompt=turn_prompt,
        al_handle=reservation.handle,
        al_invocation_id=reservation.invocation_id,
    )
    if replaced_handle:
        updated_session = store.update_session_handle_and_create_turn(
            context.job_id, turn.session, reservation.handle, turn_record
        )
        return updated_session, turn_record
    store.create_turn(turn_record)
    return session, turn_record


def _reserve_turn(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    turn_key: str,
    turn_index: int,
    prompt: str,
    latest_turn: TurnRecord | None,
) -> tuple[SessionRecord, TurnRecord]:
    existing_session = context.store.get_session(context.job_id, turn.session)
    if existing_session is None:
        if latest_turn is not None:
            raise EngineError(f"Missing session row {turn.session!r} for turn {turn_key}")
        return _reserve_new_session(
            context, node, turn, turn_key=turn_key, turn_index=turn_index, prompt=prompt
        )
    return _reserve_existing_session(
        context,
        node,
        turn,
        existing_session,
        turn_key=turn_key,
        turn_index=turn_index,
        prompt=prompt,
        latest_turn=latest_turn,
    )


def _wait_and_finalize(
    context: RunContext,
    session: SessionRecord,
    node_name: str,
    turn_record: TurnRecord,
) -> tuple[Path, TurnUsage | None]:
    try:
        outcome = context.agent_layer.wait(session.workdir_path, turn_record.al_invocation_id)
    except WaitDetachedError as exc:
        raise GraphDrained(DrainReason.SHUTDOWN) from exc
    final_status = _terminal_status(outcome.state) or TurnTerminalStatus.FAILED
    desired_state = context.store.get_job(context.job_id).desired_state
    needs_confirmed = (
        final_status == TurnTerminalStatus.CANCELLED or desired_state != DesiredState.ACTIVE
    )
    if needs_confirmed and not outcome.is_confirmed_terminal:
        raise EngineError(
            f"Turn {turn_record.turn_key} ({turn_record.al_invocation_id}) "
            "did not confirm termination"
        )
    turn_error: str | None = None
    error_kind: ErrorKind | None = None
    if final_status != TurnTerminalStatus.COMPLETED:
        turn_error = (outcome.error or "").strip() or f"Turn ended with status {final_status.value}"
        error_kind = (
            ErrorKind.CANCELLED
            if final_status == TurnTerminalStatus.CANCELLED
            else ErrorKind.TURN_FAILED
        )
    usage, usage_warning = _resolve_outcome_usage(session, outcome)
    transitioned = context.store.finalize_turn(
        turn_record.job_id,
        turn_record.turn_key,
        turn_record.attempt,
        final_status,
        usage=usage,
    )
    if transitioned:
        _emit_usage_warning(
            context.store,
            context.job_id,
            node_name=node_name,
            session=session,
            invocation_id=turn_record.al_invocation_id,
            warning=usage_warning,
        )
    if final_status != TurnTerminalStatus.COMPLETED:
        if transitioned:
            emit_turn_completed(
                context,
                node_name,
                ExecutedTurn(session, turn_record, usage),
                status=final_status,
                outcome=TurnOutcome(final_status),
                error=turn_error,
                error_kind=error_kind,
            )
        desired_state = context.store.get_job(context.job_id).desired_state
        if desired_state != DesiredState.ACTIVE:
            raise GraphDrained(drain_reason_for_desired_state(desired_state))
        detail = f": {outcome.error}" if outcome.error else ""
        raise TurnFailedError(
            f"Turn {turn_record.turn_key} on node {node_name!r} ended with status "
            f"{str(final_status)!r}{detail}",
            provider=session.agent.agent,
            al_invocation_id=turn_record.al_invocation_id,
            error_kind=error_kind,
            failure_kind=outcome.failure_kind,
            prompt_delivery=outcome.prompt_delivery,
            termination_confirmed=outcome.termination_confirmed,
            workdir=session.workdir_path,
        )
    return turn_record.prompt_file.parent, usage


def _claim_before_launch(
    context: RunContext,
    session: SessionRecord,
    node_name: str,
    turn_record: TurnRecord,
    *,
    newly_reserved: bool,
) -> None:
    if context.agent_layer.is_detaching():
        raise GraphDrained(DrainReason.SHUTDOWN)
    claim = context.store.claim_turn_for_launch(
        context.job_id,
        turn_record.turn_key,
        turn_record.attempt,
        cancel_if_inactive=newly_reserved,
    )
    if claim.cancelled_now:
        emit_turn_completed(
            context,
            node_name,
            ExecutedTurn(session, claim.turn),
            status=TurnTerminalStatus.CANCELLED,
            outcome=TurnOutcome.CANCELLED,
        )
    if claim.desired_state != DesiredState.ACTIVE:
        raise GraphDrained(drain_reason_for_desired_state(claim.desired_state))
    if not claim.can_launch:
        raise EngineError(
            f"Turn {turn_record.turn_key} (attempt {turn_record.attempt}) cannot launch from "
            f"status {str(claim.turn.status)!r}"
        )


def _cancel_and_drain(
    context: RunContext,
    turn_record: TurnRecord,
    session: SessionRecord,
    desired_state: DesiredState,
    *,
    invocation_id: str | None = None,
) -> NoReturn:
    try:
        cancel_turn(
            context.store,
            context.agent_layer,
            context.job_id,
            turn_record,
            session,
            holds_lock=True,
            invocation_id=invocation_id,
        )
    except WaitDetachedError as exc:
        raise GraphDrained(DrainReason.SHUTDOWN) from exc
    raise GraphDrained(drain_reason_for_desired_state(desired_state))


def _launch_turn_invocation(
    context: RunContext,
    node: AgentNode,
    session: SessionRecord,
    turn_record: TurnRecord,
) -> DispatchResult:
    store = context.store
    agent_layer = context.agent_layer
    try:
        if store.is_initial_session_turn(
            context.job_id, turn_record.al_handle, turn_record.turn_key, turn_record.attempt
        ):
            mcp_config = SessionDir(store.session_dir(session.session_id)).write_mcp_config()
            return agent_layer.start(
                session.workdir_path,
                reservation_handle=turn_record.al_handle,
                invocation_id=turn_record.al_invocation_id,
                agent=session.agent,
                prompt_file=turn_record.prompt_file,
                mcp_config=mcp_config,
                role=node.role.name,
                allowed_skills=session.allowed_skills,
            )
        return agent_layer.continue_session(
            session.workdir_path,
            handle=turn_record.al_handle,
            reservation_id=turn_record.al_invocation_id,
            prompt_file=turn_record.prompt_file,
        )
    except AgentLayerError:
        desired_state = store.get_job(context.job_id).desired_state
        if desired_state == DesiredState.ACTIVE:
            raise
        _cancel_and_drain(context, turn_record, session, desired_state)


def _cancel_if_inactive(
    context: RunContext,
    session: SessionRecord,
    turn_record: TurnRecord,
    *,
    desired_state: DesiredState | None = None,
) -> None:
    resolved = (
        desired_state
        if desired_state is not None
        else context.store.get_job(context.job_id).desired_state
    )
    if resolved != DesiredState.ACTIVE:
        _signal_cancel(
            context.agent_layer,
            session.workdir_path,
            turn_record.al_invocation_id,
        )


def execute_turn(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    turn_key: str,
    turn_index: int,
    prompt: str,
) -> tuple[Path, ExecutedTurn | None]:
    """Drive `(job_id, turn_key)` to `completed`; return `(turn_dir, ExecutedTurn | None)`."""
    store = context.store
    job_id = context.job_id
    latest_turn = store.get_latest_turn(job_id, turn_key)

    if latest_turn is not None and latest_turn.status == TurnStatus.COMPLETED:
        turn_dir = latest_turn.prompt_file.parent
        if store.has_turn_completed_event(latest_turn):
            return turn_dir, None
        session = require_session(store, job_id, turn.session, turn_key)
        usage = (
            TurnUsage.model_validate_json(latest_turn.usage_json)
            if latest_turn.usage_json
            else None
        )
        return turn_dir, ExecutedTurn(session, latest_turn, usage)
    if latest_turn is not None and latest_turn.status == TurnStatus.RUNNING:
        session = require_session(store, job_id, turn.session, turn_key)
        _cancel_if_inactive(context, session, latest_turn)
        turn_dir, usage = _wait_and_finalize(context, session, node.name, latest_turn)
        return turn_dir, ExecutedTurn(session, latest_turn, usage)

    newly_reserved = False
    if latest_turn is not None and latest_turn.status == TurnStatus.RESERVED:
        session = require_session(store, job_id, turn.session, turn_key)
        turn_record = latest_turn
        expects_tool, expects_check = expected_turn_outcome(node)
        SessionDir(store.session_dir(session.session_id)).activate_turn(
            turn_key=turn_key,
            attempt=turn_record.attempt,
            expects_tool=expects_tool,
            expects_check=expects_check,
            context=turn.context,
            turn_dir=turn_record.prompt_file.parent,
        )
    elif latest_turn is None or latest_turn.status in (TurnStatus.FAILED, TurnStatus.CANCELLED):
        session, turn_record = _reserve_turn(
            context,
            node,
            turn,
            turn_key=turn_key,
            turn_index=turn_index,
            prompt=prompt,
            latest_turn=latest_turn,
        )
        newly_reserved = True
    else:
        raise EngineError(f"Unexpected turn status {str(latest_turn.status)!r} for {turn_key}")

    _claim_before_launch(context, session, node.name, turn_record, newly_reserved=newly_reserved)

    try:
        invocation = _launch_turn_invocation(context, node, session, turn_record)
    except AgentLayerError as exc:
        if newly_reserved or exc.returncode != EXIT_RESERVATION_EXPIRED:
            raise
        # An adopted reservation confirmed expired before launch never started; finalize it and
        # re-reserve once so pre-reserved retries do not stay stuck in RESERVED.
        if store.finalize_turn(
            job_id, turn_record.turn_key, turn_record.attempt, TurnTerminalStatus.CANCELLED
        ):
            emit_turn_completed(
                context,
                node.name,
                ExecutedTurn(session, turn_record),
                status=TurnTerminalStatus.CANCELLED,
                outcome=TurnOutcome.CANCELLED,
            )
        expired_turn = store.get_latest_turn(job_id, turn_key)
        session, turn_record = _reserve_turn(
            context,
            node,
            turn,
            turn_key=turn_key,
            turn_index=turn_index,
            prompt=prompt,
            latest_turn=expired_turn,
        )
        _claim_before_launch(context, session, node.name, turn_record, newly_reserved=True)
        invocation = _launch_turn_invocation(context, node, session, turn_record)
    running = store.mark_turn_running(
        job_id,
        turn_record.turn_key,
        turn_record.attempt,
        al_handle=invocation.handle,
        al_invocation_id=invocation.invocation_id,
    )
    if not running.transitioned:
        if running.desired_state != DesiredState.ACTIVE:
            _cancel_and_drain(
                context,
                turn_record,
                session,
                running.desired_state,
                invocation_id=invocation.invocation_id,
            )
        turn_dir, usage = _wait_and_finalize(context, session, node.name, running.turn)
        return turn_dir, ExecutedTurn(session, running.turn, usage)

    context.emit(
        TurnStartedEvent,
        node=node.name,
        session_name=running.turn.session_name,
        turn_key=running.turn.turn_key,
        turn_index=running.turn.turn_index,
        attempt=running.turn.attempt,
        agent=session.agent,
    )
    _cancel_if_inactive(context, session, running.turn, desired_state=running.desired_state)
    turn_dir, usage = _wait_and_finalize(context, session, node.name, running.turn)
    return turn_dir, ExecutedTurn(session, running.turn, usage)


def reserve_rerouted_turn(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    session: SessionRecord,
    failed_turn: TurnRecord,
    task_id: str,
    prompt: str,
    replacement_agent: AgentSpec,
    reroute_update_json: dict[str, Any] | None = None,
) -> tuple[SessionRecord, TurnRecord]:
    """Reserve a fresh handle and rebind an unstarted session to `replacement_agent`."""
    if replacement_agent.model is None:
        raise EngineError(
            f"Rerouted session {session.session_name!r} on node {node.name!r} "
            "requires AgentSpec.model"
        )
    reservation = context.agent_layer.reserve_start(session.workdir_path)
    session_dir = SessionDir(context.store.session_dir(session.session_id))
    update_path: Path | None = None
    try:
        attempt = failed_turn.attempt + 1
        turn_record = _prepare_reserved_turn(
            context,
            node,
            turn,
            session_dir=session_dir,
            turn_key=failed_turn.turn_key,
            turn_index=failed_turn.turn_index,
            attempt=attempt,
            prompt=prompt,
            al_handle=reservation.handle,
            al_invocation_id=reservation.invocation_id,
        )
        if reroute_update_json:
            update_path = session_dir.write_reroute_update(
                task_id,
                PersistedRerouteUpdate(
                    turn_key=failed_turn.turn_key,
                    attempt=attempt,
                    al_handle=reservation.handle,
                    agent=replacement_agent,
                    update=reroute_update_json,
                ),
            )
        updated_session = context.store.rebind_session_for_reroute(
            context.job_id,
            session.session_name,
            agent=replacement_agent,
            al_handle=reservation.handle,
            turn=turn_record,
        )
    except Exception:
        if update_path is not None:
            update_path.unlink(missing_ok=True)
        cancel_untracked_reservation(
            context.agent_layer,
            session.workdir_path,
            reservation.invocation_id,
            job_id=context.job_id,
            session_name=session.session_name,
        )
        raise
    return updated_session, turn_record


def reserve_new_rerouted_session(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    task_id: str,
    turn_key: str,
    turn_index: int,
    prompt: str,
    replacement_agent: AgentSpec,
    reroute_update_json: dict[str, Any] | None = None,
) -> tuple[SessionRecord, TurnRecord]:
    """Reserve a brand-new session directly on `replacement_agent` with bound reroute state."""
    if replacement_agent.model is None:
        raise EngineError(
            f"Rerouted session {turn.session!r} on node {node.name!r} requires AgentSpec.model"
        )
    assert turn.workdir is not None
    reservation = context.agent_layer.reserve_start(turn.workdir)
    session_id = str(uuid4())
    session_dir = SessionDir(context.store.session_dir(session_id))
    update_path: Path | None = None
    try:
        session_dir.init(workflow=context.workflow.name, role=node.role.name)
        now = utc_now()
        session = SessionRecord(
            job_id=context.job_id,
            session_name=turn.session,
            session_id=session_id,
            role_name=node.role.name,
            al_handle=reservation.handle,
            agent_json=replacement_agent.model_dump_json(),
            workdir=str(turn.workdir),
            allowed_skills_json=SessionRecord.encode_allowed_skills(turn.allowed_skills),
            created_at=now,
        )
        turn_record = _prepare_reserved_turn(
            context,
            node,
            turn,
            session_dir=session_dir,
            turn_key=turn_key,
            turn_index=turn_index,
            attempt=1,
            prompt=prompt,
            al_handle=reservation.handle,
            al_invocation_id=reservation.invocation_id,
            created_at=now,
        )
        if reroute_update_json:
            update_path = session_dir.write_reroute_update(
                task_id,
                PersistedRerouteUpdate(
                    turn_key=turn_key,
                    attempt=1,
                    al_handle=reservation.handle,
                    agent=replacement_agent,
                    update=reroute_update_json,
                ),
            )
        context.store.create_session_and_turn(session, turn_record)
    except Exception:
        if update_path is not None:
            update_path.unlink(missing_ok=True)
        cancel_untracked_reservation(
            context.agent_layer,
            turn.workdir,
            reservation.invocation_id,
            job_id=context.job_id,
            session_name=turn.session,
        )
        raise
    return session, turn_record


def mark_turn_failed(context: RunContext, turn_key: str) -> None:
    latest_turn = context.store.get_latest_turn(context.job_id, turn_key)
    if latest_turn is not None:
        context.store.mark_turn_failed(context.job_id, turn_key, latest_turn.attempt)
