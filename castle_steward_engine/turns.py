"""Turn lifecycle, session reservation, and Agent Layer invocation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from castle_steward_engine.agent_layer import (
    AgentLayerClient,
    NoProviderConversationError,
)
from castle_steward_engine.errors import EngineError, TurnFailedError
from castle_steward_engine.events import (
    TurnCompletedEvent,
    TurnOutcome,
    TurnStartedEvent,
    TurnTerminalStatus,
    append_event,
)
from castle_steward_engine.mcp_server import SessionDir
from castle_steward_engine.store import SessionRecord, Store, TurnRecord
from castle_steward_engine.workflow import AgentNode, Turn, Workflow


@dataclass(frozen=True)
class RunContext:
    store: Store
    agent_layer: AgentLayerClient
    default_workdir: Path | None
    workflow: Workflow
    job_id: UUID
    artifacts_dir: Path
    existing_wait_ids: frozenset[str] = frozenset()

    def emit(self, event_cls: type[Any], **fields: Any) -> None:
        append_event(self.store.events_path(self.job_id), event_cls, job_id=self.job_id, **fields)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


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


def _prepare_reserved_turn(
    context: RunContext,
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
        node=node.name,
        session_name=turn.session,
        al_handle=al_handle,
        al_invocation_id=al_invocation_id,
        status="reserved",
        prompt_path=str(prompt_path),
        created_at=created_at or _utc_now(),
    )


def _reserve_new_session(
    context: RunContext,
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
    store = context.store
    reservation = context.agent_layer.reserve_start(turn.workdir)
    session_id = str(uuid4())
    session_dir = SessionDir(store.session_dir(session_id))
    session_dir.init(workflow=context.workflow.name, role=node.role.name)
    now = _utc_now()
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
    except NoProviderConversationError:
        if latest_turn is None or not store.is_first_turn_of_session(
            context.job_id, turn.session, turn_key
        ):
            raise
        # Keep immutable session_id/session.json/mcp-config.json; replace only al_handle.
        reservation = agent_layer.reserve_start(session.workdir_path)
        replaced_handle = True
    session_dir = SessionDir(store.session_dir(session.session_id))
    turn_record = _prepare_reserved_turn(
        context,
        node,
        turn,
        session_dir=session_dir,
        turn_key=turn_key,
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
    prompt: str,
    latest_turn: TurnRecord | None,
) -> tuple[SessionRecord, TurnRecord]:
    """Reserve a new, continued, or retried turn and persist its files + SQLite row."""
    existing_session = context.store.get_session(context.job_id, turn.session)
    if existing_session is None:
        if latest_turn is not None:
            raise EngineError(f"Missing session row {turn.session!r} for turn {turn_key}")
        return _reserve_new_session(context, node, turn, turn_key=turn_key, prompt=prompt)
    return _reserve_existing_session(
        context,
        node,
        turn,
        existing_session,
        turn_key=turn_key,
        prompt=prompt,
        latest_turn=latest_turn,
    )


def emit_turn_completed(
    context: RunContext,
    node_name: str,
    executed_turn: tuple[SessionRecord, TurnRecord] | None,
    *,
    status: TurnTerminalStatus,
    outcome: TurnOutcome,
) -> None:
    if executed_turn is None:
        return
    session, turn_record = executed_turn
    context.emit(
        TurnCompletedEvent,
        node=node_name,
        session_name=turn_record.session_name,
        turn_key=turn_record.turn_key,
        attempt=turn_record.attempt,
        agent=session.agent,
        prompt_path=turn_record.prompt_file,
        status=status,
        outcome=outcome,
    )


def _wait_and_finalize(
    context: RunContext,
    session: SessionRecord,
    node_name: str,
    turn_record: TurnRecord,
) -> Path:
    outcome = context.agent_layer.wait(session.workdir_path, turn_record.al_invocation_id)
    final_status: TurnTerminalStatus = (
        "completed"
        if outcome.state == "completed"
        else ("cancelled" if outcome.state == "cancelled" else "failed")
    )
    context.store.update_turn_status(
        turn_record.job_id, turn_record.turn_key, turn_record.attempt, final_status, completed=True
    )
    if final_status != "completed":
        emit_turn_completed(
            context, node_name, (session, turn_record), status=final_status, outcome=final_status
        )
        detail = f": {outcome.error}" if outcome.error else ""
        raise TurnFailedError(
            f"Turn {turn_record.turn_key} on node {node_name!r} ended with status "
            f"{final_status!r}{detail}"
        )
    return turn_record.prompt_file.parent


def execute_turn(
    context: RunContext,
    node: AgentNode,
    turn: Turn,
    *,
    turn_key: str,
    prompt: str,
) -> tuple[Path, tuple[SessionRecord, TurnRecord] | None]:
    """Drive `(job_id, turn_key)` to `completed`; return `(turn_dir, (session, turn) | None)`."""
    store = context.store
    agent_layer = context.agent_layer
    job_id = context.job_id
    session_name = turn.session
    latest_turn = store.get_latest_turn(job_id, turn_key)

    if latest_turn is not None and latest_turn.status == "completed":
        return latest_turn.prompt_file.parent, None
    if latest_turn is not None and latest_turn.status == "running":
        session = require_session(store, job_id, session_name, turn_key)
        return _wait_and_finalize(context, session, node.name, latest_turn), (session, latest_turn)

    if latest_turn is not None and latest_turn.status == "reserved":
        session = require_session(store, job_id, session_name, turn_key)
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
    elif latest_turn is None or latest_turn.status in ("failed", "cancelled"):
        session, turn_record = _reserve_turn(
            context, node, turn, turn_key=turn_key, prompt=prompt, latest_turn=latest_turn
        )
    else:
        raise EngineError(f"Unexpected turn status {latest_turn.status!r} for {turn_key}")

    if store.is_initial_session_turn(
        job_id, turn_record.al_handle, turn_record.turn_key, turn_record.attempt
    ):
        invocation = agent_layer.start(
            session.workdir_path,
            reservation_handle=turn_record.al_handle,
            invocation_id=turn_record.al_invocation_id,
            agent=session.agent,
            prompt_file=turn_record.prompt_file,
            mcp_config=SessionDir(store.session_dir(session.session_id)).mcp_config_path,
            role=node.role.name,
            allowed_skills=session.allowed_skills,
        )
    else:
        invocation = agent_layer.continue_session(
            session.workdir_path,
            handle=turn_record.al_handle,
            reservation_id=turn_record.al_invocation_id,
            prompt_file=turn_record.prompt_file,
        )
    running_turn = store.update_turn_status(
        job_id,
        turn_record.turn_key,
        turn_record.attempt,
        "running",
        al_handle=invocation.handle,
        al_invocation_id=invocation.invocation_id,
    )
    context.emit(
        TurnStartedEvent,
        node=node.name,
        session_name=running_turn.session_name,
        turn_key=running_turn.turn_key,
        attempt=running_turn.attempt,
        agent=session.agent,
        prompt_path=running_turn.prompt_file,
    )
    return _wait_and_finalize(context, session, node.name, running_turn), (session, running_turn)


def mark_turn_failed(context: RunContext, turn_key: str) -> None:
    latest_turn = context.store.get_latest_turn(context.job_id, turn_key)
    if latest_turn is not None:
        context.store.update_turn_status(context.job_id, turn_key, latest_turn.attempt, "failed")
