"""Multi-turn agent conversations: nudges, human waits, and the wait gatekeeper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from castle_steward_engine.errors import (
    EngineError,
    ErrorKind,
    IncompleteWorkError,
    TurnFailedError,
    TurnTerminalStatus,
)
from castle_steward_engine.fsutil import atomic_write_text
from castle_steward_engine.runtime.context import NodeServices, node_summary
from castle_steward_engine.runtime.session_files import (
    INVALID_OUTCOME_FILENAME,
    MISSING_OUTCOME_FILENAME,
    SUBMISSION_FILENAME,
    SessionDir,
    format_validation_error,
)
from castle_steward_engine.runtime.turns import (
    ExecutedTurn,
    TurnContract,
    emit_turn_completed,
    execute_turn,
    make_turn_key,
    mark_turn_failed,
    require_session,
)
from castle_steward_engine.sdk.events import NodeSummary, TurnOutcome
from castle_steward_engine.sdk.retry import _current_control
from castle_steward_engine.sdk.roles import (
    CHECK_DONE_TOOL_NAME,
    WAIT_GATEKEEPER_ROLE,
    Role,
    Turn,
    WaitGatekeeper,
    WaitGateVerdict,
)
from castle_steward_engine.sdk.waits import (
    QuestionsReply,
    QuestionsWait,
    Wait,
    WaitReply,
    format_answer,
    parse_wait,
    validate_wait_reply,
)
from castle_steward_engine.store import SessionRecord


class InterruptWait(Protocol):
    """Pause the running node on a human wait and return the raw reply once it resumes."""

    def __call__(
        self,
        services: NodeServices,
        wait: Wait,
        *,
        task_id: str,
        ordinal: int,
        turn_key: str | None = None,
        session: SessionRecord | None = None,
    ) -> Any: ...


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


def _resolve_initial_turn(services: NodeServices, ask: Callable[[], Turn], task_id: str) -> Turn:
    """Resolve persisted turn/session context on resume; call `ask()` only once."""
    context = services.context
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

    raw_turn = ask()
    raw_workdir = raw_turn.workdir or context.default_workdir
    if raw_workdir is None:
        raise EngineError(
            f"Node {services.node!r} requires Turn.workdir or Engine(default_workdir=...)"
        )
    return replace(raw_turn, workdir=raw_workdir.resolve())


def _interrupt_agent_wait(
    services: NodeServices,
    interrupt_wait: InterruptWait,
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
        else require_session(
            services.context.store, services.context.job_id, session_name, turn_key
        )
    )
    raw_reply = interrupt_wait(
        services,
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
    services: NodeServices,
    *,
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
    context = services.context
    if not nudged:
        emit_turn_completed(
            context,
            services.node,
            executed_turn,
            status=TurnTerminalStatus.COMPLETED,
            outcome=outcome,
            error=event_error,
            error_kind=ErrorKind.INCOMPLETE,
        )
        if executed_turn is not None:
            services.warn(
                "turn_nudge",
                warning_message,
                provider=executed_turn.session.agent.agent,
                details={"outcome": outcome.value},
            )
        return nudge_prompt
    mark_turn_failed(context, turn_key)
    emit_turn_completed(
        context,
        services.node,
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
    services: NodeServices,
    gatekeeper: WaitGatekeeper,
    state: Any,
    wait: Wait,
    caller_session: SessionRecord,
    caller_turn_key: str,
    interrupt_wait: InterruptWait,
) -> WaitGateVerdict:
    """Run one fresh-context gatekeeper check as its own agent conversation."""

    def _ask() -> Turn:
        raw = gatekeeper.ask(state, wait, caller_session.agent, services.agent_layer())
        return replace(
            raw,
            session=f"gatekeeper:{caller_turn_key}",
            workdir=raw.workdir or caller_session.workdir_path,
        )

    try:
        return run_agent_conversation(
            services,
            role=WAIT_GATEKEEPER_ROLE,
            expects=WaitGateVerdict,
            ask=_ask,
            state=state,
            task_id=f"{caller_turn_key}:gatekeeper",
            interrupt_wait=interrupt_wait,
            summary=lambda _s, verdict: _gatekeeper_summary(verdict),
        )
    except (TurnFailedError, IncompleteWorkError) as exc:
        # Caller recovery policies apply only to the caller's own turns.
        raise EngineError(f"Wait gatekeeper failed for {services.node!r}: {exc}") from exc


def _review_or_open_agent_wait(
    services: NodeServices,
    interrupt_wait: InterruptWait,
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
    gatekeeper = services.context.workflow.wait_gatekeeper
    if (
        gatekeeper is not None
        and wait.review_before_human
        and gate_rejections < gatekeeper.max_revisions
    ):
        verdict = _run_wait_gatekeeper(
            services, gatekeeper, state, wait, caller_session, turn_key, interrupt_wait
        )
        if not verdict.approved:
            return False, _format_gatekeeper_feedback(verdict)
    elif gatekeeper is not None and wait.review_before_human:
        services.warn(
            "wait_gatekeeper_bypassed",
            f"Opening {wait.type} without review after {gate_rejections} rejected drafts.",
        )
    reply_prompt = _interrupt_agent_wait(
        services,
        interrupt_wait,
        wait,
        session_name=caller_session.session_name,
        session=caller_session,
        task_id=task_id,
        turn_key=turn_key,
        ordinal=wait_ordinal,
    )
    return True, reply_prompt


def run_agent_conversation[R: BaseModel](
    services: NodeServices,
    *,
    role: Role,
    expects: type[R],
    ask: Callable[[], Turn],
    state: Any,
    task_id: str,
    interrupt_wait: InterruptWait,
    check: str | None = None,
    summary: Callable[[Any, R], NodeSummary | None] | None = None,
) -> R:
    """Run turns until the agent's result validates, nudging once and opening human waits."""
    context = services.context
    node_name = services.node

    initial_turn = _resolve_initial_turn(services, ask, task_id)
    expects_tool = role.tool_name(expects) if check is None else None
    contract = TurnContract(node_name, role.name, expects_tool, check)
    check_fn = role.check_fn(check) if check is not None else None
    target = expects_tool or CHECK_DONE_TOOL_NAME

    round_index = 0
    wait_ordinal = 0
    prompt = initial_turn.prompt
    nudged = False
    gate_rejections = 0

    while True:
        services.check_stop()
        turn_key = make_turn_key(task_id, round_index)
        turn_dir, executed_turn = execute_turn(
            context,
            contract,
            initial_turn,
            turn_key=turn_key,
            turn_index=round_index,
            prompt=prompt,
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
                    services,
                    interrupt_wait,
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
            with _current_control.set(services):
                outcome = SessionDir.read_outcome(
                    turn_dir, expects=expects, context=initial_turn.context, check_fn=check_fn
                )
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            atomic_write_text(turn_dir / INVALID_OUTCOME_FILENAME, detail)
            (turn_dir / SUBMISSION_FILENAME).unlink(missing_ok=True)
            prompt = _handle_incomplete_outcome(
                services,
                turn_key=turn_key,
                executed_turn=executed_turn,
                nudged=nudged,
                outcome=TurnOutcome.INVALID,
                event_error=detail,
                warning_message=(
                    f"Agent submission on {node_name} was invalid; nudging to retry ({detail})"
                ),
                failure_message=(
                    f"Node {node_name!r} ended with invalid state after {target} nudge: {detail}"
                ),
                nudge_prompt=_invalid_outcome_nudge(expects_tool, detail),
                cause=exc,
            )
            nudged = True
            round_index += 1
            continue

        if outcome[0] == "question":
            emit_turn_completed(
                context,
                node_name,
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
                services,
                interrupt_wait,
                state,
                outcome[1],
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
        if outcome[0] == "submission":
            # Emitted before returning so a crash in the caller never loses the turn's cost record.
            emit_turn_completed(
                context,
                node_name,
                executed_turn,
                status=TurnTerminalStatus.COMPLETED,
                outcome=TurnOutcome.SUBMISSION,
                summary=(
                    node_summary(context, node_name, summary, state, outcome[1])
                    if executed_turn is not None
                    else None
                ),
            )
            return outcome[1]

        if not nudged:
            atomic_write_text(turn_dir / MISSING_OUTCOME_FILENAME, "")
        prompt = _handle_incomplete_outcome(
            services,
            turn_key=turn_key,
            executed_turn=executed_turn,
            nudged=nudged,
            outcome=TurnOutcome.MISSING,
            event_error=f"Turn ended without calling {target}",
            warning_message=(
                f"Agent finished {node_name} without calling {target}; nudging to complete"
            ),
            failure_message=f"Node {node_name!r} ended without calling {target} after nudge.",
            nudge_prompt=_missing_outcome_nudge(expects_tool),
        )
        nudged = True
        round_index += 1
