"""Step, wait, and agent node runners plus state-update validation and canonical wait replay."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, cast

from langgraph.errors import GraphDrained, GraphInterrupt
from langgraph.runtime import Runtime
from langgraph.types import Interrupt, interrupt
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from castle_steward_engine._retry import current_job
from castle_steward_engine.errors import (
    FAILURE_KIND_AUTH_REQUIRED,
    PROMPT_DELIVERY_NOT_DELIVERED,
    EngineError,
    ErrorKind,
    IncompleteWorkError,
    TurnFailedError,
    TurnTerminalStatus,
)
from castle_steward_engine.events import (
    AgentWaitOpenedEvent,
    JobEvent,
    JobWarningEvent,
    ReplyRecordedEvent,
    StepEvent,
    TurnCompletedEvent,
    TurnOutcome,
    WaitOpenedEvent,
)
from castle_steward_engine.fsutil import atomic_write_text
from castle_steward_engine.mcp_server import (
    INVALID_OUTCOME_FILENAME,
    MISSING_OUTCOME_FILENAME,
    SUBMISSION_FILENAME,
    SessionDir,
    format_validation_error,
)
from castle_steward_engine.routing import agent_label
from castle_steward_engine.status import DesiredState, DrainReason
from castle_steward_engine.store import SessionRecord
from castle_steward_engine.turns import (
    ExecutedTurn,
    QuotaWarningState,
    RunContext,
    emit_turn_completed,
    execute_turn,
    expected_turn_outcome,
    load_reroute_update,
    make_turn_key,
    mark_turn_failed,
    require_session,
    reserve_rerouted_turn,
)
from castle_steward_engine.waits import (
    NonBlankStr,
    NotePolicy,
    Option,
    Question,
    QuestionsReply,
    QuestionsWait,
    Wait,
    WaitBadge,
    WaitReply,
    is_wait,
    parse_wait,
    validate_wait_reply,
)
from castle_steward_engine.workflow import (
    CHECK_DONE_TOOL_NAME,
    WAIT_GATEKEEPER_ROLE,
    AgentNode,
    AgentSpec,
    JobInfo,
    NodeSummary,
    QuotaReading,
    QuotaSnapshot,
    RerouteResult,
    StepNode,
    Turn,
    WaitGatekeeper,
    WaitGateVerdict,
    WaitNode,
)

logger = logging.getLogger(__name__)
_STEP_KEY = TypeAdapter(NonBlankStr)
_REROUTE_JSON: TypeAdapter[dict[str, Any]] = TypeAdapter(dict[str, Any])
_AUTH_WAIT_VERSION_PREFIX = "auth:"
# Wait-row turn keys that keep sign-in waits apart from the turn's own agent wait.
_AUTH_WAIT_TURN_SUFFIX = "#auth"
_AUTH_WAIT_ASK_SUFFIX = "#auth_ask"


class _AuthSignInAction(StrEnum):
    RETRY = "retry"
    STOP = "stop"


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
    context: RunContext, node_name: str, workdir: Path | None, snapshot: QuotaSnapshot
) -> None:
    target_dir = workdir or context.default_workdir
    states = context.quota_warning_states
    for agent, reading in sorted(snapshot.by_agent.items()):
        state: QuotaWarningState
        if reading.status is not None and reading.status != "ok":
            state = ("unavailable", reading.status, reading.reason)
        else:
            state = ("blocked",) if reading.blocked else ("ok",)
        if states.get(agent) == state:
            continue

        hint = ""
        if reading.reauth_required or reading.status in (
            "credentials_unavailable",
            "login_expired",
        ):
            where = f"in {target_dir}" if target_dir is not None else "in this repository"
            hint = f" — run `al {agent}` {where} to sign in"
        if state[0] == "unavailable":
            _, status, reason = state
            reason_suffix = f" ({reason})" if reason else ""
            _emit_job_warning(
                context,
                code="quota_unavailable",
                message=f"{agent} quota {status}{reason_suffix}{hint}",
                node=node_name,
                provider=agent,
                details={
                    "status": status,
                    **({"reason": reason} if reason else {}),
                    **({"workdir": str(target_dir)} if target_dir is not None else {}),
                },
            )
        elif state[0] == "blocked":
            _emit_job_warning(
                context,
                code="quota_blocked",
                message=(
                    f"{agent} requires re-authentication{hint}"
                    if hint
                    else f"{agent} subscription quota reports blocked "
                    "(model-specific overrides may still be eligible)"
                ),
                node=node_name,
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


def _auth_wait_provider(wait: Wait) -> str | None:
    version = wait.version or ""
    if not version.startswith(_AUTH_WAIT_VERSION_PREFIX):
        return None
    return version.removeprefix(_AUTH_WAIT_VERSION_PREFIX)


def _auth_retry_provider(
    row_type: str, payload_json: str, auth_waits: dict[str, str]
) -> str | None:
    """Track auth sign-in waits and return the provider cleared when a retry reply arrives."""
    if row_type == "wait_opened":
        wait_ev = WaitOpenedEvent.model_validate_json(
            payload_json, extra="ignore", context={"stored": True}
        )
        if (provider := _auth_wait_provider(wait_ev.wait)) is not None:
            auth_waits[wait_ev.wait_id] = provider
    elif row_type == "reply_recorded":
        reply_ev = ReplyRecordedEvent.model_validate_json(
            payload_json, extra="ignore", context={"stored": True}
        )
        if (
            isinstance(reply_ev.reply, QuestionsReply)
            and reply_ev.reply.answers
            and reply_ev.reply.answers[0].choice == _AuthSignInAction.RETRY
        ):
            return auth_waits.get(reply_ev.wait_id)
    return None


def _auth_failed_agents(context: RunContext) -> frozenset[str]:
    """Derive providers currently marked auth-failed for this job from append-only events."""
    burned: set[str] = set()
    auth_waits: dict[str, str] = {}
    for row in context.store.list_job_events(
        context.job_id,
        types=("job_resumed", "job_warning", "turn_completed", "wait_opened", "reply_recorded"),
    ):
        if row.type == "job_resumed":
            burned.clear()
        elif row.type == "job_warning":
            warn_ev = JobWarningEvent.model_validate_json(
                row.payload_json, extra="ignore", context={"stored": True}
            )
            if warn_ev.provider and warn_ev.code in ("auth_rerouted", "provider_auth_failed"):
                burned.add(warn_ev.provider)
        elif row.type == "turn_completed":
            turn_ev = TurnCompletedEvent.model_validate_json(
                row.payload_json, extra="ignore", context={"stored": True}
            )
            if turn_ev.status == TurnTerminalStatus.COMPLETED:
                burned.discard(turn_ev.agent.agent)
        elif (cleared := _auth_retry_provider(row.type, row.payload_json, auth_waits)) is not None:
            burned.discard(cleared)
    return frozenset(burned)


def _failed_agents_since_resume(context: RunContext, node: str) -> frozenset[str]:
    agents: set[str] = set()
    auth_waits: dict[str, str] = {}
    for row in context.store.list_job_events(
        context.job_id, types=("job_resumed", "turn_completed", "wait_opened", "reply_recorded")
    ):
        if row.type == "job_resumed":
            agents.clear()
            continue
        if row.type != "turn_completed":
            if (
                cleared := _auth_retry_provider(row.type, row.payload_json, auth_waits)
            ) is not None:
                agents.discard(cleared)
            continue
        ev = TurnCompletedEvent.model_validate_json(
            row.payload_json, extra="ignore", context={"stored": True}
        )
        if ev.node == node and ev.outcome in (TurnOutcome.FAILED, TurnOutcome.CANCELLED):
            agents.add(ev.agent.agent)
    return frozenset(agents)


def _job_info(
    runtime: Runtime[RunContext], node_name: str, *, extra_burned: frozenset[str] = frozenset()
) -> JobInfo:
    context = runtime.context

    def _quota_with_warnings(workdir: Path | None) -> QuotaSnapshot:
        snapshot = context.agent_layer.quota(workdir)
        with context.quota_warning_lock:
            _emit_quota_warnings(context, node_name, workdir, snapshot)
        # Providers auth-failed on this job read as blocked so routing excludes them.
        burned = {"blocked": True, "reauth_required": True}
        by_agent = dict(snapshot.by_agent)
        for provider in _auth_failed_agents(context) | extra_burned:
            by_agent[provider] = by_agent.get(provider, QuotaReading()).model_copy(update=burned)
        return QuotaSnapshot(by_agent=by_agent, by_model=snapshot.by_model)

    return JobInfo(
        job_id=context.job_id,
        artifacts_dir=context.artifacts_dir,
        _options_fn=context.agent_layer.options,
        _quota_fn=_quota_with_warnings,
        _check_stop_fn=lambda: _raise_if_draining(runtime),
        _warn_fn=lambda code, message, provider, details: _emit_job_warning(
            context, code=code, message=message, node=node_name, provider=provider, details=details
        ),
        _claim_target_fn=lambda path: context.store.claim_target_path(context.job_id, path),
        _claimed_target_fn=lambda: context.store.claimed_target_path(context.job_id),
        _sync_worktree_fn=context.agent_layer.sync_if_unsynced,
        _failed_agents_since_resume_fn=lambda node: _failed_agents_since_resume(context, node),
    )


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
    parts: list[str] = []
    for question, answer in zip(wait.questions, reply.answers, strict=True):
        if answer.choice is not None:
            label = next(opt.label for opt in question.options if opt.id == answer.choice)
            parts.append(f"{label}\nNote: {answer.text}" if answer.text is not None else label)
        else:
            assert answer.text is not None
            parts.append(f"Other: {answer.text}" if question.options else answer.text)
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


@dataclass(frozen=True)
class _Launched:
    """One executed turn round plus the turn-loop state auth recovery may have changed."""

    turn: Turn
    reroute_update: dict[str, Any]
    wait_ordinal: int
    turn_dir: Path
    executed_turn: ExecutedTurn | None


def _interrupt_auth_signin_wait(
    context: RunContext,
    node_name: str,
    wait: QuestionsWait,
    *,
    task_id: str,
    ordinal: int,
    turn_key: str | None,
) -> None:
    """Pause on a sign-in wait; return on a retry reply and abandon the job on a stop reply."""
    raw_reply = _interrupt_wait(
        context, node_name, wait, task_id=task_id, ordinal=ordinal, turn_key=turn_key
    )
    reply = validate_wait_reply(wait, raw_reply, tolerant=True)
    assert isinstance(reply, QuestionsReply)
    if reply.answers[0].choice != _AuthSignInAction.STOP:
        return
    transition = context.store.transition_desired_state(
        context.job_id,
        DesiredState.ABANDONED,
        allowed_from=(DesiredState.ACTIVE, DesiredState.PAUSED, DesiredState.ABANDONED),
    )
    if transition.previous_state != DesiredState.ABANDONED:
        context.emit(JobEvent, type="job_abandon_requested")
    raise GraphDrained(DrainReason.ABANDON_REQUESTED)


def _open_auth_signin_wait(
    context: RunContext,
    node_name: str,
    *,
    provider: str,
    workdir: Path | None,
    task_id: str,
    ordinal: int,
    turn_key: str | None,
) -> None:
    where = f"`{workdir}`" if workdir is not None else "this repository"
    wait = QuestionsWait(
        questions=(
            Question(
                prompt=f"Sign in to `{provider}` and retry `{node_name}`?",
                allow_other=False,
                options=(
                    Option(
                        id=_AuthSignInAction.RETRY,
                        label="Retry after signing in",
                        note=NotePolicy.NONE,
                    ),
                    Option(id=_AuthSignInAction.STOP, label="Stop job", note=NotePolicy.NONE),
                ),
            ),
        ),
        context=(
            f"Provider `{provider}` requires sign-in before `{node_name}` can continue.\n\n"
            f"Run `al {provider}` in {where} to sign in, then choose **Retry after signing in**."
        ),
        badge=WaitBadge(label="Sign-in Required", tone="blocked"),
        meta=(provider, str(workdir)) if workdir is not None else (provider,),
        is_escalation=True,
        version=f"{_AUTH_WAIT_VERSION_PREFIX}{provider}",
    )
    _interrupt_auth_signin_wait(
        context, node_name, wait, task_id=task_id, ordinal=ordinal, turn_key=turn_key
    )


def _replay_auth_waits(
    context: RunContext,
    node_name: str,
    *,
    task_id: str,
    ordinal: int = 0,
    turn_key: str | None = None,
) -> int:
    """Replay recorded sign-in waits for `task_id` from `ordinal`; return the next ordinal."""
    while (
        existing := context.store.get_wait_by_task(context.job_id, task_id, ordinal)
    ) is not None:
        wait = parse_wait(existing.wait_json)
        if (
            (turn_key is not None and existing.turn_key != turn_key)
            or not isinstance(wait, QuestionsWait)
            or _auth_wait_provider(wait) is None
        ):
            break
        _interrupt_auth_signin_wait(
            context, node_name, wait, task_id=task_id, ordinal=ordinal, turn_key=existing.turn_key
        )
        ordinal += 1
    return ordinal


def _effective_state(state: Any, reroute_update: dict[str, Any]) -> Any:
    if reroute_update and isinstance(state, BaseModel):
        return state.model_copy(update=reroute_update)
    return state


def _reroute_turn(
    context: RunContext,
    runtime: Runtime[RunContext],
    node: AgentNode,
    state: Any,
    turn: Turn,
    *,
    session: SessionRecord | None,
    reroute_update: dict[str, Any],
    validators: dict[str, TypeAdapter[Any]] | None,
    turn_key: str,
    attempt: int,
    prompt: str,
) -> tuple[Turn, dict[str, Any]] | None:
    """Reserve the unstarted first turn on a replacement provider, or None when none is eligible."""
    failed = session.agent if session is not None else turn.agent
    if node.reroute is None or failed is None:
        return None
    job = _job_info(runtime, node.name, extra_burned=frozenset({failed.agent}))
    rerouted = node.reroute(_effective_state(state, reroute_update), failed, job)
    if rerouted is None:
        return None
    update: dict[str, Any] = {}
    if validators is not None:
        update = _validate_state_update(
            node.name, validators, {**reroute_update, **rerouted.state_update}
        )
    replacement = replace(turn, agent=rerouted.agent)
    reserve_rerouted_turn(
        context,
        node,
        replacement,
        session=session,
        turn_key=turn_key,
        attempt=attempt,
        prompt=prompt,
        state_update=_REROUTE_JSON.dump_python(update, mode="json"),
    )
    _emit_job_warning(
        context,
        code="auth_rerouted",
        message=(
            f"Provider {failed.agent} requires sign-in; rerouting {node.name} "
            f"to {agent_label(rerouted.agent)}"
        ),
        node=node.name,
        provider=failed.agent,
        details={
            "failure_kind": FAILURE_KIND_AUTH_REQUIRED,
            "replacement": rerouted.agent.model_dump(mode="json"),
        },
    )
    return replacement, update


def _recover_auth(
    context: RunContext,
    runtime: Runtime[RunContext],
    node: AgentNode,
    state: Any,
    turn: Turn,
    exc: TurnFailedError | None,
    *,
    may_reroute: bool,
    reroute_update: dict[str, Any],
    validators: dict[str, TypeAdapter[Any]] | None,
    task_id: str,
    turn_key: str,
    wait_ordinal: int,
    prompt: str,
) -> tuple[Turn, dict[str, Any], int] | dict[str, Any]:
    """Reroute a provably unstarted fresh turn, else pause for sign-in.

    `exc` is None for a fresh session preassigned to an auth-burned provider, which is never
    launched. Returns the next `(turn, reroute_update, wait_ordinal)`, or the node's `on_failed`
    update when that fallback absorbs the failure.
    """
    store = context.store
    session = store.get_session(context.job_id, turn.session)
    if session is None:
        assert turn.agent is not None
        provider, workdir, attempt = turn.agent.agent, turn.workdir, 1
    else:
        failed_turn = store.get_latest_turn(context.job_id, turn_key)
        assert exc is not None and failed_turn is not None
        provider, workdir, attempt = (
            session.agent.agent,
            session.workdir_path,
            failed_turn.attempt + 1,
        )
        may_reroute = (
            may_reroute
            and exc.prompt_delivery == PROMPT_DELIVERY_NOT_DELIVERED
            and exc.termination_confirmed
            and store.is_first_turn_of_session(context.job_id, session.session_name, turn_key)
            and store.is_initial_session_turn(
                context.job_id, failed_turn.al_handle, turn_key, failed_turn.attempt
            )
        )
    if may_reroute:
        rerouted = _reroute_turn(
            context,
            runtime,
            node,
            state,
            turn,
            session=session,
            reroute_update=reroute_update,
            validators=validators,
            turn_key=turn_key,
            attempt=attempt,
            prompt=prompt,
        )
        if rerouted is not None:
            return (*rerouted, wait_ordinal)
        if exc is not None and node.reroute is None and node.on_failed is not None:
            try:
                fallback = node.on_failed(state, exc)
            except TurnFailedError:
                pass
            else:
                _emit_job_warning(
                    context,
                    code="provider_auth_failed",
                    message=f"Provider {provider} requires sign-in on {node.name}",
                    node=node.name,
                    provider=provider,
                    details={"failure_kind": FAILURE_KIND_AUTH_REQUIRED},
                )
                return fallback
    _open_auth_signin_wait(
        context,
        node.name,
        provider=provider,
        workdir=workdir,
        task_id=task_id,
        ordinal=wait_ordinal,
        turn_key=turn_key + _AUTH_WAIT_TURN_SUFFIX,
    )
    return turn, reroute_update, wait_ordinal + 1


def _launch_turn(
    context: RunContext,
    runtime: Runtime[RunContext],
    node: AgentNode,
    state: Any,
    turn: Turn,
    *,
    reroute_update: dict[str, Any],
    validators: dict[str, TypeAdapter[Any]] | None,
    task_id: str,
    round_index: int,
    wait_ordinal: int,
    prompt: str,
) -> _Launched | dict[str, Any]:
    """Execute one turn round, recovering from structured `auth_required` failures."""
    turn_key = make_turn_key(task_id, round_index)
    while True:
        wait_ordinal = _replay_auth_waits(
            context,
            node.name,
            task_id=task_id,
            ordinal=wait_ordinal,
            turn_key=turn_key + _AUTH_WAIT_TURN_SUFFIX,
        )
        # Only a first turn the operator has not already been asked to retry may be rerouted.
        may_reroute = round_index == 0 and wait_ordinal == 0
        exc: TurnFailedError | None = None
        if not (
            may_reroute
            and not node.best_effort
            and turn.agent is not None
            and context.store.get_session(context.job_id, turn.session) is None
            and turn.agent.agent in _auth_failed_agents(context)
        ):
            try:
                turn_dir, executed_turn = execute_turn(
                    context, node, turn, turn_key=turn_key, turn_index=round_index, prompt=prompt
                )
            except TurnFailedError as failed:
                if failed.failure_kind != FAILURE_KIND_AUTH_REQUIRED or node.best_effort:
                    raise
                exc = failed
            else:
                return _Launched(turn, reroute_update, wait_ordinal, turn_dir, executed_turn)
        recovered = _recover_auth(
            context,
            runtime,
            node,
            state,
            turn,
            exc,
            may_reroute=may_reroute,
            reroute_update=reroute_update,
            validators=validators,
            task_id=task_id,
            turn_key=turn_key,
            wait_ordinal=wait_ordinal,
            prompt=prompt,
        )
        if isinstance(recovered, dict):
            return recovered
        turn, reroute_update, wait_ordinal = recovered


def _resolve_initial_turn_with_auth_wait(
    context: RunContext, node: AgentNode, state: Any, task_id: str
) -> tuple[Turn, int]:
    """Resolve the initial turn, pausing for sign-in when `ask()` fails on an auth exclusion."""
    wait_turn_key = make_turn_key(task_id, 0) + _AUTH_WAIT_ASK_SUFFIX
    ordinal = _replay_auth_waits(context, node.name, task_id=task_id, turn_key=wait_turn_key)
    while True:
        try:
            return _resolve_initial_turn(context, node, state, task_id), ordinal
        except TurnFailedError as exc:
            if (
                node.best_effort
                or exc.failure_kind != FAILURE_KIND_AUTH_REQUIRED
                or not exc.provider
            ):
                raise
            _open_auth_signin_wait(
                context,
                node.name,
                provider=exc.provider,
                workdir=exc.workdir or context.default_workdir,
                task_id=task_id,
                ordinal=ordinal,
                turn_key=wait_turn_key,
            )
            ordinal += 1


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

    def _reroute(current_state: Any, _failed: AgentSpec, job: JobInfo) -> RerouteResult | None:
        try:
            raw = gatekeeper.ask(current_state, wait, caller_session.agent, job)
        except ValueError, TurnFailedError:
            return None
        return RerouteResult(agent=raw.agent) if raw.agent is not None else None

    gate_node = AgentNode(
        name=node_name,
        role=WAIT_GATEKEEPER_ROLE,
        expects=WaitGateVerdict,
        ask=_ask,
        then=lambda _s, verdict: verdict,
        reroute=_reroute,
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
    node: AgentNode,
    state: Any,
    runtime: Runtime[RunContext],
    task_id: str,
    *,
    validators: dict[str, TypeAdapter[Any]] | None = None,
) -> Any:
    context = runtime.context

    initial_turn, wait_ordinal = _resolve_initial_turn_with_auth_wait(context, node, state, task_id)
    reroute_update = (
        _validate_state_update(
            node.name, validators, load_reroute_update(context, make_turn_key(task_id, 0))
        )
        if validators is not None
        else {}
    )
    expects_tool, expects_check = expected_turn_outcome(node)
    check_fn = node.role.check_fn(expects_check) if expects_check is not None else None
    target = expects_tool or CHECK_DONE_TOOL_NAME

    round_index = 0
    prompt = initial_turn.prompt
    nudged = False
    gate_rejections = 0

    while True:
        _raise_if_draining(runtime)
        turn_key = make_turn_key(task_id, round_index)
        launched = _launch_turn(
            context,
            runtime,
            node,
            state,
            initial_turn,
            reroute_update=reroute_update,
            validators=validators,
            task_id=task_id,
            round_index=round_index,
            wait_ordinal=wait_ordinal,
            prompt=prompt,
        )
        if isinstance(launched, dict):
            return launched
        initial_turn, reroute_update, wait_ordinal = (
            launched.turn,
            launched.reroute_update,
            launched.wait_ordinal,
        )
        turn_dir, executed_turn = launched.turn_dir, launched.executed_turn
        effective_state = _effective_state(state, reroute_update)

        if executed_turn is None and not _has_non_question_outcome(turn_dir):
            existing = context.store.get_wait_by_task(context.job_id, task_id, wait_ordinal)
            if existing is not None:
                # Sign-in waits the gatekeeper opened for this turn precede its caller wait.
                _replay_auth_waits(context, node.name, task_id=f"{turn_key}:gatekeeper")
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
            with current_job.set(_job_info(runtime, node.name)):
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
                effective_state,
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
                    _node_summary(context, node.name, node.summary, effective_state, payload)
                    if executed_turn is not None
                    else None
                ),
            )
            result = node.then(effective_state, payload)
            return {**reroute_update, **result} if reroute_update else result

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


def _run_agent_node(
    node: AgentNode,
    state: Any,
    runtime: Runtime[RunContext],
    validators: dict[str, TypeAdapter[Any]],
) -> dict[str, Any]:
    assert runtime.execution_info is not None
    return cast(
        dict[str, Any],
        _run_agent_turns(
            node, state, runtime, runtime.execution_info.task_id, validators=validators
        ),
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
    if not isinstance(update, dict):
        raise EngineError(
            f"Node {node_name!r} must return a dict state update, got {type(update).__name__}"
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
        assert runtime.execution_info is not None
        task_id = runtime.execution_info.task_id
        wait_ordinal = _replay_auth_waits(context, node.name, task_id=task_id)
        job = _job_info(runtime, node.name)
        if node.serialize_by is not None:
            started_at = context.store.start_queue_turn(
                context.job_id,
                task_id,
                _STEP_KEY.validate_python(node.serialize_by(state), strict=True),
            )
            if started_at is None:
                raise GraphDrained(DrainReason.QUEUED)
            job = replace(job, step_started_at=started_at)
            _raise_if_draining(runtime)
        context.emit(StepEvent, type="step_started", node=node.name)
        while True:
            try:
                with current_job.set(job):
                    update = _validate_state_update(node.name, validators, node.fn(state, job))
                break
            except TurnFailedError as exc:
                # A step that cannot route around an auth-failed provider pauses for sign-in.
                if exc.failure_kind != FAILURE_KIND_AUTH_REQUIRED or not exc.provider:
                    raise
                _open_auth_signin_wait(
                    context,
                    node.name,
                    provider=exc.provider,
                    workdir=exc.workdir or context.default_workdir,
                    task_id=task_id,
                    ordinal=wait_ordinal,
                    turn_key=None,
                )
                wait_ordinal += 1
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


def make_agent_runner(
    node: AgentNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        try:
            update = _run_agent_node(node, state, runtime, validators)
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
