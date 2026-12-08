"""Step, wait, and agent node runners plus state-update validation and canonical wait replay."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, cast

from langgraph.errors import GraphDrained, GraphInterrupt
from langgraph.runtime import Runtime
from langgraph.types import Interrupt, interrupt
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from castle_steward_engine.errors import EngineError, IncompleteWorkError, TurnFailedError
from castle_steward_engine.events import (
    AgentWaitOpenedEvent,
    ErrorKind,
    JobWarningEvent,
    StepEvent,
    TurnOutcome,
    TurnTerminalStatus,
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
from castle_steward_engine.status import DrainReason
from castle_steward_engine.store import SessionRecord
from castle_steward_engine.turns import (
    RunContext,
    emit_turn_completed,
    execute_turn,
    expected_turn_outcome,
    mark_turn_failed,
    require_session,
)
from castle_steward_engine.waits import TextReply, Wait, WaitReply, is_wait, validate_wait_reply
from castle_steward_engine.workflow import (
    CHECK_DONE_TOOL_NAME,
    AgentNode,
    JobInfo,
    QuotaSnapshot,
    StepNode,
    Turn,
    WaitNode,
)

logger = logging.getLogger(__name__)
_WAIT_ADAPTER: TypeAdapter[Wait] = TypeAdapter(Wait)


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
    for agent, reading in sorted(snapshot.by_agent.items()):
        if reading.status is not None and reading.status != "ok":
            reason = f" ({reading.reason})" if reading.reason else ""
            if reading.status == "credentials_unavailable":
                where = f"in {target_dir}" if target_dir is not None else "in this repository"
                hint = f" — run `al {agent}` {where} to sign in"
            else:
                hint = ""
            _emit_job_warning(
                context,
                code="quota_unavailable",
                message=f"{agent} quota {reading.status}{reason}{hint}",
                node=node_name,
                provider=agent,
                details={
                    "status": reading.status,
                    **({"reason": reading.reason} if reading.reason else {}),
                    **({"workdir": str(target_dir)} if target_dir is not None else {}),
                },
            )
        elif reading.blocked:
            _emit_job_warning(
                context,
                code="quota_blocked",
                message=(
                    f"{agent} subscription quota reports blocked "
                    "(model-specific overrides may still be eligible)"
                ),
                node=node_name,
                provider=agent,
                details={"blocked": True},
            )


def _raise_if_draining(runtime: Runtime[RunContext]) -> None:
    if runtime.drain_requested:
        raise GraphDrained(runtime.drain_reason or DrainReason.PAUSE_REQUESTED)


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
    session: SessionRecord | None = None,
) -> Any:
    try:
        return interrupt({"node": node_name, "wait": wait.model_dump(mode="json")})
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
            )
            if inserted:
                _emit_wait_opened(
                    context, wait_id=wait_id, node_name=node_name, wait=wait, session=session
                )
        raise


def _resolve_initial_turn(context: RunContext, node: AgentNode, state: Any, task_id: str) -> Turn:
    """Resolve persisted turn/session context on resume; call `node.ask(state)` only once."""
    first_turn = context.store.get_latest_turn(context.job_id, f"{task_id}:0")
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
    )
    return _format_wait_reply_prompt(validate_wait_reply(wait_spec, raw_reply))


def _has_non_question_outcome(turn_dir: Path) -> bool:
    return any(
        (turn_dir / marker).exists()
        for marker in (INVALID_OUTCOME_FILENAME, MISSING_OUTCOME_FILENAME, SUBMISSION_FILENAME)
    )


def _run_agent_node(node: AgentNode, state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
    context = runtime.context
    assert runtime.execution_info is not None
    task_id = runtime.execution_info.task_id

    initial_turn = _resolve_initial_turn(context, node, state, task_id)
    expects_tool, expects_check = expected_turn_outcome(node)
    check_fn = node.role.check_fn(expects_check) if expects_check is not None else None

    round_index = 0
    wait_ordinal = 0
    prompt = initial_turn.prompt
    nudged = False

    while True:
        _raise_if_draining(runtime)
        turn_key = f"{task_id}:{round_index}"
        turn_dir, executed_turn = execute_turn(
            context, node, initial_turn, turn_key=turn_key, prompt=prompt
        )

        if executed_turn is None and not _has_non_question_outcome(turn_dir):
            existing = context.store.get_wait_by_task(context.job_id, task_id, wait_ordinal)
            if existing is not None:
                prompt = _interrupt_agent_wait(
                    context,
                    node.name,
                    _WAIT_ADAPTER.validate_json(existing.wait_json),
                    session_name=initial_turn.session,
                    task_id=task_id,
                    turn_key=turn_key,
                    ordinal=wait_ordinal,
                )
                wait_ordinal += 1
                round_index += 1
                continue

        try:
            kind, payload = SessionDir.read_outcome(
                turn_dir, expects=node.expects, context=initial_turn.context, check_fn=check_fn
            )
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            atomic_write_text(turn_dir / INVALID_OUTCOME_FILENAME, detail)
            (turn_dir / SUBMISSION_FILENAME).unlink(missing_ok=True)
            if not nudged:
                emit_turn_completed(
                    context,
                    node.name,
                    executed_turn,
                    status=TurnTerminalStatus.COMPLETED,
                    outcome=TurnOutcome.INVALID,
                    error=detail,
                    error_kind=ErrorKind.INCOMPLETE,
                )
                if executed_turn is not None:
                    _emit_job_warning(
                        context,
                        code="turn_nudge",
                        message=(
                            f"Agent submission on {node.name} was invalid; "
                            f"nudging to retry ({detail})"
                        ),
                        node=node.name,
                        provider=executed_turn[0].agent.agent,
                        details={"outcome": "invalid"},
                    )
                nudged = True
                prompt = _invalid_outcome_nudge(expects_tool, detail)
                round_index += 1
                continue
            mark_turn_failed(context, turn_key, error=detail, error_kind=ErrorKind.INCOMPLETE.value)
            emit_turn_completed(
                context,
                node.name,
                executed_turn,
                status=TurnTerminalStatus.FAILED,
                outcome=TurnOutcome.INVALID,
                error=detail,
                error_kind=ErrorKind.INCOMPLETE,
            )
            target = expects_tool or CHECK_DONE_TOOL_NAME
            raise IncompleteWorkError(
                f"Node {node.name!r} ended with invalid state after {target} nudge: {detail}"
            ) from exc

        if kind == "question":
            assert is_wait(payload)
            emit_turn_completed(
                context,
                node.name,
                executed_turn,
                status=TurnTerminalStatus.COMPLETED,
                outcome=TurnOutcome.QUESTION,
            )
            prompt = _interrupt_agent_wait(
                context,
                node.name,
                _attach_session_context(payload, initial_turn.session),
                session_name=initial_turn.session,
                session=executed_turn[0] if executed_turn is not None else None,
                task_id=task_id,
                turn_key=turn_key,
                ordinal=wait_ordinal,
            )
            wait_ordinal += 1
            round_index += 1
            continue
        if kind == "submission":
            emit_turn_completed(
                context,
                node.name,
                executed_turn,
                status=TurnTerminalStatus.COMPLETED,
                outcome=TurnOutcome.SUBMISSION,
            )
            return node.then(state, payload)

        if not nudged:
            atomic_write_text(turn_dir / MISSING_OUTCOME_FILENAME, "")
            emit_turn_completed(
                context,
                node.name,
                executed_turn,
                status=TurnTerminalStatus.COMPLETED,
                outcome=TurnOutcome.MISSING,
                error=f"Turn ended without calling {expects_tool or CHECK_DONE_TOOL_NAME}",
                error_kind=ErrorKind.INCOMPLETE,
            )
            if executed_turn is not None:
                _emit_job_warning(
                    context,
                    code="turn_nudge",
                    message=(
                        f"Agent finished {node.name} without calling "
                        f"{expects_tool or CHECK_DONE_TOOL_NAME}; nudging to complete"
                    ),
                    node=node.name,
                    provider=executed_turn[0].agent.agent,
                    details={"outcome": "missing"},
                )
            nudged = True
            prompt = _missing_outcome_nudge(expects_tool)
            round_index += 1
            continue
        target = expects_tool or CHECK_DONE_TOOL_NAME
        missing_err = f"Node {node.name!r} ended without calling {target} after nudge."
        mark_turn_failed(
            context, turn_key, error=missing_err, error_kind=ErrorKind.INCOMPLETE.value
        )
        emit_turn_completed(
            context,
            node.name,
            executed_turn,
            status=TurnTerminalStatus.FAILED,
            outcome=TurnOutcome.MISSING,
            error=missing_err,
            error_kind=ErrorKind.INCOMPLETE,
        )
        raise IncompleteWorkError(missing_err)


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
        context.emit(StepEvent, type="step_started", node=node.name)

        def _quota_with_warnings(workdir: Path | None) -> QuotaSnapshot:
            snapshot = context.agent_layer.quota(workdir)
            _emit_quota_warnings(context, node.name, workdir, snapshot)
            return snapshot

        job_info = JobInfo(
            job_id=context.job_id,
            artifacts_dir=context.artifacts_dir,
            _options_fn=context.agent_layer.options,
            _quota_fn=_quota_with_warnings,
            _check_stop_fn=lambda: _raise_if_draining(runtime),
            _warn_fn=lambda code, message, provider, details: _emit_job_warning(
                context,
                code=code,
                message=message,
                node=node.name,
                provider=provider,
                details=details,
            ),
        )
        update = _validate_state_update(node.name, validators, node.fn(state, job_info))
        context.emit(StepEvent, type="step_completed", node=node.name)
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
            wait = _WAIT_ADAPTER.validate_json(existing.wait_json)
        else:
            wait = node.ask(state)
            if not is_wait(wait):
                raise EngineError(
                    f"Wait node {node.name!r} ask() must return a Wait variant, "
                    f"got {type(wait).__name__}"
                )
        raw_reply = _interrupt_wait(context, node.name, wait, task_id=task_id, ordinal=0)
        reply = validate_wait_reply(wait, raw_reply)
        return _validate_state_update(node.name, validators, node.then(state, reply))

    return _run


def make_agent_runner(
    node: AgentNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        try:
            update = _run_agent_node(node, state, runtime)
        except TurnFailedError as exc:
            if node.on_failed is None:
                raise
            update = node.on_failed(state, exc)
        return _validate_state_update(node.name, validators, update)

    return _run
