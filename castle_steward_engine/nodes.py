"""Step, wait, and agent node runners plus state-update validation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Annotated, Any, cast

from langgraph.errors import GraphDrained, GraphInterrupt
from langgraph.runtime import Runtime
from langgraph.types import Interrupt, interrupt
from pydantic import BaseModel, TypeAdapter, ValidationError

from castle_steward_engine.errors import EngineError, IncompleteWorkError
from castle_steward_engine.events import AgentWaitOpenedEvent, StepEvent, WaitOpenedEvent
from castle_steward_engine.mcp_server import (
    INVALID_OUTCOME_FILENAME,
    SUBMISSION_FILENAME,
    SessionDir,
    atomic_write_text,
    format_validation_error,
)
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
    StepNode,
    WaitNode,
)


def _raise_if_draining(runtime: Runtime[RunContext]) -> None:
    if runtime.drain_requested:
        raise GraphDrained(runtime.drain_reason or "stop_requested")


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


def _interrupt_wait(
    context: RunContext,
    node_name: str,
    wait: Wait,
    *,
    session: SessionRecord | None = None,
) -> Any:
    try:
        return interrupt({"node": node_name, "wait": wait.model_dump(mode="json")})
    except GraphInterrupt as exc:
        interrupts: Sequence[Interrupt] = exc.args[0]
        if interrupts and (wait_id := interrupts[0].id) not in context.existing_wait_ids:
            if session is None:
                context.emit(WaitOpenedEvent, wait_id=wait_id, node=node_name, wait=wait)
            else:
                context.emit(
                    AgentWaitOpenedEvent,
                    wait_id=wait_id,
                    node=node_name,
                    session_name=session.session_name,
                    agent=session.agent,
                    wait=wait,
                )
        raise


def _run_agent_node(node: AgentNode, state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
    context = runtime.context
    assert runtime.execution_info is not None
    task_id = runtime.execution_info.task_id

    turn = node.ask(state)
    workdir = turn.workdir or context.default_workdir
    if workdir is None:
        raise EngineError(
            f"Node {node.name!r} requires Turn.workdir or Engine(default_workdir=...)"
        )
    resolved_turn = replace(turn, workdir=workdir.resolve())
    expects_tool, expects_check = expected_turn_outcome(node)
    check_fn = node.role.check_fn(expects_check) if expects_check is not None else None

    round_index = 0
    prompt = resolved_turn.prompt
    nudged = False

    while True:
        _raise_if_draining(runtime)
        turn_key = f"{task_id}:{round_index}"
        turn_dir, executed_turn = execute_turn(
            context, node, resolved_turn, turn_key=turn_key, prompt=prompt
        )

        try:
            kind, payload = SessionDir.read_outcome(
                turn_dir, expects=node.expects, context=resolved_turn.context, check_fn=check_fn
            )
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            atomic_write_text(turn_dir / INVALID_OUTCOME_FILENAME, detail)
            (turn_dir / SUBMISSION_FILENAME).unlink(missing_ok=True)
            if not nudged:
                emit_turn_completed(
                    context, node.name, executed_turn, status="completed", outcome="invalid"
                )
                nudged = True
                prompt = _invalid_outcome_nudge(expects_tool, detail)
                round_index += 1
                continue
            mark_turn_failed(context, turn_key)
            emit_turn_completed(
                context, node.name, executed_turn, status="failed", outcome="invalid"
            )
            target = expects_tool or CHECK_DONE_TOOL_NAME
            raise IncompleteWorkError(
                f"Node {node.name!r} ended with invalid state after {target} nudge: {detail}"
            ) from exc

        if kind == "question":
            assert is_wait(payload)
            emit_turn_completed(
                context, node.name, executed_turn, status="completed", outcome="question"
            )
            wait = _attach_session_context(payload, resolved_turn.session)
            session = (
                executed_turn[0]
                if executed_turn is not None
                else require_session(context.store, context.job_id, resolved_turn.session, turn_key)
            )
            raw_reply = _interrupt_wait(context, node.name, wait, session=session)
            reply = validate_wait_reply(wait, raw_reply)
            prompt = _format_wait_reply_prompt(reply)
            round_index += 1
            continue
        if kind == "submission":
            emit_turn_completed(
                context, node.name, executed_turn, status="completed", outcome="submission"
            )
            return node.then(state, payload)

        if not nudged:
            emit_turn_completed(
                context, node.name, executed_turn, status="completed", outcome="missing"
            )
            nudged = True
            prompt = _missing_outcome_nudge(expects_tool)
            round_index += 1
            continue
        mark_turn_failed(context, turn_key)
        emit_turn_completed(context, node.name, executed_turn, status="failed", outcome="missing")
        target = expects_tool or CHECK_DONE_TOOL_NAME
        raise IncompleteWorkError(f"Node {node.name!r} ended without calling {target} after nudge.")


def build_field_validators(state_cls: type[BaseModel]) -> dict[str, TypeAdapter[Any]]:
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


def make_step_runner(
    node: StepNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        context = runtime.context
        context.emit(StepEvent, type="step_started", node=node.name)
        job_info = JobInfo(
            job_id=context.job_id,
            artifacts_dir=context.artifacts_dir,
            _options_fn=context.agent_layer.options,
            _quota_fn=context.agent_layer.quota,
            _check_stop_fn=lambda: _raise_if_draining(runtime),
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
        wait = node.ask(state)
        if not is_wait(wait):
            raise EngineError(
                f"Wait node {node.name!r} ask() must return a Wait variant, "
                f"got {type(wait).__name__}"
            )
        raw_reply = _interrupt_wait(runtime.context, node.name, wait)
        reply = validate_wait_reply(wait, raw_reply)
        return _validate_state_update(node.name, validators, node.then(state, reply))

    return _run


def make_agent_runner(
    node: AgentNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        return _validate_state_update(node.name, validators, _run_agent_node(node, state, runtime))

    return _run
