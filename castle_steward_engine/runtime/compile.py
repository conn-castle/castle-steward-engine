"""Compile declarative workflows into runnable LangGraph state graphs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Annotated, Any, cast

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained, GraphInterrupt
from langgraph.graph import END as LANGGRAPH_END
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Interrupt, Send, interrupt
from pydantic import BaseModel, TypeAdapter, ValidationError

from castle_steward_engine.errors import EngineError, IncompleteWorkError, TurnFailedError
from castle_steward_engine.runtime.agent_runner import run_agent_conversation
from castle_steward_engine.runtime.children import run_child_batch
from castle_steward_engine.runtime.context import NodeServices, RunContext, node_summary
from castle_steward_engine.sdk.events import StepEvent
from castle_steward_engine.sdk.graph import (
    END,
    AgentNode,
    BranchEdge,
    FanOutEdge,
    GraphNode,
    JobsNode,
    SpawnNode,
    StepNode,
    WaitNode,
)
from castle_steward_engine.sdk.retry import _current_control
from castle_steward_engine.sdk.waits import (
    NonBlankStr,
    Wait,
    is_wait,
    parse_wait,
    validate_wait_reply,
)
from castle_steward_engine.sdk.workflow import Workflow
from castle_steward_engine.status import DrainReason
from castle_steward_engine.store import SessionRecord

_STEP_KEY = TypeAdapter(NonBlankStr)


def _raise_if_draining(runtime: Runtime[RunContext]) -> None:
    if runtime.drain_requested:
        raise GraphDrained(runtime.drain_reason or DrainReason.PAUSE_REQUESTED)


def _node_services(runtime: Runtime[RunContext], node_name: str) -> NodeServices:
    return NodeServices(runtime.context, node_name, partial(_raise_if_draining, runtime))


def _task_id(runtime: Runtime[RunContext]) -> str:
    assert runtime.execution_info is not None
    return runtime.execution_info.task_id


def _interrupt_wait(
    services: NodeServices,
    wait: Wait,
    *,
    task_id: str,
    ordinal: int,
    turn_key: str | None = None,
    session: SessionRecord | None = None,
) -> Any:
    """Pause for a human reply, recording `wait` the first time, and return the raw reply."""
    context = services.context
    try:
        return interrupt({"node": services.node, "ordinal": ordinal})
    except GraphInterrupt as exc:
        interrupts: Sequence[Interrupt] = exc.args[0]
        if interrupts:
            context.store.record_wait(
                job_id=context.job_id,
                wait_id=interrupts[0].id,
                node=services.node,
                task_id=task_id,
                ordinal=ordinal,
                wait=wait,
                turn_key=turn_key,
                agent_session=session,
            )
        raise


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
        services = _node_services(runtime, node.name)
        services.check_stop()
        context = services.context
        job = services.job_info()
        if node.serialize_by is not None:
            started_at = context.store.start_queue_turn(
                context.job_id,
                _task_id(runtime),
                _STEP_KEY.validate_python(node.serialize_by(state), strict=True),
            )
            if started_at is None:
                raise GraphDrained(DrainReason.QUEUED)
            job = replace(job, step_started_at=started_at)
            services.check_stop()
        context.emit(StepEvent, type="step_started", node=node.name)
        with _current_control.set(job):
            update = _validate_state_update(node.name, validators, node.fn(state, job))
        summary = node_summary(context, node.name, node.summary, state, update)
        context.emit(StepEvent, type="step_completed", node=node.name, summary=summary)
        return update

    return _run


def make_wait_runner(
    node: WaitNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        services = _node_services(runtime, node.name)
        services.check_stop()
        task_id = _task_id(runtime)
        existing = services.context.store.get_wait_by_task(services.context.job_id, task_id, 0)
        if existing is not None:
            wait = parse_wait(existing.wait_json)
        else:
            wait = node.ask(state)
            if not is_wait(wait):
                raise EngineError(
                    f"Wait node {node.name!r} ask() must return a Wait variant, "
                    f"got {type(wait).__name__}"
                )
        raw_reply = _interrupt_wait(services, wait, task_id=task_id, ordinal=0)
        reply = validate_wait_reply(wait, raw_reply, tolerant=True)
        return _validate_state_update(node.name, validators, node.then(state, reply))

    return _run


def make_jobs_runner(
    node: JobsNode | SpawnNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        _raise_if_draining(runtime)
        context = runtime.context
        results = run_child_batch(context, node, state, _task_id(runtime))
        raw_update = node.then(state, results) if node.then is not None else {}
        update = _validate_state_update(node.name, validators, raw_update)
        summary = node_summary(context, node.name, node.summary, state, results)
        context.emit(StepEvent, type="step_completed", node=node.name, summary=summary)
        return update

    return _run


def make_agent_runner(
    node: AgentNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        services = _node_services(runtime, node.name)
        services.check_stop()
        update: Mapping[str, Any]
        try:
            result = run_agent_conversation(
                services,
                role=node.role,
                expects=node.expects,
                check=node.check,
                ask=partial(node.ask, state),
                state=state,
                task_id=_task_id(runtime),
                interrupt_wait=_interrupt_wait,
                summary=node.summary,
            )
            update = node.then(state, result)
        except (TurnFailedError, IncompleteWorkError) as exc:
            if node.best_effort:
                services.warn(
                    "best_effort_failed",
                    f"Best-effort node {node.name!r} failed: {exc}",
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
    if isinstance(node, (JobsNode, SpawnNode)):
        return make_jobs_runner(node, validators)
    return make_agent_runner(node, validators)


def _make_branch_router(branch: BranchEdge) -> Callable[[Any], str]:
    # Engine owns the concrete workflow.state schema; avoid exposing branch.route's annotations.
    def _route(state: Any) -> str:
        route_key = branch.route(state)
        if route_key not in branch.targets:
            valid = ", ".join(sorted(branch.targets))
            raise EngineError(
                f"Branch on {branch.src!r} returned unknown route key {route_key!r} "
                f"(valid targets: {valid})"
            )
        return route_key

    return _route


def _make_fan_out_router(fan_out: FanOutEdge) -> Callable[[Any], list[Send] | str]:
    def _route(state: Any) -> list[Send] | str:
        items = list(fan_out.items(state))
        if not items:
            if fan_out.on_empty is not None:
                return LANGGRAPH_END if fan_out.on_empty == END else fan_out.on_empty
            raise EngineError(f"Fan-out from {fan_out.src!r} to {fan_out.dst!r} produced no items")
        return [Send(fan_out.dst, item) for item in items]

    return _route


def build_state_graph(
    workflow: Workflow, checkpointer: SqliteSaver
) -> CompiledStateGraph[Any, RunContext, Any, Any]:
    graph = workflow.graph
    builder: StateGraph[Any, RunContext, Any, Any] = StateGraph(
        workflow.state, context_schema=RunContext
    )
    fan_out_inputs = {fan_out.dst: fan_out.item_type for fan_out in graph.fan_outs}
    validators = build_field_validators(workflow.state)

    for node in graph.nodes.values():
        input_schema = fan_out_inputs.get(node.name)
        runner = make_node_runner(node, validators)
        if input_schema is not None:
            builder.add_node(node.name, cast(Any, runner), input_schema=cast(Any, input_schema))
        else:
            builder.add_node(node.name, cast(Any, runner))

    assert graph.entry_node is not None
    builder.add_edge(START, graph.entry_node)

    for source_node, target_node in graph.edges:
        builder.add_edge(source_node, LANGGRAPH_END if target_node == END else target_node)

    for branch in graph.branches:
        path_map = {
            key: (LANGGRAPH_END if target == END else target)
            for key, target in branch.targets.items()
        }
        builder.add_conditional_edges(branch.src, _make_branch_router(branch), cast(Any, path_map))

    for fan_out in graph.fan_outs:
        targets = [fan_out.dst]
        if fan_out.on_empty is not None:
            targets.append(LANGGRAPH_END if fan_out.on_empty == END else fan_out.on_empty)
        builder.add_conditional_edges(fan_out.src, _make_fan_out_router(fan_out), targets)

    return builder.compile(checkpointer=checkpointer)
