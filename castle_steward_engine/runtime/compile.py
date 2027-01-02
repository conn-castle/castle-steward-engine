"""Compile declarative workflows into runnable LangGraph state graphs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Annotated, Any, assert_never, cast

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
    BranchRoute,
    DirectRoute,
    FanOutRoute,
    GraphNode,
    GraphPlan,
    StepNode,
    WaitNode,
)
from castle_steward_engine.sdk.retry import _current_control
from castle_steward_engine.sdk.waits import (
    NonBlankStr,
    Wait,
    WaitReply,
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


def _interrupt_wait(
    services: NodeServices,
    wait: Wait,
    task_id: str,
    ordinal: int,
    turn_key: str | None = None,
    session: SessionRecord | None = None,
) -> WaitReply:
    """Record the wait on first interrupt and validate the reply on resume."""
    context = services.context
    try:
        raw_reply = interrupt({"node": services.node, "ordinal": ordinal})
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
    return validate_wait_reply(wait, raw_reply, tolerant=True)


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


def _run_step(
    services: NodeServices,
    node: StepNode,
    state: Any,
    task_id: str,
    validators: dict[str, TypeAdapter[Any]],
) -> dict[str, Any]:
    context = services.context
    job = services.job_info()
    if node.serialize_by is not None:
        started_at = context.store.start_queue_turn(
            context.job_id,
            task_id,
            _STEP_KEY.validate_python(node.serialize_by(state), strict=True),
        )
        if started_at is None:
            raise GraphDrained(DrainReason.QUEUED)
        job = replace(job, step_started_at=started_at)
        services.check_stop()
    context.emit(StepEvent, type="step_started", node=node.name)
    with _current_control.set(job):
        return _validate_state_update(node.name, validators, node.fn(state, job))


def _run_wait(
    services: NodeServices, node: WaitNode, state: Any, task_id: str
) -> Mapping[str, Any]:
    context = services.context
    existing = context.store.get_wait_by_task(context.job_id, task_id, 0)
    wait = parse_wait(existing.wait_json) if existing is not None else node.ask(state)
    if not is_wait(wait):
        raise EngineError(
            f"Wait node {node.name!r} ask() must return a Wait variant, got {type(wait).__name__}"
        )
    return node.then(state, _interrupt_wait(services, wait, task_id, ordinal=0))


def _run_agent(
    services: NodeServices, node: AgentNode, state: Any, task_id: str
) -> Mapping[str, Any]:
    try:
        result = run_agent_conversation(
            services,
            role=node.role,
            expects=node.expects,
            check=node.check,
            ask=partial(node.ask, state),
            state=state,
            task_id=task_id,
            interrupt_wait=partial(_interrupt_wait, services),
            summary=node.summary,
        )
        update = node.then(state, result)
        if node.job_title is not None and (title := node.job_title(state, result)) is not None:
            context = services.context
            context.store.set_job_title(context.job_id, title)
        return update
    except (TurnFailedError, IncompleteWorkError) as exc:
        if node.best_effort:
            services.warn(
                "best_effort_failed",
                f"Best-effort node {node.name!r} failed: {exc}",
                provider=exc.provider if isinstance(exc, TurnFailedError) else None,
            )
            return {}
        if isinstance(exc, TurnFailedError) and node.on_failed is not None:
            return node.on_failed(state, exc)
        raise


def make_node_runner(
    node: GraphNode, validators: dict[str, TypeAdapter[Any]]
) -> Callable[[Any, Runtime[RunContext]], dict[str, Any]]:
    """Build the LangGraph callable for any kind of workflow node."""

    def _run(state: Any, runtime: Runtime[RunContext]) -> dict[str, Any]:
        context = runtime.context
        services = NodeServices(context, node.name, partial(_raise_if_draining, runtime))
        services.check_stop()
        assert runtime.execution_info is not None
        task_id = runtime.execution_info.task_id
        if isinstance(node, AgentNode):
            return _validate_state_update(
                node.name, validators, _run_agent(services, node, state, task_id)
            )
        if isinstance(node, WaitNode):
            return _validate_state_update(
                node.name, validators, _run_wait(services, node, state, task_id)
            )

        if isinstance(node, StepNode):
            update = _run_step(services, node, state, task_id, validators)
            summary = node_summary(context, node.name, node.summary, state, update)
        else:
            results = run_child_batch(context, node, state, task_id)
            raw_update = node.then(state, results) if node.then is not None else {}
            update = _validate_state_update(node.name, validators, raw_update)
            summary = node_summary(context, node.name, node.summary, state, results)
        context.emit(StepEvent, type="step_completed", node=node.name, summary=summary)
        return update

    return _run


def _make_branch_router(src: str, branch: BranchRoute) -> Callable[[Any], str]:
    # Engine owns the concrete workflow.state schema; avoid exposing branch.route's annotations.
    def _route(state: Any) -> str:
        route_key = branch.route(state)
        if route_key not in branch.targets:
            valid = ", ".join(sorted(branch.targets))
            raise EngineError(
                f"Branch on {src!r} returned unknown route key {route_key!r} "
                f"(valid targets: {valid})"
            )
        return route_key

    return _route


def _make_fan_out_router(src: str, fan_out: FanOutRoute) -> Callable[[Any], list[Send] | str]:
    def _route(state: Any) -> list[Send] | str:
        items = list(fan_out.items(state))
        if not items:
            if fan_out.on_empty is not None:
                return LANGGRAPH_END if fan_out.on_empty == END else fan_out.on_empty
            raise EngineError(f"Fan-out from {src!r} to {fan_out.dst!r} produced no items")
        return [Send(fan_out.dst, item) for item in items]

    return _route


def build_state_graph(
    workflow: Workflow, checkpointer: SqliteSaver
) -> CompiledStateGraph[Any, RunContext, Any, Any]:
    graph = workflow.graph
    assert isinstance(graph, GraphPlan)
    builder: StateGraph[Any, RunContext, Any, Any] = StateGraph(
        workflow.state, context_schema=RunContext
    )
    fan_out_inputs = {
        route.dst: route.item_type
        for route in graph.routes.values()
        if isinstance(route, FanOutRoute)
    }
    validators = build_field_validators(workflow.state)

    for node in graph.nodes.values():
        input_schema = fan_out_inputs.get(node.name)
        runner = make_node_runner(node, validators)
        if input_schema is not None:
            builder.add_node(node.name, cast(Any, runner), input_schema=cast(Any, input_schema))
        else:
            builder.add_node(node.name, cast(Any, runner))

    builder.add_edge(START, graph.entry_node)

    for src, route in graph.routes.items():
        match route:
            case DirectRoute(dst=dst):
                builder.add_edge(src, LANGGRAPH_END if dst == END else dst)
            case BranchRoute():
                path_map = {
                    key: (LANGGRAPH_END if target == END else target)
                    for key, target in route.targets.items()
                }
                builder.add_conditional_edges(
                    src, _make_branch_router(src, route), cast(Any, path_map)
                )
            case FanOutRoute():
                targets = [route.dst]
                if route.on_empty is not None:
                    targets.append(LANGGRAPH_END if route.on_empty == END else route.on_empty)
                builder.add_conditional_edges(src, _make_fan_out_router(src, route), targets)
            case _:
                assert_never(route)

    return builder.compile(checkpointer=checkpointer)
