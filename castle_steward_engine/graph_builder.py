"""Build runnable LangGraph state graphs from declarative workflow definitions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END as LANGGRAPH_END
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from castle_steward_engine.errors import EngineError
from castle_steward_engine.nodes import (
    build_field_validators,
    make_agent_runner,
    make_step_runner,
    make_wait_runner,
)
from castle_steward_engine.turns import RunContext
from castle_steward_engine.workflow import END, BranchEdge, StepNode, WaitNode, Workflow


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


def _make_fan_out_router(
    source_node: str, target_node: str, items_fn: Callable[[Any], Sequence[Any]]
) -> Callable[[Any], list[Send]]:
    def _route(state: Any) -> list[Send]:
        items = list(items_fn(state))
        if not items:
            raise EngineError(f"Fan-out from {source_node!r} to {target_node!r} produced no items")
        return [Send(target_node, item) for item in items]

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
        if isinstance(node, StepNode):
            runner = make_step_runner(node, validators)
        elif isinstance(node, WaitNode):
            runner = make_wait_runner(node, validators)
        else:
            runner = make_agent_runner(node, validators)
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
        builder.add_conditional_edges(
            fan_out.src,
            _make_fan_out_router(fan_out.src, fan_out.dst, fan_out.items),
            [fan_out.dst],
        )

    return builder.compile(checkpointer=checkpointer)
