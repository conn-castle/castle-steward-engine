"""Declarative workflow graph, node and edge records, and static descriptions."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Annotated,
    Any,
    ClassVar,
    Final,
    Literal,
    Self,
    TypeVar,
    assert_never,
    overload,
)
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from castle_steward_engine.errors import TurnFailedError
from castle_steward_engine.sdk.events import NodeSummary
from castle_steward_engine.sdk.job import ChildJob, ChildResult, JobInfo
from castle_steward_engine.sdk.roles import Role, Turn
from castle_steward_engine.sdk.waits import (
    CodeReviewReply,
    CodeReviewWait,
    HtmlReviewReply,
    HtmlReviewWait,
    NonBlankStr,
    QuestionsReply,
    QuestionsWait,
    Wait,
)

# Keep TypeVar + Annotated alias (not PEP 695 `type AppendList[T] = ...`):
# LangGraph inspects `Annotated` reducers directly and does not unwrap `TypeAliasType`.
T = TypeVar("T")
AppendList = Annotated[list[T], operator.add]
END: Final[str] = "__end__"
NodeKind = Literal["step", "agent", "wait", "jobs"]


class NodeDescription(BaseModel):
    """Static metadata for one workflow graph node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonBlankStr
    kind: NodeKind
    role: NonBlankStr | None = None


class BranchDescription(BaseModel):
    """Static outgoing conditional branch targets from one node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    src: NonBlankStr
    targets: dict[str, str]


class FanOutDescription(BaseModel):
    """Static fan-out edge from a dispatcher node to its target node.

    `on_empty` is the node (or `__end__`) that runs instead when there are no items.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    src: NonBlankStr
    dst: NonBlankStr
    on_empty: NonBlankStr | None = None


class WorkflowDescription(BaseModel):
    """Static workflow topology and JSON schema for UI/CLI discovery."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonBlankStr
    entry_node: NonBlankStr
    nodes: list[NodeDescription]
    edges: list[tuple[str, str]]
    branches: list[BranchDescription]
    fan_outs: list[FanOutDescription]
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class StepNode:
    kind: ClassVar[NodeKind] = "step"

    name: str
    fn: Callable[[Any, JobInfo], Mapping[str, Any]]
    summary: Callable[[Any, dict[str, Any]], NodeSummary | None] | None = None
    serialize_by: Callable[[Any], str] | None = None


@dataclass(frozen=True)
class AgentNode:
    kind: ClassVar[NodeKind] = "agent"

    name: str
    role: Role
    expects: type[BaseModel]
    ask: Callable[[Any], Turn]
    then: Callable[[Any, Any], Mapping[str, Any]]
    check: str | None = None
    on_failed: Callable[[Any, TurnFailedError], Mapping[str, Any]] | None = None
    best_effort: bool = False
    summary: Callable[[Any, Any], NodeSummary | None] | None = None


@dataclass(frozen=True)
class WaitNode:
    kind: ClassVar[NodeKind] = "wait"

    name: str
    ask: Callable[[Any], Wait]
    then: Callable[[Any, Any], Mapping[str, Any]]


@dataclass(frozen=True)
class JobsNode:
    kind: ClassVar[NodeKind] = "jobs"

    name: str
    ask: Callable[[Any], Sequence[ChildJob]]
    then: Callable[[Any, Sequence[ChildResult]], Mapping[str, Any]]
    summary: Callable[[Any, Sequence[ChildResult]], NodeSummary | None] | None = None


@dataclass(frozen=True)
class SpawnNode:
    kind: ClassVar[NodeKind] = "jobs"

    name: str
    ask: Callable[[Any], Sequence[ChildJob]]
    then: Callable[[Any, Sequence[UUID]], Mapping[str, Any]] | None = None
    summary: Callable[[Any, Sequence[UUID]], NodeSummary | None] | None = None


GraphNode = StepNode | AgentNode | WaitNode | JobsNode | SpawnNode


@dataclass(frozen=True)
class DirectRoute:
    kind: ClassVar[str] = "edge"

    dst: str


@dataclass(frozen=True)
class BranchRoute:
    kind: ClassVar[str] = "branch"

    route: Callable[[Any], str]
    targets: Mapping[str, str]


@dataclass(frozen=True)
class FanOutRoute:
    kind: ClassVar[str] = "fan_out"

    dst: str
    item_type: type[BaseModel]
    items: Callable[[Any], Sequence[Any]]
    on_empty: str | None = None


Route = DirectRoute | BranchRoute | FanOutRoute


@dataclass(frozen=True)
class GraphPlan:
    """Validated, read-only graph with one outgoing route per source node.

    Create it with `Graph.freeze()`, which performs the validation.
    """

    entry_node: str
    nodes: Mapping[str, GraphNode]
    routes: Mapping[str, Route]


def _validate_roles(nodes: Mapping[str, GraphNode]) -> None:
    roles: dict[str, Role] = {}
    for node in nodes.values():
        if not isinstance(node, AgentNode):
            continue
        if roles.setdefault(node.role.name, node.role) != node.role:
            raise ValueError(f"Inconsistent Role {node.role.name!r} on node {node.name!r}")
        if node.check is None:
            if node.expects not in node.role.tools.values():
                raise ValueError(
                    f"Node {node.name!r} expects {node.expects.__name__}, "
                    f"not in role {node.role.name!r}"
                )
        else:
            if node.check not in node.role.checks:
                raise ValueError(
                    f"Node {node.name!r} references check {node.check!r}, "
                    f"not in role {node.role.name!r}"
                )
            if not (isinstance(node.expects, type) and issubclass(node.expects, BaseModel)):
                raise TypeError(
                    f"Node {node.name!r} expects must be a BaseModel subclass, got {node.expects!r}"
                )


def _state_targets(route: Route) -> tuple[str, ...]:
    """Return the targets that receive workflow state, not a fan-out item."""
    match route:
        case DirectRoute(dst=dst):
            return (dst,)
        case BranchRoute(targets=targets):
            return tuple(targets.values())
        case FanOutRoute(on_empty=on_empty):
            return () if on_empty is None else (on_empty,)
        case _:
            assert_never(route)


def _validate_targets(nodes: Mapping[str, GraphNode], routes: Mapping[str, Route]) -> None:
    for src, route in routes.items():
        if isinstance(route, BranchRoute) and not route.targets:
            raise ValueError(f"Branch on {src!r} has no targets")
        if isinstance(route, FanOutRoute) and route.dst not in nodes:
            raise ValueError(f"Fan-out target {route.dst!r} is not a registered node")
        for dst in _state_targets(route):
            if dst != END and dst not in nodes:
                label = "Fan-out on_empty" if isinstance(route, FanOutRoute) else route.kind
                raise ValueError(f"{label} target {dst!r} is not a registered node or END")


def _validate_fan_outs(
    entry: str, nodes: Mapping[str, GraphNode], routes: Mapping[str, Route]
) -> None:
    state_targets = {dst for route in routes.values() for dst in _state_targets(route)}
    item_types: dict[str, type[BaseModel]] = {}
    for route in routes.values():
        if not isinstance(route, FanOutRoute):
            continue
        dst, target = route.dst, nodes[route.dst]
        if isinstance(target, StepNode) and target.serialize_by is not None:
            raise ValueError(f"Serialized step {dst!r} cannot be a fan-out target")
        if isinstance(target, (JobsNode, SpawnNode)):
            raise ValueError(f"Jobs node {dst!r} cannot be a fan-out target")
        if item_types.setdefault(dst, route.item_type) is not route.item_type:
            raise ValueError(f"Conflicting fan_out item_type for {dst!r}")
        if isinstance(routes.get(dst), BranchRoute):
            raise ValueError(f"Cannot branch directly off fan-out target {dst!r}")
        if dst == entry:
            raise ValueError(f"Fan-out target {dst!r} cannot also be the entry node")
        if dst in state_targets:
            raise ValueError(f"Fan-out target {dst!r} cannot be targeted by an edge or branch")


def _validate_reachability(
    entry: str, nodes: Mapping[str, GraphNode], routes: Mapping[str, Route]
) -> None:
    if dead_ends := sorted(set(nodes) - set(routes)):
        raise ValueError(f"Nodes have no outgoing route: {', '.join(dead_ends)}")
    reachable = {END}
    stack = [entry]
    while stack:
        if (curr := stack.pop()) not in reachable:
            reachable.add(curr)
            route = routes[curr]
            stack.extend(_state_targets(route))
            if isinstance(route, FanOutRoute):
                stack.append(route.dst)
    if unreachable := sorted(set(nodes) - reachable):
        raise ValueError(f"Nodes unreachable from {entry!r}: {', '.join(unreachable)}")


class Graph[S: BaseModel]:
    """Declarative workflow graph compiled privately by the engine."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.entry_node: str | None = None
        self._routes: list[tuple[str, Route]] = []

    def _register_node(self, node: GraphNode) -> None:
        if not node.name or node.name == END:
            raise ValueError(f"Invalid node name: {node.name!r}")
        if node.name in self.nodes:
            raise ValueError(f"Duplicate node name: {node.name!r}")
        self.nodes[node.name] = node

    def step(
        self,
        name: str,
        fn: Callable[[S, JobInfo], Mapping[str, Any]],
        *,
        summary: Callable[[S, dict[str, Any]], NodeSummary | None] | None = None,
        serialize_by: Callable[[S], str] | None = None,
    ) -> Self:
        """Add a step. Steps sharing a `serialize_by(state)` key run one at a time in FIFO order.

        The `step_completed` event records `summary(state, update)`.
        """
        self._register_node(StepNode(name=name, fn=fn, summary=summary, serialize_by=serialize_by))
        return self

    def agent[R: BaseModel](
        self,
        name: str,
        *,
        role: Role,
        expects: type[R],
        ask: Callable[[Any], Turn],
        then: Callable[[Any, R], Mapping[str, Any]],
        check: str | None = None,
        on_failed: Callable[[Any, TurnFailedError], Mapping[str, Any]] | None = None,
        best_effort: bool = False,
        summary: Callable[[Any, R], NodeSummary | None] | None = None,
    ) -> Self:
        """Add an agent; `summary(state, result)` is recorded on its `turn_completed` event."""
        if best_effort and on_failed is not None:
            raise ValueError(f"Agent node {name!r} cannot combine best_effort=True with on_failed")
        self._register_node(
            AgentNode(
                name=name,
                role=role,
                expects=expects,
                ask=ask,
                then=then,
                check=check,
                on_failed=on_failed,
                best_effort=best_effort,
                summary=summary,
            )
        )
        return self

    @overload
    def wait(
        self,
        name: str,
        *,
        ask: Callable[[S], QuestionsWait],
        then: Callable[[S, QuestionsReply], Mapping[str, Any]],
    ) -> Self: ...

    @overload
    def wait(
        self,
        name: str,
        *,
        ask: Callable[[S], CodeReviewWait],
        then: Callable[[S, CodeReviewReply], Mapping[str, Any]],
    ) -> Self: ...

    @overload
    def wait(
        self,
        name: str,
        *,
        ask: Callable[[S], HtmlReviewWait],
        then: Callable[[S, HtmlReviewReply], Mapping[str, Any]],
    ) -> Self: ...

    def wait(
        self,
        name: str,
        *,
        ask: Callable[[S], Wait],
        then: Callable[[S, Any], Mapping[str, Any]],
    ) -> Self:
        """Register a human wait node (persisted on first interrupt; not re-called on resume)."""
        self._register_node(WaitNode(name=name, ask=ask, then=then))
        return self

    def jobs(
        self,
        name: str,
        *,
        ask: Callable[[S], Sequence[ChildJob]],
        then: Callable[[S, Sequence[ChildResult]], Mapping[str, Any]],
        summary: Callable[[S, Sequence[ChildResult]], NodeSummary | None] | None = None,
    ) -> Self:
        """Run independent jobs once per visit and pass results to `then` in `ask` order.

        Failed children block until resumed or abandoned. The `step_completed` event records
        `summary(state, results)`.
        """
        self._register_node(JobsNode(name=name, ask=ask, then=then, summary=summary))
        return self

    def spawn(
        self,
        name: str,
        *,
        ask: Callable[[S], Sequence[ChildJob]],
        then: Callable[[S, Sequence[UUID]], Mapping[str, Any]] | None = None,
        summary: Callable[[S, Sequence[UUID]], NodeSummary | None] | None = None,
    ) -> Self:
        """Start independent jobs once per visit and continue without waiting for them.

        `then` and `summary` receive the job IDs in `ask` order. A crash can repeat `ask`, which
        must return the same jobs in the same order.
        """
        self._register_node(SpawnNode(name=name, ask=ask, then=then, summary=summary))
        return self

    def entry(self, name: str) -> Self:
        self.entry_node = name
        return self

    def edge(self, src: str, dst: str) -> Self:
        self._routes.append((src, DirectRoute(dst=dst)))
        return self

    def branch(self, src: str, route: Callable[[S], str], targets: dict[str, str]) -> Self:
        frozen_targets = MappingProxyType(dict(targets))
        self._routes.append((src, BranchRoute(route=route, targets=frozen_targets)))
        return self

    def fan_out[ItemT: BaseModel](
        self,
        src: str,
        dst: str,
        item_type: type[ItemT],
        items: Callable[[S], Sequence[ItemT]],
        *,
        on_empty: str | None = None,
    ) -> Self:
        route = FanOutRoute(dst=dst, item_type=item_type, items=items, on_empty=on_empty)
        self._routes.append((src, route))
        return self

    def freeze(self) -> GraphPlan:
        """Validate the graph and return a read-only copy that later builder calls cannot change."""
        nodes, entry = dict(self.nodes), self.entry_node
        if not entry or entry not in nodes:
            raise ValueError(f"Entry node {entry!r} is missing from graph")
        _validate_roles(nodes)
        routes: dict[str, Route] = {}
        for src, route in self._routes:
            if src not in nodes:
                raise ValueError(f"{route.kind} source {src!r} is not a registered node")
            if prev := routes.get(src):
                raise ValueError(
                    f"Node {src!r} has multiple outgoing routes ({prev.kind} and {route.kind})"
                )
            routes[src] = route
        _validate_targets(nodes, routes)
        _validate_fan_outs(entry, nodes, routes)
        _validate_reachability(entry, nodes, routes)
        return GraphPlan(
            entry_node=entry, nodes=MappingProxyType(nodes), routes=MappingProxyType(routes)
        )

    def validate(self) -> None:
        """Validate entry point, roles, expectations, routing invariants, and reachability."""
        self.freeze()
