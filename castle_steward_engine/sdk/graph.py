"""Declarative workflow graph, node and edge records, and static descriptions."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Final, Literal, Self, TypeVar, overload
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
    job_title: Callable[[Any, Any], str | None] | None = None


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

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", MappingProxyType(dict(self.targets)))


@dataclass(frozen=True)
class FanOutRoute:
    kind: ClassVar[str] = "fan_out"
    dst: str
    item_type: type[BaseModel]
    items: Callable[[Any], Sequence[Any]]
    on_empty: str | None = None


Route = DirectRoute | BranchRoute | FanOutRoute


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
        job_title: Callable[[Any, R], str | None] | None = None,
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
                job_title=job_title,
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
        self._routes.append((src, BranchRoute(route=route, targets=targets)))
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

    def validate(self) -> None:
        """Validate entry point, roles, expectations, routing invariants, and reachability."""
        self.freeze()

    def freeze(self) -> GraphPlan:
        """Validate and snapshot this builder for a workflow."""
        if self.entry_node is None:
            raise ValueError("Graph has no entry node")
        routes: dict[str, Route] = {}
        for src, route in self._routes:
            if prev := routes.get(src):
                raise ValueError(
                    f"Node {src!r} has multiple outgoing routes ({prev.kind} and {route.kind})"
                )
            routes[src] = route
        return GraphPlan(self.entry_node, self.nodes, routes)


@dataclass(frozen=True)
class GraphPlan:
    """Validated, read-only graph with one outgoing route per source node."""

    entry_node: str
    nodes: Mapping[str, GraphNode]
    routes: Mapping[str, Route]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", MappingProxyType(dict(self.nodes)))
        object.__setattr__(self, "routes", MappingProxyType(dict(self.routes)))
        for key, node in self.nodes.items():
            if key != node.name:
                raise ValueError(f"Node {node.name!r} is registered under a different key {key!r}")
        if self.entry_node not in self.nodes:
            raise ValueError(f"Entry node {self.entry_node!r} is missing from graph")
        self._validate_roles()
        adjacency = self._validate_routes()
        self._validate_reachability(adjacency)

    def _validate_roles(self) -> None:
        roles: dict[str, Role] = {}
        for node in self.nodes.values():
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
                        f"Node {node.name!r} expects must be a BaseModel subclass, "
                        f"got {node.expects!r}"
                    )

    def _validate_fan_outs(self) -> set[str]:
        nodes, entry = self.nodes, self.entry_node
        fan_out_types: dict[str, type[BaseModel]] = {}
        for fo in self.routes.values():
            if not isinstance(fo, FanOutRoute):
                continue
            if fo.dst not in nodes:
                raise ValueError(f"Fan-out target {fo.dst!r} is not a registered node")
            target = nodes[fo.dst]
            if isinstance(target, StepNode) and target.serialize_by is not None:
                raise ValueError(f"Serialized step {fo.dst!r} cannot be a fan-out target")
            if isinstance(target, (JobsNode, SpawnNode)):
                raise ValueError(f"Jobs node {fo.dst!r} cannot be a fan-out target")
            if fan_out_types.setdefault(fo.dst, fo.item_type) is not fo.item_type:
                raise ValueError(f"Conflicting fan_out item_type for {fo.dst!r}")

        if entry in fan_out_types:
            raise ValueError(f"Fan-out target {entry!r} cannot also be the entry node")
        return set(fan_out_types)

    def _validate_routes(self) -> dict[str, set[str]]:
        nodes = self.nodes
        adjacency: dict[str, set[str]] = {name: set() for name in nodes}
        fan_out_targets = self._validate_fan_outs()
        for src, route in self.routes.items():
            kind = route.kind
            if src not in nodes:
                raise ValueError(f"{kind} source {src!r} is not a registered node")
            if isinstance(route, BranchRoute):
                if src in fan_out_targets:
                    raise ValueError(f"Cannot branch directly off fan-out target {src!r}")
                targets = tuple(route.targets.values())
                if not targets:
                    raise ValueError(f"Branch on {src!r} has no targets")
            elif isinstance(route, FanOutRoute):
                adjacency[src].add(route.dst)
                kind = "Fan-out on_empty"
                targets = () if route.on_empty is None else (route.on_empty,)
            else:
                targets = (route.dst,)
            for dst in targets:
                if dst != END:
                    if dst not in nodes:
                        raise ValueError(f"{kind} target {dst!r} is not a registered node or END")
                    if dst in fan_out_targets:
                        raise ValueError(
                            f"Fan-out target {dst!r} cannot be targeted by an edge or branch"
                        )
                    adjacency[src].add(dst)
        return adjacency

    def _validate_reachability(self, adjacency: dict[str, set[str]]) -> None:
        nodes, entry = self.nodes, self.entry_node
        if dead_ends := sorted(nodes.keys() - self.routes.keys()):
            raise ValueError(f"Nodes have no outgoing route: {', '.join(dead_ends)}")

        reachable: set[str] = set()
        stack = [entry]
        while stack:
            if (curr := stack.pop()) not in reachable:
                reachable.add(curr)
                stack.extend(adjacency[curr])
        if unreachable := sorted(set(nodes) - reachable):
            raise ValueError(f"Nodes unreachable from {entry!r}: {', '.join(unreachable)}")
