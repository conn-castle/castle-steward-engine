"""Declarative workflow graph, node and edge records, and static descriptions."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal, Self, TypeVar, overload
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
    """Static fan-out edge from a dispatcher node to its target node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    src: NonBlankStr
    dst: NonBlankStr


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
    name: str
    fn: Callable[[Any, JobInfo], Mapping[str, Any]]
    summary: Callable[[Any, dict[str, Any]], NodeSummary | None] | None = None
    serialize_by: Callable[[Any], str] | None = None


@dataclass(frozen=True)
class AgentNode:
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
    name: str
    ask: Callable[[Any], Wait]
    then: Callable[[Any, Any], Mapping[str, Any]]


@dataclass(frozen=True)
class JobsNode:
    name: str
    ask: Callable[[Any], Sequence[ChildJob]]
    then: Callable[[Any, Sequence[ChildResult]], Mapping[str, Any]]
    summary: Callable[[Any, Sequence[ChildResult]], NodeSummary | None] | None = None


@dataclass(frozen=True)
class SpawnNode:
    name: str
    ask: Callable[[Any], Sequence[ChildJob]]
    then: Callable[[Any, Sequence[UUID]], Mapping[str, Any]] | None = None
    summary: Callable[[Any, Sequence[UUID]], NodeSummary | None] | None = None


GraphNode = StepNode | AgentNode | WaitNode | JobsNode | SpawnNode


@dataclass(frozen=True)
class BranchEdge:
    src: str
    route: Callable[[Any], str]
    targets: dict[str, str]


@dataclass(frozen=True)
class FanOutEdge:
    src: str
    dst: str
    item_type: type[BaseModel]
    items: Callable[[Any], Sequence[Any]]
    on_empty: str | None = None


class Graph[S: BaseModel]:
    """Declarative workflow graph compiled privately by the engine."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.entry_node: str | None = None
        self.edges: list[tuple[str, str]] = []
        self.branches: list[BranchEdge] = []
        self.fan_outs: list[FanOutEdge] = []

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

        Failed children block until resumed or abandoned. `ask` repeats when the parent wakes and
        must return the same jobs in the same order. The `step_completed` event records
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
        self.edges.append((src, dst))
        return self

    def branch(self, src: str, route: Callable[[S], str], targets: dict[str, str]) -> Self:
        self.branches.append(BranchEdge(src=src, route=route, targets=dict(targets)))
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
        self.fan_outs.append(
            FanOutEdge(src=src, dst=dst, item_type=item_type, items=items, on_empty=on_empty)
        )
        return self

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

    def validate(self) -> None:  # noqa: C901
        """Validate entry point, roles, expectations, routing invariants, and reachability."""
        nodes, entry = self.nodes, self.entry_node
        if not entry or entry not in nodes:
            raise ValueError(f"Entry node {entry!r} is missing from graph")
        self._validate_roles()

        outgoing: dict[str, str] = {}
        adjacency: dict[str, set[str]] = {name: set() for name in nodes}
        plain_targets: set[str] = set()
        fan_out_types: dict[str, type[BaseModel]] = {}

        def _claim(src: str, kind: str) -> None:
            if src not in nodes:
                raise ValueError(f"{kind} source {src!r} is not a registered node")
            if prev := outgoing.get(src):
                raise ValueError(f"Node {src!r} has multiple outgoing routes ({prev} and {kind})")
            outgoing[src] = kind

        for fo in self.fan_outs:
            _claim(fo.src, "fan_out")
            if fo.dst not in nodes:
                raise ValueError(f"Fan-out target {fo.dst!r} is not a registered node")
            target = nodes[fo.dst]
            if isinstance(target, StepNode) and target.serialize_by is not None:
                raise ValueError(f"Serialized step {fo.dst!r} cannot be a fan-out target")
            if isinstance(target, (JobsNode, SpawnNode)):
                raise ValueError(f"Jobs node {fo.dst!r} cannot be a fan-out target")
            if fan_out_types.setdefault(fo.dst, fo.item_type) is not fo.item_type:
                raise ValueError(f"Conflicting fan_out item_type for {fo.dst!r}")
            adjacency[fo.src].add(fo.dst)
            if fo.on_empty is not None and fo.on_empty != END:
                if fo.on_empty not in nodes:
                    raise ValueError(
                        f"Fan-out on_empty target {fo.on_empty!r} is not a registered node or END"
                    )
                adjacency[fo.src].add(fo.on_empty)
                plain_targets.add(fo.on_empty)

        routes: list[tuple[str, str, Sequence[str]]] = [
            *((src, "edge", (dst,)) for src, dst in self.edges),
            *((b.src, "branch", tuple(b.targets.values())) for b in self.branches),
        ]
        for src, kind, targets in routes:
            _claim(src, kind)
            if kind == "branch":
                if src in fan_out_types:
                    raise ValueError(f"Cannot branch directly off fan-out target {src!r}")
                if not targets:
                    raise ValueError(f"Branch on {src!r} has no targets")
            for dst in targets:
                if dst != END:
                    if dst not in nodes:
                        raise ValueError(f"{kind} target {dst!r} is not a registered node or END")
                    adjacency[src].add(dst)
                    plain_targets.add(dst)

        for dst in fan_out_types:
            if dst == entry:
                raise ValueError(f"Fan-out target {dst!r} cannot also be the entry node")
            if dst in plain_targets:
                raise ValueError(f"Fan-out target {dst!r} cannot be targeted by an edge or branch")

        if dead_ends := sorted(set(nodes) - set(outgoing)):
            raise ValueError(f"Nodes have no outgoing route: {', '.join(dead_ends)}")

        reachable: set[str] = set()
        stack = [entry]
        while stack:
            if (curr := stack.pop()) not in reachable:
                reachable.add(curr)
                stack.extend(adjacency[curr])
        if unreachable := sorted(set(nodes) - reachable):
            raise ValueError(f"Nodes unreachable from {entry!r}: {', '.join(unreachable)}")
