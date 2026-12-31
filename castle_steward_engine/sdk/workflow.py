"""Workflow definition and entry-point discovery."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Final

from pydantic import BaseModel, JsonValue

from castle_steward_engine.errors import WorkflowNotFoundError
from castle_steward_engine.sdk.graph import (
    AgentNode,
    BranchDescription,
    FanOutDescription,
    Graph,
    JobsNode,
    NodeDescription,
    SpawnNode,
    StepNode,
    WaitNode,
    WorkflowDescription,
)
from castle_steward_engine.sdk.job import Evaluation, JobLabel, StartInfo
from castle_steward_engine.sdk.roles import WAIT_GATEKEEPER_ROLE, Role, WaitGatekeeper
from castle_steward_engine.sdk.waits import CodeDiff, is_code_diff

WORKFLOW_ENTRY_POINT_GROUP: Final[str] = "castle_steward_engine.workflows"


@dataclass(frozen=True)
class Workflow:
    """Registered workflow definition.

    `validate_start` runs fast local checks for direct starts only. Raise `ValueError`,
    `OSError` or `EngineError` to reject. Setup steps can be reused here, ignoring their updates.
    """

    name: str
    input: type[BaseModel]
    state: type[BaseModel]
    graph: Graph[Any]
    label: Callable[[Any], JobLabel] | None = None
    diff: Callable[[Any], CodeDiff | None] | None = None
    stats: Callable[[Any], BaseModel] | None = None
    evaluations: Callable[[Any], Sequence[Evaluation]] | None = None
    wait_gatekeeper: WaitGatekeeper | None = None
    validate_start: Callable[[Any, StartInfo], object] | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Workflow name must be non-empty")
        if "input" not in self.state.model_fields:
            raise ValueError(f"Workflow state {self.state.__name__} must declare an 'input' field")
        self.graph.validate()
        if self.wait_gatekeeper is not None:
            for node in self.graph.nodes.values():
                if isinstance(node, AgentNode) and node.role.name == WAIT_GATEKEEPER_ROLE.name:
                    raise ValueError(
                        f"Node {node.name!r} cannot reuse reserved role "
                        f"{WAIT_GATEKEEPER_ROLE.name!r}"
                    )

    @property
    def roles(self) -> dict[str, Role]:
        """Derive role map directly from agent nodes and optional wait gatekeeper."""
        resolved = {
            node.role.name: node.role
            for node in self.graph.nodes.values()
            if isinstance(node, AgentNode)
        }
        if self.wait_gatekeeper is not None:
            resolved[WAIT_GATEKEEPER_ROLE.name] = WAIT_GATEKEEPER_ROLE
        return resolved

    def initial_state(self, raw_input: BaseModel | dict[str, Any]) -> BaseModel:
        """Validate workflow input and construct initial state."""
        validated = (
            raw_input if isinstance(raw_input, self.input) else self.input.model_validate(raw_input)
        )
        return self.state.model_validate({"input": validated})

    def resolve_label(self, validated_input: BaseModel) -> JobLabel:
        """Derive a validated `JobLabel` for `validated_input`."""
        if self.label is None:
            return JobLabel(group=self.name, title=None)
        derived = self.label(validated_input)
        if not isinstance(derived, JobLabel):
            raise TypeError(
                f"Workflow {self.name!r} label callback must return JobLabel, "
                f"got {type(derived).__name__}"
            )
        return derived

    def _validated_state(self, raw_state: BaseModel | dict[str, Any]) -> BaseModel:
        return (
            raw_state if isinstance(raw_state, self.state) else self.state.model_validate(raw_state)
        )

    def resolve_diff(self, raw_state: BaseModel | dict[str, Any] | None) -> CodeDiff | None:
        """Derive an optional view-only `CodeDiff` target for `raw_state`."""
        if self.diff is None or not raw_state:
            return None
        derived = self.diff(self._validated_state(raw_state))
        if derived is not None and not is_code_diff(derived):
            raise TypeError(
                f"Workflow {self.name!r} diff callback must return CodeDiff or None, "
                f"got {type(derived).__name__}"
            )
        return derived

    def resolve_stats(
        self, raw_state: BaseModel | dict[str, Any] | None
    ) -> dict[str, JsonValue] | None:
        """Derive optional workflow stats JSON for `raw_state` (None before first checkpoint)."""
        if self.stats is None or not raw_state:
            return None
        derived = self.stats(self._validated_state(raw_state))
        if not isinstance(derived, BaseModel):
            raise TypeError(
                f"Workflow {self.name!r} stats callback must return a BaseModel, "
                f"got {type(derived).__name__}"
            )
        return derived.model_dump(mode="json")

    def resolve_evaluations(self, raw_state: BaseModel | dict[str, Any] | None) -> list[Evaluation]:
        """Derive completed workflow evaluations for `raw_state` (empty before first checkpoint)."""
        if self.evaluations is None or not raw_state:
            return []
        return list(self.evaluations(self._validated_state(raw_state)))

    def describe(self) -> WorkflowDescription:
        """Return static graph topology and input JSON schema for this workflow."""
        assert self.graph.entry_node is not None
        nodes: list[NodeDescription] = []
        for node in self.graph.nodes.values():
            if isinstance(node, StepNode):
                nodes.append(NodeDescription(name=node.name, kind="step"))
            elif isinstance(node, WaitNode):
                nodes.append(NodeDescription(name=node.name, kind="wait"))
            elif isinstance(node, (JobsNode, SpawnNode)):
                nodes.append(NodeDescription(name=node.name, kind="jobs"))
            else:
                nodes.append(NodeDescription(name=node.name, kind="agent", role=node.role.name))
        return WorkflowDescription(
            name=self.name,
            entry_node=self.graph.entry_node,
            nodes=nodes,
            edges=list(self.graph.edges),
            branches=[
                BranchDescription(src=branch.src, targets=dict(branch.targets))
                for branch in self.graph.branches
            ],
            fan_outs=[
                FanOutDescription(src=fan_out.src, dst=fan_out.dst)
                for fan_out in self.graph.fan_outs
            ],
            input_schema=self.input.model_json_schema(),
        )


def _load_entry_point(ep: EntryPoint) -> Workflow:
    loaded = ep.load()
    if not isinstance(loaded, Workflow):
        raise TypeError(f"Entry point {ep.name!r} did not resolve to a Workflow")
    if loaded.name != ep.name:
        raise ValueError(
            f"Entry point name {ep.name!r} does not match workflow.name {loaded.name!r}"
        )
    return loaded


def load_workflow(name: str) -> Workflow:
    """Load only the named workflow entry point."""
    matches = list(entry_points(group=WORKFLOW_ENTRY_POINT_GROUP, name=name))
    if not matches:
        raise WorkflowNotFoundError(f"Unknown workflow: {name!r}")
    if len(matches) > 1:
        raise ValueError(f"Multiple workflow entry points registered for {name!r}")
    return _load_entry_point(matches[0])


def load_workflows() -> dict[str, Workflow]:
    """Load all registered workflows from entry points."""
    workflows: dict[str, Workflow] = {}
    for ep in entry_points(group=WORKFLOW_ENTRY_POINT_GROUP):
        if ep.name in workflows:
            raise ValueError(f"Multiple workflow entry points registered for {ep.name!r}")
        workflows[ep.name] = _load_entry_point(ep)
    return workflows
