"""Workflow definition SDK (stdlib + pydantic only)."""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, Self, TypeVar, overload
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    JsonValue,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from castle_steward_engine.errors import TurnFailedError, WorkflowNotFoundError
from castle_steward_engine.waits import (
    CodeDiff,
    CodeReviewReply,
    CodeReviewWait,
    DetailSection,
    HtmlReviewReply,
    HtmlReviewWait,
    NonBlankStr,
    QuestionsReply,
    QuestionsWait,
    Wait,
    WaitLinks,
    is_code_diff,
)

# --- Constants & reducer alias ---

# Keep TypeVar + Annotated alias (not PEP 695 `type AppendList[T] = ...`):
# LangGraph inspects `Annotated` reducers directly and does not unwrap `TypeAliasType`.
T = TypeVar("T")

END: Final[str] = "__end__"
WORKFLOW_ENTRY_POINT_GROUP: Final[str] = "castle_steward_engine.workflows"
ASK_TOOL_MODELS: Final[Mapping[str, type[QuestionsWait | CodeReviewWait | HtmlReviewWait]]] = (
    MappingProxyType(
        {
            "request_human_input": QuestionsWait,
            "request_human_code_review": CodeReviewWait,
            "request_human_html_review": HtmlReviewWait,
        }
    )
)
CHECK_DONE_TOOL_NAME: Final[str] = "check_done"
BUILTIN_TOOL_NAMES: Final[frozenset[str]] = frozenset((*ASK_TOOL_MODELS, CHECK_DONE_TOOL_NAME))

AppendList = Annotated[list[T], operator.add]


# --- Public author-facing SDK ---


class JobLabel(BaseModel):
    """Display grouping, optional title, target path, and exclusive lock path."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    group: NonBlankStr
    title: NonBlankStr | None = None
    target_path: NonBlankStr | None = None
    lock_path: NonBlankStr | None = None

    @field_validator("target_path", "lock_path", mode="before")
    @classmethod
    def _coerce_path(cls, value: object) -> object:
        return str(value) if isinstance(value, Path) else value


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


class AgentSpec(BaseModel):
    """Target agent configuration for a session."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    agent: NonBlankStr
    model: NonBlankStr | None = None
    reasoning_effort: NonBlankStr | None = None


class Evaluation(BaseModel):
    """One completed semi-quantitative evaluation emitted by a workflow."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: NonBlankStr
    rubric_version: StrictInt = Field(ge=1)
    rater: NonBlankStr
    agent: AgentSpec
    scores: dict[NonBlankStr, Annotated[StrictInt | StrictFloat, Field(allow_inf_nan=False)]] = (
        Field(min_length=1)
    )
    summary: NonBlankStr

    @field_validator("agent")
    @classmethod
    def _require_resolved_model(cls, value: AgentSpec) -> AgentSpec:
        if value.model is None:
            raise ValueError("Evaluation agent must include a resolved model")
        return value


class NodeSummary(BaseModel):
    """What a node did, recorded on its completion event. Text fields are Markdown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr | None = None  # Short inline headline
    body: NonBlankStr | None = None  # Prose shown below the headline
    details: DetailSection | None = None
    links: WaitLinks = ()


class ChildJob(BaseModel):
    """One independent job for a `jobs` node to create."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow: NonBlankStr
    input: dict[str, Any] | InstanceOf[BaseModel]


class ChildResult(BaseModel):
    """How one job created by a `jobs` node ended."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    phase: Literal["completed", "abandoned"]
    workflow_stats: dict[str, JsonValue] | None = None


class AgentPricing(BaseModel):
    """Model pricing coverage reported by Agent Layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: NonBlankStr
    provider_reported: bool = False
    models: tuple[NonBlankStr, ...] = ()
    reason: str | None = None


class AgentLayerUserConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    path: str | None = None
    status: NonBlankStr


class AgentLayerEntry(BaseModel):
    """An instruction or skill reported by Agent Layer, including inactive copies."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: NonBlankStr
    scope: NonBlankStr
    source: NonBlankStr
    status: NonBlankStr


class AgentLayerInspect(BaseModel):
    """Effective configuration reported by `al inspect --json`."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: Literal[1]
    user_config: AgentLayerUserConfig
    instructions: tuple[AgentLayerEntry, ...]
    skills: tuple[AgentLayerEntry, ...]


class _DispatchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FieldOption(_DispatchModel):
    supported: bool | None = None
    configured: str = ""
    suggestions: tuple[str, ...] | None = None
    allow_custom: bool = False
    source: str | None = None
    discovery_error: str | None = None


class CapabilityOption(_DispatchModel):
    supported: bool = False
    reason: str | None = None


class ReadinessOption(_DispatchModel):
    ready: bool
    reason: str | None = None
    fix: str | None = None


class DispatchAgentOption(_DispatchModel):
    agent: NonBlankStr
    available: bool = False
    unavailable_reason: str | None = None
    linked_worktree_trust: ReadinessOption | None = None
    pricing: AgentPricing | None = None
    model: FieldOption = Field(default_factory=FieldOption)
    reasoning_effort: FieldOption = Field(default_factory=FieldOption)
    session_mcp_servers: CapabilityOption = Field(default_factory=CapabilityOption)
    session_skills: CapabilityOption = Field(default_factory=CapabilityOption)


class AvailableAgent(BaseModel):
    """Agent availability reported by Agent Layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent: NonBlankStr
    default_model: NonBlankStr | None = None
    default_reasoning_effort: NonBlankStr | None = None
    reasoning_effort_supported: bool | None = None
    session_mcp: bool = False
    session_skills: bool = False
    pricing: AgentPricing | None = None

    def covers_model_pricing(self, model: str) -> bool:
        """Whether Agent Layer can report a USD cost for this model."""
        if self.pricing is None:
            return False
        if self.pricing.provider_reported:
            return True
        if self.agent == "codex":
            model = model.removeprefix("openai/")
        return self.pricing.kind == "estimated_api_equivalent" and model in self.pricing.models


class DispatchOptions(_DispatchModel):
    approvals_mode: str | None = None
    agents: tuple[DispatchAgentOption, ...] = ()

    def available_agents(self) -> dict[str, AvailableAgent]:
        """Project discovery results onto the providers available for routing."""
        result: dict[str, AvailableAgent] = {}
        for entry in self.agents:
            if not entry.available:
                continue
            agent = AvailableAgent(
                agent=entry.agent,
                pricing=entry.pricing,
                default_model=entry.model.configured.strip() or None,
                default_reasoning_effort=entry.reasoning_effort.configured.strip() or None,
                reasoning_effort_supported=entry.reasoning_effort.supported,
                session_mcp=entry.session_mcp_servers.supported,
                session_skills=entry.session_skills.supported,
            )
            result[agent.agent] = agent
        return result


class QuotaReading(BaseModel):
    """Point-in-time probe status, block flag, and weekly burn-rate pace for an agent or pool."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    status: NonBlankStr | None = None  # None when agent was absent from the quota response
    reason: NonBlankStr | None = None
    blocked: bool = False
    pace_ratio: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    observed_at: NonBlankStr | None = None


class QuotaSnapshot(BaseModel):
    """Quota telemetry keyed by provider agent and model pool."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    by_agent: dict[str, QuotaReading] = Field(default_factory=dict)
    by_model: dict[str, dict[str, QuotaReading]] = Field(default_factory=dict)

    def for_spec(self, spec: AgentSpec) -> QuotaReading:
        """Return quota reading for `spec`.

        Model-specific entries in `by_model` are authoritative for `blocked` (e.g., a model
        covered by credits while the included pool is exhausted stays unblocked), while unlisted
        models inherit `by_agent`. Probe `status` and `reason` come from `by_agent` when present;
        `pace_ratio` and `observed_at` fall back to `by_agent` when omitted on the model entry.
        """
        agent_reading = self.by_agent.get(spec.agent)
        model_reading = (
            models.get(spec.model)
            if spec.model is not None and (models := self.by_model.get(spec.agent)) is not None
            else None
        )
        if model_reading is None:
            return agent_reading if agent_reading is not None else QuotaReading()
        if agent_reading is None:
            return model_reading
        return QuotaReading(
            status=agent_reading.status,
            reason=agent_reading.reason,
            blocked=model_reading.blocked,
            pace_ratio=(
                model_reading.pace_ratio
                if model_reading.pace_ratio is not None
                else agent_reading.pace_ratio
            ),
            observed_at=(
                model_reading.observed_at
                if model_reading.observed_at is not None
                else agent_reading.observed_at
            ),
        )


class AnsweredQuestion(BaseModel):
    """Answered `request_human_input` wait from an earlier agent turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node: NonBlankStr
    wait: QuestionsWait
    reply: QuestionsReply


@dataclass(frozen=True)
class StartInfo(ABC):
    """Job ID and fast local Agent Layer checks available before the job is recorded."""

    job_id: UUID

    @abstractmethod
    def agent_layer_inspect(self, workdir: Path) -> AgentLayerInspect: ...

    @abstractmethod
    def dispatch_options(self, workdir: Path | None = None) -> DispatchOptions: ...

    def available_agents(self, workdir: Path | None = None) -> dict[str, AvailableAgent]:
        """Return available agents reported by Agent Layer for `workdir`."""
        return self.dispatch_options(workdir).available_agents()


@dataclass(frozen=True)
class JobInfo(StartInfo):
    """Read-only job metadata and host capabilities passed to step nodes."""

    artifacts_dir: Path
    # Original start time of the serialized step, including on replay.
    step_started_at: datetime | None = field(default=None, kw_only=True)

    @abstractmethod
    def agent_quota(self, workdir: Path | None = None) -> QuotaSnapshot: ...

    @abstractmethod
    def check_stop(self) -> None: ...

    @abstractmethod
    def warn(
        self,
        code: str,
        message: str,
        *,
        provider: str | None = None,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None: ...

    @abstractmethod
    def claim_target_path(self, path: Path) -> None: ...

    @abstractmethod
    def claimed_target_path(self) -> Path | None: ...

    @abstractmethod
    def sync_worktree_if_unsynced(self, workdir: Path) -> None: ...

    @abstractmethod
    def failed_agents_since_resume(self, node: str) -> frozenset[str]: ...

    @abstractmethod
    def start_jobs(self, jobs: Sequence[ChildJob]) -> tuple[UUID, ...]:
        """Start non-blocking children once per step. Replay the same jobs in the same order."""
        ...

    @abstractmethod
    def answered_agent_questions(self) -> tuple[AnsweredQuestion, ...]: ...


@dataclass(frozen=True)
class Role:
    """Fixed MCP tool and completion-check contract for an agent session."""

    name: str
    tools: Mapping[str, type[BaseModel]] = field(default_factory=dict)
    checks: Mapping[str, Callable[[dict[str, JsonValue]], BaseModel]] = field(default_factory=dict)
    can_ask_human: bool = True

    def _validate_tools(self) -> dict[str, type[BaseModel]]:
        seen_models: dict[type[BaseModel], str] = {}
        validated: dict[str, type[BaseModel]] = {}
        for tname, model in self.tools.items():
            if not tname or not tname.strip() or any(ch.isspace() for ch in tname):
                raise ValueError(f"Invalid tool name {tname!r} in role {self.name!r}")
            if tname in BUILTIN_TOOL_NAMES:
                raise ValueError(f"Tool name {tname!r} collides with built-in MCP tool")
            if not (isinstance(model, type) and issubclass(model, BaseModel)):
                raise TypeError(
                    f"Role tool {tname!r} must map to a BaseModel subclass, got {model!r}"
                )
            if model in seen_models:
                raise ValueError(
                    f"Model {model.__name__} mapped to multiple tools in role {self.name!r}: "
                    f"{seen_models[model]!r} and {tname!r}"
                )
            seen_models[model] = tname
            validated[tname] = model
        return validated

    def _validate_checks(self) -> dict[str, Callable[[dict[str, JsonValue]], BaseModel]]:
        validated: dict[str, Callable[[dict[str, JsonValue]], BaseModel]] = {}
        for cname, fn in self.checks.items():
            if not cname or not cname.strip() or any(ch.isspace() for ch in cname):
                raise ValueError(f"Invalid check name {cname!r} in role {self.name!r}")
            if cname in BUILTIN_TOOL_NAMES:
                raise ValueError(f"Check name {cname!r} collides with built-in MCP tool")
            if not callable(fn):
                raise TypeError(f"Role check {cname!r} must be callable, got {fn!r}")
            validated[cname] = fn
        return validated

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip() or any(ch.isspace() for ch in self.name):
            raise ValueError(f"Invalid role name: {self.name!r}")
        object.__setattr__(self, "tools", MappingProxyType(self._validate_tools()))
        object.__setattr__(self, "checks", MappingProxyType(self._validate_checks()))

    def __hash__(self) -> int:
        return hash(
            (
                self.name,
                self.can_ask_human,
                tuple(sorted(self.tools.items())),
                tuple(sorted(self.checks.items())),
            )
        )

    def tool_name(self, model: type[BaseModel]) -> str:
        """Return the registered MCP tool name for `model`."""
        for tname, registered in self.tools.items():
            if registered is model:
                return tname
        raise ValueError(f"Model {model.__name__} is not registered on role {self.name!r}")

    def check_fn(self, check_name: str) -> Callable[[dict[str, JsonValue]], BaseModel]:
        """Return the registered completion-check callback for `check_name`."""
        fn = self.checks.get(check_name)
        if fn is None:
            raise ValueError(f"Check {check_name!r} is not registered on role {self.name!r}")
        return fn


class SandboxMode(StrEnum):
    """Execution sandbox mode enforced by Agent Layer for an agent session."""

    HOST = "host"
    ISOLATED = "isolated"


def validate_allowed_skills(skills: Sequence[str] | None) -> tuple[str, ...] | None:
    """Validate optional repository skill allowlist (tri-state: None, (), or non-empty unique)."""
    if skills is None:
        return None
    if isinstance(skills, (str, bytes)) or not isinstance(skills, Sequence):
        raise TypeError(
            f"allowed_skills must be a sequence of skill names or None, got {type(skills).__name__}"
        )
    seen: set[str] = set()
    validated: list[str] = []
    for raw in skills:
        if not isinstance(raw, str):
            raise TypeError(f"Skill name must be a str, got {type(raw).__name__}")
        if not raw or raw != raw.strip() or "\x00" in raw:
            raise ValueError(
                f"Skill name must be non-empty without NUL bytes or leading/trailing whitespace: "
                f"{raw!r}"
            )
        if raw in seen:
            raise ValueError(f"Duplicate skill name: {raw!r}")
        seen.add(raw)
        validated.append(raw)
    return tuple(validated)


@dataclass(frozen=True)
class Turn:
    """Prompt and session parameters returned by an agent node's `ask` callback.

    `allowed_skills` uses tri-state semantics on new sessions (`None` loads all repository skills,
    `()` disables all skills via `--no-skills`, and a non-empty tuple scopes via `--allow-skill`).
    On a continuation turn, `allowed_skills=None` inherits the existing session's skill scope.

    `sandbox` is fixed when a session is created and must match on every continuation.
    """

    session: str
    prompt: str
    context: dict[str, JsonValue] = field(default_factory=dict)
    agent: AgentSpec | None = None
    workdir: Path | None = None
    allowed_skills: tuple[str, ...] | None = None
    sandbox: SandboxMode = SandboxMode.HOST

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_skills", validate_allowed_skills(self.allowed_skills))
        object.__setattr__(self, "sandbox", SandboxMode(self.sandbox))


class WaitGateVerdict(BaseModel):
    """Submit your wait-review verdict (`approved=true` with no findings, or `approved=false` with
    specific findings to fix).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    approved: StrictBool = Field(
        description="True only when the request is ready for the human without revision."
    )
    findings: tuple[NonBlankStr, ...] = Field(
        default=(),
        description=(
            "Specific, actionable issues to fix before asking the human (empty if approved)."
        ),
    )

    @model_validator(mode="after")
    def _validate_findings(self) -> WaitGateVerdict:
        if not self.approved and not self.findings:
            raise ValueError("Unapproved gatekeeper verdict requires at least one finding")
        if self.approved and self.findings:
            raise ValueError("Approved gatekeeper verdict must not include findings")
        return self


WAIT_GATEKEEPER_ROLE = Role(
    name="wait_gatekeeper",
    tools={"submit_wait_review": WaitGateVerdict},
    can_ask_human=False,
)


@dataclass(frozen=True)
class WaitGatekeeper:
    """Fresh-context gatekeeper reviewing agent-authored waits before human display."""

    ask: Callable[[Any, Wait, AgentSpec, JobInfo], Turn]
    max_revisions: int = 2

    def __post_init__(self) -> None:
        if self.max_revisions < 1:
            raise ValueError(f"WaitGatekeeper max_revisions must be >= 1, got {self.max_revisions}")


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

        Failed children block until resumed or abandoned. The `step_completed` event records
        `summary(state, results)`.
        """
        self._register_node(JobsNode(name=name, ask=ask, then=then, summary=summary))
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
            if isinstance(target, JobsNode):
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
            elif isinstance(node, JobsNode):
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


# --- Workflow entry-point discovery ---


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


# --- Internal graph AST records ---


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


GraphNode = StepNode | AgentNode | WaitNode | JobsNode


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
