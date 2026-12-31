"""Job metadata, child jobs, and host capabilities passed to workflow callbacks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    JsonValue,
    StrictFloat,
    StrictInt,
    field_validator,
)

from castle_steward_engine.sdk.providers import (
    AgentDiscovery,
    AgentLayerInspect,
    AgentSpec,
    AvailableAgent,
    QuotaSnapshot,
)
from castle_steward_engine.sdk.waits import NonBlankStr, QuestionsReply, QuestionsWait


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


class AnsweredQuestion(BaseModel):
    """Answered `request_human_input` wait from an earlier agent turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node: NonBlankStr
    wait: QuestionsWait
    reply: QuestionsReply


class ExecutionControl(Protocol):
    """Stop checks and warnings for the running node."""

    def check_stop(self) -> None: ...

    def warn(
        self,
        code: str,
        message: str,
        *,
        provider: str | None = None,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None: ...


class StartAgentLayerAccess(Protocol):
    """Fast, local, read-only Agent Layer access available before the job is recorded."""

    def inspect(self, workdir: Path) -> AgentLayerInspect: ...

    def discover(self, workdir: Path | None = None) -> AgentDiscovery: ...

    def available_agents(self, workdir: Path | None = None) -> dict[str, AvailableAgent]: ...


class ProviderAccess(Protocol):
    """Read-only provider data for choosing agents."""

    def discover(self, workdir: Path | None = None) -> AgentDiscovery: ...

    def available_agents(self, workdir: Path | None = None) -> dict[str, AvailableAgent]: ...

    def quota(self, workdir: Path | None = None) -> QuotaSnapshot: ...


class AgentLayerAccess(StartAgentLayerAccess, ProviderAccess, Protocol):
    """Full Agent Layer access for a running job."""

    def sync(self, workdir: Path) -> None:
        """Run `al sync` in `workdir` if it has not been synced."""
        ...


class TargetClaim(Protocol):
    """The job's durable, exclusive claim on its target path."""

    def claim(self, path: Path) -> None: ...

    def claimed(self) -> Path | None: ...


@dataclass(frozen=True)
class StartInfo:
    """Job ID and fast local Agent Layer checks available before the job is recorded."""

    job_id: UUID
    agent_layer: StartAgentLayerAccess = field(repr=False, compare=False)


@dataclass(frozen=True)
class JobInfo(StartInfo):
    """Read-only job metadata and host capabilities passed to step nodes."""

    agent_layer: AgentLayerAccess = field(repr=False, compare=False)
    artifacts_dir: Path
    target: TargetClaim = field(repr=False, compare=False)
    _control: ExecutionControl = field(repr=False, compare=False)
    failed_agents_since_resume: Callable[[str], frozenset[str]] = field(repr=False, compare=False)
    answered_agent_questions: Callable[[], tuple[AnsweredQuestion, ...]] = field(
        repr=False, compare=False
    )
    # Starts non-blocking children once per step. Replay the same jobs in the same order.
    start_jobs: Callable[[Sequence[ChildJob]], tuple[UUID, ...]] = field(repr=False, compare=False)
    # Original start time of the serialized step, including on replay.
    step_started_at: datetime | None = field(default=None, kw_only=True)

    def check_stop(self) -> None:
        self._control.check_stop()

    def warn(
        self,
        code: str,
        message: str,
        *,
        provider: str | None = None,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None:
        self._control.warn(code, message, provider=provider, details=details)
