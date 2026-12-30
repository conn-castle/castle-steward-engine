"""Job metadata, child jobs, and host capabilities passed to workflow callbacks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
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
    AgentLayerInspect,
    AgentSpec,
    AvailableAgent,
    DispatchOptions,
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
