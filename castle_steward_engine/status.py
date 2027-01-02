"""Job status, summary, wait, compatibility-check, and canonical phase derivation models."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from typing import TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from castle_steward_engine.sdk.waits import CodeDiff, NonBlankStr, Wait


class DesiredState(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    ABANDONED = "abandoned"


class Phase(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    WAITING = "waiting"
    FAILED = "failed"
    ABANDONING = "abandoning"
    ABANDONED = "abandoned"
    COMPLETED = "completed"


WAIT_PHASES = (Phase.WAITING, Phase.PAUSED, Phase.FAILED, Phase.ABANDONED, Phase.COMPLETED)


class JobSort(StrEnum):
    """What a job list is ordered by. Jobs without a value come last in either direction."""

    CREATED = "created"
    UPDATED = "updated"
    COST = "cost"
    ENGINE_TIME = "engine_time"
    HUMAN_WAIT = "human_wait"
    RATING = "rating"


class JobFilters(TypedDict, total=False):
    """Conditions that a listed job must all meet. `None` means any."""

    group: str | None
    workflow: str | None
    since: datetime | None  # `created_at` at or after
    until: datetime | None  # `created_at` before
    search: str | None  # every word is in the title, group or workflow, or starts the job ID
    ended: bool | None
    # Only jobs created before this, with `ended` as it was then.
    as_of: datetime | None
    related_to: UUID | None  # that job's parent and children
    job_ids: Sequence[UUID] | None


class TurnStatus(StrEnum):
    RESERVED = "reserved"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class DrainReason(StrEnum):
    QUEUED = "queued"
    SHUTDOWN = "shutdown"
    PAUSE_REQUESTED = "pause_requested"
    ABANDON_REQUESTED = "abandon_requested"


class PendingWait(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    wait_id: str
    node: NonBlankStr
    session_name: NonBlankStr | None = None
    answered: bool = False
    opened_at: str
    wait: Wait


class OpenWait(BaseModel):
    """Unanswered human wait joined with its owning job metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    job_id: UUID
    workflow: str
    group: str
    title: str | None = None
    wait_id: str
    node: NonBlankStr
    session_name: NonBlankStr | None = None
    opened_at: str
    wait: Wait


class ActiveTurnInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_key: str
    attempt: int
    node: str
    session_name: str
    al_handle: str
    al_invocation_id: str
    status: TurnStatus


class EvaluationStats(BaseModel):
    """One persisted workflow rating, including its individual scores."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    rubric_version: int
    rater: str
    agent: str
    model: str
    reasoning_effort: str | None
    scores: dict[str, float]
    summary: str
    created_at: str


class JobSummary(BaseModel):
    """Canonical job summary derived directly from `engine.db` and per-job lock state."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )

    job_id: UUID
    workflow: str
    group: str
    title: str | None = None
    parent_job_id: UUID | None = None  # Set when another job spawned this child job
    phase: Phase
    desired_state: DesiredState
    last_error: str | None = None
    warning_count: int = 0
    cost_usd: float | None = None
    created_at: str
    updated_at: str
    ended_at: str | None = None


class GroupSummary(BaseModel):
    """One job group and how many of its jobs have ended."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    ended_jobs: int


class JobActivity(BaseModel):
    """Time and wait totals derived from one job's events."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine_seconds: float = Field(ge=0.0)
    human_wait_seconds: float = Field(ge=0.0)
    planned_wait_count: int = Field(ge=0)
    escalation_wait_count: int = Field(ge=0)


class JobStatus(JobSummary):
    input: JsonValue
    workflow_stats: dict[str, JsonValue] | None = None
    target_path: str | None = None
    diff: CodeDiff | None = None
    next_nodes: list[str] = Field(default_factory=list)
    pending_waits: list[PendingWait] = Field(default_factory=list)
    active_turns: list[ActiveTurnInfo] = Field(default_factory=list)


class WaitResult(BaseModel):
    """Current snapshots for all watched jobs, in argument order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timed_out: bool
    triggered_job_ids: tuple[UUID, ...]
    statuses: tuple[JobStatus, ...]


class RunResult(JobStatus):
    """Job status returned by `Engine.run()`, including the workflow's checkpoint state."""

    state: dict[str, JsonValue] | None = None


class CheckpointSummary(BaseModel):
    """Runner-owned SQLite read cache powering control-plane inspection and scheduling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    next_nodes: list[str] = Field(default_factory=list)
    live_wait_ids: list[str] = Field(default_factory=list)
    diff: CodeDiff | None = None
    workflow_stats: dict[str, JsonValue] | None = None


def parse_checkpoint_summary(raw_json: str) -> CheckpointSummary:
    """Deserialize a stored `CheckpointSummary` (ignoring additive unknown fields)."""
    return CheckpointSummary.model_validate_json(raw_json, extra="ignore")


class StartResult(BaseModel):
    """Typed return value for `Engine.start()`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    workflow: NonBlankStr
    group: NonBlankStr
    title: NonBlankStr | None = None


class CompatibilityIssue(BaseModel):
    """Incompatible active job detected by `Engine.check_active_jobs()`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    workflow: str
    reason: str


class CheckResult(BaseModel):
    """Read-only compatibility check report across active jobs in `engine.db`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool
    checked: int
    issues: list[CompatibilityIssue] = Field(default_factory=list)


def ended_phase(desired_state: DesiredState) -> Phase:
    return Phase.ABANDONED if desired_state == DesiredState.ABANDONED else Phase.COMPLETED


def derive_phase(
    *,
    ended_at: str | None,
    desired_state: DesiredState,
    running: bool,
    last_error: str | None,
    has_unanswered_waits: bool,
) -> Phase:
    """Derive canonical job phase strictly from persisted SQLite fields and lock state."""
    if ended_at is not None:
        return ended_phase(desired_state)
    if desired_state == DesiredState.ABANDONED:
        return Phase.ABANDONING
    if running:
        return Phase.PAUSING if desired_state == DesiredState.PAUSED else Phase.RUNNING
    if last_error is not None:
        return Phase.FAILED
    if desired_state == DesiredState.PAUSED:
        return Phase.PAUSED
    if has_unanswered_waits:
        return Phase.WAITING
    return Phase.QUEUED
