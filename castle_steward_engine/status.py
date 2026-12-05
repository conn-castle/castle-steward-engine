"""Job status, start result, pending-wait, and canonical phase derivation models."""

from __future__ import annotations

from typing import Literal, get_args
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from castle_steward_engine.waits import NonBlankStr, Wait

DesiredState = Literal["active", "paused", "abandoned"]
Phase = Literal[
    "queued",
    "running",
    "pausing",
    "paused",
    "waiting",
    "failed",
    "abandoning",
    "abandoned",
    "completed",
]
JobSummaryPhase = Phase | Literal["ended", "unknown"]
JOB_SUMMARY_PHASES: tuple[JobSummaryPhase, ...] = (*get_args(Phase), "ended", "unknown")
TurnStatus = Literal["reserved", "running", "completed", "failed", "cancelled"]
TerminalTurnStatus = Literal["completed", "failed", "cancelled"]
DrainReason = Literal["shutdown", "pause_requested", "abandon_requested"]

DRAIN_REASON_SHUTDOWN: DrainReason = "shutdown"
DRAIN_REASON_PAUSE: DrainReason = "pause_requested"
DRAIN_REASON_ABANDON: DrainReason = "abandon_requested"


class PendingWait(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    wait_id: str
    node: NonBlankStr
    answered: bool = False
    opened_at: str | None = None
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


class JobStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    workflow: str
    phase: Phase
    desired_state: DesiredState
    last_error: str | None = None
    next_nodes: list[str] = Field(default_factory=list)
    pending_waits: list[PendingWait] = Field(default_factory=list)
    active_turns: list[ActiveTurnInfo] = Field(default_factory=list)
    state: dict[str, JsonValue] | None = None
    ended_at: str | None = None


class StartResult(BaseModel):
    """Typed return value for `Engine.start()` and the pinned `start` CLI contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    workflow: NonBlankStr
    group: NonBlankStr
    title: NonBlankStr | None = None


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
        return "abandoned" if desired_state == "abandoned" else "completed"
    if desired_state == "abandoned":
        return "abandoning"
    if running:
        return "pausing" if desired_state == "paused" else "running"
    if last_error is not None:
        return "failed"
    if desired_state == "paused":
        return "paused"
    if has_unanswered_waits:
        return "waiting"
    return "queued"
