"""Job status, pending-wait, and phase derivation models."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from castle_steward_engine.store import TurnStatus
from castle_steward_engine.waits import NonBlankStr, Wait

Phase = Literal["pending", "running", "paused", "stopping", "stopped", "completed", "failed"]


class PendingWait(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    wait_id: str
    node: NonBlankStr
    answered: bool = False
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
    workflow_version: str
    phase: Phase
    last_error: str | None = None
    next_nodes: list[str] = Field(default_factory=list)
    pending_waits: list[PendingWait] = Field(default_factory=list)
    active_turns: list[ActiveTurnInfo] = Field(default_factory=list)
    state: dict[str, JsonValue] | None = None


def derive_phase(
    *,
    running: bool,
    stop_pending: bool,
    last_error: str | None,
    has_checkpoint: bool,
    has_next: bool,
    has_interrupts: bool,
) -> Phase:
    if running:
        return "stopping" if stop_pending else "running"
    if last_error is not None:
        return "failed"
    if has_checkpoint and not has_next and not has_interrupts:
        return "completed"
    if stop_pending:
        return "stopped"
    if has_interrupts:
        return "paused"
    return "pending"
