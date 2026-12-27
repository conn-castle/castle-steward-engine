"""Input, append-only wave history, and durable state for the `cleanup` workflow."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, Field

from castle_steward_coding.cleanup.tools import CleanupItem, CleanupPlan
from castle_steward_coding.models import _STATE_MODEL_CONFIG, _ConfigInput
from castle_steward_coding.state import WorkflowState, WorkflowStateUpdate
from castle_steward_coding.tools import BaseBranch
from castle_steward_engine import AppendList, ChildResult, NonBlankStr


class CleanupPhase(StrEnum):
    """Cleanup phases in the order they run."""

    INTERFACES = "interfaces"
    CONDENSE = "condense"


class CleanupInput(_ConfigInput):
    """Validated input accepted when starting a `cleanup` job."""

    base_branch: BaseBranch | None = None


class CleanupOutcome(BaseModel):
    """How the child job for one planned item ended."""

    model_config = _STATE_MODEL_CONFIG

    item: CleanupItem
    job_id: UUID
    phase: Literal["completed", "abandoned"]
    pr_number: int | None = None
    pr_url: NonBlankStr | None = None
    pr_merged: bool = False
    stop_reason: NonBlankStr | None = None

    @classmethod
    def from_result(cls, item: CleanupItem, result: ChildResult) -> Self:
        # Jobs abandoned before their first checkpoint have no stats.
        if result.workflow_stats is None and result.phase == "completed":
            raise ValueError(
                f"Job {result.job_id} ({item.title}) completed without workflow stats. "
                "Cannot determine whether its PR merged. Check the PR and the engine log."
            )
        return cls.model_validate(
            {
                **(result.workflow_stats or {}),
                "item": item,
                "job_id": result.job_id,
                "phase": result.phase,
            },
            extra="ignore",  # Project only the child stats needed for cleanup.
        )


class CleanupWave(BaseModel):
    """One finished wave. It has no outcomes if there was nothing worth doing."""

    model_config = _STATE_MODEL_CONFIG

    report_path: Path | None  # None for condense waves
    outcomes: tuple[CleanupOutcome, ...] = ()
    final_wave: bool = False

    @property
    def phase(self) -> CleanupPhase:
        return CleanupPhase.INTERFACES if self.report_path else CleanupPhase.CONDENSE

    @property
    def merged(self) -> tuple[CleanupOutcome, ...]:
        return tuple(outcome for outcome in self.outcomes if outcome.pr_merged)


class CleanupStateUpdate(WorkflowStateUpdate, total=False):
    """Typed partial patch for `cleanup` workflow state."""

    worktree: Path
    base_sha: str
    previous_report_path: Path | None
    report_path: Path
    plan: CleanupPlan | None
    waves: list[CleanupWave]


class CleanupState(WorkflowState):
    """Durable checkpoint state for `cleanup`. Each wave replaces `setup` to pick a new planner."""

    input: CleanupInput
    worktree: Path | None = None  # Detached worktree the audit and planning agents read
    base_sha: NonBlankStr | None = None  # Base commit of the current wave
    previous_report_path: Path | None = None  # Report the latest interface audit started from
    report_path: Path | None = None  # Latest interface audit report
    plan: CleanupPlan | None = None  # Pending jobs for this wave
    waves: AppendList[CleanupWave] = Field(default_factory=list)

    @property
    def workdir(self) -> Path:
        return self.worktree or self.input.checkout

    @property
    def base_branch(self) -> str | None:
        return self.input.base_branch

    @property
    def task_text(self) -> str:
        return f"Plan `{self.phase}` cleanup tasks for this repository."

    @property
    def phase(self) -> CleanupPhase | None:
        """The first phase that is not finished, or None when all are."""
        if not self.waves:
            return CleanupPhase.INTERFACES
        last = self.waves[-1]
        if last.phase is CleanupPhase.INTERFACES:
            # An exhausted audit needs confirmation only if it led to merges.
            if self.merged_for(last.report_path):
                return CleanupPhase.INTERFACES
            return CleanupPhase.CONDENSE
        count = sum(w.phase is CleanupPhase.CONDENSE for w in self.waves)
        if last.merged and not last.final_wave and count < self.require_config().max_condense_waves:
            return CleanupPhase.CONDENSE
        return None

    @property
    def needs_audit(self) -> bool:
        return self.phase is CleanupPhase.INTERFACES and (
            not self.waves or not self.waves[-1].merged or self.waves[-1].final_wave
        )

    @property
    def active_report(self) -> Path | None:
        return self.report_path if self.phase is CleanupPhase.INTERFACES else None

    def merged_for(self, report_path: Path | None) -> list[CleanupOutcome]:
        return [o for w in self.waves if w.report_path == report_path for o in w.merged]

    def require_plan(self) -> CleanupPlan:
        if self.plan is None:
            raise RuntimeError("No cleanup plan to run")
        return self.plan

    def finish_wave(
        self, outcomes: tuple[CleanupOutcome, ...] = (), *, final_wave: bool = False
    ) -> CleanupStateUpdate:
        assert self.phase is not None
        return {
            "waves": [
                CleanupWave(
                    report_path=self.active_report,
                    outcomes=outcomes,
                    final_wave=final_wave,
                )
            ],
            "plan": None,
        }
