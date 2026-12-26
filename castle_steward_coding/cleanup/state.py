"""Input, append-only wave history, and durable state for the `cleanup` workflow."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from castle_steward_coding.cleanup.tools import CleanupItem, CleanupPlan
from castle_steward_coding.models import _STATE_MODEL_CONFIG, _ConfigInput
from castle_steward_coding.state import WorkflowState, WorkflowStateUpdate
from castle_steward_coding.tools import BaseBranch
from castle_steward_engine import AppendList, NonBlankStr


class CleanupPhase(StrEnum):
    """Cleanup phases in the order they run."""

    INTERFACES = "interfaces"
    CONDENSE = "condense"
    DEAD_CODE = "dead_code"


MAX_CONDENSE_WAVES = 3
_MAX_WAVES = {CleanupPhase.CONDENSE: MAX_CONDENSE_WAVES, CleanupPhase.DEAD_CODE: 1}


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
    task_check_concern: NonBlankStr | None = None  # Why the child stopped at `check_task`


class CleanupWave(BaseModel):
    """One finished wave. It has no outcomes if there was nothing worth doing."""

    model_config = _STATE_MODEL_CONFIG

    phase: CleanupPhase
    base_sha: NonBlankStr
    summary: NonBlankStr  # From the plan, or from the audit if it found no candidates
    outcomes: tuple[CleanupOutcome, ...] = ()

    @property
    def merged(self) -> tuple[CleanupOutcome, ...]:
        return tuple(outcome for outcome in self.outcomes if outcome.pr_merged)


class CleanupStateUpdate(WorkflowStateUpdate, total=False):
    """Typed partial patch for `cleanup` workflow state."""

    worktree: Path
    base_sha: str
    report_path: Path
    plan: CleanupPlan
    waves: list[CleanupWave]


class CleanupState(WorkflowState):
    """Durable checkpoint state for `cleanup`. Each wave replaces `setup` to pick a new planner."""

    input: CleanupInput
    worktree: Path | None = None  # Detached worktree the audit and planning agents read
    base_sha: NonBlankStr | None = None  # Base commit of the current wave
    report_path: Path | None = None  # Latest interface audit report
    plan: CleanupPlan | None = None  # Latest submitted plan
    waves: AppendList[CleanupWave] = Field(default_factory=list)

    @property
    def workdir(self) -> Path:
        return self.worktree or self.input.checkout

    @property
    def base_branch(self) -> str | None:
        return self.input.base_branch

    @property
    def task_text(self) -> str:
        return f"Plan the next `{self.phase}` wave of cleanup jobs for this repository."

    @property
    def phase(self) -> CleanupPhase | None:
        """The first phase that is not finished, or None when all are."""
        for phase in CleanupPhase:
            waves = [wave for wave in self.waves if wave.phase is phase]
            if not waves or (waves[-1].merged and len(waves) != _MAX_WAVES.get(phase)):
                return phase
        return None
