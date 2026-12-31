"""Input, append-only wave history, and durable state for the `cleanup` workflow."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, Field

from castle_steward_coding.cleanup.tools import CleanupItem, WaveItemUpdate
from castle_steward_coding.models import _STATE_MODEL_CONFIG, _ConfigInput
from castle_steward_coding.state import WorkflowState, WorkflowStateUpdate
from castle_steward_coding.tools import BaseBranch
from castle_steward_engine import AppendList, ChildResult, NonBlankStr

MAX_CLEANUP_CYCLES = 2


class CleanupPhase(StrEnum):
    """Cleanup phases in the order they run within each cycle."""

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
    """One finished wave of parallel cleanup tasks."""

    model_config = _STATE_MODEL_CONFIG

    cycle: int
    phase: CleanupPhase
    outcomes: tuple[CleanupOutcome, ...] = ()

    @property
    def merged(self) -> tuple[CleanupOutcome, ...]:
        return tuple(outcome for outcome in self.outcomes if outcome.pr_merged)


class CleanupStateUpdate(WorkflowStateUpdate, total=False):
    """Typed partial patch for `cleanup` workflow state."""

    worktree: Path
    previous_base_sha: str | None
    base_sha: str
    previous_report_path: Path | None
    report_path: Path
    cycle: int
    phase: CleanupPhase | None
    pending_waves: tuple[tuple[CleanupItem, ...], ...]
    waves: list[CleanupWave]


class CleanupState(WorkflowState):
    """Durable checkpoint state for `cleanup`. Runs up to two `interfaces -> condense` cycles."""

    input: CleanupInput
    worktree: Path | None = None  # Detached worktree the audit and planning agents read
    previous_base_sha: NonBlankStr | None = None  # Base commit before the previous wave merged
    base_sha: NonBlankStr | None = None  # Base commit of the current wave
    previous_report_path: Path | None = None  # Report the latest interface audit updated from
    report_path: Path | None = None  # Latest interface audit report
    cycle: int = 1  # Active cleanup cycle (1..MAX_CLEANUP_CYCLES)
    phase: CleanupPhase | None = CleanupPhase.INTERFACES  # Active phase, or None when done
    pending_waves: tuple[tuple[CleanupItem, ...], ...] = ()  # Remaining waves in the active phase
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

    def current_wave(self) -> tuple[CleanupItem, ...]:
        if not self.pending_waves:
            raise RuntimeError("No cleanup wave to run")
        return self.pending_waves[0]

    def remaining_ids(self) -> tuple[str, ...]:
        return tuple(item.id for wave in self.pending_waves for item in wave)

    def last_outcomes(self) -> tuple[CleanupOutcome, ...]:
        if not self.waves:
            raise RuntimeError("No finished cleanup wave to inspect")
        return self.waves[-1].outcomes

    def unmerged_outcomes(self) -> list[CleanupOutcome]:
        return [o for wave in self.waves for o in wave.outcomes if not o.pr_merged]

    def _cycle_has_merges(self, *, phase: CleanupPhase | None = None) -> bool:
        return any(
            w.cycle == self.cycle and (phase is None or w.phase is phase) and w.merged
            for w in self.waves
        )

    def set_pending_waves(
        self,
        waves: tuple[tuple[CleanupItem, ...], ...],
        *,
        extra_merged: bool = False,
    ) -> CleanupStateUpdate:
        if waves:
            return {"pending_waves": waves}
        assert self.phase is not None
        if self.phase is CleanupPhase.INTERFACES:
            # Always run condense in cycle 1; in cycle 2, skip it if interfaces merged nothing.
            if (
                self.cycle == 1
                or extra_merged
                or self._cycle_has_merges(phase=CleanupPhase.INTERFACES)
            ):
                return {"phase": CleanupPhase.CONDENSE, "pending_waves": ()}
            return {"phase": None, "pending_waves": ()}
        if self.cycle < MAX_CLEANUP_CYCLES and (extra_merged or self._cycle_has_merges()):
            return {
                "cycle": self.cycle + 1,
                "phase": CleanupPhase.INTERFACES,
                "pending_waves": (),
            }
        return {"phase": None, "pending_waves": ()}

    def resolve_wave_update(
        self, waves: tuple[tuple[WaveItemUpdate, ...], ...]
    ) -> tuple[tuple[CleanupItem, ...], ...]:
        """Return the updated waves with each entry's edits applied to its planned item."""
        by_id = {item.id: item for wave in self.pending_waves for item in wave}
        resolved: list[tuple[CleanupItem, ...]] = []
        for wave in waves:
            items: list[CleanupItem] = []
            for entry in wave:
                item = by_id[entry.id]
                patch = entry.model_dump(include={"title", "task"}, exclude_none=True)
                if patch:
                    item = item.model_copy(update=patch)
                items.append(item)
            resolved.append(tuple(items))
        return tuple(resolved)

    def finish_wave(self, outcomes: tuple[CleanupOutcome, ...]) -> CleanupStateUpdate:
        assert self.phase is not None
        wave = CleanupWave(cycle=self.cycle, phase=self.phase, outcomes=outcomes)
        return {
            **self.set_pending_waves(self.pending_waves[1:], extra_merged=bool(wave.merged)),
            "waves": [wave],
        }
