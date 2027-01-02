"""Job statistics model and event-timeline activity derivation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final
from uuid import UUID

from pydantic import BaseModel, ConfigDict, JsonValue

from castle_steward_engine.sdk.events import (
    AgentWaitOpenedEvent,
    JobEvent,
    JobFailedEvent,
    ReplyRecordedEvent,
    RunEvent,
    WaitOpenedEvent,
    WaitWithdrawnEvent,
)
from castle_steward_engine.status import EvaluationStats, JobActivity, JobSummary, Phase

# `job_completed` and `job_abandoned` are left out because `ended_at` says when a job ended. They
# are written slightly later, so using them too would change the time once they arrive.
ACTIVITY_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "job_started",
        "job_queued",
        "job_waiting",
        "job_paused",
        "job_resumed",
        "job_failed",
        "wait_opened",
        "agent_wait_opened",
        "wait_withdrawn",
        "reply_recorded",
    }
)


class JobStats(JobSummary, JobActivity):
    """One job's row in the statistics dashboard."""

    evaluations: list[EvaluationStats]
    is_triage_follow_up: bool
    triage_follow_up_ids: tuple[UUID, ...]
    workflow_stats: dict[str, JsonValue] | None = None


class UnfinishedStats(JobActivity):
    """The values of an unfinished job that the dashboard searches, sorts and totals."""

    job_id: UUID
    workflow: str
    group: str
    title: str | None
    phase: Phase
    created_at: str
    cost_usd: float | None
    rating: float | None  # average for the requested evaluation kind
    flags: list[str]  # the true `workflow_stats` fields


class PhaseStats(BaseModel):
    """Jobs in one phase.

    `flags` counts the jobs with each true `workflow_stats` field. It is empty for completed jobs,
    because reading every stored summary is slow.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    phase: Phase
    jobs: int
    flags: dict[str, int]


class EvaluationAverage(BaseModel):
    """Mean score for one evaluation kind, weighting each rated job equally."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    average: float
    jobs: int


class StatsSummary(BaseModel):
    """Totals across every job in a statistics scope."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cost_usd: float | None
    engine_seconds: float
    human_wait_seconds: float
    phases: list[PhaseStats]
    evaluations: list[EvaluationAverage]


@dataclass
class _ActivityClock:
    engine_seconds: float = 0.0
    human_wait_seconds: float = 0.0
    in_run: bool = False
    suspended: bool = False
    open_waits: set[str] = field(default_factory=set)
    wait_is_escalation: dict[str, bool] = field(default_factory=dict)
    last_ts: datetime | None = None

    def accrue(self, ts: datetime) -> None:
        if self.last_ts is not None:
            elapsed = max((ts - self.last_ts).total_seconds(), 0.0)
            if self.open_waits and not self.suspended:
                self.human_wait_seconds += elapsed
            elif self.in_run:
                self.engine_seconds += elapsed
        self.last_ts = ts

    def apply(self, ev: RunEvent) -> None:
        if isinstance(ev, JobEvent) and ev.type == "job_started":
            # Prior run exited without a closing event (hard crash); never credit offline gap.
            self.in_run = False
        self.accrue(ev.ts)
        match ev:
            case JobEvent(type="job_started"):
                self.in_run, self.suspended = True, False
            case JobEvent(type="job_resumed"):
                self.suspended = False
            case JobEvent(type="job_waiting" | "job_queued"):
                self.in_run = False
            case JobEvent(type="job_paused") | JobFailedEvent():
                self.in_run, self.suspended = False, True
            case WaitOpenedEvent() | AgentWaitOpenedEvent():
                self.open_waits.add(ev.wait_id)
                self.wait_is_escalation[ev.wait_id] = ev.wait.is_escalation
            case WaitWithdrawnEvent() | ReplyRecordedEvent():
                self.open_waits.discard(ev.wait_id)


def derive_job_activity(events: Iterable[RunEvent], *, phase: Phase, now: datetime) -> JobActivity:
    """Derive a job's activity totals from its activity events and current phase.

    Engine time runs from `job_started` until the run closes (`job_waiting`, `job_queued`,
    `job_paused`, `job_failed`, or the job ending) and pauses while any human wait is open. Human
    wait time is the wall-clock union of open waits while the job is active (suspended while paused
    or failed). Open intervals count up to `now`, which for an ended job is when it ended.
    """
    clock = _ActivityClock()
    for ev in events:
        if ev.type in ACTIVITY_EVENT_TYPES:
            clock.apply(ev)

    ended = phase in (Phase.COMPLETED, Phase.ABANDONED)
    clock.in_run = clock.in_run and (ended or phase in (Phase.RUNNING, Phase.PAUSING))
    clock.suspended = clock.suspended or phase in (Phase.PAUSED, Phase.FAILED)
    clock.accrue(now)

    escalations = sum(clock.wait_is_escalation.values())
    return JobActivity(
        engine_seconds=clock.engine_seconds,
        human_wait_seconds=clock.human_wait_seconds,
        planned_wait_count=len(clock.wait_is_escalation) - escalations,
        escalation_wait_count=escalations,
    )
