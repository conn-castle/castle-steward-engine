"""Job statistics model and event-timeline activity derivation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from castle_steward_engine.events import (
    AgentWaitOpenedEvent,
    JobEvent,
    JobFailedEvent,
    ReplyRecordedEvent,
    RunEvent,
    WaitOpenedEvent,
    WaitWithdrawnEvent,
)
from castle_steward_engine.status import JobSummary, Phase

ACTIVITY_EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        "job_started",
        "job_queued",
        "job_waiting",
        "job_paused",
        "job_resumed",
        "job_failed",
        "job_completed",
        "job_abandoned",
        "wait_opened",
        "agent_wait_opened",
        "wait_withdrawn",
        "reply_recorded",
    }
)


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


class JobStats(JobSummary):
    """One job's row in the statistics dashboard."""

    evaluations: list[EvaluationStats]
    engine_seconds: float = Field(ge=0.0)
    human_wait_seconds: float = Field(ge=0.0)
    planned_wait_count: int = Field(ge=0)
    escalation_wait_count: int = Field(ge=0)
    workflow_stats: dict[str, JsonValue] | None = None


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
            case JobEvent(type="job_completed" | "job_abandoned"):
                self.in_run, self.suspended = False, False
                self.open_waits.clear()
            case WaitOpenedEvent() | AgentWaitOpenedEvent():
                self.open_waits.add(ev.wait_id)
                self.wait_is_escalation[ev.wait_id] = ev.wait.is_escalation
            case WaitWithdrawnEvent() | ReplyRecordedEvent():
                self.open_waits.discard(ev.wait_id)


def derive_job_stats(
    job: JobSummary,
    events: Iterable[RunEvent],
    *,
    now: datetime,
    evaluations: list[EvaluationStats] | None = None,
    workflow_stats: dict[str, JsonValue] | None = None,
) -> JobStats:
    """Derive a job's dashboard statistics from its summary, activity events, and workflow stats.

    Engine time runs from `job_started` until the run closes (`job_waiting`, `job_queued`,
    `job_paused`, `job_failed`, `job_completed`, or `job_abandoned`) and pauses while any human
    wait is open. Human wait time is the wall-clock union of open waits while the job is active
    (suspended while paused, failed, or ended). Open intervals on live jobs count up to `now`.
    """
    clock = _ActivityClock()
    for ev in events:
        clock.apply(ev)

    clock.in_run = clock.in_run and job.phase in (Phase.RUNNING, Phase.PAUSING)
    clock.suspended = clock.suspended or job.phase in (
        Phase.PAUSED,
        Phase.FAILED,
        Phase.COMPLETED,
        Phase.ABANDONED,
    )
    clock.accrue(now)

    escalations = sum(clock.wait_is_escalation.values())
    return JobStats(
        **dict(job),
        evaluations=evaluations or [],
        engine_seconds=clock.engine_seconds,
        human_wait_seconds=clock.human_wait_seconds,
        planned_wait_count=len(clock.wait_is_escalation) - escalations,
        escalation_wait_count=escalations,
        workflow_stats=workflow_stats,
    )
