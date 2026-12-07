"""Pydantic run-event schemas persisted canonically in SQLite `events` (stdlib + pydantic)."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    TypeAdapter,
    ValidationError,
)

from castle_steward_engine.waits import NonBlankStr, Wait, WaitReply
from castle_steward_engine.workflow import AgentSpec

_EVENT_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ErrorKind(StrEnum):
    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    INCOMPLETE = "incomplete"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    AGENT_ERROR = "agent_error"
    WORKFLOW_ERROR = "workflow_error"


class TurnTerminalStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TurnOutcome(StrEnum):
    SUBMISSION = "submission"
    QUESTION = "question"
    MISSING = "missing"
    INVALID = "invalid"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EventBase(BaseModel):
    model_config = _EVENT_MODEL_CONFIG

    seq: StrictInt = Field(ge=1)
    ts: AwareDatetime
    job_id: UUID
    type: str


class JobCreatedEvent(EventBase):
    type: Literal["job_created"] = "job_created"
    workflow: NonBlankStr
    group: NonBlankStr
    title: NonBlankStr | None = None


class JobEvent(EventBase):
    """Lifecycle milestone emitted by `Engine` (including `job_started` on resumes)."""

    type: Literal[
        "job_started",
        "job_waiting",
        "job_pausing",
        "job_paused",
        "job_resumed",
        "job_abandon_requested",
        "job_abandoned",
        "job_completed",
    ]


class JobFailedEvent(EventBase):
    type: Literal["job_failed"] = "job_failed"
    error: NonBlankStr
    error_kind: ErrorKind | None = None
    provider: NonBlankStr | None = None
    retry_after: NonBlankStr | None = None
    al_invocation_id: NonBlankStr | None = None


class JobWarningEvent(EventBase):
    type: Literal["job_warning"] = "job_warning"
    code: NonBlankStr
    message: NonBlankStr
    node: NonBlankStr | None = None
    provider: NonBlankStr | None = None
    details: dict[str, JsonValue] = Field(default_factory=dict)


class StepEvent(EventBase):
    type: Literal["step_started", "step_completed"]
    node: NonBlankStr


class _TurnEvent(EventBase):
    node: NonBlankStr
    session_name: NonBlankStr
    turn_key: NonBlankStr
    attempt: StrictInt = Field(ge=1)
    agent: AgentSpec


class TurnStartedEvent(_TurnEvent):
    type: Literal["turn_started"] = "turn_started"


class TurnCompletedEvent(_TurnEvent):
    type: Literal["turn_completed"] = "turn_completed"
    status: TurnTerminalStatus
    outcome: TurnOutcome
    error: NonBlankStr | None = None
    error_kind: ErrorKind | None = None
    retry_after: NonBlankStr | None = None
    al_invocation_id: NonBlankStr | None = None


class _WaitOpenedBase(EventBase):
    wait_id: NonBlankStr
    node: NonBlankStr
    wait: Wait


class WaitOpenedEvent(_WaitOpenedBase):
    type: Literal["wait_opened"] = "wait_opened"


class AgentWaitOpenedEvent(_WaitOpenedBase):
    type: Literal["agent_wait_opened"] = "agent_wait_opened"
    session_name: NonBlankStr
    agent: AgentSpec


class WaitWithdrawnEvent(EventBase):
    type: Literal["wait_withdrawn"] = "wait_withdrawn"
    wait_id: NonBlankStr
    node: NonBlankStr


class ReplyRecordedEvent(EventBase):
    type: Literal["reply_recorded"] = "reply_recorded"
    wait_id: NonBlankStr
    node: NonBlankStr
    reply: WaitReply


RunEvent = Annotated[
    JobCreatedEvent
    | JobEvent
    | JobFailedEvent
    | JobWarningEvent
    | StepEvent
    | TurnStartedEvent
    | TurnCompletedEvent
    | WaitOpenedEvent
    | AgentWaitOpenedEvent
    | WaitWithdrawnEvent
    | ReplyRecordedEvent,
    Field(discriminator="type"),
]

_RUN_EVENT_ADAPTER: TypeAdapter[RunEvent] = TypeAdapter(RunEvent)


def parse_run_event(payload_json: str) -> RunEvent:
    """Validate and deserialize a JSON-encoded `RunEvent` record."""
    try:
        return _RUN_EVENT_ADAPTER.validate_json(payload_json)
    except ValidationError as exc:
        raise ValueError(f"Invalid event record: {exc}") from exc


__all__ = [
    "AgentWaitOpenedEvent",
    "ErrorKind",
    "EventBase",
    "JobCreatedEvent",
    "JobEvent",
    "JobFailedEvent",
    "JobWarningEvent",
    "ReplyRecordedEvent",
    "RunEvent",
    "StepEvent",
    "TurnCompletedEvent",
    "TurnOutcome",
    "TurnStartedEvent",
    "TurnTerminalStatus",
    "WaitOpenedEvent",
    "WaitWithdrawnEvent",
    "parse_run_event",
]
