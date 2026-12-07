"""Pydantic run-event schemas persisted canonically in SQLite `events` (stdlib + pydantic)."""

from __future__ import annotations

import re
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


_RESETS_AT_RE = re.compile(
    r"resets?\s+at\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))",
    re.IGNORECASE,
)


def classify_error(
    message: str, *, exc: BaseException | None = None
) -> tuple[ErrorKind, str | None]:
    """Classify a failure into a structured `ErrorKind` and optional `retry_after` timestamp."""
    lower = message.lower()
    retry_match = _RESETS_AT_RE.search(message)
    retry_after = retry_match.group(1) if retry_match else None

    if (
        "429" in lower
        or "rate_limit" in lower
        or "rate limit" in lower
        or "quota exhausted" in lower
        or "too many requests" in lower
    ):
        return ErrorKind.RATE_LIMIT, retry_after
    if (
        "credentials_unavailable" in lower
        or "missing_credentials" in lower
        or "reauth_required" in lower
        or "unauthorized" in lower
        or "authentication" in lower
        or "api error 401" in lower
        or "api error 403" in lower
    ):
        return ErrorKind.AUTH, retry_after
    exc_name = type(exc).__name__ if exc is not None else ""
    if exc_name == "IncompleteWorkError":
        return ErrorKind.INCOMPLETE, retry_after
    if "timed out" in lower or "timeout" in lower:
        return ErrorKind.TIMEOUT, retry_after
    if "cancelled" in lower or "canceled" in lower:
        return ErrorKind.CANCELLED, retry_after
    if exc_name in ("TurnFailedError", "AgentLayerError", "NoProviderConversationError"):
        return ErrorKind.AGENT_ERROR, retry_after
    return ErrorKind.WORKFLOW_ERROR, retry_after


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
    "classify_error",
    "parse_run_event",
]
