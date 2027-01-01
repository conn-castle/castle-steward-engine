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
    model_validator,
)

from castle_steward_engine.errors import ErrorKind, TurnTerminalStatus
from castle_steward_engine.sdk.providers import AgentSpec
from castle_steward_engine.sdk.waits import DetailSection, NonBlankStr, Wait, WaitLinks, WaitReply

# Historical records are replayed as stored and can omit fields with defaults.
_EVENT_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class CostKind(StrEnum):
    PROVIDER_REPORTED = "provider_reported"
    ESTIMATED_API_EQUIVALENT = "estimated_api_equivalent"


class TurnUsage(BaseModel):
    """Normalized per-turn token usage and USD cost."""

    model_config = _EVENT_MODEL_CONFIG

    model: NonBlankStr
    input_tokens: StrictInt = Field(ge=0)
    output_tokens: StrictInt = Field(ge=0)
    cached_input_tokens: StrictInt | None = Field(default=None, ge=0)
    cache_creation_tokens: StrictInt | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    cost_kind: CostKind | None = None

    @model_validator(mode="after")
    def _check_cost_pair(self) -> TurnUsage:
        if (self.cost_usd is None) != (self.cost_kind is None):
            raise ValueError("cost_usd and cost_kind must either both be set or both be None")
        return self


class SummaryItem(BaseModel):
    model_config = _EVENT_MODEL_CONFIG

    id: NonBlankStr
    title: NonBlankStr  # Inline Markdown
    body: NonBlankStr  # Markdown shown on expansion


class SummaryGroup(BaseModel):
    model_config = _EVENT_MODEL_CONFIG

    label: NonBlankStr
    items: tuple[SummaryItem, ...]


class NodeSummary(BaseModel):
    """What a node did, recorded on its completion event. Text fields are Markdown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr | None = None  # Short inline headline
    body: NonBlankStr | None = None  # Prose shown below the headline
    details: DetailSection | None = None
    groups: tuple[SummaryGroup, ...] = ()
    links: WaitLinks = ()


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
    spawn_node: NonBlankStr | None = None
    group: NonBlankStr
    title: NonBlankStr | None = None


class JobTitleChangedEvent(EventBase):
    type: Literal["job_title_changed"] = "job_title_changed"
    title: NonBlankStr


class JobEvent(EventBase):
    """Lifecycle milestone emitted by `Engine` (including `job_started` on resumes)."""

    type: Literal[
        "job_started",
        "job_queued",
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
    summary: NodeSummary | None = None  # `step_completed` only


class _TurnEvent(EventBase):
    node: NonBlankStr
    session_name: NonBlankStr
    turn_key: NonBlankStr
    turn_index: StrictInt = Field(ge=0)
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
    al_invocation_id: NonBlankStr | None = None
    usage: TurnUsage | None = None
    summary: NodeSummary | None = None  # Submissions only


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


type RunEvent = Annotated[
    JobCreatedEvent
    | JobTitleChangedEvent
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
    """Deserialize a stored JSON-encoded `RunEvent` record (ignoring unknown fields)."""
    try:
        return _RUN_EVENT_ADAPTER.validate_json(
            payload_json, extra="ignore", context={"stored": True}
        )
    except ValidationError as exc:
        raise ValueError(f"Invalid event record: {exc}") from exc


__all__ = [
    "AgentWaitOpenedEvent",
    "CostKind",
    "ErrorKind",
    "EventBase",
    "JobCreatedEvent",
    "JobEvent",
    "JobFailedEvent",
    "JobTitleChangedEvent",
    "JobWarningEvent",
    "NodeSummary",
    "ReplyRecordedEvent",
    "RunEvent",
    "StepEvent",
    "SummaryGroup",
    "SummaryItem",
    "TurnCompletedEvent",
    "TurnOutcome",
    "TurnStartedEvent",
    "TurnTerminalStatus",
    "TurnUsage",
    "WaitOpenedEvent",
    "WaitWithdrawnEvent",
    "parse_run_event",
]
