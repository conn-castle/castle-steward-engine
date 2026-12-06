"""Append-only, Pydantic-validated per-job JSONL run feed (stdlib + pydantic; POSIX fcntl)."""

from __future__ import annotations

import fcntl
import json
import os
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, BinaryIO, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    TypeAdapter,
    ValidationError,
)

from castle_steward_engine.waits import NonBlankStr, Wait, WaitReply
from castle_steward_engine.workflow import AgentSpec

_EVENT_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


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


class _EventBase(BaseModel):
    model_config = _EVENT_MODEL_CONFIG

    seq: StrictInt = Field(ge=1)
    ts: AwareDatetime
    job_id: UUID


class JobCreatedEvent(_EventBase):
    type: Literal["job_created"] = "job_created"
    workflow: NonBlankStr
    group: NonBlankStr
    title: NonBlankStr | None = None


class JobEvent(_EventBase):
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


class JobFailedEvent(_EventBase):
    type: Literal["job_failed"] = "job_failed"
    error: NonBlankStr


class StepEvent(_EventBase):
    type: Literal["step_started", "step_completed"]
    node: NonBlankStr


class _TurnEvent(_EventBase):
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


class _WaitOpenedBase(_EventBase):
    wait_id: NonBlankStr
    node: NonBlankStr
    wait: Wait


class WaitOpenedEvent(_WaitOpenedBase):
    type: Literal["wait_opened"] = "wait_opened"


class AgentWaitOpenedEvent(_WaitOpenedBase):
    type: Literal["agent_wait_opened"] = "agent_wait_opened"
    session_name: NonBlankStr
    agent: AgentSpec


class WaitWithdrawnEvent(_EventBase):
    type: Literal["wait_withdrawn"] = "wait_withdrawn"
    wait_id: NonBlankStr
    node: NonBlankStr


class ReplyRecordedEvent(_EventBase):
    type: Literal["reply_recorded"] = "reply_recorded"
    wait_id: NonBlankStr
    node: NonBlankStr
    reply: WaitReply


RunEvent = Annotated[
    JobCreatedEvent
    | JobEvent
    | JobFailedEvent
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
_TAIL_CHUNK_BYTES = 4096


def _parse_seq(line: bytes, path: Path) -> int:
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in event feed {path}: {exc}") from exc
    seq = raw.get("seq") if isinstance(raw, dict) else None
    if not isinstance(seq, int) or isinstance(seq, bool):
        raise ValueError(f"Event record in {path} is missing integer 'seq'")
    return seq


def _recover_tail_seq(fh: BinaryIO, path: Path) -> int:
    """Return last valid `seq`, truncating an unterminated torn final line left by a crash."""
    size = fh.seek(0, os.SEEK_END)
    if size == 0:
        return 0
    pos = size
    buf = b""
    while True:
        step = min(_TAIL_CHUNK_BYTES, pos)
        pos -= step
        fh.seek(pos)
        buf = fh.read(step) + buf
        raw_lines = buf.splitlines(keepends=True)
        non_empty = [idx for idx, line in enumerate(raw_lines) if line.strip()]
        if not non_empty:
            if pos == 0:
                return 0
            continue
        last_idx = non_empty[-1]
        last_line = raw_lines[last_idx]
        if last_line.endswith(b"\n"):
            if last_idx == 0 and pos > 0:
                continue
            return _parse_seq(last_line, path)
        # Unterminated final line (missing '\n'): find the preceding complete line, then truncate.
        if len(non_empty) >= 2:
            prev_idx = non_empty[-2]
            if prev_idx > 0 or pos == 0:
                prev_seq = _parse_seq(raw_lines[prev_idx], path)
                truncate_at = pos + sum(len(line) for line in raw_lines[:last_idx])
                fh.truncate(truncate_at)
                return prev_seq
        if pos == 0:
            fh.truncate(0)
            return 0


def append_event[E: _EventBase](
    path: Path,
    event_cls: type[E],
    *,
    job_id: UUID,
    **fields: Any,
) -> E:
    """Validate and atomically append a single event line to `path`, flushing immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_APPEND, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            with os.fdopen(fd, "r+b", closefd=False) as fh:
                seq = _recover_tail_seq(fh, path) + 1
                event = event_cls(seq=seq, ts=datetime.now(UTC), job_id=job_id, **fields)
                fh.seek(0, os.SEEK_END)
                fh.write((event.model_dump_json() + "\n").encode("utf-8"))
                fh.flush()
                return event
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _append_validated_event(
    events: list[RunEvent],
    line: bytes,
    path: Path,
    *,
    after_seq: int,
    allow_torn: bool,
) -> None:
    try:
        event = _RUN_EVENT_ADAPTER.validate_json(line)
    except ValidationError as exc:
        if allow_torn:
            return
        raise ValueError(f"Invalid event record in {path}: {exc}") from exc
    if event.seq > after_seq:
        events.append(event)


def read_events(
    path: Path,
    *,
    after_seq: int = 0,
    limit: int | None = None,
) -> list[RunEvent]:
    """Read and validate events from `path` with `seq > after_seq` (empty if file is absent)."""
    if after_seq < 0:
        raise ValueError(f"after_seq must be >= 0, got {after_seq}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    try:
        fh = path.open("rb")
    except FileNotFoundError:
        return []
    events: list[RunEvent] = []
    with fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            pending_line: tuple[bytes, bytes] | None = None
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                if pending_line is not None:
                    _append_validated_event(
                        events, pending_line[1], path, after_seq=after_seq, allow_torn=False
                    )
                    if limit is not None and len(events) >= limit:
                        pending_line = None
                        break
                pending_line = (raw_line, line)
            if pending_line is not None and (limit is None or len(events) < limit):
                _append_validated_event(
                    events,
                    pending_line[1],
                    path,
                    after_seq=after_seq,
                    allow_torn=not pending_line[0].endswith(b"\n"),
                )
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return events


__all__ = [
    "AgentWaitOpenedEvent",
    "JobCreatedEvent",
    "JobEvent",
    "JobFailedEvent",
    "ReplyRecordedEvent",
    "RunEvent",
    "StepEvent",
    "TurnCompletedEvent",
    "TurnOutcome",
    "TurnStartedEvent",
    "TurnTerminalStatus",
    "WaitOpenedEvent",
    "WaitWithdrawnEvent",
]
