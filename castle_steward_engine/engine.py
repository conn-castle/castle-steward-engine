"""Durable workflow runner facade backed by SQLite + LangGraph checkpointing."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast
from uuid import UUID, uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import RunControl
from langgraph.types import Command, Interrupt
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from castle_steward_engine.agent_layer import AgentLayer, AgentLayerClient
from castle_steward_engine.errors import (
    EngineError,
    StaleWaitError,
    UnknownWaitError,
    WorkflowVersionMismatchError,
)
from castle_steward_engine.events import (
    JobEvent,
    JobFailedEvent,
    ReplyRecordedEvent,
    RunEvent,
    append_event,
    read_events,
)
from castle_steward_engine.graph_builder import build_state_graph
from castle_steward_engine.status import (
    ActiveTurnInfo,
    JobStatus,
    PendingWait,
    Phase,
    derive_phase,
)
from castle_steward_engine.store import SQLITE_BUSY_TIMEOUT_SECONDS, Store
from castle_steward_engine.turns import RunContext
from castle_steward_engine.waits import NonBlankStr, Wait, WaitReply, validate_wait_reply
from castle_steward_engine.workflow import AgentNode, WaitNode, Workflow, load_workflow

_RUN_END_EVENTS: dict[Phase, Literal["job_completed", "job_stopped", "job_paused"]] = {
    "completed": "job_completed",
    "stopped": "job_stopped",
    "paused": "job_paused",
}
_JSON_ADAPTER: TypeAdapter[Any] = TypeAdapter(Any)


class _StoreRunControl(RunControl):
    """Cooperative drain signal backed by `jobs.stop_seq > jobs.ack_seq` in SQLite."""

    def __init__(self, store: Store, job_id: UUID) -> None:
        super().__init__()
        self._store = store
        self._job_id = job_id

    @property
    def drain_requested(self) -> bool:
        return super().drain_requested or self._store.is_stop_pending(self._job_id)

    @property
    def drain_reason(self) -> str | None:
        if self._store.is_stop_pending(self._job_id):
            return "stop_requested"
        return super().drain_reason


class _InterruptPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    node: NonBlankStr
    wait: Wait


def _parse_pending_wait(pending_interrupt: Interrupt, *, answered: bool) -> PendingWait:
    try:
        payload = _InterruptPayload.model_validate(pending_interrupt.value)
        return PendingWait(
            wait_id=pending_interrupt.id,
            node=payload.node,
            answered=answered,
            wait=payload.wait,
        )
    except ValidationError as exc:
        raise EngineError(
            f"Malformed interrupt payload for wait {pending_interrupt.id!r}: {exc}"
        ) from exc


def _dump_json_state(values: Any) -> dict[str, JsonValue] | None:
    if not values:
        return None
    dumped = _JSON_ADAPTER.dump_python(values, mode="json")
    return dumped if isinstance(dumped, dict) else None


def open_checkpointer_conn(db_path: Path) -> sqlite3.Connection:
    """Open a dedicated SQLite connection for LangGraph's SqliteSaver."""
    conn = sqlite3.connect(
        str(db_path),
        timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
        check_same_thread=False,
        isolation_level="DEFERRED",
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


class Engine:
    """Durable workflow runner backed by SQLite + LangGraph checkpointing."""

    def __init__(
        self,
        *,
        state_dir: Path | None = None,
        agent_layer: AgentLayerClient | None = None,
        workflows: dict[str, Workflow] | None = None,
        default_workdir: Path | None = None,
    ) -> None:
        self.store = Store(state_dir)
        self.agent_layer: AgentLayerClient = agent_layer or AgentLayer()
        self.default_workdir = default_workdir.resolve() if default_workdir is not None else None
        self._workflows: dict[str, Workflow] = dict(workflows) if workflows is not None else {}
        self._allow_entry_points = workflows is None
        self._checkpointer_conn = open_checkpointer_conn(self.store.db_path)
        self._checkpointer = SqliteSaver(self._checkpointer_conn)
        self._graphs: dict[str, CompiledStateGraph[Any, RunContext, Any, Any]] = {}

    def close(self) -> None:
        self._checkpointer_conn.close()
        self.store.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get_workflow(self, name: str) -> Workflow:
        workflow = self._workflows.get(name)
        if workflow is None:
            if not self._allow_entry_points:
                raise KeyError(f"Unknown workflow: {name!r}")
            workflow = load_workflow(name)
            self._workflows[name] = workflow
        return workflow

    def _get_graph(self, workflow: Workflow) -> CompiledStateGraph[Any, RunContext, Any, Any]:
        graph = self._graphs.get(workflow.name)
        if graph is None:
            graph = build_state_graph(workflow, self._checkpointer)
            self._graphs[workflow.name] = graph
        return graph

    def _thread_config(self, job_id: UUID) -> dict[str, dict[str, str]]:
        return {"configurable": {"thread_id": str(job_id)}}

    def _emit(self, job_id: UUID, event_cls: type[Any], **fields: Any) -> None:
        append_event(self.store.events_path(job_id), event_cls, job_id=job_id, **fields)

    def _snapshot_status(self, job_id: UUID, *, running: bool) -> JobStatus:
        job = self.store.get_job(job_id)
        workflow = self._get_workflow(job.workflow)
        snapshot = self._get_graph(workflow).get_state(cast(Any, self._thread_config(job_id)))
        active_turns = [
            ActiveTurnInfo.model_validate(turn, from_attributes=True)
            for turn in self.store.list_active_turns(job_id)
        ]
        answered_ids = set(
            self.store.get_replies(
                job_id, [pending_interrupt.id for pending_interrupt in snapshot.interrupts]
            ).keys()
        )
        pending_waits = [
            _parse_pending_wait(pending_interrupt, answered=pending_interrupt.id in answered_ids)
            for pending_interrupt in snapshot.interrupts
        ]
        phase = derive_phase(
            running=running,
            stop_pending=job.stop_pending,
            last_error=job.last_error,
            has_checkpoint=snapshot.created_at is not None,
            has_next=bool(snapshot.next),
            has_interrupts=bool(snapshot.interrupts),
        )
        return JobStatus(
            job_id=job.job_id,
            workflow=job.workflow,
            workflow_version=job.workflow_version,
            phase=phase,
            last_error=job.last_error,
            next_nodes=list(snapshot.next),
            pending_waits=pending_waits,
            active_turns=active_turns,
            state=_dump_json_state(snapshot.values),
        )

    def start(self, workflow: str, raw_input: BaseModel | dict[str, Any]) -> UUID:
        """Validate input and record a pending job without executing it."""
        workflow_def = self._get_workflow(workflow)
        validated = (
            raw_input
            if isinstance(raw_input, workflow_def.input)
            else workflow_def.input.model_validate(raw_input)
        )
        job_id = uuid4()
        self.store.create_job(
            job_id,
            workflow=workflow_def.name,
            workflow_version=workflow_def.version,
            input_json=validated.model_dump_json(),
        )
        return job_id

    def reply(
        self,
        job_id: UUID,
        wait_id: str,
        value: WaitReply | Mapping[str, Any],
        *,
        version: str | None = None,
    ) -> None:
        """Validate and record a reply for a currently pending wait/ask interrupt."""
        job = self.store.get_job(job_id)
        workflow = self._get_workflow(job.workflow)
        if workflow.version != job.workflow_version:
            raise WorkflowVersionMismatchError(
                f"Job {job_id} was created with {workflow.name}@{job.workflow_version}, "
                f"cannot reply with {workflow.name}@{workflow.version}"
            )
        snapshot = self._get_graph(workflow).get_state(cast(Any, self._thread_config(job_id)))

        target = next(
            (
                pending_interrupt
                for pending_interrupt in snapshot.interrupts
                if pending_interrupt.id == wait_id
            ),
            None,
        )
        if target is None:
            raise UnknownWaitError(f"Wait {wait_id!r} is not pending on job {job_id}")

        pending = _parse_pending_wait(target, answered=False)
        if pending.node not in workflow.graph.nodes:
            raise EngineError(f"Interrupt {wait_id!r} references unknown node {pending.node!r}")
        if version is not None and pending.wait.version != version:
            raise StaleWaitError(
                f"Wait {wait_id!r} version mismatch: "
                f"expected {version!r}, current is {pending.wait.version!r}"
            )

        node = workflow.graph.nodes[pending.node]
        if not isinstance(node, (WaitNode, AgentNode)):
            raise EngineError(f"Node {pending.node!r} does not accept replies")

        validated = validate_wait_reply(pending.wait, value)
        self.store.record_reply(job_id, wait_id, validated.model_dump_json())
        self._emit(job_id, ReplyRecordedEvent, wait_id=wait_id, node=pending.node, reply=validated)

    def stop(self, job_id: UUID) -> None:
        """Request cooperative stop for `job_id`."""
        self.store.request_stop(job_id)

    def run(self, job_id: UUID) -> JobStatus:
        """Start or resume a job until completion, pause, cooperative stop, or error."""
        job = self.store.get_job(job_id)
        workflow = self._get_workflow(job.workflow)
        if workflow.version != job.workflow_version:
            raise WorkflowVersionMismatchError(
                f"Job {job_id} was created with {workflow.name}@{job.workflow_version}, "
                f"cannot run with {workflow.name}@{workflow.version}"
            )
        graph = self._get_graph(workflow)
        config = cast(Any, self._thread_config(job_id))

        with self.store.job_lock(job_id):
            snapshot = graph.get_state(config)
            graph_input: Any = None
            should_invoke = True
            if snapshot.created_at is None:
                graph_input = workflow.initial_state(json.loads(job.input_json))
            elif snapshot.interrupts:
                answered = self.store.get_replies(
                    job_id, [pending_interrupt.id for pending_interrupt in snapshot.interrupts]
                )
                if not answered:
                    should_invoke = False
                else:
                    graph_input = Command(
                        resume={wait_id: json.loads(raw) for wait_id, raw in answered.items()}
                    )
            elif not snapshot.next:
                should_invoke = False

            if should_invoke:
                self.store.ack_stop(job_id)
                self.store.set_last_error(job_id, None)
                self._emit(job_id, JobEvent, type="job_started")
                context = RunContext(
                    store=self.store,
                    agent_layer=self.agent_layer,
                    default_workdir=self.default_workdir,
                    workflow=workflow,
                    job_id=job_id,
                    artifacts_dir=self.store.artifacts_dir(job_id),
                    existing_wait_ids=frozenset(
                        pending_interrupt.id for pending_interrupt in snapshot.interrupts
                    ),
                )
                control = _StoreRunControl(self.store, job_id)
                try:
                    graph.invoke(
                        graph_input, config, context=context, durability="sync", control=control
                    )
                except GraphDrained:
                    pass
                except Exception as exc:
                    error_message = f"{type(exc).__name__}: {exc}"
                    self.store.set_last_error(job_id, error_message)
                    try:
                        self._emit(job_id, JobFailedEvent, error=error_message)
                    except Exception as emit_exc:
                        exc.add_note(f"Failed to append JobFailedEvent: {emit_exc}")
                    raise
                status = self._snapshot_status(job_id, running=False)
                if (end_type := _RUN_END_EVENTS.get(status.phase)) is not None:
                    self._emit(job_id, JobEvent, type=end_type)
                return status

            return self._snapshot_status(job_id, running=False)

    def events(
        self,
        job_id: UUID,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[RunEvent]:
        """Read validated append-only run events for `job_id` with `seq > after_seq`."""
        self.store.get_job(job_id)
        return read_events(self.store.events_path(job_id), after_seq=after_seq, limit=limit)

    def inspect(self, job_id: UUID) -> JobStatus:
        """Non-blocking snapshot of job phase, pending waits, active turns, and state."""
        return self._snapshot_status(job_id, running=self.store.is_running(job_id))
