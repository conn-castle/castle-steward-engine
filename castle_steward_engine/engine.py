"""Durable workflow runner facade backed by SQLite + LangGraph public checkpointing."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphDrained
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import RunControl
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from castle_steward_engine.agent_layer import AgentLayer, AgentLayerClient
from castle_steward_engine.errors import (
    EngineError,
    JobBusyError,
    JobStateError,
    StaleWaitError,
    TurnFailedError,
    UnknownWaitError,
    WaitDetachedError,
    WorkflowNotFoundError,
)
from castle_steward_engine.events import (
    JobCreatedEvent,
    JobEvent,
    JobFailedEvent,
    JobWarningEvent,
    ReplyRecordedEvent,
    RunEvent,
    WaitWithdrawnEvent,
    parse_run_event,
)
from castle_steward_engine.graph_builder import build_state_graph
from castle_steward_engine.stats import ACTIVITY_EVENT_TYPES, JobStats, derive_job_stats
from castle_steward_engine.status import (
    ActiveTurnInfo,
    CheckResult,
    CompatibilityIssue,
    DesiredState,
    DrainReason,
    JobStatus,
    JobSummary,
    PendingWait,
    Phase,
    StartResult,
    derive_phase,
)
from castle_steward_engine.store import (
    SQLITE_BUSY_TIMEOUT_SECONDS,
    SQLITE_PRAGMAS,
    JobRecord,
    Store,
)
from castle_steward_engine.turns import (
    RunContext,
    cancel_active_turns,
    drain_reason_for_desired_state,
    error_kind_for,
)
from castle_steward_engine.waits import CodeDiff, Wait, WaitReply, parse_wait, validate_wait_reply
from castle_steward_engine.workflow import Workflow, load_workflow, load_workflows

_JSON_ADAPTER: TypeAdapter[Any] = TypeAdapter(Any)
logger = logging.getLogger(__name__)


def configure_engine_logging() -> None:
    """Attach a formatted stderr handler to `castle_steward_engine` once (no Alembic INFO noise)."""
    pkg_logger = logging.getLogger("castle_steward_engine")
    if not pkg_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        pkg_logger.addHandler(handler)
        pkg_logger.setLevel(logging.INFO)
        pkg_logger.propagate = False


class _StoreRunControl(RunControl):
    """Cooperative drain signal backed by `jobs.desired_state != 'active'` and client detach."""

    def __init__(self, store: Store, job_id: UUID, agent_layer: AgentLayerClient) -> None:
        super().__init__()
        self._store = store
        self._job_id = job_id
        self._agent_layer = agent_layer

    @property
    def drain_requested(self) -> bool:
        if self._agent_layer.is_detaching():
            return True
        if super().drain_requested:
            return True
        return self._store.get_job(self._job_id).desired_state != DesiredState.ACTIVE

    @property
    def drain_reason(self) -> str | None:
        if self._agent_layer.is_detaching():
            return DrainReason.SHUTDOWN
        desired = self._store.get_job(self._job_id).desired_state
        if desired != DesiredState.ACTIVE:
            return drain_reason_for_desired_state(desired)
        return super().drain_reason


def _decode_stored_wait(job_id: UUID, wait_id: str, raw_json: str) -> Wait:
    try:
        return parse_wait(raw_json)
    except ValidationError as exc:
        raise EngineError(f"Corrupt stored wait {wait_id!r} on job {job_id}: {exc}") from exc


def _dump_json_state(values: Any) -> dict[str, JsonValue] | None:
    if not values:
        return None
    dumped = _JSON_ADAPTER.dump_python(values, mode="json")
    return dumped if isinstance(dumped, dict) else None


def _is_complete(snapshot: StateSnapshot) -> bool:
    return snapshot.created_at is not None and not snapshot.next and not snapshot.interrupts


def open_checkpointer_conn(db_path: Path) -> sqlite3.Connection:
    """Open a dedicated SQLite connection for LangGraph's SqliteSaver."""
    conn = sqlite3.connect(
        str(db_path),
        timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
        check_same_thread=False,
        isolation_level="DEFERRED",
    )
    for pragma in SQLITE_PRAGMAS:
        conn.execute(pragma)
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
        create: bool = True,
    ) -> None:
        self.store = Store(state_dir, create=create)
        self.agent_layer: AgentLayerClient = agent_layer or AgentLayer()
        self.default_workdir = default_workdir.resolve() if default_workdir is not None else None
        self._workflows: dict[str, Workflow] = dict(workflows) if workflows is not None else {}
        self._allow_entry_points = workflows is None
        self._checkpointer_conn = open_checkpointer_conn(self.store.db_path)
        self._checkpointer = SqliteSaver(self._checkpointer_conn)
        self._graphs: dict[str, CompiledStateGraph[Any, RunContext, Any, Any]] = {}
        self._graph_lock = threading.Lock()

    def close(self) -> None:
        with self._checkpointer.lock:
            self._checkpointer_conn.close()
        self.store.close()

    def detach(self) -> None:
        """Terminate only local wait subprocesses so an in-flight `run()` drains cleanly."""
        self.agent_layer.detach()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get_workflow(self, name: str) -> Workflow:
        with self._graph_lock:
            workflow = self._workflows.get(name)
            if workflow is None:
                if not self._allow_entry_points:
                    raise WorkflowNotFoundError(f"Unknown workflow: {name!r}")
                workflow = load_workflow(name)
                self._workflows[name] = workflow
            return workflow

    def list_workflows(self) -> list[Workflow]:
        """Return installed or explicitly registered workflows sorted by name."""
        source = load_workflows() if self._allow_entry_points else self._workflows
        return [workflow for _, workflow in sorted(source.items())]

    def _get_graph(self, workflow: Workflow) -> CompiledStateGraph[Any, RunContext, Any, Any]:
        with self._graph_lock:
            graph = self._graphs.get(workflow.name)
            if graph is None:
                graph = build_state_graph(workflow, self._checkpointer)
                self._graphs[workflow.name] = graph
            return graph

    def _thread_config(self, job_id: UUID) -> dict[str, dict[str, str]]:
        return {"configurable": {"thread_id": str(job_id)}}

    def _emit(self, job_id: UUID, event_cls: type[Any], **fields: Any) -> None:
        self.store.append_event(job_id, event_cls, **fields)

    def _pending_waits(self, job_id: UUID, *, live_interrupt_ids: set[str]) -> list[PendingWait]:
        """Read pending waits canonically from SQLite `waits`."""
        pending: list[PendingWait] = []
        for row in self.store.list_waits(job_id):
            if row.answered_at is not None and row.wait_id not in live_interrupt_ids:
                continue
            pending.append(
                PendingWait(
                    wait_id=row.wait_id,
                    node=row.node,
                    session_name=row.session_name,
                    answered=row.answered_at is not None,
                    opened_at=row.opened_at,
                    wait=_decode_stored_wait(job_id, row.wait_id, row.wait_json),
                )
            )
        return pending

    def _status_from_snapshot(
        self,
        job_id: UUID,
        *,
        snapshot: StateSnapshot | None,
        running: bool,
        job: JobRecord | None = None,
    ) -> JobStatus:
        resolved_job = job if job is not None else self.store.get_job(job_id)
        active_turns = [
            ActiveTurnInfo.model_validate(turn, from_attributes=True)
            for turn in self.store.list_active_turns(job_id)
        ]
        live_interrupt_ids = (
            {pending_interrupt.id for pending_interrupt in snapshot.interrupts}
            if snapshot is not None
            else set()
        )
        pending_waits = self._pending_waits(job_id, live_interrupt_ids=live_interrupt_ids)
        phase = derive_phase(
            ended_at=resolved_job.ended_at,
            desired_state=resolved_job.desired_state,
            running=running,
            last_error=resolved_job.last_error,
            has_unanswered_waits=any(not wait.answered for wait in pending_waits),
        )
        diff: CodeDiff | None = None
        if snapshot is not None and (wf := self._workflows.get(resolved_job.workflow)) is not None:
            with suppress(ValidationError):
                diff = wf.resolve_diff(snapshot.values)
        return JobStatus(
            job_id=resolved_job.job_id,
            workflow=resolved_job.workflow,
            group=resolved_job.group_name,
            title=resolved_job.title,
            target_path=resolved_job.target_path,
            diff=diff,
            phase=phase,
            desired_state=resolved_job.desired_state,
            last_error=resolved_job.last_error,
            warning_count=self.store.count_job_warnings(job_id),
            cost_usd=self.store.sum_job_cost_usd(job_id),
            next_nodes=list(snapshot.next) if snapshot is not None else [],
            pending_waits=pending_waits,
            active_turns=active_turns,
            state=_dump_json_state(snapshot.values) if snapshot is not None else None,
            created_at=resolved_job.created_at,
            updated_at=resolved_job.updated_at,
            ended_at=resolved_job.ended_at,
        )

    def _snapshot_status(self, job_id: UUID, *, running: bool) -> JobStatus:
        job = self.store.get_job(job_id)
        workflow = self._get_workflow(job.workflow)
        snapshot: StateSnapshot | None = None
        try:
            snapshot = self._get_graph(workflow).get_state(cast(Any, self._thread_config(job_id)))
        except ValidationError as exc:
            if job.ended_at is None:
                raise
            logger.warning(
                "Ended job %s checkpoint incompatible with current schema: %s", job_id, exc
            )
        return self._status_from_snapshot(job_id, snapshot=snapshot, running=running, job=job)

    def _prune_stale_waits(self, job_id: UUID, snapshot: StateSnapshot) -> None:
        """Withdraw unanswered waits missing from the checkpoint (e.g. a rolled-back superstep)."""
        live_ids = {pending_interrupt.id for pending_interrupt in snapshot.interrupts}
        for row in self.store.list_unanswered_waits(job_id):
            if row.wait_id not in live_ids and self.store.delete_unanswered_wait(
                job_id, row.wait_id
            ):
                self._emit(job_id, WaitWithdrawnEvent, wait_id=row.wait_id, node=row.node)

    def reconcile_stale_waits(self, job_id: UUID) -> None:
        """Prune stale unanswered waits for an unlocked active job after a mid-step crash."""
        try:
            with self.store.job_lock(job_id, retry_attempts=1):
                job = self.store.get_job(job_id)
                if job.ended_at is not None or not self.store.list_unanswered_waits(job_id):
                    return
                workflow = self._get_workflow(job.workflow)
                snapshot = self._get_graph(workflow).get_state(
                    cast(Any, self._thread_config(job_id))
                )
                self._prune_stale_waits(job_id, snapshot)
        except JobBusyError:
            return

    def _resolve_job_lock_path(self, job: JobRecord, workflow: Workflow) -> str | None:
        validated = workflow.input.model_validate_json(job.input_json)
        return workflow.resolve_label(validated).lock_path

    def reconcile_missing_locks(self) -> None:
        """Backfill `lock_path` for active pre-migration jobs, isolating per-job failures."""
        for active in self.store.list_active_unlocked_jobs():
            try:
                wf = self._get_workflow(active.workflow)
                if (lock_path := self._resolve_job_lock_path(active, wf)) is not None:
                    self.store.claim_target_path(active.job_id, Path(lock_path))
            except (WorkflowNotFoundError, ValidationError) as exc:
                logger.warning("Skipping lock backfill for active job %s: %s", active.job_id, exc)
            except Exception as exc:
                error_message = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Failed to reconcile lock for active job %s: %s",
                    active.job_id,
                    error_message,
                )
                if active.last_error != error_message and not self.store.is_running(active.job_id):
                    self._emit(
                        active.job_id,
                        JobWarningEvent,
                        code="lock_reconcile_failed",
                        message=error_message,
                    )
                    self.store.set_last_error(active.job_id, error_message)

    def start(
        self,
        workflow: str,
        raw_input: BaseModel | dict[str, Any],
        *,
        job_id: UUID | None = None,
    ) -> StartResult:
        """Validate input, record a queued job in SQLite, and emit `job_created`."""
        workflow_def = self._get_workflow(workflow)
        validated = (
            raw_input
            if isinstance(raw_input, workflow_def.input)
            else workflow_def.input.model_validate(raw_input)
        )
        label = workflow_def.resolve_label(validated)
        if label.lock_path is not None:
            self.reconcile_missing_locks()
        resolved_id = job_id if job_id is not None else uuid4()
        self.store.create_job(
            resolved_id,
            workflow=workflow_def.name,
            input_json=validated.model_dump_json(),
            group=label.group,
            title=label.title,
            target_path=label.target_path,
            lock_path=label.lock_path,
        )
        self._emit(
            resolved_id,
            JobCreatedEvent,
            workflow=workflow_def.name,
            group=label.group,
            title=label.title,
        )
        return StartResult(
            job_id=resolved_id,
            workflow=workflow_def.name,
            group=label.group,
            title=label.title,
        )

    def reply(
        self,
        job_id: UUID,
        wait_id: str,
        value: WaitReply | Mapping[str, Any],
        *,
        version: str | None = None,
    ) -> None:
        """Validate and record a reply strictly against the persisted `waits` row."""
        job = self.store.get_job(job_id)
        if job.ended_at is not None:
            raise JobStateError(f"Cannot reply to ended job {job_id}")
        wait_row = self.store.get_wait(job_id, wait_id)
        if wait_row is None or wait_row.answered_at is not None:
            raise UnknownWaitError(f"Wait {wait_id!r} is not pending on job {job_id}")
        wait_spec = _decode_stored_wait(job_id, wait_id, wait_row.wait_json)
        if version is not None and wait_spec.version != version:
            raise StaleWaitError(
                f"Wait {wait_id!r} version mismatch: "
                f"expected {version!r}, current is {wait_spec.version!r}"
            )
        validated = validate_wait_reply(wait_spec, value)
        updated = self.store.record_reply(job_id, wait_id, validated.model_dump_json())
        if not updated:
            raise UnknownWaitError(f"Wait {wait_id!r} is no longer pending on job {job_id}")
        self._emit(job_id, ReplyRecordedEvent, wait_id=wait_id, node=wait_row.node, reply=validated)

    def pause(self, job_id: UUID) -> JobStatus:
        """Immediately pause `job_id`, cancelling active turns until termination is confirmed."""
        transition = self.store.transition_desired_state(
            job_id,
            DesiredState.PAUSED,
            allowed_from=(DesiredState.ACTIVE, DesiredState.PAUSED),
        )
        was_paused = transition.previous_state == DesiredState.PAUSED
        try:
            with self.store.job_lock(job_id, retry_attempts=1):
                current = self.store.get_job(job_id)
                if current.ended_at is not None or current.desired_state != DesiredState.PAUSED:
                    return self._snapshot_status(job_id, running=False)
                has_active = bool(self.store.list_active_turns(job_id))
                if has_active:
                    self._emit(job_id, JobEvent, type="job_pausing")
                    cancel_active_turns(self.store, self.agent_layer, job_id, holds_lock=True)
                current = self.store.get_job(job_id)
                if (
                    current.ended_at is None
                    and current.desired_state == DesiredState.PAUSED
                    and (not was_paused or has_active)
                ):
                    self._emit(job_id, JobEvent, type="job_paused")
                return self._snapshot_status(job_id, running=False)
        except JobBusyError:
            current = self.store.get_job(job_id)
            if (
                not was_paused
                and current.ended_at is None
                and current.desired_state == DesiredState.PAUSED
            ):
                self._emit(job_id, JobEvent, type="job_pausing")
            cancel_active_turns(self.store, self.agent_layer, job_id, holds_lock=False)
            return self.inspect(job_id)

    def resume(self, job_id: UUID) -> JobStatus:
        """Mark a paused or failed job active again, clear `last_error`, and emit `job_resumed`."""
        try:
            with self.store.job_lock(job_id, retry_attempts=1):
                transition = self.store.transition_desired_state(
                    job_id,
                    DesiredState.ACTIVE,
                    allowed_from=(DesiredState.ACTIVE, DesiredState.PAUSED),
                    clear_last_error=True,
                )
                if transition.previous_state == DesiredState.PAUSED or transition.had_error:
                    self._emit(job_id, JobEvent, type="job_resumed")
                return self._snapshot_status(job_id, running=False)
        except JobBusyError:
            current = self.store.get_job(job_id)
            if current.ended_at is not None:
                raise JobStateError(f"Job {job_id} has already ended") from None
            if current.desired_state == DesiredState.PAUSED:
                raise JobStateError(f"Cannot resume job {job_id} while it is pausing") from None
            if current.desired_state == DesiredState.ABANDONED:
                raise JobStateError(f"Cannot resume abandoned job {job_id}") from None
            return self.inspect(job_id)

    def abandon(self, job_id: UUID) -> JobStatus:
        """Terminally abandon `job_id`, cancelling active turns without deleting worktrees."""
        transition = self.store.transition_desired_state(
            job_id,
            DesiredState.ABANDONED,
            allowed_from=(DesiredState.ACTIVE, DesiredState.PAUSED, DesiredState.ABANDONED),
        )
        if transition.previous_state != DesiredState.ABANDONED:
            self._emit(job_id, JobEvent, type="job_abandon_requested")
        try:
            with self.store.job_lock(job_id, retry_attempts=1):
                return self._finalize_abandon_locked(job_id)
        except JobBusyError:
            cancel_active_turns(self.store, self.agent_layer, job_id, holds_lock=False)
            try:
                with self.store.job_lock(job_id):
                    return self._finalize_abandon_locked(job_id)
            except JobBusyError:
                return self.inspect(job_id)

    def _finalize_abandon_locked(
        self, job_id: UUID, *, snapshot: StateSnapshot | None = None
    ) -> JobStatus:
        cancel_active_turns(self.store, self.agent_layer, job_id, holds_lock=True)
        end_result = self.store.mark_ended(
            job_id, expected_desired_states=(DesiredState.ABANDONED,)
        )
        if end_result.newly_ended:
            self._emit(job_id, JobEvent, type="job_abandoned")
        if snapshot is not None:
            return self._status_from_snapshot(job_id, snapshot=snapshot, running=False)
        return self._snapshot_status(job_id, running=False)

    def _mark_completed_locked(self, job_id: UUID, snapshot: StateSnapshot) -> JobStatus:
        end_result = self.store.mark_ended(
            job_id, expected_desired_states=(DesiredState.ACTIVE, DesiredState.PAUSED)
        )
        if end_result.newly_ended:
            self._emit(job_id, JobEvent, type="job_completed")
        elif (
            end_result.ended_at is None
            and self.store.get_job(job_id).desired_state == DesiredState.ABANDONED
        ):
            return self._finalize_abandon_locked(job_id, snapshot=snapshot)
        return self._status_from_snapshot(job_id, snapshot=snapshot, running=False)

    def _plan_run(
        self, job: JobRecord, workflow: Workflow, snapshot: StateSnapshot
    ) -> tuple[bool, Any]:
        if snapshot.created_at is None:
            return True, workflow.initial_state(json.loads(job.input_json))
        if snapshot.interrupts:
            answered = self.store.get_replies(
                job.job_id, [pending_interrupt.id for pending_interrupt in snapshot.interrupts]
            )
            if answered:
                return True, Command(
                    resume={wait_id: json.loads(raw) for wait_id, raw in answered.items()}
                )
            if self.store.list_active_turns(job.job_id):
                return True, None
            return False, None
        if not snapshot.next:
            return False, None
        return True, None

    def _finish_run_locked(
        self,
        job_id: UUID,
        graph: CompiledStateGraph[Any, RunContext, Any, Any],
        config: Any,
        *,
        drain_reason: str | None,
    ) -> JobStatus:
        post_snapshot = graph.get_state(config)
        self._prune_stale_waits(job_id, post_snapshot)
        if drain_reason == DrainReason.SHUTDOWN:
            self._emit(job_id, JobEvent, type="job_queued")
            return self._status_from_snapshot(job_id, snapshot=post_snapshot, running=False)

        post_job = self.store.get_job(job_id)
        try:
            if post_job.desired_state == DesiredState.ABANDONED:
                return self._finalize_abandon_locked(job_id, snapshot=post_snapshot)
            if post_job.desired_state == DesiredState.PAUSED:
                cancel_active_turns(self.store, self.agent_layer, job_id, holds_lock=True)
            if _is_complete(post_snapshot):
                return self._mark_completed_locked(job_id, post_snapshot)
        except WaitDetachedError:
            self._emit(job_id, JobEvent, type="job_queued")
            return self._status_from_snapshot(job_id, snapshot=post_snapshot, running=False)

        status = self._status_from_snapshot(job_id, snapshot=post_snapshot, running=False)
        if status.phase == Phase.PAUSED:
            self._emit(job_id, JobEvent, type="job_paused")
        elif status.phase == Phase.WAITING:
            self._emit(job_id, JobEvent, type="job_waiting")
        else:
            self._emit(job_id, JobEvent, type="job_queued")
        return status

    def _record_run_failure(
        self,
        job_id: UUID,
        graph: CompiledStateGraph[Any, RunContext, Any, Any],
        config: Any,
        exc: Exception,
    ) -> None:
        error_message = f"{type(exc).__name__}: {exc}"
        error_kind = error_kind_for(exc)
        provider: str | None = None
        al_invocation_id: str | None = None
        if isinstance(exc, TurnFailedError):
            provider = exc.provider
            al_invocation_id = exc.al_invocation_id
            if exc.error_kind is not None:
                error_kind = exc.error_kind
        logger.error(
            "Job %s failed [%s] provider=%s invocation=%s: %s",
            job_id,
            error_kind.value,
            provider or "-",
            al_invocation_id or "-",
            error_message,
        )
        self.store.set_last_error(job_id, error_message)
        try:
            self._prune_stale_waits(job_id, graph.get_state(config))
        except Exception as prune_exc:
            exc.add_note(f"Failed to prune stale waits after error: {prune_exc}")
        try:
            self._emit(
                job_id,
                JobFailedEvent,
                error=error_message,
                error_kind=error_kind,
                provider=provider,
                al_invocation_id=al_invocation_id,
            )
        except Exception as emit_exc:
            exc.add_note(f"Failed to append JobFailedEvent: {emit_exc}")

    def _require_runnable(self, job_id: UUID) -> JobRecord:
        job = self.store.get_job(job_id)
        if job.desired_state != DesiredState.ACTIVE:
            raise JobStateError(
                f"Cannot run job {job_id}: desired_state is {str(job.desired_state)!r} "
                "(call resume first)"
            )
        return job

    def run(self, job_id: UUID) -> JobStatus:
        """Start or resume an active job until completion, wait, pause, detach, or error."""
        job = self._require_runnable(job_id)
        if job.ended_at is not None:
            return self._snapshot_status(job_id, running=False)
        workflow = self._get_workflow(job.workflow)
        graph = self._get_graph(workflow)
        config = cast(Any, self._thread_config(job_id))

        with self.store.job_lock(job_id):
            job = self._require_runnable(job_id)
            if job.ended_at is not None:
                return self._snapshot_status(job_id, running=False)

            snapshot = graph.get_state(config)
            should_invoke, graph_input = self._plan_run(job, workflow, snapshot)
            if not should_invoke:
                self._prune_stale_waits(job_id, snapshot)
                if _is_complete(snapshot):
                    return self._mark_completed_locked(job_id, snapshot)
                return self._status_from_snapshot(job_id, snapshot=snapshot, running=False)

            self.store.set_last_error(job_id, None)
            context = RunContext(
                store=self.store,
                agent_layer=self.agent_layer,
                default_workdir=self.default_workdir,
                workflow=workflow,
                job_id=job_id,
                artifacts_dir=self.store.artifacts_dir(job_id),
            )
            control = _StoreRunControl(self.store, job_id, self.agent_layer)
            drain_reason: str | None = None
            try:
                if job.lock_path is None and (
                    expected_lock := self._resolve_job_lock_path(job, workflow)
                ):
                    self.store.claim_target_path(job_id, Path(expected_lock))
                self._emit(job_id, JobEvent, type="job_started")
                graph.invoke(
                    graph_input, config, context=context, durability="sync", control=control
                )
            except GraphDrained as exc:
                drain_reason = exc.reason
            except Exception as exc:
                self._record_run_failure(job_id, graph, config, exc)
                raise
            return self._finish_run_locked(job_id, graph, config, drain_reason=drain_reason)

    def events(
        self,
        job_id: UUID,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[RunEvent]:
        """Read validated append-only run events for `job_id` with `seq > after_seq`."""
        self.store.get_job(job_id)
        rows = self.store.list_job_events(job_id, after_seq=after_seq, limit=limit)
        return [parse_run_event(row.payload_json) for row in rows]

    def inspect(self, job_id: UUID) -> JobStatus:
        """Non-blocking snapshot of job phase, pending waits, active turns, and state."""
        return self._snapshot_status(job_id, running=self.store.is_running(job_id))

    def resolve_job_diff(self, job_id: UUID) -> CodeDiff | None:
        """Resolve the view-only `CodeDiff` target for `job_id`, or None if unavailable."""
        job = self.store.get_job(job_id)
        workflow = self._get_workflow(job.workflow)
        try:
            snapshot = self._get_graph(workflow).get_state(cast(Any, self._thread_config(job_id)))
            return workflow.resolve_diff(snapshot.values)
        except ValidationError as exc:
            if job.ended_at is None:
                raise
            logger.warning(
                "Ended job %s diff unavailable due to incompatible schema: %s", job_id, exc
            )
            return None

    def _workflow_stats(self, job: JobSummary) -> dict[str, JsonValue] | None:
        try:
            workflow = self._get_workflow(job.workflow)
            if workflow.stats is None:
                return None
            snapshot = self._get_graph(workflow).get_state(
                cast(Any, self._thread_config(job.job_id))
            )
            return workflow.resolve_stats(snapshot.values)
        except ValidationError as exc:
            if job.ended_at is None:
                raise
            logger.warning("Ended job %s workflow stats unavailable: %s", job.job_id, exc)
            return None
        except WorkflowNotFoundError as exc:
            logger.warning("Job %s workflow stats unavailable: %s", job.job_id, exc)
            return None

    def stats(
        self,
        *,
        group: str | None = None,
        workflow: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[JobStats]:
        """Derive statistics rows, newest first, for jobs created in `[since, until)`."""
        now = datetime.now(UTC)
        return [
            derive_job_stats(
                job,
                (
                    parse_run_event(e.payload_json)
                    for e in self.store.list_job_events(job.job_id, types=ACTIVITY_EVENT_TYPES)
                ),
                now=now,
                workflow_stats=self._workflow_stats(job),
            )
            for job in self.store.list_jobs(
                group=group, workflow=workflow, since=since, until=until
            )
        ]

    def check_active_jobs(self) -> CheckResult:
        """Verify every active job's checkpoint loads cleanly against the current workflow code."""
        active_jobs = self.store.list_active_jobs()
        issues: list[CompatibilityIssue] = []
        for job in active_jobs:
            try:
                workflow = self._get_workflow(job.workflow)
                workflow.input.model_validate_json(job.input_json)
                graph = self._get_graph(workflow)
                config = cast(Any, self._thread_config(job.job_id))
                missing_nodes: set[str] = set()
                for wait_row in self.store.list_unanswered_waits(job.job_id):
                    parse_wait(wait_row.wait_json)
                    if wait_row.node not in workflow.graph.nodes:
                        missing_nodes.add(wait_row.node)
                # Use the graph's allowlisted checkpointer so strict msgpack deserializes cleanly.
                saved = graph._state_checkpointer(config).get_tuple(config)
                stale_fields: list[str] = []
                if saved is not None:
                    snapshot = graph.get_state(config)
                    workflow.state.model_validate(snapshot.values)
                    values = saved.checkpoint.get("channel_values", {})
                    pending = {
                        key.removeprefix("branch:to:")
                        for key in values
                        if key.startswith("branch:to:")
                    }
                    pending |= {
                        node
                        for send in values.get("__pregel_tasks", ())
                        if isinstance(node := getattr(send, "node", None), str)
                    }
                    missing_nodes |= pending - set(workflow.graph.nodes)
                    stale_fields = sorted(
                        {key for key in values if not key.startswith(("__", "branch:"))}
                        - set(workflow.state.model_fields)
                    )
                if missing_nodes:
                    issues.append(
                        CompatibilityIssue(
                            job_id=job.job_id,
                            workflow=job.workflow,
                            reason=f"Missing node(s) in workflow graph: {sorted(missing_nodes)}",
                        )
                    )
                if stale_fields:
                    issues.append(
                        CompatibilityIssue(
                            job_id=job.job_id,
                            workflow=job.workflow,
                            reason=f"Stale state field(s) missing from model: {stale_fields}",
                        )
                    )
            except Exception as exc:
                issues.append(
                    CompatibilityIssue(
                        job_id=job.job_id,
                        workflow=job.workflow,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                )
        return CheckResult(ok=not issues, checked=len(active_jobs), issues=issues)
