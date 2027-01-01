"""Durable workflow runner facade backed by SQLite + LangGraph public checkpointing."""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from typing import Any, Unpack, cast
from uuid import UUID, uuid4

from langgraph.errors import GraphDrained
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import RunControl
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from castle_steward_engine.agent_layer import AgentLayer, AgentLayerClient, StartAgentLayerAdapter
from castle_steward_engine.db import utc_now
from castle_steward_engine.errors import (
    EngineError,
    JobBusyError,
    JobNotFoundError,
    JobStateError,
    NoProviderConversationError,
    StaleWaitError,
    StartRejectedError,
    TurnFailedError,
    UnknownWaitError,
    WaitDetachedError,
    WorkflowNotFoundError,
)
from castle_steward_engine.runtime.checkpoints import CheckpointAdapter
from castle_steward_engine.runtime.compile import build_state_graph
from castle_steward_engine.runtime.context import RunContext
from castle_steward_engine.runtime.turns import (
    cancel_active_turns,
    cancel_untracked_reservation,
    drain_reason_for_desired_state,
    error_kind_for,
    reserve_fresh_retry_turn,
)
from castle_steward_engine.sdk.events import (
    JobEvent,
    JobFailedEvent,
    RunEvent,
    WaitWithdrawnEvent,
    parse_run_event,
)
from castle_steward_engine.sdk.job import StartInfo
from castle_steward_engine.sdk.waits import (
    CodeDiff,
    Wait,
    WaitReply,
    parse_wait,
    validate_wait_reply,
)
from castle_steward_engine.sdk.workflow import Workflow, load_workflow, load_workflows
from castle_steward_engine.stats import (
    ACTIVITY_EVENT_TYPES,
    FINAL_EVENT_TYPES,
    JobStats,
    PhaseStats,
    StatsSummary,
    derive_job_activity,
)
from castle_steward_engine.status import (
    ActiveTurnInfo,
    CheckpointSummary,
    CheckResult,
    CompatibilityIssue,
    DesiredState,
    DrainReason,
    JobActivity,
    JobFilters,
    JobSort,
    JobStatus,
    JobSummary,
    PendingWait,
    Phase,
    RunResult,
    StartResult,
    derive_phase,
    parse_checkpoint_summary,
)
from castle_steward_engine.store import (
    JobRecord,
    Store,
    WaitRecord,
    validate_job_replyable,
)

_JSON_ADAPTER: TypeAdapter[Any] = TypeAdapter(Any)
_STATS_BATCH_SIZE = 200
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


def _decode_checkpoint_summary(job: JobRecord) -> CheckpointSummary | None:
    if job.checkpoint_summary_json is None:
        return None
    try:
        return parse_checkpoint_summary(job.checkpoint_summary_json)
    except ValidationError as exc:
        raise EngineError(f"Corrupt checkpoint summary on job {job.job_id}: {exc}") from exc


def _summarize_values(
    workflow: Workflow,
    values: Any,
    *,
    next_nodes: Sequence[str],
    live_wait_ids: Sequence[str],
    job_id: UUID,
) -> CheckpointSummary:
    diff: CodeDiff | None = None
    try:
        diff = workflow.resolve_diff(values)
    except Exception:
        logger.exception("Job %s diff omitted from checkpoint summary", job_id)
    workflow_stats: dict[str, JsonValue] | None = None
    try:
        workflow_stats = workflow.resolve_stats(values)
    except Exception:
        logger.exception("Job %s workflow stats omitted from checkpoint summary", job_id)
    return CheckpointSummary(
        next_nodes=list(next_nodes),
        live_wait_ids=list(live_wait_ids),
        diff=diff,
        workflow_stats=workflow_stats,
    )


def _summarize_checkpoint(
    workflow: Workflow, snapshot: StateSnapshot, *, job_id: UUID
) -> CheckpointSummary:
    return _summarize_values(
        workflow,
        snapshot.values,
        next_nodes=snapshot.next,
        live_wait_ids=[pending_interrupt.id for pending_interrupt in snapshot.interrupts],
        job_id=job_id,
    )


def _chunk_needs_live_snapshot(chunk: Mapping[str, Any]) -> bool:
    return any(
        task.get("error") or any(intr.get("id") for intr in task.get("interrupts") or ())
        for task in chunk.get("tasks") or ()
    )


def _to_run_result(status: JobStatus, state: dict[str, JsonValue] | None) -> RunResult:
    return RunResult.model_validate({**dict(status), "state": state})


def _dump_json_state(values: Any) -> dict[str, JsonValue] | None:
    if not values:
        return None
    dumped = _JSON_ADAPTER.dump_python(values, mode="json")
    return dumped if isinstance(dumped, dict) else None


def _is_complete(snapshot: StateSnapshot) -> bool:
    return snapshot.created_at is not None and not snapshot.next and not snapshot.interrupts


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
        installed_version: str | None = None,
    ) -> None:
        self.store = Store(state_dir, create=create)
        self.list_jobs = self.store.list_jobs
        self.agent_layer: AgentLayerClient = agent_layer or AgentLayer()
        self.default_workdir = default_workdir.resolve() if default_workdir is not None else None
        self._installed_version = installed_version
        self._workflows: dict[str, Workflow] = dict(workflows) if workflows is not None else {}
        self._allow_entry_points = workflows is None
        self._checkpoints = CheckpointAdapter(self.store.db_path)
        self._graphs: dict[str, CompiledStateGraph[Any, RunContext, Any, Any]] = {}
        self._graph_lock = threading.Lock()

    def owns_job_checkpoint(self, job: JobRecord) -> bool:
        """True iff this engine version may deserialize `job`'s LangGraph checkpoint."""
        return job.engine_version is None or job.engine_version == self._installed_version

    def close(self) -> None:
        self._checkpoints.close()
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
                graph = build_state_graph(workflow, self._checkpoints.saver)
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

    def _status_from_summary(
        self,
        job: JobRecord,
        *,
        running: bool,
        summary: CheckpointSummary | None,
    ) -> JobStatus:
        job_id = job.job_id
        active_turns = [
            ActiveTurnInfo.model_validate(turn, from_attributes=True)
            for turn in self.store.list_active_turns(job_id)
        ]
        live_interrupt_ids = set(summary.live_wait_ids) if summary is not None else set()
        pending_waits = self._pending_waits(job_id, live_interrupt_ids=live_interrupt_ids)
        phase = derive_phase(
            ended_at=job.ended_at,
            desired_state=job.desired_state,
            running=running,
            last_error=job.last_error,
            has_unanswered_waits=any(not wait.answered for wait in pending_waits),
        )
        return JobStatus(
            input=json.loads(job.input_json),
            job_id=job_id,
            workflow=job.workflow,
            group=job.group_name,
            title=job.title,
            parent_job_id=job.parent_job_id,
            target_path=job.target_path,
            diff=summary.diff if summary is not None else None,
            phase=phase,
            desired_state=job.desired_state,
            last_error=job.last_error,
            warning_count=self.store.count_job_warnings(job_id),
            workflow_stats=summary.workflow_stats if summary else None,
            cost_usd=self.store.sum_job_cost_usd(job_id),
            next_nodes=list(summary.next_nodes) if summary is not None else [],
            pending_waits=pending_waits,
            active_turns=active_turns,
            created_at=job.created_at,
            updated_at=job.updated_at,
            ended_at=job.ended_at,
        )

    def _snapshot_status(self, job_id: UUID, *, running: bool) -> JobStatus:
        job = self.store.get_job(job_id)
        return self._status_from_summary(
            job, running=running, summary=_decode_checkpoint_summary(job)
        )

    def _save_streamed_summary(
        self,
        job_id: UUID,
        workflow: Workflow,
        graph: CompiledStateGraph[Any, RunContext, Any, Any],
        config: Any,
        chunk: Mapping[str, Any],
    ) -> None:
        next_nodes = list(chunk.get("next") or ())
        if next_nodes == ["__start__"]:
            return
        try:
            # `stream_mode="checkpoints"` reports step-record interrupts (`live=False`), which
            # include completed parallel tasks with empty `{}` updates and omit interrupts on
            # errored tasks. Re-read the live snapshot whenever a chunk has interrupts or errors.
            if _chunk_needs_live_snapshot(chunk):
                summary = _summarize_checkpoint(workflow, graph.get_state(config), job_id=job_id)
            else:
                summary = _summarize_values(
                    workflow,
                    chunk.get("values"),
                    next_nodes=next_nodes,
                    live_wait_ids=(),
                    job_id=job_id,
                )
            self.store.save_checkpoint_summary(job_id, summary)
        except Exception:
            logger.exception("Job %s mid-run checkpoint summary refresh failed", job_id)

    def _persist_checkpoint_state(
        self, job_id: UUID, workflow: Workflow, snapshot: StateSnapshot
    ) -> None:
        self.store.release_completed_step(job_id, [t.id for t in snapshot.tasks])
        self._prune_stale_waits(job_id, snapshot)
        summary = _summarize_checkpoint(workflow, snapshot, job_id=job_id)
        self.store.save_checkpoint_summary(job_id, summary)
        self.store.sync_evaluations(job_id, workflow.resolve_evaluations(snapshot.values))

    def _prune_stale_waits(self, job_id: UUID, snapshot: StateSnapshot) -> None:
        """Withdraw unanswered waits missing from the checkpoint (e.g. a rolled-back superstep)."""
        live_ids = {pending_interrupt.id for pending_interrupt in snapshot.interrupts}
        for row in self.store.list_unanswered_waits(job_id):
            if row.wait_id not in live_ids and self.store.delete_unanswered_wait(
                job_id, row.wait_id
            ):
                self._emit(job_id, WaitWithdrawnEvent, wait_id=row.wait_id, node=row.node)

    def read_checkpoint_state(self, job_id: UUID) -> dict[str, JsonValue] | None:
        """Load raw checkpoint state JSON for an owned job."""
        job = self.store.get_job(job_id)
        if not self.owns_job_checkpoint(job):
            raise EngineError(
                f"Cannot read checkpoint state for job {job_id}: pinned to engine version "
                f"{job.engine_version!r}, running version is {self._installed_version!r}"
            )
        workflow = self._get_workflow(job.workflow)
        snapshot = self._get_graph(workflow).get_state(cast(Any, self._thread_config(job_id)))
        return _dump_json_state(snapshot.values)

    def start(
        self,
        workflow: str,
        raw_input: BaseModel | dict[str, Any],
        *,
        job_id: UUID | None = None,
    ) -> StartResult:
        """Validate input and run local preflight before recording the job and `job_created`."""
        job = self.prepare_start(workflow, raw_input, job_id=job_id)
        self.store.create_jobs([job])
        return StartResult(
            job_id=job.job_id, workflow=job.workflow, group=job.group_name, title=job.title
        )

    def prepare_start(
        self,
        workflow: str,
        raw_input: BaseModel | dict[str, Any],
        *,
        job_id: UUID | None = None,
    ) -> JobRecord:
        """Run every `start` check and return the job without recording it."""
        job = self._new_job(job_id or uuid4(), workflow, raw_input)
        workflow_def = self._get_workflow(workflow)
        if workflow_def.validate_start is not None:
            state = workflow_def.initial_state(
                workflow_def.input.model_validate_json(job.input_json)
            )
            try:
                workflow_def.validate_start(
                    state, StartInfo(job.job_id, StartAgentLayerAdapter(self.agent_layer))
                )
            except (ValueError, OSError, EngineError) as exc:
                raise StartRejectedError(f"Cannot start {workflow}: {exc}") from exc
        return job

    def _new_job(
        self, job_id: UUID, workflow: str, raw_input: BaseModel | dict[str, Any]
    ) -> JobRecord:
        """Validate input and build a queued job row pinned to this engine version."""
        workflow_def = self._get_workflow(workflow)
        validated = (
            raw_input
            if isinstance(raw_input, workflow_def.input)
            else workflow_def.input.model_validate(raw_input)
        )
        label = workflow_def.resolve_label(validated)
        now = utc_now()
        return JobRecord(
            job_id=job_id,
            workflow=workflow_def.name,
            input_json=validated.model_dump_json(),
            group_name=label.group,
            title=label.title,
            target_path=label.target_path,
            lock_path=label.lock_path,
            created_at=now,
            updated_at=now,
            engine_version=self._installed_version,
        )

    def _pending_wait(self, job_id: UUID, wait_id: str, *, allow_failed: bool) -> WaitRecord:
        job = self.store.get_job(job_id)
        if allow_failed:
            if job.ended_at is not None or job.desired_state == DesiredState.ABANDONED:
                raise JobStateError(f"Cannot open review for ended or abandoned job {job_id}")
        else:
            validate_job_replyable(job)
        row = self.store.get_wait(job_id, wait_id)
        if row is None or row.answered_at is not None:
            raise UnknownWaitError(f"Wait {wait_id!r} is not pending on job {job_id}")
        return row

    def review_wait(self, job_id: UUID, wait_id: str) -> Wait:
        """Failed jobs can still have an open review, but cannot accept replies."""
        row = self._pending_wait(job_id, wait_id, allow_failed=True)
        return _decode_stored_wait(job_id, wait_id, row.wait_json)

    def is_wait_pending(self, job_id: UUID, wait_id: str, *, allow_failed: bool = False) -> bool:
        try:
            self._pending_wait(job_id, wait_id, allow_failed=allow_failed)
        except JobNotFoundError, JobStateError, UnknownWaitError:
            return False
        return True

    def reply(
        self,
        job_id: UUID,
        wait_id: str,
        value: WaitReply | Mapping[str, Any],
        *,
        version: str | None = None,
    ) -> None:
        """Validate and record a reply strictly against the persisted `waits` row."""
        wait_row = self._pending_wait(job_id, wait_id, allow_failed=False)
        wait_spec = _decode_stored_wait(job_id, wait_id, wait_row.wait_json)
        if version is not None and wait_spec.version != version:
            raise StaleWaitError(
                f"Wait {wait_id!r} version mismatch: "
                f"expected {version!r}, current is {wait_spec.version!r}"
            )
        validated = validate_wait_reply(wait_spec, value)
        if not self.store.record_reply(job_id, wait_id, validated):
            raise UnknownWaitError(f"Wait {wait_id!r} is no longer pending on job {job_id}")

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

    def _resume_locked(
        self,
        job_id: UUID,
        *,
        allow_fresh_retry: bool,
        auto_fresh_retry: bool,
        session_name: str | None,
    ) -> JobStatus:
        reserved_fresh = None
        job = self.store.get_job(job_id)
        # Never overwrite a pause that lands while Agent Layer is being probed below.
        resumable_from = tuple(
            state
            for state in (DesiredState.ACTIVE, DesiredState.PAUSED)
            if state == job.desired_state
        )
        is_failed = job.last_error is not None and job.ended_at is None and bool(resumable_from)
        if allow_fresh_retry or (auto_fresh_retry and is_failed):
            summary = _decode_checkpoint_summary(job)
            reserved_fresh = reserve_fresh_retry_turn(
                self.store,
                self.agent_layer,
                job,
                next_nodes=summary.next_nodes if summary is not None else (),
                session_name=session_name,
                only_if_needed=not allow_fresh_retry,
            )
        try:
            transition = self.store.transition_desired_state(
                job_id,
                DesiredState.ACTIVE,
                allowed_from=resumable_from,
                clear_last_error=True,
                fresh_retry_turn=reserved_fresh[1] if reserved_fresh is not None else None,
            )
        except Exception:
            if reserved_fresh is not None:
                cancel_untracked_reservation(
                    self.agent_layer,
                    reserved_fresh[0],
                    reserved_fresh[1].al_invocation_id,
                    job_id=job_id,
                    session_name=reserved_fresh[1].session_name,
                )
            raise
        if transition.previous_state == DesiredState.PAUSED or transition.had_error:
            self._emit(job_id, JobEvent, type="job_resumed")
        return self._snapshot_status(job_id, running=False)

    def resume(
        self,
        job_id: UUID,
        *,
        allow_fresh_retry: bool = False,
        auto_fresh_retry: bool = False,
        session_name: str | None = None,
    ) -> JobStatus:
        """Reactivate a paused or failed job and clear its error.

        `allow_fresh_retry` requires a fresh first turn. `auto_fresh_retry` prefers normal
        continuation, replacing only a failed job's conversation with unknown provider acceptance.
        """
        if session_name is not None and not allow_fresh_retry:
            raise JobStateError("--session requires allow_fresh_retry=True")
        try:
            with self.store.job_lock(job_id, retry_attempts=1):
                return self._resume_locked(
                    job_id,
                    allow_fresh_retry=allow_fresh_retry,
                    auto_fresh_retry=auto_fresh_retry,
                    session_name=session_name,
                )
        except JobBusyError:
            current = self.store.get_job(job_id)
            if current.ended_at is not None:
                raise JobStateError(f"Job {job_id} has already ended") from None
            if current.desired_state == DesiredState.PAUSED:
                raise JobStateError(f"Cannot resume job {job_id} while it is pausing") from None
            if current.desired_state == DesiredState.ABANDONED:
                raise JobStateError(f"Cannot resume abandoned job {job_id}") from None
            if allow_fresh_retry:
                reason = (
                    f"Cannot enable fresh retry for job {job_id}: job lock is busy; retry"
                    if current.last_error is not None
                    else f"Cannot enable fresh retry while job {job_id} is running"
                )
                raise JobStateError(reason) from None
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

    def _prune_ended_checkpoints(self, job_id: UUID, snapshot: StateSnapshot | None) -> None:
        """Delete a newly ended job's LangGraph checkpoints and writes older than its latest one.

        `snapshot` is the latest state the caller already read; pass None to read it here.
        Every row is kept unless the latest checkpoint loads and no saved checkpoint in the
        thread records DeltaChannel history, which is rebuilt from ancestor rows.
        """
        try:
            job = self.store.get_job(job_id)
            if not self.owns_job_checkpoint(job):
                logger.warning("Job %s checkpoint cleanup skipped: unowned checkpoint", job_id)
                return
            graph = self._get_graph(self._get_workflow(job.workflow))
            if self._checkpoints.uses_delta_channels(graph):
                logger.warning(
                    "Job %s checkpoint cleanup skipped: workflow %r uses DeltaChannel",
                    job_id,
                    job.workflow,
                )
                return
            if snapshot is None:
                try:
                    snapshot = graph.get_state(cast(Any, self._thread_config(job_id)))
                    _dump_json_state(snapshot.values)
                except Exception as exc:
                    # Type only: a deserialization error message can quote checkpoint content.
                    logger.warning(
                        "Job %s checkpoint cleanup skipped: latest checkpoint unreadable (%s)",
                        job_id,
                        type(exc).__name__,
                    )
                    return
            latest_checkpoint_id = snapshot.config["configurable"].get("checkpoint_id")
            if latest_checkpoint_id is None:
                return
            self._checkpoints.prune_before(job_id, latest_checkpoint_id)
        except WorkflowNotFoundError as exc:
            logger.warning("Job %s checkpoint cleanup skipped: %s", job_id, exc)
        except Exception:
            logger.exception("Job %s ended checkpoint cleanup failed", job_id)

    def _finalize_abandon_locked(
        self, job_id: UUID, snapshot: StateSnapshot | None = None
    ) -> JobStatus:
        cancel_active_turns(self.store, self.agent_layer, job_id, holds_lock=True)
        end_result = self.store.mark_ended(
            job_id, expected_desired_states=(DesiredState.ABANDONED,)
        )
        if end_result.newly_ended:
            self._emit(job_id, JobEvent, type="job_abandoned")
            self._prune_ended_checkpoints(job_id, snapshot)
        return self._snapshot_status(job_id, running=False)

    def _mark_completed_locked(self, job_id: UUID, snapshot: StateSnapshot) -> JobStatus:
        end_result = self.store.mark_ended(
            job_id, expected_desired_states=(DesiredState.ACTIVE, DesiredState.PAUSED)
        )
        if end_result.newly_ended:
            self._emit(job_id, JobEvent, type="job_completed")
            self._prune_ended_checkpoints(job_id, snapshot)
        elif (
            end_result.ended_at is None
            and self.store.get_job(job_id).desired_state == DesiredState.ABANDONED
        ):
            return self._finalize_abandon_locked(job_id, snapshot)
        return self._snapshot_status(job_id, running=False)

    def _plan_run(
        self, job: JobRecord, workflow: Workflow, snapshot: StateSnapshot
    ) -> tuple[bool, Any]:
        if snapshot.created_at is None:
            saved_input = workflow.input.model_validate(
                json.loads(job.input_json), context={"stored": True}
            )
            return True, workflow.initial_state(saved_input)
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
        workflow: Workflow,
        graph: CompiledStateGraph[Any, RunContext, Any, Any],
        config: Any,
        *,
        drain_reason: str | None,
    ) -> RunResult:
        post_snapshot = graph.get_state(config)
        self._persist_checkpoint_state(job_id, workflow, post_snapshot)
        state = _dump_json_state(post_snapshot.values)
        if drain_reason == DrainReason.SHUTDOWN:
            self._emit(job_id, JobEvent, type="job_queued")
            return _to_run_result(self._snapshot_status(job_id, running=False), state)

        post_job = self.store.get_job(job_id)
        try:
            if post_job.desired_state == DesiredState.ABANDONED:
                return _to_run_result(self._finalize_abandon_locked(job_id, post_snapshot), state)
            if post_job.desired_state == DesiredState.PAUSED:
                cancel_active_turns(self.store, self.agent_layer, job_id, holds_lock=True)
            if _is_complete(post_snapshot):
                return _to_run_result(self._mark_completed_locked(job_id, post_snapshot), state)
        except WaitDetachedError:
            self._emit(job_id, JobEvent, type="job_queued")
            return _to_run_result(self._snapshot_status(job_id, running=False), state)

        status = self._snapshot_status(job_id, running=False)
        if status.phase == Phase.PAUSED:
            self._emit(job_id, JobEvent, type="job_paused")
        elif status.phase == Phase.WAITING:
            self._emit(job_id, JobEvent, type="job_waiting")
        else:
            self._emit(job_id, JobEvent, type="job_queued")
        return _to_run_result(status, state)

    def _record_run_failure(
        self,
        job_id: UUID,
        workflow: Workflow,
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
        elif isinstance(exc, NoProviderConversationError):
            provider = exc.provider
            al_invocation_id = exc.al_invocation_id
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
            self._persist_checkpoint_state(job_id, workflow, graph.get_state(config))
        except Exception as prune_exc:
            exc.add_note(f"Failed to reconcile post-error state: {prune_exc}")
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
        if job.ended_at is None and not self.owns_job_checkpoint(job):
            raise EngineError(
                f"Refusing to run job {job_id}: pinned to engine version "
                f"{job.engine_version!r}, running version is {self._installed_version!r}"
            )
        return job

    def _ended_run_result(self, job: JobRecord) -> RunResult:
        state: dict[str, JsonValue] | None = None
        if self.owns_job_checkpoint(job):
            try:
                state = self.read_checkpoint_state(job.job_id)
            except (ValidationError, WorkflowNotFoundError) as exc:
                logger.warning("Ended job %s checkpoint state unavailable: %s", job.job_id, exc)
        return _to_run_result(
            self._status_from_summary(job, running=False, summary=_decode_checkpoint_summary(job)),
            state,
        )

    def run(self, job_id: UUID) -> RunResult:
        """Start or resume an active job until completion, wait, pause, detach, or error."""
        job = self._require_runnable(job_id)
        if job.ended_at is not None:
            return self._ended_run_result(job)
        workflow = self._get_workflow(job.workflow)
        graph = self._get_graph(workflow)
        config = cast(Any, self._thread_config(job_id))

        with self.store.job_lock(job_id):
            job = self._require_runnable(job_id)
            if job.ended_at is not None:
                return self._ended_run_result(job)

            snapshot = graph.get_state(config)
            should_invoke, graph_input = self._plan_run(job, workflow, snapshot)
            if not should_invoke:
                self._persist_checkpoint_state(job_id, workflow, snapshot)
                state = _dump_json_state(snapshot.values)
                if _is_complete(snapshot):
                    return _to_run_result(self._mark_completed_locked(job_id, snapshot), state)
                return _to_run_result(self._snapshot_status(job_id, running=False), state)

            if job.last_error is not None:
                # A direct retry must yield its failed turn just like resume().
                self.store.transition_desired_state(
                    job_id,
                    DesiredState.ACTIVE,
                    allowed_from=(DesiredState.ACTIVE,),
                    clear_last_error=True,
                )
            context = RunContext(
                store=self.store,
                agent_layer=self.agent_layer,
                default_workdir=self.default_workdir,
                workflow=workflow,
                job_id=job_id,
                artifacts_dir=self.store.artifacts_dir(job_id),
                new_job=self._new_job,
            )
            control = _StoreRunControl(self.store, job_id, self.agent_layer)
            drain_reason: str | None = None
            try:
                self._emit(job_id, JobEvent, type="job_started")
                for chunk in graph.stream(
                    graph_input,
                    config,
                    context=context,
                    durability="sync",
                    control=control,
                    stream_mode="checkpoints",
                ):
                    # Queue ownership follows the checkpoint even if the summary fails.
                    self.store.release_completed_step(job_id, [t["id"] for t in chunk["tasks"]])
                    self._save_streamed_summary(job_id, workflow, graph, config, chunk)
            except GraphDrained as exc:
                drain_reason = exc.reason
            except Exception as exc:
                self._record_run_failure(job_id, workflow, graph, config, exc)
                raise
            return self._finish_run_locked(
                job_id, workflow, graph, config, drain_reason=drain_reason
            )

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
        """Non-blocking SQLite snapshot of job phase, pending waits, active turns, and summary."""
        return self._snapshot_status(job_id, running=self.store.is_running(job_id))

    def resolve_job_diff(self, job_id: UUID) -> CodeDiff | None:
        """Resolve the view-only `CodeDiff` target for `job_id`, or None if unavailable."""
        summary = _decode_checkpoint_summary(self.store.get_job(job_id))
        return summary.diff if summary is not None else None

    def _workflow_stats(self, job: JobRecord) -> dict[str, JsonValue] | None:
        try:
            summary = _decode_checkpoint_summary(job)
        except EngineError as exc:
            logger.warning("Job %s workflow stats unavailable: %s", job.job_id, exc)
            return None
        return summary.workflow_stats if summary is not None else None

    def stats(
        self,
        *,
        sort: JobSort = JobSort.CREATED,
        descending: bool = True,
        rating_kind: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        **filters: Unpack[JobFilters],
    ) -> list[JobStats]:
        """Derive a statistics row for each matching job, as of `as_of` or now."""
        as_of = filters["as_of"] = filters.get("as_of") or datetime.now(UTC)
        by_activity = sort in (JobSort.ENGINE_TIME, JobSort.HUMAN_WAIT)
        live = self._save_final_activity(**filters)[1] if by_activity else {}
        jobs = self.store.list_job_snapshots(
            sort=sort,
            descending=descending,
            rating_kind=rating_kind,
            live_activity=live,
            limit=limit,
            offset=offset,
            **filters,
        )
        job_ids = [job.job_id for job, _ in jobs]
        evaluations = self.store.list_evaluations(job_ids, as_of)
        activity = live | self.store.saved_activity(job_ids, as_of)
        activity |= self._derive_activity(
            [job for job, _ in jobs if job.job_id not in activity], now=as_of
        )
        return [
            JobStats(
                **dict(job),
                **dict(activity[job.job_id]),
                evaluations=evaluations.get(job.job_id, []),
                workflow_stats=self._workflow_stats(record),
            )
            for job, record in jobs
        ]

    def stats_summary(self, **filters: Unpack[JobFilters]) -> StatsSummary:
        """Total the statistics of every matching job, as of `as_of` or now."""
        filters["as_of"] = filters.get("as_of") or datetime.now(UTC)
        live, activity = self._save_final_activity(**filters)
        total = self.store.saved_stats_summary(**filters)
        jobs: Counter[Phase] = Counter()
        flags: defaultdict[Phase, Counter[str]] = defaultdict(Counter)
        for phase in total.phases:
            jobs[phase.phase] += phase.jobs
            flags[phase.phase].update(phase.flags)
        for job, record in live:
            jobs[job.phase] += 1
            if job.phase != Phase.COMPLETED:
                stats = self._workflow_stats(record) or {}
                flags[job.phase].update(key for key, value in stats.items() if value is True)
        times = activity.values()
        return total.model_copy(
            update={
                "engine_seconds": total.engine_seconds + sum(t.engine_seconds for t in times),
                "human_wait_seconds": total.human_wait_seconds
                + sum(t.human_wait_seconds for t in times),
                "phases": [
                    PhaseStats(phase=phase, jobs=count, flags=dict(flags[phase]))
                    for phase, count in jobs.items()
                ],
            }
        )

    def _save_final_activity(
        self, **filters: Unpack[JobFilters]
    ) -> tuple[list[tuple[JobSummary, JobRecord]], dict[UUID, JobActivity]]:
        """Save activity for every matching ended job, and return the other jobs with theirs."""
        as_of = filters["as_of"]
        assert as_of is not None
        unsaved = self.store.list_job_snapshots(activity_unsaved=True, **filters)
        activity = self._derive_activity([job for job, _ in unsaved], now=as_of)
        saved = self.store.saved_activity(list(activity), as_of)
        live = [(job, record) for job, record in unsaved if job.job_id not in saved]
        return live, {job.job_id: activity[job.job_id] for job, _ in live}

    def _derive_activity(
        self, jobs: Sequence[JobSummary], *, now: datetime
    ) -> dict[UUID, JobActivity]:
        """Replay activity events, saving the results that can no longer change."""
        activity: dict[UUID, JobActivity] = {}
        for batch in batched(jobs, _STATS_BATCH_SIZE, strict=False):
            final: dict[UUID, JobActivity] = {}
            payloads = self.store.event_payloads_for_jobs(
                [job.job_id for job in batch], types=ACTIVITY_EVENT_TYPES
            )
            for job in batch:
                events = [parse_run_event(raw) for raw in payloads.pop(job.job_id, ())]
                derived = derive_job_activity(events, phase=job.phase, now=now)
                activity[job.job_id] = derived
                if any(ev.type in FINAL_EVENT_TYPES and ev.ts <= now for ev in events):
                    final[job.job_id] = derived
            del payloads
            self.store.save_activity(final)
        return activity

    def check_active_jobs(self) -> CheckResult:
        """Verify every owned active job's checkpoint loads cleanly against current code."""
        owned_jobs = [job for job in self.store.list_active_jobs() if self.owns_job_checkpoint(job)]
        issues: list[CompatibilityIssue] = []
        for job in owned_jobs:
            try:
                workflow = self._get_workflow(job.workflow)
                workflow.input.model_validate_json(job.input_json, context={"stored": True})
                graph = self._get_graph(workflow)
                config = cast(Any, self._thread_config(job.job_id))
                missing_nodes: set[str] = set()
                for wait_row in self.store.list_unanswered_waits(job.job_id):
                    parse_wait(wait_row.wait_json)
                    if wait_row.node not in workflow.graph.nodes:
                        missing_nodes.add(wait_row.node)
                saved = self._checkpoints.saved_channels(graph, config)
                stale_fields: list[str] = []
                if saved is not None:
                    snapshot = graph.get_state(config)
                    workflow.state.model_validate(snapshot.values)
                    pending, saved_fields = saved
                    missing_nodes |= pending - set(workflow.graph.nodes)
                    stale_fields = sorted(saved_fields - set(workflow.state.model_fields))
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
        return CheckResult(ok=not issues, checked=len(owned_jobs), issues=issues)
