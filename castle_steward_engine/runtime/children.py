"""Durable child-job batches created and replayed by `jobs` and `spawn` nodes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import uuid5

from langgraph.errors import GraphDrained

from castle_steward_engine.errors import EngineError
from castle_steward_engine.runtime.context import RunContext
from castle_steward_engine.sdk.events import StepEvent
from castle_steward_engine.sdk.graph import JobsNode, SpawnNode
from castle_steward_engine.sdk.job import ChildJob, ChildResult
from castle_steward_engine.status import DesiredState, DrainReason, parse_checkpoint_summary
from castle_steward_engine.store import JobRecord


def _child_result(child: JobRecord) -> ChildResult:
    raw = child.checkpoint_summary_json
    return ChildResult(
        job_id=child.job_id,
        phase="abandoned" if child.desired_state == DesiredState.ABANDONED else "completed",
        workflow_stats=parse_checkpoint_summary(raw).workflow_stats if raw is not None else None,
    )


def _build_child_records(
    context: RunContext,
    task_id: str,
    specs: Sequence[ChildJob],
    *,
    blocking: bool,
) -> list[JobRecord]:
    records: list[JobRecord] = []
    for index, spec in enumerate(specs):
        job_id = uuid5(context.job_id, f"{task_id}:{index}")
        child = context.new_job(job_id, spec.workflow, spec.input)
        child.parent_job_id = context.job_id
        child.parent_task_id = task_id if blocking else None
        child.child_index = index if blocking else None
        records.append(child)
    return records


def _create_children(
    context: RunContext, node_name: str, task_id: str, jobs: Sequence[ChildJob], *, blocking: bool
) -> list[JobRecord]:
    """Create one atomic batch per task. Replays must supply the same ordered jobs."""
    records = _build_child_records(context, task_id, jobs, blocking=blocking)
    ids = tuple(record.job_id for record in records)
    # Committed batches are contiguous. Probe one past the end for shorter replays.
    next_id = uuid5(context.job_id, f"{task_id}:{len(records)}")
    existing = context.store.get_jobs_by_ids((*ids, next_id))
    if existing:
        if existing.keys() != set(ids) or any(
            (prev := existing[rec.job_id]).workflow != rec.workflow
            or prev.input_json != rec.input_json
            for rec in records
        ):
            raise EngineError(
                f"Inconsistent child jobs on replay for node {node_name!r} task {task_id!r}"
            )
        return [existing[job_id] for job_id in ids]
    if records:
        context.store.create_jobs(records)
    return records


def run_child_batch(
    context: RunContext, node: JobsNode | SpawnNode, state: Any, task_id: str
) -> tuple[Any, ...]:
    """Start or replay a node's batch and return what its `then` receives.

    That is each `ChildResult` for a `jobs` node, which drains until every child has ended, or
    each job ID for a `spawn` node.
    """
    blocking = isinstance(node, JobsNode)
    # Only blocking children record their task. A wake reuses them without repeating `ask`.
    children = context.store.list_child_jobs(context.job_id, task_id)
    if not children:
        try:
            children = _create_children(
                context, node.name, task_id, node.ask(state), blocking=blocking
            )
        except Exception as exc:
            # Attribute the failure to this node; a successful batch starts it below.
            try:
                context.emit(StepEvent, type="step_started", node=node.name)
            except Exception as emit_exc:
                exc.add_note(f"Failed to append StepEvent: {emit_exc}")
            raise
    if blocking and any(child.ended_at is None for child in children):
        raise GraphDrained(DrainReason.QUEUED)
    context.emit(StepEvent, type="step_started", node=node.name)
    return tuple(_child_result(child) if blocking else child.job_id for child in children)
