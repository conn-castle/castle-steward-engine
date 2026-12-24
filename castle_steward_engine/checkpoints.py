"""LangGraph SQLite checkpointer adapter, compatibility inspection, and ended-job pruning."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.constants import TASKS
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from castle_steward_engine.errors import EngineError
from castle_steward_engine.store import SQLITE_BUSY_TIMEOUT_SECONDS, SQLITE_PRAGMAS
from castle_steward_engine.workflow import Workflow

_JSON_ADAPTER: TypeAdapter[Any] = TypeAdapter(Any)
_BRANCH_TO_PREFIX = "branch:to:"
_INTERNAL_CHANNEL_PREFIXES = ("__", "branch:")
_DELTA_COUNTERS_METADATA_KEY = "counters_since_delta_snapshot"

logger = logging.getLogger(__name__)


class CheckpointInspection(BaseModel):
    """Compatibility findings from inspecting a job's latest saved checkpoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    missing_nodes: frozenset[str] = frozenset()
    stale_fields: tuple[str, ...] = ()


def open_checkpointer_conn(db_path: Path) -> sqlite3.Connection:
    """Open a dedicated SQLite connection for LangGraph's `SqliteSaver`."""
    conn = sqlite3.connect(
        str(db_path),
        timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
        check_same_thread=False,
        isolation_level="DEFERRED",
    )
    for pragma in SQLITE_PRAGMAS:
        conn.execute(pragma)
    return conn


def thread_config(job_id: UUID) -> dict[str, dict[str, str]]:
    """Build the LangGraph runnable config dict addressing `job_id`'s checkpoint thread."""
    return {"configurable": {"thread_id": str(job_id)}}


def dump_json_state(values: Any) -> dict[str, JsonValue] | None:
    """Serialize checkpoint state values into a JSON-compatible dictionary."""
    if not values:
        return None
    dumped = _JSON_ADAPTER.dump_python(values, mode="json")
    return dumped if isinstance(dumped, dict) else None


def graph_checkpointer(
    graph: CompiledStateGraph[Any, Any, Any, Any],
) -> BaseCheckpointSaver[Any]:
    """Return the compiled graph's public checkpointer (already strict-msgpack allowlisted)."""
    checkpointer = graph.checkpointer
    if not isinstance(checkpointer, BaseCheckpointSaver):
        raise EngineError("Compiled workflow graph does not have a checkpointer")
    return checkpointer


def _pending_nodes(channel_values: Mapping[str, Any]) -> set[str]:
    pending = {
        key.removeprefix(_BRANCH_TO_PREFIX)
        for key in channel_values
        if key.startswith(_BRANCH_TO_PREFIX)
    }
    pending |= {
        node
        for send in channel_values.get(TASKS) or ()
        if isinstance(node := getattr(send, "node", None), str)
    }
    return pending


def _has_delta_channel(graph: CompiledStateGraph[Any, Any, Any, Any]) -> bool:
    return any(isinstance(ch, DeltaChannel) for ch in graph.channels.values())


class CheckpointAdapter:
    """Owns the SQLite LangGraph checkpointer, active-job compatibility checks, and pruning."""

    def __init__(self, db_path: Path) -> None:
        self._conn = open_checkpointer_conn(db_path)
        self._saver = SqliteSaver(self._conn)

    @property
    def saver(self) -> BaseCheckpointSaver[Any]:
        return self._saver

    def close(self) -> None:
        with self._saver.lock:
            self._conn.close()

    def get_state(
        self,
        graph: CompiledStateGraph[Any, Any, Any, Any],
        job_id: UUID,
    ) -> StateSnapshot:
        return graph.get_state(cast(Any, thread_config(job_id)))

    def inspect_active(
        self,
        graph: CompiledStateGraph[Any, Any, Any, Any],
        workflow: Workflow,
        job_id: UUID,
    ) -> CheckpointInspection:
        """Verify `job_id`'s latest saved checkpoint matches `workflow`'s graph and state model."""
        config = cast(Any, thread_config(job_id))
        saved = graph_checkpointer(graph).get_tuple(config)
        if saved is None:
            return CheckpointInspection()
        snapshot = graph.get_state(config)
        workflow.state.model_validate(snapshot.values)
        values = saved.checkpoint.get("channel_values", {})
        missing_nodes = frozenset(_pending_nodes(values) - set(workflow.graph.nodes))
        stale_fields = tuple(
            sorted(
                {key for key in values if not key.startswith(_INTERNAL_CHANNEL_PREFIXES)}
                - set(workflow.state.model_fields)
            )
        )
        return CheckpointInspection(missing_nodes=missing_nodes, stale_fields=stale_fields)

    def _resolve_prunable_checkpoint_id(
        self,
        graph: CompiledStateGraph[Any, Any, Any, Any],
        *,
        job_id: UUID,
        snapshot: StateSnapshot | None,
    ) -> str | None:
        if snapshot is None:
            try:
                snapshot = self.get_state(graph, job_id)
                dump_json_state(snapshot.values)
            except Exception as exc:
                # Type only: a deserialization error message can quote checkpoint content.
                logger.warning(
                    "Job %s checkpoint cleanup skipped: latest checkpoint unreadable (%s)",
                    job_id,
                    type(exc).__name__,
                )
                return None
        checkpoint_id = snapshot.config.get("configurable", {}).get("checkpoint_id")
        return checkpoint_id if isinstance(checkpoint_id, str) else None

    def prune_ended(
        self,
        graph: CompiledStateGraph[Any, Any, Any, Any],
        *,
        job_id: UUID,
        workflow_name: str,
        snapshot: StateSnapshot | None = None,
    ) -> bool:
        """Delete checkpoints and writes older than `job_id`'s latest safe checkpoint.

        `snapshot` is the latest state the caller already read; pass None to read it here.
        Every row is kept unless the latest checkpoint loads and neither the current graph nor
        any saved checkpoint in the thread records `DeltaChannel` history, which is rebuilt from
        ancestor rows.
        """
        if _has_delta_channel(graph):
            logger.warning(
                "Job %s checkpoint cleanup skipped: workflow %r uses DeltaChannel",
                job_id,
                workflow_name,
            )
            return False
        latest_checkpoint_id = self._resolve_prunable_checkpoint_id(
            graph, job_id=job_id, snapshot=snapshot
        )
        if latest_checkpoint_id is None:
            return False
        thread_id = str(job_id)
        with self._saver.cursor(transaction=False) as cur, self._conn:
            # The workflow may have changed since these rows were written, so trust the
            # marker LangGraph saved with them rather than the current channel types.
            needs_ancestors = cur.execute(
                "SELECT 1 FROM checkpoints WHERE thread_id = ? AND json_extract("
                f"CAST(metadata AS TEXT), '$.{_DELTA_COUNTERS_METADATA_KEY}') IS NOT NULL "
                "LIMIT 1",
                (thread_id,),
            ).fetchone()
            if needs_ancestors is not None:
                logger.warning(
                    "Job %s checkpoint cleanup skipped: saved DeltaChannel history "
                    "depends on earlier checkpoints",
                    job_id,
                )
                return False
            cur.execute(
                "UPDATE checkpoints SET parent_checkpoint_id = NULL "
                "WHERE thread_id = ? AND checkpoint_ns = '' AND checkpoint_id = ?",
                (thread_id, latest_checkpoint_id),
            )
            for table in ("checkpoints", "writes"):
                cur.execute(
                    f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_id < ?",
                    (thread_id, latest_checkpoint_id),
                )
        return True
