"""LangGraph checkpoint adapter: the only module that touches checkpointer internals."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph

from castle_steward_engine.store import SQLITE_BUSY_TIMEOUT_SECONDS, SQLITE_PRAGMAS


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


class CheckpointAdapter:
    """Owns the SQLite LangGraph checkpointer and all direct access to its saved rows."""

    def __init__(self, db_path: Path) -> None:
        self._conn = open_checkpointer_conn(db_path)
        self.saver = SqliteSaver(self._conn)

    def close(self) -> None:
        with self.saver.lock:
            self._conn.close()

    def saved_channels(
        self, graph: CompiledStateGraph[Any, Any, Any, Any], config: Any
    ) -> tuple[set[str], set[str]] | None:
        """Return the latest checkpoint's pending node names and state channel names, if any."""
        # The compiled graph's checkpointer is allowlisted, so strict msgpack deserializes cleanly.
        saved = cast(BaseCheckpointSaver[Any], graph.checkpointer).get_tuple(config)
        if saved is None:
            return None
        values = saved.checkpoint.get("channel_values", {})
        pending = {key.removeprefix("branch:to:") for key in values if key.startswith("branch:to:")}
        pending |= {
            node
            for send in values.get("__pregel_tasks", ())
            if isinstance(node := getattr(send, "node", None), str)
        }
        return pending, {key for key in values if not key.startswith(("__", "branch:"))}

    def prune_before(self, job_id: UUID, checkpoint_id: str) -> None:
        """Delete `job_id`'s checkpoints and writes older than `checkpoint_id`."""
        thread_id = str(job_id)
        with self.saver.cursor(transaction=False) as cur, self._conn:
            cur.execute(
                "UPDATE checkpoints SET parent_checkpoint_id = NULL "
                "WHERE thread_id = ? AND checkpoint_ns = '' AND checkpoint_id = ?",
                (thread_id, checkpoint_id),
            )
            for table in ("checkpoints", "writes"):
                cur.execute(
                    f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_id < ?",
                    (thread_id, checkpoint_id),
                )
