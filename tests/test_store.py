"""Tests for SQLite Store, Alembic schema parity, and concurrency behavior."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext

from castle_steward_engine import JobNotFoundError
from castle_steward_engine.engine import open_checkpointer_conn
from castle_steward_engine.store import (
    METADATA,
    SQLITE_BUSY_TIMEOUT_SECONDS,
    Store,
    TurnRecord,
    include_name,
)


def test_alembic_metadata_parity_ignores_langgraph_tables(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        cp_conn = sqlite3.connect(str(store.db_path))
        try:
            cp_conn.execute("CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY)")
            cp_conn.commit()
        finally:
            cp_conn.close()

        with store._read_engine.connect() as conn:
            ctx = MigrationContext.configure(conn, opts={"include_name": include_name})
            assert compare_metadata(ctx, METADATA) == []
    finally:
        store.close()


def test_sqlite_connections_use_wal_normal_sync_and_busy_timeout(tmp_path: Path) -> None:
    expected_ms = int(SQLITE_BUSY_TIMEOUT_SECONDS * 1000)
    store = Store(tmp_path)
    try:
        with store._read_engine.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA journal_mode").scalar_one().lower() == "wal"
            assert conn.exec_driver_sql("PRAGMA synchronous").scalar_one() == 1
            assert conn.exec_driver_sql("PRAGMA busy_timeout").scalar_one() == expected_ms
        cp = open_checkpointer_conn(store.db_path)
        try:
            assert cp.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
            assert cp.execute("PRAGMA synchronous").fetchone()[0] == 1
            assert cp.execute("PRAGMA busy_timeout").fetchone()[0] == expected_ms
        finally:
            cp.close()
    finally:
        store.close()


def test_store_reads_do_not_block_during_write_lock(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        jid = uuid4()
        store.create_job(jid, workflow="demo", workflow_version="1.0.0", input_json="{}")
        writer = sqlite3.connect(str(store.db_path), timeout=0.1, isolation_level=None)
        try:
            writer.execute("BEGIN IMMEDIATE")
            assert store.get_job(jid).job_id == jid
            reader = Store(tmp_path)
            try:
                assert reader.get_job(jid).job_id == jid
            finally:
                reader.close()
        finally:
            writer.execute("ROLLBACK")
            writer.close()

        # Loud errors on missing rows (and no orphan turn inserted on failed session update)
        missing = uuid4()
        orphan_turn = TurnRecord(
            job_id=missing,
            turn_key="k:0",
            attempt=1,
            node="decide",
            session_name="lead",
            al_handle="h1",
            al_invocation_id="inv1",
            status="reserved",
            prompt_path=str(tmp_path / "p.md"),
            created_at="2026-11-26T00:00:00+00:00",
        )
        with pytest.raises(JobNotFoundError):
            store.request_stop(missing)
        with pytest.raises(JobNotFoundError):
            store.set_last_error(missing, "boom")
        with pytest.raises(LookupError):
            store.update_session_handle_and_create_turn(missing, "lead", "h2", orphan_turn)
        assert store.get_latest_turn(missing, "k:0") is None
        with pytest.raises(LookupError):
            store.update_turn_status(missing, "k:0", 1, "completed")
    finally:
        store.close()
