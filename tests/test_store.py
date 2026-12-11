"""Tests for SQLite Store, Alembic migrations, schema parity, and concurrency behavior."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy.engine import URL

from castle_steward_engine import JobNotFoundError, JobStateError, Phase, SchemaVersionError
from castle_steward_engine.engine import open_checkpointer_conn
from castle_steward_engine.events import JobEvent
from castle_steward_engine.status import DesiredState, TurnStatus
from castle_steward_engine.store import (
    METADATA,
    SQLITE_BUSY_TIMEOUT_SECONDS,
    Store,
    TurnRecord,
    create_sqlite_engine,
    include_name,
)
from castle_steward_engine.waits import TextWait

_PRIOR_REVISION = "49ded16b5c4b"
_UNKNOWN_FUTURE_REVISION = "ffffffffffff"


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


def test_populated_prior_revision_migrates_to_head_and_rejects_unknown_revision(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "engine.db"
    migrations_dir = Path(__file__).resolve().parent.parent / "castle_steward_engine" / "migrations"
    cfg = Config()
    cfg.set_main_option("script_location", str(migrations_dir))

    # Build a populated DB at the prior revision (`49ded16b5c4b`) before Job 2a.
    engine = create_sqlite_engine(URL.create("sqlite", database=str(db_path)))
    job_id = uuid4()
    try:
        with engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, _PRIOR_REVISION)
            conn.exec_driver_sql(
                "INSERT INTO jobs "
                "(job_id, workflow, workflow_version, input_json, last_error, stop_seq, ack_seq, "
                "created_at, updated_at) "
                "VALUES (?, 'demo', '0.0.10', '{}', NULL, 1, 0, '2026-12-01T00:00:00+00:00', "
                "'2026-12-01T00:00:00+00:00')",
                (job_id.hex,),
            )
            conn.exec_driver_sql(
                "INSERT INTO replies (job_id, wait_id, reply_json, answered_at) "
                "VALUES (?, 'w-old', '{\"text\": \"hi\"}', '2026-12-01T00:01:00+00:00')",
                (job_id.hex,),
            )
    finally:
        engine.dispose()

    # Non-create open must fail without migrating an older DB or creating an empty one.
    empty_dir = tmp_path / "empty"
    with pytest.raises(JobNotFoundError):
        Store(empty_dir, create=False)
    assert not empty_dir.exists()
    with pytest.raises(SchemaVersionError, match=_PRIOR_REVISION):
        Store(tmp_path, create=False)

    # Opening Store with create=True upgrades cleanly to head, replacing `replies` with `waits`.
    store = Store(tmp_path)
    try:
        migrated = store.get_job(job_id)
        assert migrated.workflow == "demo"
        assert migrated.desired_state == "active"
        assert migrated.ended_at is None
        assert migrated.target_path is None
        assert migrated.lock_path is None
        assert store.list_waits(job_id) == []
    finally:
        store.close()

    raw = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in raw.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert "waits" in tables and "events" in tables and "replies" not in tables
        turn_cols = {row[1] for row in raw.execute("PRAGMA table_info(turns)").fetchall()}
        assert {"cost_usd", "usage_json"} <= turn_cols
    finally:
        raw.close()

    # Verify turn usage/cost migration downgrades cleanly and re-upgrades to head.
    recheck = create_sqlite_engine(URL.create("sqlite", database=str(db_path)))
    try:
        with recheck.begin() as conn:
            cfg.attributes["connection"] = conn
            command.downgrade(cfg, "d4e5f6a7b8c9")
            cols_before = {
                row[1] for row in conn.exec_driver_sql("PRAGMA table_info(turns)").fetchall()
            }
            job_cols_before = {
                row[1] for row in conn.exec_driver_sql("PRAGMA table_info(jobs)").fetchall()
            }
            assert "cost_usd" not in cols_before and "usage_json" not in cols_before
            assert "lock_path" not in job_cols_before
            command.upgrade(cfg, "head")
    finally:
        recheck.dispose()

    raw = sqlite3.connect(str(db_path))
    try:
        # Unknown or newer schema revision must fail loudly with SchemaVersionError.
        raw.execute("UPDATE alembic_version SET version_num = ?", (_UNKNOWN_FUTURE_REVISION,))
        raw.commit()
    finally:
        raw.close()
    with pytest.raises(SchemaVersionError, match=_UNKNOWN_FUTURE_REVISION):
        Store(tmp_path)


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


def test_store_reads_do_not_block_and_errors_are_typed(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        jid = uuid4()
        store.create_job(jid, workflow="demo", input_json="{}")
        with pytest.raises(JobStateError, match="already exists"):
            store.create_job(jid, workflow="demo", input_json="{}")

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
            turn_index=0,
            node="decide",
            session_name="lead",
            al_handle="h1",
            al_invocation_id="inv1",
            status=TurnStatus.RESERVED,
            prompt_path=str(tmp_path / "p.md"),
            created_at="2026-11-26T00:00:00+00:00",
        )
        with pytest.raises(JobNotFoundError):
            store.transition_desired_state(
                missing, DesiredState.PAUSED, allowed_from=(DesiredState.ACTIVE,)
            )
        with pytest.raises(JobNotFoundError):
            store.set_last_error(missing, "boom")
        with pytest.raises(LookupError):
            store.update_session_handle_and_create_turn(missing, "lead", "h2", orphan_turn)
        assert store.get_latest_turn(missing, "k:0") is None
        with pytest.raises(LookupError):
            store.mark_turn_failed(missing, "k:0", 1)
    finally:
        store.close()


def test_store_lists_jobs_and_sequences_events(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        j1, j2 = uuid4(), uuid4()
        store.create_job(j1, workflow="alpha", input_json="{}", group="repo-a", title="first")
        store.create_job(j2, workflow="beta", input_json="{}", group="repo-b", title="second")
        store.record_wait(
            job_id=j1,
            wait_id="w1",
            node="ask",
            task_id="t1",
            ordinal=0,
            wait_json=TextWait(question="Proceed?").model_dump_json(),
        )
        store.mark_ended(j2)

        assert [(j.job_id, j.phase) for j in store.list_jobs(phase=Phase.WAITING)] == [
            (j1, Phase.WAITING)
        ]
        assert [j.job_id for j in store.list_jobs(limit=1, offset=1)] == [j1]
        assert [j.job_id for j in store.list_jobs(group="repo-b", workflow="beta")] == [j2]
        assert [(w.job_id, w.wait_id, w.group) for w in store.list_open_waits(group="repo-a")] == [
            (j1, "w1", "repo-a")
        ]

        e1 = store.append_event(j1, JobEvent, type="job_started")
        e2 = store.append_event(j2, JobEvent, type="job_completed")
        e3 = store.append_event(j1, JobEvent, type="job_waiting")
        assert (e1.seq, e2.seq, e3.seq) == (1, 1, 2)
        assert [row.seq for row in store.list_job_events(j1, after_seq=1)] == [2]
        assert store.latest_event_id() == 3
        assert [(row.id, row.job_id, row.seq) for row in store.list_events_after(after_id=1)] == [
            (2, j2, 1),
            (3, j1, 2),
        ]
    finally:
        store.close()


def test_store_lock_path_exclusivity_and_claim_target_path(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        wt_a = tmp_path / "wt-a"
        wt_b = tmp_path / "wt-b"
        j1, j2, j3 = uuid4(), uuid4(), uuid4()
        # Multiple active jobs with lock_path=None sharing the same display target_path succeed.
        store.create_job(j1, workflow="code", input_json="{}", target_path=str(tmp_path))
        store.create_job(j2, workflow="code", input_json="{}", target_path=str(tmp_path))

        # claim_target_path updates target_path + lock_path and is idempotent for the owner.
        store.claim_target_path(j1, wt_a)
        store.claim_target_path(j1, wt_a)
        rec1 = store.get_job(j1)
        assert rec1.target_path == str(wt_a.resolve()) and rec1.lock_path == str(wt_a.resolve())

        # Another active job cannot claim or start with the same lock_path.
        with pytest.raises(JobStateError, match=str(j1)):
            store.claim_target_path(j2, wt_a)
        with pytest.raises(JobStateError, match=str(j1)):
            store.create_job(
                j3,
                workflow="ship",
                input_json="{}",
                target_path=str(wt_a.resolve()),
                lock_path=str(wt_a.resolve()),
            )

        # Claiming a different path succeeds; ending j1 releases wt_a for j3.
        store.claim_target_path(j2, wt_b)
        store.mark_ended(j1)
        store.create_job(
            j3,
            workflow="ship",
            input_json="{}",
            target_path=str(wt_a.resolve()),
            lock_path=str(wt_a.resolve()),
        )
        assert store.get_job(j3).lock_path == str(wt_a.resolve())
        with pytest.raises(JobStateError, match="already ended"):
            store.claim_target_path(j1, wt_a)
    finally:
        store.close()
