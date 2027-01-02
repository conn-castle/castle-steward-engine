"""Tests for SQLite Store, Alembic migrations, schema parity, and concurrency behavior."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from pydantic import ValidationError
from sqlalchemy.engine import URL

from castle_steward_engine import (
    Engine,
    EngineError,
    JobNotFoundError,
    JobStateError,
    Phase,
    SchemaVersionError,
)
from castle_steward_engine.db import all_metadata
from castle_steward_engine.devices import DeviceStore
from castle_steward_engine.errors import InvalidDeviceError
from castle_steward_engine.runtime.checkpoints import open_checkpointer_conn
from castle_steward_engine.sdk import waits
from castle_steward_engine.sdk.events import (
    AgentWaitOpenedEvent,
    JobEvent,
    JobWarningEvent,
    ReplyRecordedEvent,
    WaitOpenedEvent,
    parse_run_event,
)
from castle_steward_engine.sdk.job import Evaluation
from castle_steward_engine.sdk.providers import AgentSpec
from castle_steward_engine.sdk.waits import (
    CodeReviewWait,
    Question,
    QuestionsReply,
    QuestionsWait,
    parse_wait,
    validate_wait_reply,
)
from castle_steward_engine.stats import JobStats
from castle_steward_engine.status import (
    CheckpointSummary,
    DesiredState,
    JobSort,
    TurnStatus,
    parse_checkpoint_summary,
)
from castle_steward_engine.store import (
    SQLITE_BUSY_TIMEOUT_SECONDS,
    Store,
    TurnRecord,
    create_sqlite_engine,
    include_name,
)
from castle_steward_engine.version import SCHEMA_EPOCH
from tests.conftest import add_job

_PRIOR_REVISION = "49ded16b5c4b"
_EPOCH_INTRO_REVISION = "b8c9d0e1f2a3"
_UNKNOWN_FUTURE_REVISION = "ffffffffffff"
_MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "castle_steward_engine" / "migrations"
_REWRITE_DDL_RE = re.compile(r"\b(?:DROP\s+(?:TABLE|COLUMN)|RENAME\s+TO)\b", re.IGNORECASE)


def _alembic_cfg() -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(_MIGRATIONS_DIR))
    return cfg


def test_alembic_metadata_parity_ignores_langgraph_tables(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        cp_conn = sqlite3.connect(str(store.db_path))
        try:
            cp_conn.execute("CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY)")
            cp_conn.commit()
        finally:
            cp_conn.close()

        metadata = all_metadata()
        assert "devices" in metadata.tables
        with store._read_engine.connect() as conn:
            ctx = MigrationContext.configure(conn, opts={"include_name": include_name})
            assert compare_metadata(ctx, metadata) == []
    finally:
        store.close()


def test_populated_prior_revision_migrates_to_head_and_enforces_epoch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "engine.db"
    cfg = _alembic_cfg()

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
    with pytest.raises(SchemaVersionError, match=f"{_PRIOR_REVISION}.*stew-engine serve"):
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

    # Verify irreversible `a7b8c9d0e1f2` migration fails loudly on downgrade and rolls back cleanly.
    recheck = create_sqlite_engine(URL.create("sqlite", database=str(db_path)))
    try:
        with pytest.raises(NotImplementedError), recheck.begin() as conn:
            cfg.attributes["connection"] = conn
            command.downgrade(cfg, "f6a7b8c9d0e1")
    finally:
        recheck.dispose()

    def _exec(*sqls: str) -> None:
        with closing(sqlite3.connect(str(db_path))) as conn:
            for sql in sqls:
                conn.execute(sql)
            conn.commit()

    with closing(sqlite3.connect(str(db_path))) as raw:
        assert raw.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_EPOCH
    _exec(f"UPDATE alembic_version SET version_num = '{_UNKNOWN_FUTURE_REVISION}'")
    with caplog.at_level(logging.WARNING, logger="castle_steward_engine.store"):
        Store(tmp_path, create=False).close()
        Store(tmp_path, create=True).close()
    assert _UNKNOWN_FUTURE_REVISION in caplog.text

    _exec(f"PRAGMA user_version = {SCHEMA_EPOCH + 1}")
    for create in (True, False):
        with pytest.raises(SchemaVersionError, match="schema epoch"):
            Store(tmp_path, create=create)

    _exec(
        f"PRAGMA user_version = {SCHEMA_EPOCH}",
        "UPDATE alembic_version SET version_num = 'a7b8c9d0e1f2'",
    )
    with pytest.raises(SchemaVersionError, match=r"a7b8c9d0e1f2.*stew-engine serve"):
        Store(tmp_path, create=False)


def test_breaking_epoch_migration_requires_zero_open_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import castle_steward_engine.store as store_mod

    db_path = tmp_path / "engine.db"
    cfg = _alembic_cfg()
    engine = create_sqlite_engine(URL.create("sqlite", database=str(db_path)))
    try:
        with engine.begin() as conn:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, _EPOCH_INTRO_REVISION)
            conn.exec_driver_sql(
                "INSERT INTO jobs (job_id, workflow, input_json, created_at, updated_at) "
                "VALUES (?, 'demo', '{}', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')",
                (uuid4().hex,),
            )
    finally:
        engine.dispose()

    with pytest.raises(SchemaVersionError, match="stew-engine serve"):
        Store(tmp_path, create=False)
    with pytest.raises(SchemaVersionError, match=r"1 open job"):
        Store(tmp_path, create=True)

    # Once every job has ended, the epoch-bump migration is allowed to run.
    with closing(sqlite3.connect(str(db_path))) as raw:
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 1
        raw.execute("UPDATE jobs SET ended_at = updated_at")
        raw.commit()
        Store(tmp_path, create=True).close()
        assert raw.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_EPOCH

    # An engine from before the bump refuses the migrated database.
    monkeypatch.setattr(store_mod, "SCHEMA_EPOCH", 1)
    for create in (True, False):
        with pytest.raises(SchemaVersionError, match="newer than code epoch 1"):
            Store(tmp_path, create=create)


def test_tolerant_stored_json_readers_and_strict_external_validation(tmp_path: Path) -> None:
    repo = json.dumps(str(tmp_path))
    diff_raw = f'{{"type":"commit_diff","repo":{repo},"base":"a","head":"b","x":2}}'
    wait_raw = f'{{"type":"code_review","question":"Check?","x":1,"diff":{diff_raw}}}'
    links = [
        json.loads(diff_raw),
        {"type": "artifact", "name": "spec.md"},
        {"type": "file", "path": "/tmp/spec"},
    ]
    wait_raw = json.dumps({**json.loads(wait_raw), "links": links})
    parsed_wait = parse_wait(wait_raw)
    assert parsed_wait.links == (waits.Artifact(name="spec.md"),)
    with pytest.raises(ValidationError):
        waits.QuestionsWait.model_validate({"questions": [{"prompt": "OK?"}], "links": links})
    assert isinstance(parsed_wait, waits.CodeReviewWait)
    assert isinstance(parsed_wait.diff, waits.CommitDiff)

    ev_raw = (
        f'{{"seq":1,"ts":"2026-12-11T00:00:00Z","job_id":"{uuid4()}","type":"wait_opened",'
        f'"wait_id":"w1","node":"n","x":1,"wait":{wait_raw}}}'
    )
    event = parse_run_event(ev_raw)
    assert isinstance(event, WaitOpenedEvent) and event.wait == parsed_wait

    summary_raw = (
        f'{{"next_nodes":["n"],"live_wait_ids":["w1"],"x":9,"diff":{diff_raw},'
        '"workflow_stats":{"r":2}}'
    )
    summary = parse_checkpoint_summary(summary_raw)
    assert summary.live_wait_ids == ["w1"] and summary.diff and summary.workflow_stats == {"r": 2}

    reply_extra = {
        "type": "code_review",
        "approved": True,
        "x": 1,
        "comments": [{"body": "ok", "y": 2}],
    }
    parsed_reply = validate_wait_reply(parsed_wait, reply_extra, tolerant=True)
    assert isinstance(parsed_reply, waits.CodeReviewReply) and parsed_reply.approved is True
    with pytest.raises(ValidationError):
        validate_wait_reply(parsed_wait, reply_extra)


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
        add_job(store, jid)
        with pytest.raises(JobStateError, match="already exists"):
            add_job(store, jid)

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
        with pytest.raises(EngineError, match="Unknown session"):
            store.update_session_handle_and_create_turn(missing, "lead", "h2", orphan_turn)
        assert store.get_latest_turn(missing, "k:0") is None
        with pytest.raises(EngineError, match="Unknown turn"):
            store.mark_turn_failed(missing, "k:0", 1)
        with pytest.raises(EngineError, match="Unknown turn"):
            store.claim_turn_for_launch(jid, "k:0", 1, cancel_if_inactive=False)
        with pytest.raises(EngineError, match="Unknown turn"):
            store.mark_turn_running(jid, "k:0", 1, al_handle="h1", al_invocation_id="inv1")

        with pytest.raises(InvalidDeviceError):
            DeviceStore(store.db_engine).add_device("   ", "https://peer.example.ts.net")
    finally:
        store.close()


def test_store_lists_jobs_and_sequences_events(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        j1, j2 = uuid4(), uuid4()
        add_job(store, j1, workflow="alpha", group_name="repo-a", title="first")
        add_job(store, j2, workflow="beta", group_name="repo-b", title="second")
        store.record_wait(
            job_id=j1,
            wait_id="w1",
            node="ask",
            task_id="t1",
            ordinal=0,
            wait=QuestionsWait(questions=(Question(prompt="Proceed?"),)),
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

        (e1,) = store.list_job_events(j1, types=("wait_opened",))
        e2 = store.append_event(j2, JobEvent, type="job_completed")
        e3 = store.append_event(j1, JobEvent, type="job_waiting")
        assert (e1.seq, e2.seq, e3.seq) == (2, 2, 3)
        assert [row.seq for row in store.list_job_events(j1, after_seq=2)] == [3]
        assert store.latest_event_id() == 5
        assert [(row.id, row.job_id, row.seq) for row in store.list_events_after(after_id=3)] == [
            (4, j2, 2),
            (5, j1, 3),
        ]
        assert store.event_payloads_for_jobs([], types=("job_started",)) == {}
        assert store.event_payloads_for_jobs([j1], types=()) == {}
        grouped = store.event_payloads_for_jobs(
            [j1, *(uuid4() for _ in range(1000)), j2, j1], types=("wait_opened", "job_waiting")
        )
        assert [parse_run_event(raw).seq for raw in grouped[j1]] == [2, 3]
        assert j2 not in grouped
    finally:
        store.close()


def test_waits_and_replies_are_recorded_only_with_their_events(tmp_path: Path) -> None:
    wait = QuestionsWait(questions=(Question(prompt="Proceed?"),))
    reply = QuestionsReply(answers=(waits.Answer(text="ok"),))
    with closing(Store(tmp_path)) as store:
        jid = add_job(store)

        def open_wait(name: str) -> None:
            store.record_wait(
                job_id=jid, wait_id=name, node="ask", task_id=name, ordinal=0, wait=wait
            )

        open_wait("w")
        open_wait("w")
        with store.db_engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TRIGGER full BEFORE INSERT ON events "
                "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
            )
        with pytest.raises(sa.exc.IntegrityError, match="disk full"):
            open_wait("other")
        with pytest.raises(sa.exc.IntegrityError, match="disk full"):
            store.record_reply(jid, "w", reply)
        assert [w.wait_id for w in store.list_unanswered_waits(jid)] == ["w"]
        with store.db_engine.begin() as conn:
            conn.exec_driver_sql("DROP TRIGGER full")
        assert store.record_reply(jid, "w", reply)
        assert not store.record_reply(jid, "w", reply)
        assert store.get_replies(jid, ["w"]) == {"w": reply.model_dump_json()}
        recorded = [row.type for row in store.list_job_events(jid)]
        assert recorded == ["job_created", "wait_opened", "reply_recorded"]


def _rating(score: int, rater: str = "a", kind: str = "r") -> Evaluation:
    return Evaluation(
        kind=kind,
        rubric_version=1,
        rater=rater,
        agent=AgentSpec(agent="codex", model="m"),
        scores={"x": score, "y": 5} if rater == "a" else {"x": score},
        summary="ok",
    )


def _average(row: JobStats) -> float | None:
    return mean(mean(e.scores.values()) for e in row.evaluations) if row.evaluations else None


def _seed_stats_jobs(store: Store) -> list[UUID]:
    """Add 12 jobs: every third is abandoned, and the last three stay open."""
    ids = [uuid4() for _ in range(12)]
    for n, jid in enumerate(ids):
        parent = ids[0] if n in (3, 4) else None
        add_job(store, jid, group_name=f"g{n % 2}", parent_job_id=parent)
        store.append_event(jid, JobEvent, type="job_started")
        summary = CheckpointSummary(workflow_stats={"merged": n % 4 < 2})
        store.save_checkpoint_summary(jid, summary)
        store.create_turn(
            TurnRecord(
                job_id=jid,
                turn_key="k",
                attempt=1,
                turn_index=0,
                status=TurnStatus.COMPLETED,
                node="go",
                session_name="lead",
                al_handle="h",
                al_invocation_id="i",
                prompt_path="p",
                created_at=datetime.now(UTC).isoformat(),
                cost_usd=n / 4,
            )
        )
        store.sync_evaluations(jid, [_rating(n, rater) for rater in "ab"[: n % 3]])
        if n % 3 == 0:
            active = (DesiredState.ACTIVE,)
            store.transition_desired_state(jid, DesiredState.ABANDONED, allowed_from=active)
        if n < 9:
            store.mark_ended(jid, expected_desired_states=tuple(DesiredState))
    store.set_last_error(ids[10], "boom")
    return ids


@pytest.mark.parametrize("scope", [{}, {"group": "g1"}, {"workflow": "other"}])
def test_stats_summary_totals_match_rows(tmp_path: Path, scope: dict[str, Any]) -> None:
    with Engine(state_dir=tmp_path, workflows={}) as engine:
        ids = _seed_stats_jobs(engine.store)
        total = engine.stats_summary(**scope)
        rows = engine.stats(ended=True, **scope)
        assert total.cost_usd == (sum(r.cost_usd or 0 for r in rows) if rows else None)
        assert total.engine_seconds == pytest.approx(sum(r.engine_seconds for r in rows))
        assert all(r.engine_seconds > 0 for r in rows)
        assert {p.phase: p.jobs for p in total.phases} == Counter(r.phase for r in rows)
        for phase in total.phases:
            assert phase.flags == (
                {"merged": 1} if phase.phase == Phase.ABANDONED and not scope else {}
            )
        rated = [score for r in rows if (score := _average(r)) is not None]
        if rated:
            (rating,) = total.evaluations
            assert (rating.kind, rating.jobs) == ("r", len(rated))
            assert rating.average == pytest.approx(mean(rated))
        else:
            assert not total.evaluations
        if not scope:
            assert [r.job_id for r in engine.stats(limit=5, offset=2)] == ids[::-1][2:7]


def test_stats_pages_follow_one_order_across_every_job(tmp_path: Path) -> None:
    with Engine(state_dir=tmp_path, workflows={}) as engine:
        ids = _seed_stats_jobs(engine.store)
        for sort, descending in product(JobSort, (True, False)):
            query: dict[str, Any] = {"ended": True, "sort": sort, "descending": descending}
            rows = engine.stats(**query)
            values = [
                {
                    JobSort.CREATED: row.created_at,
                    JobSort.UPDATED: row.updated_at,
                    JobSort.COST: row.cost_usd,
                    JobSort.ENGINE_TIME: row.engine_seconds,
                    JobSort.HUMAN_WAIT: row.human_wait_seconds,
                    JobSort.RATING: _average(row),
                }[sort]
                for row in rows
            ]
            known = [v for v in values if v is not None]
            assert values == sorted(known, reverse=descending) + [None] * (len(rows) - len(known))
            assert {row.job_id for row in rows} == set(ids[:9])
            for offset in (0, 5):
                assert engine.stats(limit=5, offset=offset, **query) == rows[offset : offset + 5]


def test_as_of_keeps_ended_rows_and_totals_while_jobs_change(tmp_path: Path) -> None:
    with Engine(state_dir=tmp_path, workflows={}) as engine:
        ids = _seed_stats_jobs(engine.store)
        as_of = datetime.now(UTC)

        def view() -> list[Any]:
            rows = [engine.stats(ended=True, sort=sort, as_of=as_of) for sort in JobSort]
            unfinished = {row.job_id for row in engine.stats(ended=False, as_of=as_of)}
            return [rows, engine.stats_summary(as_of=as_of), unfinished]

        before = view()
        assert before[2] == set(ids[9:])
        add_job(engine.store)
        engine.store.mark_ended(ids[11])
        engine.store.append_event(ids[11], JobEvent, type="job_completed")
        assert view() == before
        assert engine.stats_summary() != before[1]

        # A late final event cannot change the time, even on a fresh replay.
        engine.store.append_event(ids[2], JobEvent, type="job_completed")
        with engine.store.db_engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM job_activity")
        assert view() == before


def test_unfinished_stats_agree_with_full_rows_as_of_one_time(tmp_path: Path) -> None:
    with Engine(state_dir=tmp_path, workflows={}) as engine:
        ids = _seed_stats_jobs(engine.store)
        as_of = datetime.now(UTC)
        listed = engine.unfinished_stats(rating_kind="r", as_of=as_of)
        assert [job.job_id for job in listed] == ids[:8:-1]
        full = engine.stats(job_ids=ids[9:], as_of=as_of)
        for job, row in zip(listed, full, strict=True):
            assert (job.job_id, job.phase, job.cost_usd) == (row.job_id, row.phase, row.cost_usd)
            assert job.rating == _average(row)
            assert job.flags == (["merged"] if (row.workflow_stats or {})["merged"] else [])
        engine.store.sync_evaluations(ids[11], [_rating(1, "late")])
        again = engine.unfinished_stats(rating_kind="r", as_of=as_of)
        assert [job.rating for job in again] == [job.rating for job in listed]
        later = engine.stats(job_ids=ids[9:], as_of=as_of)
        assert [row.evaluations for row in later] == [row.evaluations for row in full]


def test_malformed_workflow_stats_lose_only_their_own_flags(tmp_path: Path) -> None:
    with Engine(state_dir=tmp_path, workflows={}) as engine:
        ids = _seed_stats_jobs(engine.store)
        before = engine.stats_summary()
        with engine.store.db_engine.begin() as conn:
            conn.exec_driver_sql(
                """UPDATE jobs SET checkpoint_summary_json = '{"workflow_stats": [true]}'
                WHERE job_id = ?""",
                (ids[0].hex,),
            )
        flags = {p.phase: p.flags.get("merged", 0) for p in engine.stats_summary().phases}
        expected = {p.phase: p.flags.get("merged", 0) for p in before.phases}
        assert flags == {**expected, Phase.ABANDONED: expected[Phase.ABANDONED] - 1}


def test_rating_order_uses_only_the_requested_kind(tmp_path: Path) -> None:
    with Engine(state_dir=tmp_path, workflows={}) as engine:
        ids = [add_job(engine.store) for _ in range(3)]
        for jid, kind, score in ((ids[0], "other", 10), (ids[1], "retro", 3), (ids[2], "retro", 7)):
            engine.store.sync_evaluations(jid, [_rating(score, kind=kind)])
        rows = engine.stats(sort=JobSort.RATING, rating_kind="retro")
        assert [row.job_id for row in rows] == [ids[2], ids[1], ids[0]]


def test_search_matches_every_word_literally(tmp_path: Path) -> None:
    with closing(Store(tmp_path)) as store:
        fix = add_job(store, title="Équipe: Fix 100% CPU", group_name="repo-a", workflow="code")
        docs = add_job(store, title="Update docs", group_name="repo-a", workflow="ship")
        untitled = add_job(store, group_name="repo-b", workflow="code")
        for search, expected in (
            ("", {fix, docs, untitled}),
            ("fix", {fix}),
            ("REPO-A ship", {docs}),
            ("repo-a missing", set()),
            ("0%", {fix}),
            ("_", set()),
            ("équipe", {fix}),
            ("--- repo", set()),
            ("-", {fix, docs, untitled}),  # every group has one
            ("- code-", set()),
            (str(untitled)[:13], {untitled}),
        ):
            assert {j.job_id for j in store.list_jobs(search=search)} == expected, search
            assert store.count_jobs(search=search) == len(expected)


def test_dashboard_lists_filter_jobs_without_reading_every_row(tmp_path: Path) -> None:
    with Engine(state_dir=tmp_path, workflows={}) as engine:
        store = engine.store
        ids = _seed_stats_jobs(store)
        statements = _queries(store)
        ended = store.list_jobs(ended=True, sort=JobSort.UPDATED, limit=4)
        assert [j.job_id for j in ended] == ids[8:4:-1]
        assert [j.job_id for j in store.list_jobs(ended=False)] == ids[:8:-1]
        assert {j.job_id for j in store.list_jobs(related_to=ids[0])} == {ids[3], ids[4]}
        assert [j.job_id for j in store.list_jobs(related_to=ids[3])] == [ids[0]]
        assert [(g.name, g.ended_jobs) for g in store.list_groups()] == [("g0", 5), ("g1", 4)]
        store.list_jobs(limit=1)
        assert store.count_jobs(ended=True, search="g0") == 5
        store.list_active_jobs()
        store.list_open_waits()
        engine.stats_summary()
        with closing(sqlite3.connect(store.db_path)) as conn:
            steps = [
                row[3]
                for sql, params in statements
                if sql.startswith("SELECT")
                for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)
            ]
        scans = [step for step in steps if re.match(r"SCAN (jobs|waits|turns|events)\b", step)]
        assert scans and all("INDEX" in step for step in scans), scans

        # The API always sends `as_of`. Counting open jobs must not read the ended ones.
        statements.clear()
        assert store.count_jobs(ended=False, as_of=datetime.now(UTC)) == 3
        ((sql, params),) = statements
        with closing(sqlite3.connect(store.db_path)) as conn:
            plan = [row[3] for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)]
        assert any("ix_jobs_open (created_at<?)" in step for step in plan), plan
        assert not any("ix_jobs_created_at" in step or "SCAN" in step for step in plan), plan


def _queries(store: Store) -> list[tuple[str, tuple[Any, ...]]]:
    queries: list[tuple[str, tuple[Any, ...]]] = []

    @sa.event.listens_for(store.db_engine, "before_cursor_execute")
    def capture(_conn: Any, _cursor: Any, stmt: str, params: tuple[Any, ...], *_: Any) -> None:
        queries.append((stmt, params))

    return queries


def test_job_pages_filter_phases_and_scope_aggregates(tmp_path: Path) -> None:
    with closing(Store(tmp_path)) as store:
        ids = {phase: uuid4() for phase in Phase}
        for jid in ids.values():
            add_job(store, jid)
            store.append_event(jid, JobWarningEvent, code="w", message="warn")
        for state, phases in (
            (DesiredState.ABANDONED, (Phase.ABANDONED, Phase.ABANDONING)),
            (DesiredState.PAUSED, (Phase.PAUSING, Phase.PAUSED)),
        ):
            for phase in phases:
                store.transition_desired_state(
                    ids[phase], state, allowed_from=(DesiredState.ACTIVE,)
                )
        store.mark_ended(ids[Phase.COMPLETED])
        store.mark_ended(ids[Phase.ABANDONED], expected_desired_states=(DesiredState.ABANDONED,))
        store.set_last_error(ids[Phase.FAILED], "boom")
        store.record_wait(
            job_id=ids[Phase.WAITING],
            wait_id="w1",
            node="ask",
            task_id="t1",
            ordinal=0,
            wait=QuestionsWait(questions=(Question(prompt="ok?"),)),
        )
        with store.job_lock(ids[Phase.RUNNING]), store.job_lock(ids[Phase.PAUSING]):
            jobs = store.list_jobs()
            assert {j.phase: j.job_id for j in jobs} == ids
            for job in jobs:
                assert job.warning_count == 1
                assert store.list_jobs(phase=job.phase) == [job]
            assert store.list_jobs(phase=Phase.QUEUED, limit=1) == [
                j for j in jobs if j.phase == Phase.QUEUED
            ]
            assert store.list_jobs(phase=Phase.QUEUED, offset=1) == []
            assert store.list_jobs(offset=2) == jobs[2:]
            assert store.list_jobs(limit=1 << 63) == jobs
            with pytest.raises(ValueError, match="limit"):
                store.list_jobs(offset=1 << 63, limit=0)

            queries = _queries(store)
            assert store.list_jobs(offset=1 << 63) == []
            assert store.list_jobs(phase=Phase.COMPLETED, offset=1 << 63) == []
            assert not queries
            assert store.list_jobs(workflow="missing") == []
            assert len(queries) == 1

            queries.clear()
            page = store.list_jobs(limit=2, offset=1)
            assert page == jobs[1:3]
            bounds, waits, warnings, costs = (params for _, params in queries)
            assert bounds == (2, 1)
            assert set(waits) == {j.job_id.hex for j in page if not j.ended_at}
            assert set(warnings) - {"job_warning"} == set(costs) == {j.job_id.hex for j in page}


def test_stats_batches_activity_and_reuses_job_summaries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import castle_steward_engine.engine as engine_mod

    with Engine(state_dir=tmp_path, workflows={}) as engine:
        store = engine.store
        ids = [uuid4() for _ in range(10)]
        for index, jid in enumerate(ids):
            add_job(store, jid)
            store.append_event(jid, JobEvent, type="job_started")
            store.append_event(jid, JobEvent, type="job_completed")
            store.mark_ended(jid)
            store.save_checkpoint_summary(jid, CheckpointSummary(workflow_stats={"n": index}))
        with store.db_engine.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE jobs SET checkpoint_summary_json = '{bad' WHERE job_id = ?", (ids[0].hex,)
            )
        # Verify large histories are processed in bounded batches and previous payloads are freed
        # before the next batch is fetched.
        import weakref

        class _TrackedPayload(str):
            __slots__ = ("__weakref__",)

        batch_sizes: list[int] = []
        prior_refs: list[weakref.ref[str]] = []
        orig_payloads = store.event_payloads_for_jobs

        def _track_batches(job_ids: Any, *, types: Any) -> dict[Any, list[str]]:
            assert all(ref() is None for ref in prior_refs)
            prior_refs.clear()
            batch_sizes.append(len(job_ids))
            tracked: dict[Any, list[str]] = {}
            for jid, payloads in orig_payloads(job_ids, types=types).items():
                wrapped: list[str] = []
                for payload in payloads:
                    item = _TrackedPayload(payload)
                    prior_refs.append(weakref.ref(item))
                    wrapped.append(item)
                tracked[jid] = wrapped
            return tracked

        monkeypatch.setattr(engine_mod, "_STATS_BATCH_SIZE", 4)
        monkeypatch.setattr(store, "event_payloads_for_jobs", _track_batches)
        rows = {row.job_id: row for row in engine.stats()}
        assert batch_sizes == [4, 4, 2]
        assert prior_refs and all(ref() is None for ref in prior_refs)
        assert rows[ids[0]].workflow_stats is None
        assert "workflow stats unavailable" in caplog.text
        assert rows[ids[1]].workflow_stats == {"n": 1}

        # Ended jobs never change, so their events are replayed only once.
        batch_sizes.clear()
        queries = _queries(store)
        assert {row.job_id: row for row in engine.stats()} == rows
        assert not batch_sizes and len(queries) <= 6

        queries.clear()
        assert engine.stats(group="missing") == []
        assert len(queries) == 1


def test_store_lock_path_exclusivity_and_claim_target_path(tmp_path: Path) -> None:
    store = Store(tmp_path)
    try:
        wt_a, wt_b = tmp_path / "wt-a", tmp_path / "wt-b"
        resolved_a = str(wt_a.resolve())
        j1, j2, j3 = uuid4(), uuid4(), uuid4()
        add_job(store, j1, workflow="code", target_path=str(tmp_path))
        add_job(store, j2, workflow="code", target_path=str(tmp_path))

        store.claim_target_path(j1, wt_a)
        store.claim_target_path(j1, wt_a)
        rec1 = store.get_job(j1)
        assert rec1.target_path == resolved_a and rec1.lock_path == resolved_a

        with pytest.raises(JobStateError, match=str(j1)):
            store.claim_target_path(j2, wt_a)
        with pytest.raises(JobStateError, match=str(j1)):
            add_job(store, j3, workflow="ship", lock_path=resolved_a)

        store.claim_target_path(j2, wt_b)
        store.mark_ended(j1)
        add_job(store, j3, workflow="ship", lock_path=resolved_a)
        assert store.get_job(j3).lock_path == resolved_a
        with pytest.raises(JobStateError, match="already ended"):
            store.claim_target_path(j1, wt_a)
    finally:
        store.close()


def test_unify_questions_wait_migration_rewrites_legacy_waits_and_events(tmp_path: Path) -> None:
    cfg, jid, ts = _alembic_cfg(), uuid4(), "2026-12-10T10:00:00+00:00"
    link = {"type": "link", "url": "https://example.com/db"}
    l_text = {"type": "text", "question": "DB?", "context": "Ctx", "version": "v1", "links": [link]}
    opts = [
        {"id": "s", "label": "Stop"},
        {"id": "n", "label": "Skip", "note": None},
        {"id": "f", "label": "Fix", "note": "required"},
    ]
    l_choice = {"type": "choice", "question": "Pick", "is_escalation": True, "options": opts}
    c_rep, t_rep = {"type": "choice", "choice": "f", "note": "g"}, {"type": "text", "text": "pg"}
    cr = {"type": "code_review", "question": "Diff", "diff": {"type": "patch", "path": "/tmp/a.p"}}
    eng = create_sqlite_engine(URL.create("sqlite", database=str(tmp_path / "engine.db")))
    try:
        with eng.begin() as conn:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "f6a7b8c9d0e1")
            conn.exec_driver_sql(
                "INSERT INTO jobs (job_id, workflow, group_name, input_json, desired_state, "
                "created_at, updated_at) VALUES (?, 'demo', 'g', '{}', 'active', ?, ?)",
                (jid.hex, ts, ts),
            )
            w_sql = (
                "INSERT INTO waits (job_id, wait_id, node, task_id, ordinal, wait_json, "
                "opened_at, reply_json, answered_at) VALUES (?, ?, 'ask', ?, 0, ?, ?, ?, ?)"
            )
            seed_w = [("wt", l_text, None), ("wc", l_choice, c_rep), ("wcr", cr, None)]
            for i, (wid, wj, rj) in enumerate(seed_w):
                r_s, a_t = (json.dumps(rj), ts) if rj else (None, None)
                conn.exec_driver_sql(w_sql, (jid.hex, wid, f"t{i}", json.dumps(wj), ts, r_s, a_t))
            a_ev: dict[str, object] = {
                "wait_id": "wc",
                "session_name": "c",
                "agent": {"agent": "c"},
                "wait": l_choice,
            }
            ev_rows: list[tuple[str, dict[str, object]]] = [
                ("wait_opened", {"wait_id": "wt", "wait": l_text}),
                ("agent_wait_opened", a_ev),
                ("reply_recorded", {"wait_id": "wc", "reply": c_rep}),
                ("reply_recorded", {"wait_id": "wt", "reply": t_rep}),
                ("wait_opened", {"wait_id": "wcr", "wait": cr}),
            ]
            e_sql = "INSERT INTO events (job_id, seq, ts, type, payload_json) VALUES (?,?,?,?,?)"
            for seq, (et, flds) in enumerate(ev_rows, 1):
                p = {"seq": seq, "ts": ts, "job_id": str(jid), "type": et, "node": "ask", **flds}
                conn.exec_driver_sql(e_sql, (jid.hex, seq, ts, et, json.dumps(p)))
    finally:
        eng.dispose()

    store = Store(tmp_path)
    try:
        rows = {r.wait_id: r for r in store.list_waits(jid)}
        tw, cw = parse_wait(rows["wt"].wait_json), parse_wait(rows["wc"].wait_json)
        assert isinstance(tw, QuestionsWait) and tw.context == "Ctx" and tw.version == "v1"
        assert tw.questions[0].prompt == "DB?" and tw.questions[0].allow_other and len(tw.links)
        assert isinstance(cw, QuestionsWait) and cw.is_escalation
        cq = cw.questions[0]
        assert not cq.allow_other
        assert [o.note.value for o in cq.options] == ["none", "none", "required"]
        rep = validate_wait_reply(cw, json.loads(rows["wc"].reply_json or ""))
        assert isinstance(rep, QuestionsReply)
        assert (rep.answers[0].choice, rep.answers[0].text) == ("f", "g")
        assert isinstance(parse_wait(rows["wcr"].wait_json), CodeReviewWait)
        e0, e1, e2, e3, e4 = (parse_run_event(r.payload_json) for r in store.list_job_events(jid))
        assert isinstance(e0, WaitOpenedEvent) and isinstance(e0.wait, QuestionsWait)
        assert isinstance(e1, AgentWaitOpenedEvent) and isinstance(e1.wait, QuestionsWait)
        assert not e1.wait.questions[0].allow_other
        assert isinstance(e2, ReplyRecordedEvent) and isinstance(e2.reply, QuestionsReply)
        assert isinstance(e3, ReplyRecordedEvent) and isinstance(e3.reply, QuestionsReply)
        assert e3.reply.answers[0].text == "pg"
        assert isinstance(e4, WaitOpenedEvent) and isinstance(e4.wait, CodeReviewWait)
    finally:
        store.close()


def _breaking_schema_changes(db_path: Path, from_rev: str, to_rev: str) -> list[str]:
    def _snap(conn: sa.Connection) -> dict[str, dict[str, tuple[str, bool, object]]]:
        insp = sa.inspect(conn)
        return {
            t: {
                c["name"]: (str(c["type"]), bool(c["nullable"]), c["default"])
                for c in insp.get_columns(t)
            }
            for t in insp.get_table_names()
            if t != "alembic_version"
        }

    engine = create_sqlite_engine(URL.create("sqlite", database=str(db_path)))
    rewrites: list[str] = []

    def _on_exec(_c: Any, _cur: Any, stmt: str, *_a: Any) -> None:
        if _REWRITE_DDL_RE.search(stmt):
            rewrites.append(stmt.strip())

    try:
        with engine.connect() as conn:
            cfg = _alembic_cfg()
            cfg.attributes["connection"] = conn
            steps = [
                r
                for r in reversed(
                    list(ScriptDirectory.from_config(cfg).walk_revisions(from_rev, to_rev))
                )
                if r.revision != from_rev
            ]
            command.upgrade(cfg, from_rev)
            issues: list[str] = []
            for rev in steps:
                before_epoch = int(conn.exec_driver_sql("PRAGMA user_version").scalar_one())
                before = _snap(conn)
                rewrites.clear()
                sa.event.listen(engine, "before_cursor_execute", _on_exec)
                try:
                    command.upgrade(cfg, rev.revision)
                finally:
                    sa.event.remove(engine, "before_cursor_execute", _on_exec)
                if int(conn.exec_driver_sql("PRAGMA user_version").scalar_one()) > before_epoch:
                    continue
                after = _snap(conn)
                issues.extend(f"{rev.revision} rewrite DDL: {sql}" for sql in rewrites)
                for t, cols in before.items():
                    if t not in after:
                        issues.append(f"{rev.revision} dropped table {t}")
                        continue
                    for c, (typ, nullable, _) in cols.items():
                        nxt = after[t].get(c)
                        if nxt is None or nxt[0] != typ or (nullable and not nxt[1]):
                            issues.append(f"{rev.revision} incompatible column {t}.{c}")
                    issues.extend(
                        f"{rev.revision} non-nullable without default {t}.{c}"
                        for c, (_, nullable, default) in after[t].items()
                        if c not in cols and not nullable and default is None
                    )
            return issues
    finally:
        engine.dispose()


def test_post_epoch_migrations_enforce_schema_epoch_guard(tmp_path: Path) -> None:
    assert not _breaking_schema_changes(tmp_path / "head.db", _EPOCH_INTRO_REVISION, "head")
    assert not _breaking_schema_changes(tmp_path / "add.db", "e1f2a3b4c5d6", "b8a9d6c7e4f2")
    assert _breaking_schema_changes(tmp_path / "break.db", "b8a9d6c7e4f2", "d4e5f6a7b8c9")


def test_store_sync_evaluations_persists_typed_scores_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "st")
    try:
        jid = uuid4()
        add_job(store, jid, workflow="ship")
        astra = Evaluation(
            kind="pr_retrospective",
            rubric_version=1,
            rater="astra_medium",
            agent=AgentSpec(agent="codex", model="gpt-6.3-astra", reasoning_effort="medium"),
            scores={"value": 8, "correctness": 8},
            summary="Solid fix.",
        )
        neon = Evaluation(
            kind="pr_retrospective",
            rubric_version=1,
            rater="neon_medium",
            agent=AgentSpec(agent="antigravity", model="gemini-4-neon-medium"),
            scores={"value": 8, "correctness": 9},
            summary="Clean change.",
        )
        store.sync_evaluations(jid, [astra, neon])
        store.sync_evaluations(jid, [astra, neon])

        other = uuid4()
        add_job(store, other, workflow="ship")
        store.sync_evaluations(other, [neon])
        assert store.list_evaluations([]) == {}
        ratings = store.list_evaluations([jid, *(uuid4() for _ in range(1000)), other, jid])
        assert [(r.rater, r.model, r.reasoning_effort, r.scores) for r in ratings[jid]] == [
            ("astra_medium", "gpt-6.3-astra", "medium", astra.scores),
            ("neon_medium", "gemini-4-neon-medium", None, neon.scores),
        ]
        assert [r.rater for r in ratings[other]] == [neon.rater]
        assert store.list_evaluations([uuid4()]) == {}

        with pytest.raises(sa.exc.IntegrityError), store._engine.begin() as conn:
            conn.exec_driver_sql(
                "INSERT INTO evaluation_scores (evaluation_id, category, score) "
                "VALUES (999999, 'value', 8.0)"
            )

        # Future batch_alter_table("jobs") migrations succeed with existing evaluation FKs.
        from alembic import command
        from alembic.operations import Operations
        from alembic.runtime.migration import MigrationContext

        with store._engine.begin() as conn:
            current_revision = conn.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).scalar_one()
            conn.exec_driver_sql("UPDATE alembic_version SET version_num = 'c423ef382b57'")

        def _fake_batch_upgrade(cfg: Any, _rev: str) -> None:
            conn = cfg.attributes["connection"]
            assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 0
            ops = Operations(MigrationContext.configure(conn, opts={"render_as_batch": True}))
            with ops.batch_alter_table("jobs") as batch_op:
                batch_op.add_column(sa.Column("extra_col", sa.String(), nullable=True))
            conn.exec_driver_sql("UPDATE alembic_version SET version_num = ?", (current_revision,))

        monkeypatch.setattr(command, "upgrade", _fake_batch_upgrade)
        store._migrate()
        with store._engine.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
    finally:
        store.close()
