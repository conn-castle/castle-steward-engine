"""Behavioral tests for engine/human time derivation and stats store/diff helpers."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import sqlalchemy as sa

from castle_steward_coding import github as coding_github
from castle_steward_engine import AgentSpec, Engine, Evaluation, JobSummary, Phase, RunEvent
from castle_steward_engine.events import JobEvent, parse_run_event
from castle_steward_engine.stats import derive_job_stats
from castle_steward_engine.status import CheckpointSummary, DesiredState
from castle_steward_engine.store import Store
from tests.conftest import commit, git, init_repo

_START = datetime(2026, 1, 1, tzinfo=UTC)
_JOB_ID = uuid4()
_Q_WAIT = {"type": "questions", "questions": [{"prompt": "ok?"}]}
_PLANNED = {"wait_id": "w1", "node": "ask", "wait": _Q_WAIT}
_ESCALATION = {
    "wait_id": "w2",
    "node": "ask",
    "session_name": "coder",
    "agent": {"agent": "codex"},
    "wait": {**_Q_WAIT, "is_escalation": True},
}
_REPLY = {
    "wait_id": "w1",
    "node": "ask",
    "reply": {"type": "questions", "answers": [{"text": "go"}]},
}
_WITHDRAW = {"wait_id": "w2", "node": "ask"}


def _m(minute: int) -> datetime:
    return _START + timedelta(minutes=minute)


def _job(phase: Phase = Phase.RUNNING) -> JobSummary:
    ts = _START.isoformat()
    return JobSummary(
        job_id=_JOB_ID,
        workflow="demo",
        group="grp",
        phase=phase,
        desired_state=DesiredState.ACTIVE,
        created_at=ts,
        updated_at=ts,
    )


def _timeline(*steps: tuple[int, str, dict[str, Any]]) -> list[RunEvent]:
    return [
        parse_run_event(
            json.dumps({"seq": i, "ts": _m(m).isoformat(), "job_id": str(_JOB_ID), "type": t, **f})
        )
        for i, (m, t, f) in enumerate(steps, start=1)
    ]


@pytest.mark.parametrize(
    ("phase", "now_min", "steps", "want_engine", "want_wait", "want_waits"),
    [
        # Mixed engine runs, planned wait, escalation, and failure stops all clocks.
        (
            Phase.RUNNING,
            24 * 60,
            [
                (0, "job_started", {}),
                (10, "wait_opened", _PLANNED),
                (12, "job_waiting", {}),
                (40, "reply_recorded", _REPLY),
                (41, "job_started", {}),
                (50, "agent_wait_opened", _ESCALATION),
                (55, "wait_withdrawn", _WITHDRAW),
                (60, "job_failed", {"error": "boom"}),
            ],
            24,
            35,
            (1, 1),
        ),
        # Live running vs queued (no runner lock) and live open wait vs abandoned.
        (Phase.RUNNING, 30, [(0, "job_started", {})], 30, 0, (0, 0)),
        (Phase.QUEUED, 30, [(0, "job_started", {})], 0, 0, (0, 0)),
        (
            Phase.WAITING,
            30,
            [(0, "job_started", {}), (10, "wait_opened", _PLANNED), (11, "job_waiting", {})],
            10,
            20,
            (1, 0),
        ),
        (
            Phase.ABANDONED,
            30,
            [(0, "job_started", {}), (10, "wait_opened", _PLANNED), (20, "job_abandoned", {})],
            10,
            10,
            (1, 0),
        ),
        # Overlapping waits count union (not double); pause & fail suspend open waits.
        (
            Phase.FAILED,
            120,
            [
                (0, "job_started", {}),
                (5, "wait_opened", _PLANNED),
                (10, "agent_wait_opened", _ESCALATION),
                (15, "job_paused", {}),
                (45, "job_resumed", {}),
                (55, "reply_recorded", _REPLY),
                (60, "job_failed", {"error": "boom"}),
            ],
            5,
            25,
            (1, 1),
        ),
        # Shutdown drain (`job_queued`) preserves prior engine work; crash gap does not.
        (
            Phase.COMPLETED,
            120,
            [
                (0, "job_started", {}),
                (30, "job_queued", {}),
                (45, "job_started", {}),
                (50, "job_completed", {}),
            ],
            35,
            0,
            (0, 0),
        ),
        (
            Phase.COMPLETED,
            120,
            [(0, "job_started", {}), (100, "job_started", {}), (110, "job_completed", {})],
            10,
            0,
            (0, 0),
        ),
        # Re-opening the same wait_id after withdrawal does not double-count it.
        (
            Phase.COMPLETED,
            30,
            [
                (0, "job_started", {}),
                (5, "wait_opened", _PLANNED),
                (10, "wait_withdrawn", {"wait_id": "w1", "node": "ask"}),
                (12, "wait_opened", _PLANNED),
                (15, "reply_recorded", _REPLY),
                (20, "job_completed", {}),
            ],
            12,
            8,
            (1, 0),
        ),
    ],
)
def test_derive_job_stats_activity(
    phase: Phase,
    now_min: int,
    steps: list[tuple[int, str, dict[str, Any]]],
    want_engine: int,
    want_wait: int,
    want_waits: tuple[int, int],
) -> None:
    st = derive_job_stats(_job(phase), _timeline(*steps), now=_m(now_min))
    assert (st.engine_seconds, st.human_wait_seconds) == (want_engine * 60, want_wait * 60)
    assert (st.planned_wait_count, st.escalation_wait_count) == want_waits


def test_store_rejects_naive_bounds_and_diff_stats_counts_binary_files(
    tmp_path: Path, isolate_git_env: None
) -> None:
    del isolate_git_env
    store = Store(tmp_path / "st")
    try:
        with pytest.raises(ValueError, match="timezone-aware"):
            store.list_jobs(since=datetime(2026, 1, 1))
        with pytest.raises(ValueError, match="timezone-aware"):
            store.list_jobs(until=datetime(2026, 1, 1))
    finally:
        store.close()

    repo = init_repo(tmp_path)
    base = coding_github.head_sha(repo)
    (repo / "img.bin").write_bytes(b"\x00\x01\x02\x03")
    git(repo, "add", "img.bin")
    commit(repo, "note.txt", "a\nb\n", "add binary and text")
    head = coding_github.head_sha(repo)
    assert coding_github.diff_stats(repo, base, head) == coding_github.DiffStats(
        files=2, added=2, deleted=0
    )


def test_engine_stats_batches_queries_without_n_plus_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rating = Evaluation(
        kind="pr_retrospective",
        rubric_version=1,
        rater="r1",
        agent=AgentSpec(agent="codex", model="m1"),
        scores={"value": 9},
        summary="Good.",
    )
    with Engine(state_dir=tmp_path / "st", workflows={}) as engine:
        job_ids = [uuid4() for _ in range(15)]
        for idx, jid in enumerate(job_ids):
            engine.store.create_job(jid, workflow="demo", input_json="{}", group="grp")
            engine.store.append_event(jid, JobEvent, type="job_started")
            engine.store.append_event(jid, JobEvent, type="job_completed")
            engine.store.mark_ended(jid)
            engine.store.save_checkpoint_summary(
                jid, CheckpointSummary(workflow_stats={"rounds": idx})
            )
            engine.store.sync_evaluations(jid, [rating])
        # Corrupt one summary to verify graceful fallback without failing the whole query.
        with engine.store._engine.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE jobs SET checkpoint_summary_json = '{bad' WHERE job_id = ?",
                (job_ids[0].hex,),
            )

        queries: list[str] = []

        def _capture(_c: Any, _cur: Any, stmt: str, *_a: Any) -> None:
            queries.append(stmt)

        sa.event.listen(engine.store._engine, "before_cursor_execute", _capture)
        try:
            with caplog.at_level(logging.WARNING, logger="castle_steward_engine.engine"):
                rows = engine.stats(group="grp")
            assert len(rows) == 15
            # Constant batched queries (jobs, warnings, costs, evaluations, events) — no N+1.
            assert len(queries) <= 6, f"Expected batched queries, got {len(queries)}: {queries}"
            by_id = {row.job_id: row for row in rows}
            assert by_id[job_ids[0]].workflow_stats is None
            assert by_id[job_ids[1]].workflow_stats == {"rounds": 1}
            assert len(by_id[job_ids[1]].evaluations) == 1
            assert "workflow stats unavailable" in caplog.text

            queries.clear()
            assert engine.stats(group="missing") == []
            assert len(queries) == 1
        finally:
            sa.event.remove(engine.store._engine, "before_cursor_execute", _capture)
