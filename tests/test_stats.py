"""Behavioral tests for engine/human time derivation and stats store/diff helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from castle_steward_coding import git_ops, github
from castle_steward_engine import Phase
from castle_steward_engine.sdk.events import RunEvent, parse_run_event
from castle_steward_engine.stats import derive_job_activity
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
        # A job whose final event is missing still counts up to when it ended.
        (Phase.COMPLETED, 30, [(0, "job_started", {})], 30, 0, (0, 0)),
        (
            Phase.ABANDONED,
            30,
            [(0, "job_started", {}), (10, "wait_opened", _PLANNED), (11, "job_waiting", {})],
            10,
            20,
            (1, 0),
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
def test_derive_job_activity(
    phase: Phase,
    now_min: int,
    steps: list[tuple[int, str, dict[str, Any]]],
    want_engine: int,
    want_wait: int,
    want_waits: tuple[int, int],
) -> None:
    st = derive_job_activity(_timeline(*steps), phase=phase, now=_m(now_min))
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
    base = git_ops.head_sha(repo)
    (repo / "img.bin").write_bytes(b"\x00\x01\x02\x03")
    git(repo, "add", "img.bin")
    commit(repo, "note.txt", "a\nb\n", "add binary and text")
    head = git_ops.head_sha(repo)
    assert github.DiffStats.from_counts(git_ops.diff_counts(repo, base, head)) == github.DiffStats(
        files=2, added=2, deleted=0
    )
