"""Behavioral tests for `Supervisor`, Starlette HTTP/SSE API, security guards, and SIGTERM."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from starlette.testclient import TestClient

from castle_steward_coding import CODE_WORKFLOW
from castle_steward_engine import (
    AgentLayer,
    EngineDrainingError,
    EngineError,
    JobDir,
    JobStateError,
    Phase,
    ServeSettings,
    Supervisor,
    SupervisorBusyError,
)
from castle_steward_engine.sdk import waits
from castle_steward_engine.sdk.events import NodeSummary, StepEvent
from castle_steward_engine.sdk.graph import END, Graph
from castle_steward_engine.sdk.job import (
    ChildJob,
    ChildResult,
    Evaluation,
    JobInfo,
    JobLabel,
    StartInfo,
)
from castle_steward_engine.sdk.providers import AgentSpec
from castle_steward_engine.sdk.workflow import Workflow
from castle_steward_engine.serve import build_allowed_hosts, create_app, validate_bind_host
from castle_steward_engine.status import CheckpointSummary, DesiredState
from castle_steward_engine.testing import SimulatedCrash
from tests.coding_fakes import fake_al
from tests.conftest import DemoInput, DemoState, add_job, init_repo, init_worktree, write_app_key


class _DemoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str


class _DemoState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    input: _DemoInput
    answer: str = ""


def _wait_workflow() -> Workflow:
    g: Graph[_DemoState] = Graph()
    g.wait(
        "ask",
        ask=lambda s: waits.QuestionsWait(
            questions=(waits.Question(prompt=f"Approve {s.input.name}?"),),
            badge=waits.WaitBadge(label="Task Check", tone="warning"),
            version="v1",
        ),
        then=lambda _s, reply: {"answer": reply.answers[0].text},
    ).entry("ask").edge("ask", END)
    return Workflow(
        name="demo",
        input=_DemoInput,
        state=_DemoState,
        graph=g,
        label=lambda inp: JobLabel(group="grp", title=inp.name),
    )


class _FakeHandle:
    def __init__(self, rc: int | None = None) -> None:
        self.rc = rc

    def poll(self) -> int | None:
        return self.rc


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _sup(path: Path, max_runners: int = 1, **options: Any) -> Supervisor:
    # Keep background polls out of tests that explicitly drive the supervisor.
    if "workflows" not in options:
        options["workflows"] = {"demo": _wait_workflow()}
    return Supervisor(path, max_runners=max_runners, poll_interval_seconds=60, **options)


@pytest.fixture(name="sup")
def demo_supervisor(tmp_path: Path) -> Iterator[Supervisor]:
    with _sup(tmp_path / "st", spawner=lambda _: _FakeHandle(0)) as sup:
        yield sup


def _client(sup: Supervisor, settings: ServeSettings | None = None) -> TestClient:
    return TestClient(
        create_app(sup, settings=settings or ServeSettings()), base_url="http://127.0.0.1:8420"
    )


@pytest.mark.parametrize(
    "phase", [Phase.COMPLETED, Phase.ABANDONED, Phase.ABANDONING, Phase.FAILED]
)
def test_http_wait_replies_close_with_the_job_state(sup: Supervisor, phase: Phase) -> None:
    job_id = sup.engine.start("demo", {"name": "alpha"}).job_id
    wait_id = sup.engine.run(job_id).pending_waits[0].wait_id
    if phase == Phase.ABANDONED:
        sup.engine.abandon(job_id)
    elif phase == Phase.ABANDONING:
        sup.store.transition_desired_state(
            job_id, DesiredState.ABANDONED, allowed_from=(DesiredState.ACTIVE,)
        )
    elif phase == Phase.COMPLETED:
        sup.store.mark_ended(job_id)
    elif phase == Phase.FAILED:
        sup.store.set_last_error(job_id, "runner failed")

    with _client(sup) as client:
        job_url = f"/api/jobs/{job_id}"
        reply_url = f"{job_url}/waits/{wait_id}/reply"
        reply = waits.QuestionsReply(answers=(waits.Answer(text="go"),))
        payload = {"value": reply.model_dump(mode="json")}
        assert client.get(job_url).json()["phase"] == phase
        assert client.get("/api/waits").json()["waits"] == []
        assert client.post(reply_url, json=payload).status_code == 409
        # The write must also reject a reply if the state changed after preflight.
        with pytest.raises(JobStateError, match="Cannot reply"):
            sup.store.record_reply(job_id, wait_id, reply)
        assert [w.wait_id for w in sup.store.list_unanswered_waits(job_id)] == [wait_id]

        if phase == Phase.FAILED:
            assert client.post(f"{job_url}/resume", json={}).json()["phase"] == "waiting"
            assert [w["wait_id"] for w in client.get("/api/waits").json()["waits"]] == [wait_id]
            assert client.post(reply_url, json=payload).status_code == 200


def test_http_api_security(tmp_path: Path, sup: Supervisor) -> None:
    with _client(sup) as client:
        with pytest.raises(SupervisorBusyError):
            Supervisor(tmp_path / "st", max_runners=1, poll_interval_seconds=1.0)

        assert client.get("/api/health").json()["status"] == "ok"
        assert [w["name"] for w in client.get("/api/workflows").json()["workflows"]] == ["demo"]

        # Security guards: TrustedHost (400), non-JSON POST (415), invalid query/body (422).
        assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
        plain = client.post("/api/jobs", content="{}", headers={"content-type": "text/plain"})
        assert plain.status_code == 415
        assert client.post("/api/updates/check").status_code == 415
        assert client.post("/api/updates/check", json={"force": True}).status_code == 422
        inactive = client.post("/api/updates/check", json={})
        assert inactive.status_code == 503 and "auto_update" in inactive.json()["message"]
        assert client.get("/api/jobs?bogus=1").status_code == 422
        assert client.post("/api/jobs", json={"workflow": "demo", "input": {}}).status_code == 422


def test_corrupt_wait_is_server_error(sup: Supervisor) -> None:
    # Corrupted persisted wait JSON must surface as 500 (server fault), never 422.
    jid = sup.engine.start("demo", {"name": "corrupt"}).job_id
    wait_id = sup.engine.run(jid).pending_waits[0].wait_id
    with sup.store.db_engine.begin() as conn:
        conn.exec_driver_sql("UPDATE waits SET wait_json = ?", ('{"type": "removed_wait"}',))
    app = create_app(sup, settings=ServeSettings())
    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        assert client.get("/api/waits").status_code == 500
        assert client.get(f"/api/jobs/{jid}").status_code == 500
        body = {"value": {"answers": [{"text": "x"}]}}
        assert client.post(f"/api/jobs/{jid}/waits/{wait_id}/reply", json=body).status_code == 500


def test_http_lifecycle_and_sse_replay(tmp_path: Path) -> None:
    settings = ServeSettings(poll_interval_seconds=60.0)

    def _inline_spawner(job_id: UUID) -> _FakeHandle:
        sup.engine.run(job_id)
        return _FakeHandle(rc=0)

    with _sup(tmp_path / "st", 4, spawner=_inline_spawner) as sup:
        app = create_app(sup, settings=settings, sse_replay_batch_size=2)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            # Create job -> spawns immediately -> pauses at wait -> visible in jobs & waits.
            resp = client.post("/api/jobs", json={"workflow": "demo", "input": {"name": "alpha"}})
            assert resp.status_code == 201
            job_id = resp.json()["job_id"]
            assert resp.json()["phase"] == "waiting" and resp.json()["title"] == "alpha"
            assert [
                j["job_id"] for j in client.get("/api/jobs?phase=waiting&group=grp").json()["jobs"]
            ] == [job_id]
            overflow_page = client.get("/api/jobs?offset=9223372036854775808")
            assert overflow_page.status_code == 200 and overflow_page.json()["jobs"] == []

            waits_out = client.get("/api/waits?group=grp").json()["waits"]
            assert len(waits_out) == 1 and waits_out[0]["job_id"] == job_id
            assert waits_out[0]["wait"]["badge"] == {"label": "Task Check", "tone": "warning"}
            assert client.get(f"/api/jobs/{job_id}").json()["input"] == {"name": "alpha"}
            wait_id = waits_out[0]["wait_id"]

            # Stale wait version -> 409; valid reply -> completes job cleanly.
            reply_url = f"/api/jobs/{job_id}/waits/{wait_id}/reply"
            value = {"answers": [{"text": "go"}]}
            assert (
                client.post(reply_url, json=dict(value=value, version="wrong")).status_code == 409
            )
            replied = client.post(reply_url, json=dict(value=value, version="v1"))
            assert replied.status_code == 200 and replied.json()["phase"] == "completed"
            assert sup.engine.read_checkpoint_state(UUID(job_id)) == {
                "input": {"name": "alpha"},
                "answer": "go",
            }
            assert replied.json()["target_path"] is None
            assert client.get("/api/waits").json()["waits"] == []

            # Per-job events pagination and unknown job 404.
            ev_all = client.get(f"/api/jobs/{job_id}/events").json()["events"]
            assert ev_all[0]["type"] == "job_created" and ev_all[-1]["type"] == "job_completed"
            ev_page = client.get(f"/api/jobs/{job_id}/events?after_seq=1&limit=2").json()["events"]
            assert [e["seq"] for e in ev_page] == [2, 3]
            assert client.get(f"/api/jobs/{uuid4()}").status_code == 404

            # Control endpoints on a paused job (pause / abandon) plus legacy event replay.
            j2_id = sup.engine.start("demo", {"name": "beta"}).job_id
            assert client.post(f"/api/jobs/{j2_id}/pause", json={}).json()["phase"] == "paused"
            legacy_turn = {
                "seq": 3,
                "ts": "2026-12-01T00:00:00Z",
                "job_id": str(j2_id),
                "type": "turn_started",
                "node": "ask",
                "session_name": "lead",
                "turn_key": "t1:0",
                "attempt": 1,
                "agent": {"agent": "codex"},
                "extra_legacy": True,
            }
            with sup.store.db_engine.begin() as conn:
                conn.exec_driver_sql(
                    "INSERT INTO events (job_id, seq, ts, type, payload_json) "
                    "VALUES (?, 3, ?, 'turn_started', ?)",
                    (j2_id.hex, legacy_turn["ts"], json.dumps(legacy_turn)),
                )
            assert client.post(f"/api/jobs/{j2_id}/abandon", json={}).json()["phase"] == "abandoned"
            j2_ev_resp = client.get(f"/api/jobs/{j2_id}/events")
            assert j2_ev_resp.status_code == 200
            j2_events = j2_ev_resp.json()["events"]
            assert legacy_turn in j2_events and j2_events[-1]["type"] == "job_abandoned"

            with client.stream("GET", "/api/events") as stream:
                lines = stream.iter_lines()
                for draining in (False, True):
                    if draining:
                        sup.drain("2.0.0")
                    assert "event: ready" in lines
                    data = next(line for line in lines if line.startswith("data: "))
                    assert json.loads(data.removeprefix("data: ")) == {
                        "latest_event_id": sup.latest_event_id()
                    }
                sup.clear_drain()

            # SSE: Last-Event-ID replay (paged across batch_size=2) preserves legacy events
            # without blocking later events, and resets on invalid ID.
            seen_events: list[str] = []
            seen_data: list[str] = []
            with client.stream("GET", "/api/events", headers={"Last-Event-ID": "0"}) as stream:
                for line in stream.iter_lines():
                    if line.startswith("event: "):
                        seen_events.append(line.removeprefix("event: "))
                    elif line.startswith("data: "):
                        seen_data.append(line.removeprefix("data: "))
                        if seen_events and seen_events[-1] == "job_abandoned":
                            break
            assert {"job_created", "job_completed", "turn_started", "job_abandoned"} <= set(
                seen_events
            )
            assert any(json.loads(raw) == legacy_turn for raw in seen_data)

            reset_lines: list[str] = []
            with client.stream(
                "GET", "/api/events", headers={"Last-Event-ID": "not-an-int"}
            ) as stream:
                for line in stream.iter_lines():
                    reset_lines.append(line)
                    if line.startswith("data: "):
                        break
            reset_body = "\n".join(reset_lines)
            assert "event: reset" in reset_body and "malformed_last_event_id" in reset_body


def test_stats_filters_and_evaluations(sup: Supervisor) -> None:
    with _client(sup, ServeSettings(poll_interval_seconds=60)) as client:
        job_id = sup.engine.start("demo", {"name": "alpha"}).job_id
        sup.engine.run(job_id)  # stops at the planned human wait

        def _stats(**params: str) -> list[dict[str, object]]:
            rows: list[dict[str, object]] = client.get("/api/stats", params=params).json()["stats"]
            return rows

        (row,) = _stats(group="grp", workflow="demo")
        assert (row["job_id"], row["title"], row["phase"], row["workflow_stats"]) == (
            str(job_id),
            "alpha",
            "waiting",
            None,
        )
        assert (row["planned_wait_count"], row["escalation_wait_count"]) == (1, 0)
        assert cast(float, row["human_wait_seconds"]) > 0

        assert row["evaluations"] == []
        rating = Evaluation(
            kind="pr_retrospective",
            rubric_version=1,
            rater="astra_medium",
            agent=AgentSpec(agent="codex", model="gpt-6.3-astra", reasoning_effort="medium"),
            scores={"value": 8, "verification": 9},
            summary="Solid fix.",
        )
        sup.engine.store.sync_evaluations(job_id, [rating])
        (saved,) = cast(list[dict[str, object]], _stats()[0]["evaluations"])
        assert saved.pop("created_at")
        assert saved == {
            **rating.model_dump(exclude={"agent"}),
            "agent": "codex",
            "model": "gpt-6.3-astra",
            "reasoning_effort": "medium",
        }

        (full,) = _stats(job_ids=f"{job_id},{uuid4()}")
        query = "group=grp&rating_kind=pr_retrospective"
        (listed,) = client.get(f"/api/stats/unfinished?{query}").json()["jobs"]
        assert (listed.pop("rating"), listed.pop("flags")) == (8.5, [])
        assert listed.pop("human_wait_seconds") >= cast(float, full["human_wait_seconds"])
        assert listed.items() <= full.items()  # without the workflow statistics and evaluations
        assert client.get(f"/api/stats/unfinished?{query}&search=a").status_code == 422
        assert client.get("/api/stats?job_ids=bogus").status_code == 422

        created_at = cast(str, row["created_at"])
        assert len(_stats(since=created_at)) == 1 and _stats(until=created_at) == []
        assert _stats(group="other") == [] and _stats(workflow="other") == []
        assert client.get("/api/stats?since=yesterday").status_code == 422

        assert len(_stats(limit="1")) == 1 and _stats(limit="1", offset="1") == []
        assert len(_stats(search="ALPHA", descending="false")) == 1
        assert client.get("/api/stats?sort=cost").status_code == 422  # unfinished jobs still change
        page = client.get("/api/stats?search=alpha&offset=1").json()
        assert (page["stats"], page["total"]) == ([], 1)
        assert client.get("/api/stats/summary?search=beta").json()["phases"] == []
        assert client.get("/api/stats?limit=501").status_code == 422
        assert client.get("/api/stats/summary?group=grp").json()["phases"] == []
        sup.engine.abandon(job_id)
        assert len(_stats(ended="true", sort="cost")) == 1
        summary = client.get("/api/stats/summary?group=grp").json()
        assert summary["phases"] == [{"phase": "abandoned", "jobs": 1, "flags": {}}]
        assert client.get("/api/stats/summary?group=other").json()["phases"] == []
        assert client.get("/api/stats/summary?limit=1").status_code == 422


def test_dashboard_job_lists_split_open_and_ended_jobs(sup: Supervisor) -> None:
    with _client(sup, ServeSettings(poll_interval_seconds=60)) as client:
        open_id = str(sup.engine.start("demo", {"name": "open"}).job_id)
        ended = sup.engine.start("demo", {"name": "ended"}).job_id
        sup.engine.abandon(ended)

        def _ids(query: str) -> list[str]:
            return [job["job_id"] for job in client.get(f"/api/jobs?{query}").json()["jobs"]]

        assert _ids("ended=false") == [open_id]
        assert _ids("ended=true&sort=updated") == [str(ended)]
        assert _ids(f"related_to={open_id}") == []
        assert _ids("sort=created&descending=false") == [open_id, str(ended)]
        for query, total in (("limit=1", 2), ("search=ended", 1), ("phase=queued", None)):
            assert client.get(f"/api/jobs?{query}").json()["total"] == total
        # Open jobs' costs and update times change, so pages sorted by them could repeat rows.
        for query in (
            "sort=bogus",
            "sort=engine_time",
            "sort=cost",
            "ended=false&sort=updated",
            "search=" + "x" * 201,
        ):
            assert client.get(f"/api/jobs?{query}").status_code == 422
        assert client.get("/api/groups").json() == {"groups": [{"name": "grp", "ended_jobs": 1}]}

        # Later pages can repeat `as_of` to stay steady while more jobs end or start.
        as_of = client.get("/api/stats").json()["as_of"]
        sup.engine.abandon(UUID(open_id))
        sup.engine.start("demo", {"name": "later"})
        for path, then, now in (
            ("/api/jobs?ended=true", 1, 2),
            ("/api/jobs?ended=false", 1, 1),
            ("/api/stats?", 2, 3),
        ):
            page = client.get(f"{path}&as_of={as_of}").json()
            assert (page["total"], page["as_of"]) == (then, as_of)
            assert client.get(path).json()["total"] == now
        assert _ids(f"ended=false&as_of={as_of}") == [open_id]
        totals = client.get(f"/api/stats/summary?as_of={as_of}").json()
        assert sum(phase["jobs"] for phase in totals["phases"]) == 1


@pytest.mark.usefixtures("isolate_git_env")
def test_code_start_rejects_missing_checkout_and_persists_valid_target(tmp_path: Path) -> None:
    checkout = init_repo(tmp_path)
    with Supervisor(
        tmp_path / "st",
        max_runners=1,
        poll_interval_seconds=60.0,
        workflows={"code": CODE_WORKFLOW},
        agent_layer=fake_al(),
    ) as sup:
        raw = {"task": "Check header", "checkout": str(tmp_path / "missing")}
        with _client(sup, ServeSettings(poll_interval_seconds=60)) as client:
            response = client.post("/api/jobs", json={"workflow": "code", "input": raw})
            assert response.status_code == 422 and response.json()["error"] == "StartRejectedError"
            assert "Checkout directory does not exist" in response.json()["message"]
            assert sup.list_jobs() == [] and sup.latest_event_id() == 0

            job_id = sup.engine.start("code", {**raw, "checkout": checkout}).job_id
            queued = client.get(f"/api/jobs/{job_id}")
            assert queued.status_code == 200
            assert queued.json()["phase"] == "queued"
            assert queued.json()["target_path"] == str(checkout.resolve())


def test_slow_start_check_does_not_block_drain(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def check(_state: _DemoState, _info: StartInfo) -> None:
        entered.set()
        assert release.wait(timeout=5)

    workflows = {"demo": replace(_wait_workflow(), validate_start=check)}
    with _sup(tmp_path, workflows=workflows) as sup, ThreadPoolExecutor() as pool:
        slow = pool.submit(sup.create_job, "demo", {"name": "slow"})
        try:
            assert entered.wait(timeout=5)
            pool.submit(sup.drain, "9.9.9").result(timeout=5)
        finally:
            release.set()
        with pytest.raises(EngineDrainingError):
            slow.result(timeout=5)
        assert sup.list_jobs() == []


def test_supervisor_max_runners_crash_recording_and_startup_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handles: dict[UUID, _FakeHandle] = {}

    def _spawner(job_id: UUID) -> _FakeHandle:
        h = _FakeHandle(rc=None)
        handles[job_id] = h
        return h

    st = tmp_path / "st"
    # Long poll interval keeps manual `poll_once()` deterministic with zero watcher races.
    with _sup(st, spawner=_spawner) as sup:
        j1 = sup.create_job("demo", {"name": "one"}).job_id
        j2 = sup.create_job("demo", {"name": "two"}).job_id
        assert list(handles) == [j1]

        # Non-zero exit marks FAILED + JobFailedEvent (no spin-retry) and schedules j2 FIFO.
        handles[j1].rc = 137
        sup.poll_once()
        st1 = sup.engine.inspect(j1)
        assert st1.phase == Phase.FAILED and "137" in (st1.last_error or "")
        assert list(handles) == [j1, j2]

        # Abandon + reap j2 frees the slot; resuming j1 spawns it again.
        sup.abandon(j2)
        handles[j2].rc = 0
        sup.poll_once()
        sup.resume(j1)
        assert handles[j1].rc is None

        # Resuming before a failed handle is reaped must not let the stale exit code re-fail it,
        # even when a poll runs mid-resume (which requires resume not to hold the supervisor lock).
        engine_resume = sup.engine.resume

        def _resume_then_poll(job_id: UUID, **kwargs: Any) -> Any:
            status = engine_resume(job_id, **kwargs)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(sup.poll_once).result(timeout=5.0)
            return status

        with monkeypatch.context() as mp:
            mp.setattr(sup.engine, "resume", _resume_then_poll)
            sup.store.set_last_error(j1, "boom")
            handles[j1].rc = 1
            sup.resume(j1)
        sup.poll_once()
        assert sup.engine.inspect(j1).phase != Phase.FAILED and handles[j1].rc is None

        # Seed a dead abandoning job + a stale pre-checkpoint wait (crash before interrupt commit).
        j3 = sup.engine.start("demo", {"name": "three"}).job_id
        sup.store.transition_desired_state(
            j3, DesiredState.ABANDONED, allowed_from=(DesiredState.ACTIVE,)
        )
        j4 = sup.engine.start("demo", {"name": "four"}).job_id
        sup.store.record_wait(
            job_id=j4,
            wait_id="w-stale",
            node="ask",
            task_id="t1",
            ordinal=0,
            wait=waits.QuestionsWait(questions=(waits.Question(prompt="stale?"),)),
        )

    # Restart finalizes the dead abandoning job and schedules j4 despite its stale wait.
    with _sup(st, 3, spawner=_spawner) as sup:
        assert sup.engine.inspect(j3).phase == Phase.ABANDONED
        assert j4 in handles
        assert sup.engine.run(j4).phase == Phase.WAITING
        assert all(w.wait_id != "w-stale" for w in sup.store.list_unanswered_waits(j4))
        # External CLI write (even interleaved with an HTTP call) is scheduled on poll;
        # leaving an active job also seeds the incompatible-workflow startup check below.
        j5 = sup.engine.start("demo", {"name": "active"}).job_id
        sup._sync_events_and_notify()
        assert j5 not in handles
        sup.poll_once()
        assert j5 in handles
    with (
        pytest.raises(EngineError, match="Incompatible active job"),
        Supervisor(st, max_runners=1, poll_interval_seconds=60.0, workflows={}, spawner=_spawner),
    ):
        pass


def test_supervisor_resume_concurrent_reply_pause_and_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned: dict[UUID, list[_FakeHandle]] = {}

    def _spawner(job_id: UUID) -> _FakeHandle:
        spawned.setdefault(job_id, []).append(handle := _FakeHandle(rc=None))
        return handle

    with (
        _sup(tmp_path / "st", 2, spawner=_spawner) as sup,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        # 1) Reply + poll during a failed resume still schedules the answered job on next poll,
        # and a persistent DB error in the watcher waits instead of busy-looping.
        w_id = sup.engine.start("demo", {"name": "wait"}).job_id
        wait_id = sup.engine.run(w_id).pending_waits[0].wait_id
        entered, release = threading.Event(), threading.Event()
        queue_failed = threading.Event()
        queue_failures = 0

        def _failing_resume(_job_id: UUID, **_kwargs: Any) -> Any:
            entered.set()
            assert release.wait(timeout=5.0)
            raise RuntimeError("sqlite busy")

        def _failing_advance_queues() -> bool:
            nonlocal queue_failures
            queue_failures += 1
            queue_failed.set()
            raise RuntimeError("queue down")

        with monkeypatch.context() as mp:
            mp.setattr(sup.engine, "resume", _failing_resume)
            res_fut = pool.submit(sup.resume, w_id)
            assert entered.wait(timeout=5.0)
            try:
                sup.reply(w_id, wait_id, {"answers": [{"text": "ok"}]})
                sup.poll_once()
                assert w_id not in spawned
                mp.setattr(sup.store, "advance_queues", _failing_advance_queues)
            finally:
                release.set()
                with pytest.raises(RuntimeError, match="sqlite busy"):
                    res_fut.result(timeout=5.0)
            assert queue_failed.wait(timeout=5.0)
            time.sleep(0.1)
            assert queue_failures == 1 and w_id not in spawned

        # A transient DB error while _try_spawn reads waits must also keep the retry pending
        # without busy-looping until a later poll succeeds.
        wait_failures = 0

        def _failing_list_waits(_job_id: UUID) -> Any:
            nonlocal wait_failures
            wait_failures += 1
            raise RuntimeError("database is locked")

        with monkeypatch.context() as mp:
            mp.setattr(sup.store, "list_waits", _failing_list_waits)
            sup.poll_once()
            time.sleep(0.1)
            assert wait_failures == 1 and w_id not in spawned
        sup.poll_once()
        assert len(spawned[w_id]) == 1

        # 2) Pause during resume (holding job_lock, no prior handle) keeps its PAUSING placeholder.
        p_id = sup.engine.start("demo", {"name": "pause"}).job_id
        sup.engine.pause(p_id)
        entered.clear()
        release.clear()
        orig_append = sup.store.append_event

        def _paused_append(job_id: UUID, event_cls: Any, **fields: Any) -> Any:
            if job_id == p_id and fields.get("type") == "job_resumed":
                entered.set()
                assert release.wait(timeout=5.0)
            return orig_append(job_id, event_cls, **fields)

        notified = threading.Event()
        sup.subscribe(notified.set)
        with monkeypatch.context() as mp:
            mp.setattr(sup.store, "append_event", _paused_append)
            res_fut2 = pool.submit(sup.resume, p_id)
            assert entered.wait(timeout=5.0)
            try:
                assert sup.pause(p_id).phase == Phase.PAUSING
                notified.clear()
            finally:
                release.set()
                res_fut2.result(timeout=5.0)
        sup.poll_once()
        assert notified.is_set() and sup.engine.inspect(p_id).phase == Phase.PAUSED

    # 3) stop() waits for an in-flight resume instead of closing the engine underneath it.
    sup2 = _sup(tmp_path / "st2", spawner=_spawner)
    sup2.start()
    s_id = sup2.engine.start("demo", {"name": "stop"}).job_id
    sup2.engine.pause(s_id)
    s_entered, s_release = threading.Event(), threading.Event()
    orig_resume2 = sup2.engine.resume

    def _slow_resume(job_id: UUID, **kwargs: Any) -> Any:
        s_entered.set()
        assert s_release.wait(timeout=5.0)
        return orig_resume2(job_id, **kwargs)

    with ThreadPoolExecutor(max_workers=2) as pool2, monkeypatch.context() as mp:
        mp.setattr(sup2.engine, "resume", _slow_resume)
        res_fut3 = pool2.submit(sup2.resume, s_id)
        assert s_entered.wait(timeout=5.0)
        stop_fut = pool2.submit(sup2.stop)
        deadline = time.monotonic() + 5.0
        while not sup2._stopped and time.monotonic() < deadline:
            time.sleep(0.005)
        assert sup2._stopped and not stop_fut.done()
        s_release.set()
        assert res_fut3.result(timeout=5.0).phase == Phase.QUEUED
        stop_fut.result(timeout=5.0)


def test_bind_host_guard_and_settings_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    validate_bind_host("127.0.0.1", allow_non_loopback=False)
    validate_bind_host("::1", allow_non_loopback=False)
    validate_bind_host("localhost", allow_non_loopback=False)
    with pytest.raises(ValueError, match="allow-non-loopback"):
        validate_bind_host("0.0.0.0", allow_non_loopback=False)
    validate_bind_host("0.0.0.0", allow_non_loopback=True)
    hosts = build_allowed_hosts("0.0.0.0", ("fd7a:115c:a1e0::1",))
    assert "0.0.0.0" not in hosts and "[fd7a:115c:a1e0::1]" in hosts

    monkeypatch.setenv("STEW_ENGINE_SERVE_PORT", "9001")
    monkeypatch.setenv("STEW_ENGINE_SERVE_MAX_RUNNERS", "4")
    assert ServeSettings().port == 9001
    assert ServeSettings(port=9002).port == 9002 and ServeSettings(port=9002).max_runners == 4


def test_extra_wheel_release_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://env.example/repos/acme/plugin.v2/releases/latest"
    key_file, fifo = tmp_path / "app.pem", tmp_path / "fifo"
    os.mkfifo(fifo, 0o600)
    monkeypatch.setenv("STEW_ENGINE_EXTRA_WHEEL_RELEASE_URL", url)
    monkeypatch.setenv("STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_ID", "123")
    monkeypatch.setenv("STEW_ENGINE_EXTRA_WHEEL_GITHUB_APP_PRIVATE_KEY_FILE", str(key_file))
    with pytest.raises(EngineError, match="No such file"):
        ServeSettings()
    for content, mode, error in (
        ("s3cret", 0o640, "chmod 600"),
        ("s3cret", 0o600, "not a valid unencrypted PEM"),
    ):
        key_file.write_text(content)
        key_file.chmod(mode)
        with pytest.raises(EngineError, match=error) as exc:
            ServeSettings()
        assert "s3cret" not in str(exc.value)
    write_app_key(key_file)
    for overrides, error in (
        ({"extra_wheel_github_app_id": None}, "Set both"),
        ({"extra_wheel_github_app_private_key_file": None}, "Set both"),
        ({"extra_wheel_github_app_private_key_file": tmp_path}, "Is a directory"),
        ({"extra_wheel_github_app_private_key_file": fifo}, "not a regular file"),
        ({"extra_wheel_release_url": None}, "requires an extra-wheel release URL"),
    ):
        with pytest.raises(EngineError, match=error):
            ServeSettings(**overrides)
    for bad in ("latest", "repos/acme/./latest", "repos/acme/../latest"):
        with pytest.raises(EngineError, match="Expected a GitHub API URL"):
            ServeSettings(extra_wheel_release_url=f"https://env.example/{bad}")
    settings = ServeSettings()
    assert settings.extra_wheel_release_url == url
    assert settings.extra_wheel_github_app_id == "123"
    assert settings.extra_wheel_github_app_private_key_file == key_file
    override = url.replace("env", "cli")
    assert ServeSettings(extra_wheel_release_url=override).extra_wheel_release_url == override
    for bad in ("http://remote.example/latest", "https://remote.example:port/latest"):
        with pytest.raises(EngineError, match="Invalid release URL"):
            ServeSettings(extra_wheel_release_url=bad)


def _script(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(0o755)
    return path


@pytest.mark.usefixtures("isolate_git_env")
def test_live_sse_wake_real_spawned_runner_and_sigterm_survival(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    repo = init_worktree(tmp_path)
    port = _free_port()
    api = f"http://127.0.0.1:{port}/api"

    # Minimal stub `al` executable: returns availability on `options`, sleeps on `start` so the
    # real detached `stew-engine run` child stays live holding the job lock across SIGTERM.
    stub_pid_file = tmp_path / "stub-al.pid"
    stub_env_file = tmp_path / "stub-al.env"
    al = fake_al()
    stub_al = _script(
        tmp_path / "fake-al",
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('v1.14.3')\n"
        "    sys.exit(0)\n"
        "if 'inspect' in args:\n"
        f"    print({al.inspect_config(repo).model_dump_json()!r})\n"
        "    sys.exit(0)\n"
        "if 'options' in args:\n"
        f"    print({al.options(repo).model_dump_json()!r})\n"
        "    sys.exit(0)\n"
        "if 'quota' in args:\n"
        "    print(json.dumps({'schema_version': 1, 'results': []}))\n"
        "    sys.exit(0)\n"
        f"with open({str(stub_env_file)!r}, 'w') as f:\n"
        "    f.write(os.environ.get('PYTHONDONTWRITEBYTECODE', ''))\n"
        f"open({str(stub_pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(30)\n",
    )

    env = os.environ.copy()
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env["STEW_ENGINE_AGENT_LAYER_EXECUTABLE"] = str(stub_al)
    command = [sys.executable, "-P", "-m", "castle_steward_engine", "--state-dir", str(state_dir)]
    serve = ["serve", "--host", "127.0.0.1", "--port", str(port), "--poll-interval", "0.05"]
    server = subprocess.Popen(
        command + serve,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
    )
    client = httpx.Client(base_url=api, trust_env=False)
    sse_events: list[str] = []
    sse_ready = threading.Event()
    sse_closed = threading.Event()

    def _read_sse() -> None:
        try:
            with client.stream("GET", "events", timeout=15) as resp:
                for line in resp.iter_lines():
                    if line.startswith("event: "):
                        name = line.removeprefix("event: ")
                        sse_events.append(name)
                        if name == "ready":
                            sse_ready.set()
        except httpx.TransportError:
            pass
        finally:
            sse_closed.set()

    sse_thread = threading.Thread(target=_read_sse, daemon=True)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            with suppress(httpx.TransportError):
                if client.get("health", timeout=1).status_code == 200:
                    break
            time.sleep(0.05)
        else:
            raise AssertionError("serve did not become healthy in time")

        sse_thread.start()
        assert sse_ready.wait(timeout=5.0), "SSE stream did not emit ready"

        # POST /api/jobs triggers live SSE wake AND spawns a real detached `stew-engine run` child.
        job = {"workflow": "code", "input": {"task": "smoke", "checkout": str(repo)}}
        response = client.post("jobs", json=job, timeout=10)
        assert response.status_code == 201
        job_id = UUID(response.json()["job_id"])

        # Verify live SSE push arrived on the open stream and real runner reached `fake-al`.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if "job_created" in sse_events and stub_pid_file.is_file():
                break
            time.sleep(0.05)
        assert "job_created" in sse_events
        assert stub_pid_file.is_file() and JobDir(state_dir).is_running(job_id)
        assert stub_env_file.read_text() == "1"  # Agents inherit the runner's environment.
        stub_pgid = os.getpgid(int(stub_pid_file.read_text().strip()))
        assert stub_pgid != os.getpgrp()

        # SIGTERM exits serve cleanly (rc=0, <3s), closes SSE, and leaves spawned runner alive.
        t0 = time.monotonic()
        server.send_signal(signal.SIGTERM)
        rc = server.wait(timeout=5.0)
        elapsed = time.monotonic() - t0
        assert rc == 0 and elapsed < 3.0
        assert sse_closed.wait(timeout=3.0)
        assert JobDir(state_dir).is_running(job_id)
    finally:
        if server.poll() is None:
            server.kill()
            server.wait(timeout=5.0)
        if stub_pid_file.is_file():
            with suppress(OSError):
                pgid = os.getpgid(int(stub_pid_file.read_text().strip()))
                if pgid != os.getpgrp():
                    os.killpg(pgid, signal.SIGKILL)
        if sse_thread.is_alive():
            sse_thread.join(timeout=2.0)
        client.close()


def test_dashboard_static_ui_and_api_404(sup: Supervisor) -> None:
    with _client(sup) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]
        assert root.headers["cache-control"] == "no-store"
        assert root.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in root.headers["content-security-policy"]

        index = client.get("/index.html", headers={"If-None-Match": root.headers["etag"]})
        assert index.status_code == 200
        assert index.headers["cache-control"] == "no-store"

        css_paths = re.findall(r'href="(/assets/[^"]+\.css)"', root.text)
        js_paths = re.findall(r'src="(/assets/[^"]+\.js)"', root.text)
        assert css_paths and js_paths

        css = client.get(css_paths[0])
        assert css.status_code == 200 and "text/css" in css.headers["content-type"]
        assert css.headers["cache-control"] == "no-cache"

        for js_path in js_paths:
            js = client.get(js_path)
            assert js.status_code == 200 and "javascript" in js.headers["content-type"]
            assert js.headers["cache-control"] == "no-cache" and js.headers.get("etag")
            revalidated = client.get(js_path, headers={"If-None-Match": js.headers["etag"]})
            assert revalidated.status_code == 304
            assert revalidated.headers["cache-control"] == "no-cache"

        missing = client.get("/api/nonexistent")
        assert missing.status_code == 404
        assert missing.json()["error"] == "HTTPException"


def test_serve_and_create_app_require_built_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import castle_steward_engine.serve as serve_mod

    monkeypatch.setattr(serve_mod, "_UI_DIR", tmp_path / "missing-ui")
    # serve() must fail before opening a Supervisor/lock in state_dir.
    with pytest.raises(EngineError, match="make ui-build"):
        serve_mod.serve(tmp_path / "unused-state", settings=ServeSettings())
    assert not (tmp_path / "unused-state").exists()

    with (
        _sup(tmp_path / "state", spawner=lambda _: _FakeHandle(0)) as sup,
        pytest.raises(EngineError, match="make ui-build"),
    ):
        create_app(sup, settings=ServeSettings())


def test_device_and_release_urls() -> None:
    from castle_steward_engine.errors import InvalidDeviceError
    from castle_steward_engine.urls import normalize_device_url, release_origin

    # URL normalization: lowercase host, strip default ports, reject invalid hosts/backslashes.
    assert (
        normalize_device_url("HTTPS://Laptop.Example.TS.NET:443/")
        == "https://laptop.example.ts.net"
    )
    assert normalize_device_url("http://127.0.0.1:80/") == "http://127.0.0.1"
    assert normalize_device_url("http://127.0.0.1:8420/") == "http://127.0.0.1:8420"
    for bad in ("https://exa<mple.com", r"https://host\evil", "https://x.ts.net/sub", "*"):
        with pytest.raises(InvalidDeviceError):
            normalize_device_url(bad)

    assert release_origin("https://API.example:443/a") == release_origin("https://api.example/b")


_HUB = "https://hub.example.ts.net"


def _cors() -> ServeSettings:
    return ServeSettings(
        device_name="workstation",
        allowed_origins=(_HUB + "/",),
        allowed_origin_regex=r"^https://[a-z0-9-]+\.example\.ts\.net$",
    )


def test_cors_guards(sup: Supervisor) -> None:
    # Startup rejects wildcard origins and invalid regexes.
    with pytest.raises(EngineError, match="Wildcard"):
        create_app(sup, settings=ServeSettings(allowed_origins=("*",)))
    with pytest.raises(EngineError, match="Invalid --allow-origin-regex"):
        create_app(sup, settings=ServeSettings(allowed_origin_regex="[unclosed"))

    # Default settings keep CORS disabled.
    with _client(sup) as no_cors:
        health = no_cors.get("/api/health", headers={"Origin": _HUB})
        assert "access-control-allow-origin" not in health.headers
    with _client(sup, _cors()) as client:
        preflight = client.options(
            "/api/devices",
            headers={
                "Origin": _HUB,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == _HUB
        # Even allowed dashboard origins must never reach dispatch, including preflight.
        for origin in (_HUB, "null", ""):
            headers = {"Origin": origin, "Access-Control-Request-Method": "POST"}
            for method in ("OPTIONS", "POST"):
                r = client.request(method, "/api/dispatch/options", json={}, headers=headers)
                assert r.status_code == 403 and r.json()["error"] == "DispatchOriginError"
                assert "access-control-allow-origin" not in r.headers
        bad_cors = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
        assert "access-control-allow-origin" not in bad_cors.headers


def test_devices_crud_and_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sup: Supervisor
) -> None:
    fake_ts = _script(
        tmp_path / "tailscale",
        "#!/bin/sh\n"
        'cat <<"EOF"\n'
        '{"Peer":{"1":{"HostName":"laptop","DNSName":"laptop.example.ts.net.","OS":"macOS","Online":true},'
        '"2":{"HostName":"phone","DNSName":"phone.example.ts.net.","OS":"iOS","Online":true},'
        '"3":{"HostName":"desktop","DNSName":"desktop.example.ts.net.","OS":"macOS","Online":false}}}\n'
        "EOF\n",
    )
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")

    with _client(sup, _cors()) as client:
        assert client.get("/api/devices").json() == {"self": {"name": "workstation"}, "devices": []}
        assert client.get("/api/devices/discover").json()["peers"] == [
            {"name": "laptop", "url": "https://laptop.example.ts.net", "online": True},
            {"name": "desktop", "url": "https://desktop.example.ts.net", "online": False},
        ]

        register = partial(client.post, "/api/devices", headers={"Origin": _HUB})
        bad = register(json=dict(name="Bad", url="https://x.ts.net/sub"))
        assert bad.status_code == 422
        created = register(json=dict(name="Laptop", url="https://laptop.example.ts.net:443/"))
        assert created.status_code == 201
        assert created.headers.get("access-control-allow-origin") == _HUB
        dev = created.json()
        assert set(dev) == {"device_id", "name", "url", "created_at", "updated_at"}
        assert dev["url"] == "https://laptop.example.ts.net"
        assert dev["updated_at"] == dev["created_at"]
        assert client.get("/api/devices").json()["devices"] == [dev]
        duplicate = register(json=dict(name="Dup", url="https://laptop.example.ts.net"))
        assert duplicate.status_code == 409

        # Registered peer disappears from discovery.
        assert [p["name"] for p in client.get("/api/devices/discover").json()["peers"]] == [
            "desktop"
        ]

        # Non-dict JSON from tailscale degrades cleanly instead of raising 500.
        fake_ts.write_text("#!/bin/sh\necho '[]'\n", encoding="utf-8")
        assert client.get("/api/devices/discover").json() == {"peers": []}

        # DELETE requires JSON Content-Type (CSRF middleware) and removes cleanly.
        for status in (200, 404):
            assert (
                client.request("DELETE", f"/api/devices/{dev['device_id']}", json={}).status_code
                == status
            )
        assert client.get("/api/devices").json()["devices"] == []


def test_get_job_artifact_serves_canonical_and_rejects_unsafe(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("do not leak", encoding="utf-8")

    with Supervisor(tmp_path / "st", max_runners=1, poll_interval_seconds=60.0) as sup:
        job_id = add_job(sup.store, UUID("00000000-0000-4000-8000-000000000042"), workflow="ship")
        art_dir = sup.store.artifacts_dir(job_id)
        (art_dir / "merge-context-a1.md").write_text("# Context\nok", encoding="utf-8")
        (art_dir / "link.md").symlink_to(secret)
        with _client(sup) as client:
            base = f"/api/jobs/{job_id}/artifacts/"
            ok = client.get(base + "merge-context-a1.md")
            assert ok.status_code == 200 and ok.text == "# Context\nok"
            for path, status in [
                ("link.md", 404),
                ("missing.md", 404),
                ("..%5Csecret.txt", 400),
                ("..%2Fsecret.txt", 404),
            ]:
                assert client.get(base + path).status_code == status


def test_supervisor_other_version_spawning_and_isolation(tmp_path: Path) -> None:
    from contextlib import closing

    from castle_steward_engine.status import TurnStatus
    from castle_steward_engine.store import Store, TurnRecord

    st, spawned = tmp_path / "st", []

    def _mk(s: Store, w: str = "gone", ver: str | None = "1.0.0", inp: str = "{}") -> UUID:
        return add_job(s, workflow=w, input_json=inp, engine_version=ver)

    def _spawn(job_id: UUID) -> _FakeHandle:
        spawned.append(job_id)
        return _FakeHandle()

    with closing(Store(st)) as store:
        open_j = _mk(store, "demo", "2.0.0", '{"name":"a"}')
        other_ver = _mk(store)

    options = {"installed_version": "2.0.0", "install_root": tmp_path / "i"}
    with (
        _sup(st, max_runners=16, spawner=_spawn, **options) as sup,
        sup._poll_lock,  # Only the explicit `_try_spawn` calls may spawn.
    ):
        assert set(spawned) == {open_j, other_ver}

        question = waits.QuestionsWait(questions=(waits.Question(prompt="Q?"),))
        reply = waits.QuestionsReply(answers=(waits.Answer(text="ok"),))
        for waits_spec, live_ids, has_turn, expected in (
            ([], None, False, True),
            ([("w0", True), ("w1", False)], ["w1"], False, False),
            ([("w1", True), ("w2", False)], ["w1", "w2"], False, True),
            ([("w1", False), ("w_ghost", False)], ["w1"], False, True),
            ([("w1", False)], None, False, True),
            ([("w1", False)], ["w1"], True, True),
        ):
            jid = _mk(sup.store)
            for idx, (wid, answered) in enumerate(waits_spec):
                sup.store.record_wait(
                    job_id=jid, wait_id=wid, node="ask", task_id="t", ordinal=idx, wait=question
                )
                if answered:
                    sup.store.record_reply(jid, wid, reply)
            if live_ids is not None:
                sup.store.save_checkpoint_summary(jid, CheckpointSummary(live_wait_ids=live_ids))
            if has_turn:
                turn = TurnRecord.model_validate(
                    {
                        "job_id": jid,
                        "turn_key": "t:0",
                        "attempt": 1,
                        "turn_index": 0,
                        "node": "n",
                        "session_name": "s",
                        "al_handle": "h",
                        "al_invocation_id": "i",
                        "status": TurnStatus.RUNNING,
                        "prompt_path": "p",
                        "created_at": "2026-12-11T00:00:00Z",
                    }
                )
                sup.store.create_turn(turn)
            spawned.clear()
            sup._try_spawn(jid)
            assert (jid in spawned) is expected

        # Already-locked job (e.g. external CLI run) must not spawn a duplicate runner.
        busy_j = _mk(sup.store)
        with sup.store.job_lock(busy_j):
            spawned.clear()
            sup._try_spawn(busy_j)
            assert spawned == []

    root, invoked, st2 = tmp_path / "install", tmp_path / "invoked.txt", tmp_path / "st2"
    stub_py = root / "versions/1.0.0/venv/bin/python"
    stub_py.parent.mkdir(parents=True)
    _script(stub_py, f'#!/bin/sh\nprintf "%s\\n" "$@" > "{invoked}"\n')
    with _sup(st2, max_runners=4, installed_version="2.0.0", install_root=root) as sup:
        ok_j, miss_j = _mk(sup.store, "old", "1.0.0"), _mk(sup.store, "old", "9.9.9")
        sup._try_spawn(miss_j)
        assert sup.store.get_job(miss_j).last_error is not None
        sup._try_spawn(ok_j)
        deadline = time.monotonic() + 5.0
        while not invoked.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert str(ok_j) in invoked.read_text() and sup.store.get_job(ok_j).last_error is None

    with _sup(st2, max_runners=2) as sup:
        dev_j = _mk(sup.store, "old", "1.0.0")
        sup._try_spawn(dev_j)
        assert "1.0.0" in (sup.store.get_job(dev_j).last_error or "")


@pytest.mark.parametrize("stop", ["pause", "failure"])
def test_serialized_steps_park_and_resume_in_fifo_order(
    tmp_path: Path, stop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def step(state: _DemoState, job: JobInfo) -> dict[str, str]:
        assert job.step_started_at is not None
        calls.append(state.input.name)
        return {"answer": "done"}

    handoff: list[bool] = []

    def summarize(state: _DemoState, _update: dict[str, object]) -> None:
        if state.input.name == "4":
            handoff.append(sup.store.waiting_in_queue(jobs[2]))

    def finish(state: _DemoState, _job: JobInfo) -> dict[str, str]:
        if state.input.name == "4":
            handoff.append(sup.store.waiting_in_queue(jobs[2]))
        return {}

    graph: Graph[_DemoState] = Graph()
    graph.step("publish", step, serialize_by=lambda s: "repo/main", summary=summarize).entry(
        "publish"
    ).edge("publish", "finish")
    graph.step("finish", finish).edge("finish", END)
    workflow = Workflow(
        name="demo",
        input=_DemoInput,
        state=_DemoState,
        graph=graph,
        label=lambda inp: JobLabel(group="group", title=inp.name),
    )

    def spawn(job_id: UUID) -> _FakeHandle:
        assert sup.engine.run(job_id).phase == Phase.COMPLETED
        return _FakeHandle(0)

    sup = Supervisor(
        tmp_path,
        max_runners=1,
        poll_interval_seconds=60,
        workflows={"demo": workflow},
        spawner=spawn,
    )
    try:
        first_job = sup.engine.start("demo", {"name": "0"}).job_id
        with sup.store.job_lock(first_job):
            assert sup.store.start_queue_turn(first_job, "holder", "repo/main") is not None
            jobs = [sup.engine.start("demo", {"name": str(i)}).job_id for i in range(1, 6)]
            # Reach the step in the opposite order to job creation.
            for jid in reversed(jobs):
                assert sup.engine.run(jid).phase == Phase.QUEUED
                assert not any(e.type == "step_started" for e in sup.engine.events(jid))
            if stop == "pause":
                sup.engine.pause(jobs[-1])
                sup.engine.resume(jobs[-1])
            else:
                # Direct Engine.run retries must also rejoin at the back.
                sup.store.set_last_error(jobs[-1], "runner failed")
            assert sup.engine.run(jobs[-1]).phase == Phase.QUEUED
            if stop == "pause":
                sup.engine.pause(first_job)
            else:
                sup.store.set_last_error(first_job, "runner failed")
            sup.poll_once()
            assert not calls
        if stop == "failure":
            # A failed status refresh must not keep the turn through the next step.
            save = sup.store.save_checkpoint_summary

            def unreliable_save(job_id: UUID, summary: CheckpointSummary) -> None:
                if summary.next_nodes == ["finish"]:
                    raise RuntimeError("summary unavailable")
                save(job_id, summary)

            monkeypatch.setattr(sup.store, "save_checkpoint_summary", unreliable_save)
        for _ in range(5):
            sup.poll_once()
        assert calls == ["4", "3", "2", "1", "5"]
        assert handoff == [True, False]
    finally:
        sup.stop()


def test_stopping_runner_does_not_mask_wakeup_on_another_key(tmp_path: Path) -> None:
    from castle_steward_engine.store import Store

    store = Store(tmp_path)
    try:
        a, b, c = [add_job(store) for _ in range(3)]
        with store.job_lock(a):
            assert store.start_queue_turn(a, "a", "one")
            assert store.start_queue_turn(b, "b", "two")
            assert store.start_queue_turn(c, "c", "two") is None
            store.set_last_error(a, "failed while unwinding")
            assert not store.advance_queues()
            store.release_completed_step(b, ())
            assert store.advance_queues()
            assert store.start_queue_turn(c, "c", "two")
    finally:
        store.close()


def test_jobs_node_replays_atomic_waves_and_releases_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    received: list[ChildResult] = []
    spawned: list[UUID] = []
    checked: list[str] = []
    broken = {"a", "c"}

    def ask(state: DemoState) -> list[ChildJob]:
        wave = state.input.items[state.iteration]
        asked.append(wave)
        return [ChildJob(workflow="demo", input=_DemoInput(name=name)) for name in wave]

    def then(state: DemoState, results: Sequence[ChildResult]) -> dict[str, int]:
        received.extend(results)
        return {"iteration": state.iteration + 1}

    def work(state: _DemoState, _job: JobInfo) -> dict[str, str]:
        name = state.input.name
        if name in broken:
            broken.remove(name)
            raise SimulatedCrash
        return {"answer": name.upper()}

    def spawn(job_id: UUID) -> _FakeHandle:
        spawned.append(job_id)
        try:
            engine.run(job_id)
        except SimulatedCrash:
            return _FakeHandle(1)
        return _FakeHandle(0)

    batch: Graph[DemoState] = Graph()
    batch.jobs(
        "spawn", ask=ask, then=then, summary=lambda _, r: NodeSummary(summary=f"{len(r)} ended")
    ).entry("spawn").branch(
        "spawn",
        lambda s: "more" if s.iteration < len(s.input.items) else "done",
        {"more": "spawn", "done": END},
    )
    demo: Graph[_DemoState] = Graph()
    demo.step("work", work).entry("work").edge("work", END)

    def label(i: _DemoInput) -> JobLabel:
        return JobLabel(group="grp", title=i.name, lock_path=f"/{i.name}")

    workflows = {
        "batch": Workflow("batch", DemoInput, DemoState, batch),
        "demo": Workflow(
            "demo",
            _DemoInput,
            _DemoState,
            demo,
            label=label,
            stats=lambda s: s,
            validate_start=lambda s, _info: checked.append(s.input.name),
        ),
    }
    sup = _sup(tmp_path, workflows=workflows, spawner=spawn, installed_version="1.0.0")
    engine = sup.engine
    try:
        # A conflict on the second child must roll back the first child and its event.
        holder = engine.start("demo", {"name": "b"}).job_id
        parent = engine.start("batch", {"items": ["ab", "", "c"]}).job_id
        with pytest.raises(JobStateError, match=str(holder)):
            engine.run(parent)
        assert [e.type for e in engine.events(parent)][-2:] == ["step_started", "job_failed"]
        append_event = sup.store.append_event

        def reject_steps(job_id: UUID, event_cls: Any, **fields: Any) -> Any:
            if event_cls is StepEvent:
                raise OSError("disk full")
            return append_event(job_id, event_cls, **fields)

        with monkeypatch.context() as patch, pytest.raises(JobStateError, match=str(holder)):
            patch.setattr(sup.store, "append_event", reject_steps)
            engine.run(parent)
        assert str(holder) in (engine.inspect(parent).last_error or "")
        assert {j.job_id for j in sup.list_jobs()} == {holder, parent}
        assert {e.job_id for e in sup.store.list_events_after(after_id=0)} == {holder, parent}
        sup.abandon(holder)

        create_jobs = sup.store.create_jobs

        def crash_after_commit(jobs: Any, **kwargs: Any) -> None:
            create_jobs(jobs, **kwargs)
            raise SimulatedCrash

        with monkeypatch.context() as patch, pytest.raises(SimulatedCrash):
            patch.setattr(sup.store, "create_jobs", crash_after_commit)
            engine.run(parent)
        asleep = engine.run(parent)
        assert (asleep.phase, asleep.next_nodes) == (Phase.QUEUED, ["spawn"])
        assert [e.type for e in engine.events(parent)][-2:] == ["job_started", "job_queued"]
        children = [j for j in sup.list_jobs() if j.parent_job_id == parent]
        first, second = sorted(children, key=lambda j: j.title or "")
        assert (first.title, second.title) == ("a", "b")
        a, b = first.job_id, second.job_id
        for child in (a, b):
            assert [e.type for e in engine.events(child)] == ["job_created"]
            assert sup.store.get_job(child).engine_version == "1.0.0"

        assert sup.pause(parent).phase == Phase.PAUSED
        sup.poll_once()  # Child a can run even while the parent is paused.
        assert spawned == [a]
        assert sup.resume(parent).phase == Phase.QUEUED
        sup.poll_once()  # Run b.
        sup.poll_once()  # A failed child still holds the parent.
        assert spawned == [a, b] and sup.inspect(a).phase == Phase.FAILED
        assert sup.inspect(b).phase == Phase.COMPLETED
        sup.resume(a)
        sup.poll_once()  # Wake the parent, skip the empty wave and spawn c.
        sup.poll_once()
        sup.poll_once()
        c = spawned[-1]
        assert spawned[2:] == [a, parent, c] and sup.inspect(c).phase == Phase.FAILED
        sup.abandon(c)
        sup.poll_once()
        assert sup.inspect(parent).phase == Phase.COMPLETED and asked == ["ab"] * 3 + ["", "c"]
        assert [
            (r.job_id, r.phase, r.workflow_stats and r.workflow_stats["answer"]) for r in received
        ] == [(a, "completed", "A"), (b, "completed", "B"), (c, "abandoned", "")]
        steps = [e for e in engine.events(parent) if isinstance(e, StepEvent)]
        # Both failed spawns are attributed to the node, then each wave starts and completes once.
        spawn_failures, waves = ["step_started"] * 2, ["step_started", "step_completed"] * 3
        assert [e.type for e in steps] == spawn_failures + waves
        assert [e.summary.summary for e in steps if e.summary] == ["2 ended", "0 ended", "1 ended"]

        sup.poll_once()
        other = sup.create_job("batch", {"items": ["d"]}).job_id
        assert sup.abandon(other).phase == Phase.ABANDONED
        sup.poll_once()
        assert [j.phase for j in sup.list_jobs() if j.parent_job_id == other] == [Phase.COMPLETED]
        assert checked == ["b"]  # Only the direct start is checked, never a child job.
    finally:
        sup.stop()


def test_spawn_node_does_not_block_parent_and_rejects_inconsistent_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["x", "y"]

    def ask(_state: DemoState) -> list[ChildJob]:
        return [ChildJob(workflow="code-and-ship", input=_DemoInput(name=n)) for n in names]

    batch: Graph[DemoState] = Graph()
    batch.spawn(
        "spawn",
        ask=ask,
        then=lambda _s, ids: {"results": [str(job_id) for job_id in ids]},
        summary=lambda _s, ids: NodeSummary(summary=f"{len(ids)} spawned"),
    ).entry("spawn").edge("spawn", END)
    workflows = {
        "ship": Workflow("ship", DemoInput, DemoState, batch),
        "code-and-ship": replace(_wait_workflow(), name="code-and-ship"),
    }
    sup = _sup(tmp_path, workflows=workflows, installed_version="1.0.0")
    try:
        orig_create = sup.store.create_jobs

        def crash_once(jobs: Sequence[Any], **kwargs: Any) -> None:
            orig_create(jobs, **kwargs)
            raise SimulatedCrash

        parent = sup.engine.start("ship", {"items": ["x", "y"]}).job_id
        with monkeypatch.context() as patch, pytest.raises(SimulatedCrash):
            patch.setattr(sup.store, "create_jobs", crash_once)
            sup.engine.run(parent)
        assert not sup.store.has_open_child_jobs(parent)
        # Inconsistent replay fails loudly; exact replay completes without duplicating children.
        for changed in (["x", "z"], ["x"], ["x", "y", "z"], []):
            names = changed
            sup.engine.resume(parent)
            with pytest.raises(EngineError, match="Inconsistent child jobs on replay"):
                sup.engine.run(parent)
        names = ["x", "y"]
        sup.engine.resume(parent)
        done = sup.engine.run(parent)
        children = [j for j in sup.list_jobs() if j.parent_job_id == parent]
        children.sort(key=lambda c: c.title or "")
        assert [c.title for c in children] == names
        assert not any(r.is_triage_follow_up or r.triage_follow_up_ids for r in sup.engine.stats())
        assert all(c.phase == Phase.QUEUED for c in children)
        assert [n.kind for n in workflows["ship"].describe().nodes] == ["jobs"]
        assert done.phase == Phase.COMPLETED and done.state is not None
        assert done.state["results"] == [str(c.job_id) for c in children]
        steps = [e for e in sup.engine.events(parent) if isinstance(e, StepEvent)]
        assert steps[-1].summary == NodeSummary(summary="2 spawned")
    finally:
        sup.stop()


_DISPATCH_URL = "http://127.0.0.1/api/dispatch/"


@pytest.fixture
def dispatch(sup: Supervisor) -> Iterator[TestClient]:
    app = create_app(sup, settings=ServeSettings())
    with TestClient(app, base_url=_DISPATCH_URL) as client:
        yield client


def test_dispatch_workdir(tmp_path: Path, dispatch: TestClient) -> None:
    repo, linked, file = (tmp_path / name for name in ("repo", "linked", "file"))
    (repo / ".agent-layer").mkdir(parents=True)
    linked.mkdir()
    (linked / ".agent-layer").symlink_to(repo / ".agent-layer")
    file.mkdir()
    marker = file / ".agent-layer"
    marker.touch()
    assert dispatch.post("options", content="{}").status_code == 415
    for path in ("relative", tmp_path / "missing", marker, tmp_path, file, linked):
        assert dispatch.post("options", json={"workdir": str(path)}).status_code == 422
    assert dispatch.post("options", json={"workdir": f"{repo}\x00"}).status_code == 422


_START = dict(reservation_handle="h", agent={"agent": "codex"}, prompt="hello")
_CONTINUE = dict(handle="h", reservation_id="r", prompt="hi")


@pytest.mark.parametrize(
    "route,fields",
    [
        ("options", {}),
        ("reserve", {"handle": "-bad"}),
        ("reserve", {"handle": "h\x00"}),
        ("inspect", {"invocation_id": "-h"}),
        ("inspect", {"invocation_id": "i\x00x"}),
        ("continue", {**_CONTINUE, "handle": "-h"}),
        ("continue", {**_CONTINUE, "reservation_id": "r\x00"}),
        ("continue", {**_CONTINUE, "prompt": "  \n "}),
        *(("wait", {"timeout_seconds": t}) for t in (0, 61, True)),
        ("output", {"offset": -1}),
        ("output", {"artifact": "raw"}),
        ("start", {**_START, "reservation_handle": "-h"}),
        ("start", {**_START, "role": "-bad"}),
        ("start", {**_START, "agent": {"agent": "codex", "model": "m\x00"}}),
        ("start", {**_START, "agent": {"agent": "-codex"}}),
        ("start", {**_START, "prompt": "   "}),
        ("start", {**_START, "allowed_skills": ["a", "a"]}),
        ("start", {**_START, "allowed_skills": [" a "]}),
    ],
)
def test_dispatch_payload(
    tmp_path: Path, dispatch: TestClient, route: str, fields: dict[str, Any]
) -> None:
    (tmp_path / ".agent-layer").mkdir()
    payload = {"workdir": str(tmp_path), **fields}
    if route not in ("reserve", "continue"):
        payload.setdefault("invocation_id", "i")
    assert dispatch.post(route, json=payload).status_code == 422


def _post(
    client: TestClient, workdir: Path, route: str, status: int = 200, /, **fields: Any
) -> dict[str, Any]:
    response = client.post(route, json={"workdir": str(workdir), **fields})
    assert response.status_code == status, response.text
    result: dict[str, Any] = response.json()
    assert not {"raw_usage", "usage_warning"} & result.keys()
    return result


def test_stateless_dispatch_with_fake_agent_layer(tmp_path: Path) -> None:
    from starlette.applications import Starlette

    from castle_steward_engine.dispatch_api import dispatch_routes
    from castle_steward_engine.testing import FakeAgentLayer

    (tmp_path / ".agent-layer").mkdir()
    fake = FakeAgentLayer({}, lambda ctx: "completed" if ctx.list_tools() == [] else "failed")
    app = Starlette(routes=dispatch_routes(fake))
    with TestClient(app, base_url="http://testserver/api/dispatch/") as client:
        post = partial(_post, client, tmp_path)
        first = post("reserve")
        handle, inv = first["handle"], first["invocation_id"]
        start = dict(reservation_handle=handle, invocation_id=inv, agent={"agent": "codex"})
        assert post("start", prompt="start", **start)["state"] == "running"
        assert post("wait", invocation_id=inv)["state"] == "completed"
        next_id = post("reserve", handle=handle)["invocation_id"]
        post("continue", handle=handle, reservation_id=next_id, prompt="continue")
        assert fake.inspect(tmp_path, next_id, timeout=1).handle == handle
        assert [(c.is_continue, c.prompt) for c in fake.calls] == [
            (False, "start"),
            (True, "continue"),
        ]


@pytest.fixture
def dispatch_stub(tmp_path: Path) -> Path:
    return _script(
        tmp_path / "al",
        f"#!{sys.executable}\n"
        + r"""
import json, stat, sys, time
from pathlib import Path

if sys.argv[2:] == ["--version"]:
    print("v1.14.3")
    sys.exit()
_, quiet, group, command, *args = sys.argv
assert (quiet, group) == ("-q", "dispatch")
result = dict(handle="h", invocation_id="i", state="running")
if command == "options":
    result = dict(approvals_mode="all", agents=[dict(agent="codex", available=False,
        unavailable_reason="offline", model=dict(suggestions=["x"], allow_custom=True),
        linked_worktree_trust=dict(ready=False, reason="missing", fix="trust repo", extra=1))])
elif command == "quota":
    result = dict(schema_version=1, results=[])
elif command == "reserve":
    if args == ["--continue", "gone"]:
        sys.exit(87)
    result.update(state="reserved", invocation_id="next" if args == ["--continue", "h"] else "i")
elif command in ("start", "continue"):
    path = Path(args[args.index("--prompt-file") + 1])
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and "--mcp-config" not in args
    assert path.read_text() == f"  {command}\n"
    with open("prompts", "a") as log:
        print(path, file=log)
    reservation = args[args.index("--reservation") + 1]
    if reservation == "fail":
        print("boom", file=sys.stderr)
        sys.exit(70)
    if reservation in ("dup", "other"):
        sys.exit(82)
    if command == "continue":
        result.update(invocation_id=reservation)
elif command == "inspect":
    done = args[0] == "raced"
    result.update(
        handle="dup" if args[0] == "i-dup" else "h",
        invocation_id=args[0],
        state="completed" if done else "running",
        termination_confirmed=done,
        usage={"input_tokens": 10} if done else "invalid",
    )
elif command == "wait":
    if args[0] != "i":
        time.sleep(30)
    assert args == ["i", "--condition", "terminal"]
    result.update(state="completed", condition_met=True)
elif command == "output":
    assert args == ["i", "--artifact", "events", "--offset", "5"]
    result.update(content="hello", offset=5, next_offset=10, size_bytes=20)
elif command == "cancel":
    Path("cancel").touch()
    result.update(state="cancelled")
else:
    sys.exit(1)
print(json.dumps(result))
""",
    )


def test_dispatch_during_drain(tmp_path: Path, dispatch_stub: Path) -> None:
    from castle_steward_engine.errors import AgentLayerError, WaitDetachedError

    (tmp_path / ".agent-layer").mkdir()
    al = AgentLayer(str(dispatch_stub))
    with _sup(tmp_path / "state", agent_layer_executable=str(dispatch_stub)) as sup:
        # Fallback create_app without dispatch_client inherits supervisor's configured executable.
        fallback_app = create_app(sup, settings=ServeSettings())
        assert AgentLayerError not in fallback_app.exception_handlers
        assert WaitDetachedError not in fallback_app.exception_handlers
        with TestClient(fallback_app, base_url=_DISPATCH_URL) as fb_client:
            options = fb_client.post("options", json={"workdir": str(tmp_path)}).json()
            assert options["approvals_mode"] == "all"

        app = create_app(sup, settings=ServeSettings(), dispatch_client=al)
        sup.drain("9.9.9")
        with TestClient(app, base_url=_DISPATCH_URL) as client:
            post = partial(_post, client, tmp_path)
            assert post("options") == options
            (agent,) = options["agents"]
            assert agent["agent"] == "codex" and agent["unavailable_reason"] == "offline"
            assert agent["model"]["suggestions"] == ["x"] and agent["model"]["allow_custom"]
            trust = dict(ready=False, reason="missing", fix="trust repo")
            assert agent["linked_worktree_trust"] == trust
            projected = al.options(tmp_path)
            discovery = projected.to_discovery()
            assert discovery.approvals_mode == "all" and not discovery.agents
            assert discovery.linked_worktree_trust["codex"].model_dump() == trust
            assert projected.model_dump(mode="json") == options
            assert post("quota") == {"by_agent": {}, "by_model": {}}
            assert post("reserve")["handle"] == "h"
            assert post("reserve", handle="h")["invocation_id"] == "next"
            assert post("reserve", 409, handle="gone")["provider_acceptance_unknown"] is True
            start = dict(invocation_id="i", agent={"agent": "codex"}, prompt="  start\n")
            assert post("start", reservation_handle="h", **start)["state"] == "running"
            assert (
                post("start", reservation_handle="dup", **{**start, "invocation_id": "i-dup"})[
                    "invocation_id"
                ]
                == "i-dup"
            )
            assert post("start", 502, reservation_handle="other", **start)["error"] == (
                "AgentLayerError"
            )
            fail_err = post("start", 502, reservation_handle="fail", **start)
            assert fail_err["returncode"] == 70 and fail_err["message"] == "boom"
            for rid in ("next", "dup"):
                cont = post("continue", handle="h", reservation_id=rid, prompt="  continue\n")
                assert cont["invocation_id"] == rid
            prompts = (tmp_path / "prompts").read_text().splitlines()
            assert len(prompts) == 6 and all(not Path(p).exists() for p in prompts)

            assert post("inspect", invocation_id="i")["state"] == "running"
            assert post("wait", invocation_id="i", condition="terminal")["condition_met"] is True
            for invocation, state in (("slow", "running"), ("raced", "completed")):
                before = time.monotonic()
                timed = post("wait", invocation_id=invocation, timeout_seconds=1)
                assert time.monotonic() - before < 2
                assert timed["state"] == state and timed["condition_met"] is False
                assert timed["termination_confirmed"] == (state == "completed")
            assert not (tmp_path / "cancel").exists()
            assert post("output", invocation_id="i", artifact="events", offset=5) == {
                "content": "hello",
                "offset": 5,
                "next_offset": 10,
                "size_bytes": 20,
            }
            assert post("cancel", invocation_id="i")["state"] == "cancelled"
            assert sup.store.list_jobs() == []
            al.detach()
            assert post("wait", 503, invocation_id="i")["error"] == "WaitDetachedError"


def test_dispatch_wait_uses_isolated_concurrency_limiter(tmp_path: Path) -> None:
    import anyio
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from castle_steward_engine.agent_layer import DispatchResult
    from castle_steward_engine.dispatch_api import dispatch_routes

    (tmp_path / ".agent-layer").mkdir()
    lock, entered, release = threading.Lock(), threading.Event(), threading.Event()
    counts = [0, 0]  # [active, peak]

    class _SlowWaitClient:
        def wait(self, _wd: Path, inv: str, **_kw: Any) -> DispatchResult:
            with lock:
                counts[0] += 1
                counts[1] = max(counts[1], counts[0])
            entered.set()
            release.wait(timeout=2.0)
            with lock:
                counts[0] -= 1
            return DispatchResult(
                handle="h", invocation_id=inv, state="completed", condition_met=True
            )

    app = Starlette(
        routes=[
            Route("/api/health", lambda _r: JSONResponse({"status": "ok"})),
            *dispatch_routes(cast(Any, _SlowWaitClient()), max_concurrent_waits=1),
        ]
    )

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as ac:
            body, codes = {"workdir": str(tmp_path), "invocation_id": "i", "timeout_seconds": 5}, []

            async def _wait() -> None:
                codes.append((await ac.post("/api/dispatch/wait", json=body)).status_code)

            async with anyio.create_task_group() as tg:
                tg.start_soon(_wait)
                tg.start_soon(_wait)
                while not entered.is_set():
                    await anyio.sleep(0.01)
                await anyio.sleep(0.05)
                assert (await ac.get("/api/health")).status_code == 200 and counts[1] == 1
                release.set()
            assert codes == [200, 200]

    anyio.run(_run)
