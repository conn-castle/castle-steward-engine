"""Behavioral tests for `Supervisor`, Starlette HTTP/SSE API, security guards, and SIGTERM."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import suppress
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, ConfigDict
from starlette.testclient import TestClient

from castle_steward_coding import CODE_WORKFLOW
from castle_steward_engine import (
    END,
    AgentLayer,
    AgentSpec,
    EngineError,
    Evaluation,
    Graph,
    JobDir,
    JobInfo,
    JobLabel,
    JobStateError,
    Phase,
    ServeSettings,
    Supervisor,
    SupervisorBusyError,
    Workflow,
    waits,
)
from castle_steward_engine.serve import build_allowed_hosts, create_app, validate_bind_host
from castle_steward_engine.status import CheckpointSummary, DesiredState
from tests.conftest import init_repo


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
            questions=(waits.Question(prompt=f"Approve {s.input.name}?"),), version="v1"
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


@pytest.mark.parametrize(
    "phase", [Phase.COMPLETED, Phase.ABANDONED, Phase.ABANDONING, Phase.FAILED]
)
def test_http_wait_replies_close_with_the_job_state(tmp_path: Path, phase: Phase) -> None:
    with Supervisor(
        tmp_path / "st",
        max_runners=1,
        poll_interval_seconds=60.0,
        workflows={"demo": _wait_workflow()},
        spawner=lambda _: _FakeHandle(rc=0),
    ) as sup:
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

        with TestClient(
            create_app(sup, settings=ServeSettings()), base_url="http://127.0.0.1"
        ) as client:
            job_url = f"/api/jobs/{job_id}"
            reply_url = f"{job_url}/waits/{wait_id}/reply"
            reply = waits.QuestionsReply(answers=(waits.Answer(text="go"),))
            payload = {"value": reply.model_dump(mode="json")}
            assert client.get(job_url).json()["phase"] == phase
            assert client.get("/api/waits").json()["waits"] == []
            assert client.post(reply_url, json=payload).status_code == 409
            # The write must also reject a reply if the state changed after preflight.
            with pytest.raises(JobStateError, match="Cannot reply"):
                sup.store.record_reply(job_id, wait_id, reply.model_dump_json())
            assert [w.wait_id for w in sup.store.list_unanswered_waits(job_id)] == [wait_id]

            if phase == Phase.FAILED:
                assert client.post(f"{job_url}/resume", json={}).json()["phase"] == "waiting"
                assert [w["wait_id"] for w in client.get("/api/waits").json()["waits"]] == [wait_id]
                assert client.post(reply_url, json=payload).status_code == 200


def test_http_api_lifecycle_security_and_sse_replay(tmp_path: Path) -> None:
    wf = _wait_workflow()
    settings = ServeSettings(poll_interval_seconds=60.0)

    def _inline_spawner(job_id: UUID) -> _FakeHandle:
        sup.engine.run(job_id)
        return _FakeHandle(rc=0)

    with Supervisor(
        tmp_path / "st",
        max_runners=4,
        poll_interval_seconds=60.0,
        workflows={"demo": wf},
        spawner=_inline_spawner,
    ) as sup:
        app = create_app(sup, settings=settings, sse_replay_batch_size=2)
        with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
            with pytest.raises(SupervisorBusyError):
                Supervisor(tmp_path / "st", max_runners=1, poll_interval_seconds=1.0)

            assert client.get("/api/health").json()["status"] == "ok"
            assert [w["name"] for w in client.get("/api/workflows").json()["workflows"]] == ["demo"]

            # Security guards: TrustedHost (400), non-JSON POST (415), invalid query/body (422).
            assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
            assert (
                client.post(
                    "/api/jobs", content="{}", headers={"content-type": "text/plain"}
                ).status_code
                == 415
            )
            assert client.get("/api/jobs?bogus=1").status_code == 422
            assert (
                client.post("/api/jobs", json={"workflow": "demo", "input": {}}).status_code == 422
            )

            # Create job -> spawns immediately -> pauses at wait -> visible in jobs & waits.
            resp = client.post("/api/jobs", json={"workflow": "demo", "input": {"name": "alpha"}})
            assert resp.status_code == 201
            job_id = resp.json()["job_id"]
            assert resp.json()["phase"] == "waiting" and resp.json()["title"] == "alpha"
            assert [
                j["job_id"] for j in client.get("/api/jobs?phase=waiting&group=grp").json()["jobs"]
            ] == [job_id]

            waits_out = client.get("/api/waits?group=grp").json()["waits"]
            assert len(waits_out) == 1 and waits_out[0]["job_id"] == job_id
            wait_id = waits_out[0]["wait_id"]

            # Stale wait version -> 409; valid reply -> completes job cleanly.
            stale = client.post(
                f"/api/jobs/{job_id}/waits/{wait_id}/reply",
                json={"value": {"answers": [{"text": "go"}]}, "version": "wrong"},
            )
            assert stale.status_code == 409
            replied = client.post(
                f"/api/jobs/{job_id}/waits/{wait_id}/reply",
                json={"value": {"answers": [{"text": "go"}]}, "version": "v1"},
            )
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

            # Control endpoints on a paused job (pause / abandon).
            j2_id = sup.engine.start("demo", {"name": "beta"}).job_id
            assert client.post(f"/api/jobs/{j2_id}/pause", json={}).json()["phase"] == "paused"
            assert client.post(f"/api/jobs/{j2_id}/abandon", json={}).json()["phase"] == "abandoned"

            # Corrupted persisted wait JSON must surface as 500 (server fault), never 422.
            j3_id = sup.engine.start("demo", {"name": "corrupt"}).job_id
            sup.store.record_wait(
                job_id=j3_id,
                wait_id="w-bad",
                node="ask",
                task_id="t1",
                ordinal=0,
                wait_json='{"type": "removed_wait"}',
            )
            assert client.get("/api/waits").status_code == 500
            assert client.get(f"/api/jobs/{j3_id}").status_code == 500
            assert (
                client.post(
                    f"/api/jobs/{j3_id}/waits/w-bad/reply",
                    json={"value": {"answers": [{"text": "x"}]}},
                ).status_code
                == 500
            )

            # SSE: Last-Event-ID replay (paged across batch_size=2) and reset on invalid ID.
            seen_events: list[str] = []
            with client.stream("GET", "/api/events", headers={"Last-Event-ID": "0"}) as stream:
                for line in stream.iter_lines():
                    if line.startswith("event: "):
                        seen_events.append(line.removeprefix("event: "))
                        if seen_events[-1] == "job_abandoned":
                            break
            assert "job_created" in seen_events and "job_completed" in seen_events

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


def test_stats_api_reports_rows_and_filters_by_scope_and_time_window(tmp_path: Path) -> None:
    with Supervisor(
        tmp_path / "st",
        max_runners=1,
        poll_interval_seconds=60.0,
        workflows={"demo": _wait_workflow()},
        spawner=lambda _job_id: _FakeHandle(rc=0),
    ) as sup:
        app = create_app(sup, settings=ServeSettings(poll_interval_seconds=60.0))
        with TestClient(app, base_url="http://127.0.0.1") as client:
            job_id = sup.engine.start("demo", {"name": "alpha"}).job_id
            sup.engine.run(job_id)  # stops at the planned human wait

            def _stats(**params: str) -> list[dict[str, object]]:
                rows: list[dict[str, object]] = client.get("/api/stats", params=params).json()[
                    "stats"
                ]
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

            created_at = cast(str, row["created_at"])
            assert len(_stats(since=created_at)) == 1 and _stats(until=created_at) == []
            assert _stats(group="other") == [] and _stats(workflow="other") == []
            assert client.get("/api/stats?since=yesterday").status_code == 422


def test_job_detail_exposes_persisted_target_path_before_first_checkpoint(tmp_path: Path) -> None:
    checkout = tmp_path / "worktree"
    checkout.mkdir()
    with Supervisor(
        tmp_path / "st",
        max_runners=1,
        poll_interval_seconds=60.0,
        workflows={"code": CODE_WORKFLOW},
    ) as sup:
        job_id = sup.engine.start("code", {"task": "Check header", "checkout": checkout}).job_id
        with TestClient(
            create_app(sup, settings=ServeSettings(poll_interval_seconds=60.0)),
            base_url="http://127.0.0.1",
        ) as client:
            queued = client.get(f"/api/jobs/{job_id}")
            assert queued.status_code == 200
            assert queued.json()["phase"] == "queued"
            assert queued.json()["target_path"] == str(checkout.resolve())


def test_supervisor_max_runners_crash_recording_and_startup_reconcile(tmp_path: Path) -> None:
    wf = _wait_workflow()
    handles: dict[UUID, _FakeHandle] = {}

    def _spawner(job_id: UUID) -> _FakeHandle:
        h = _FakeHandle(rc=None)
        handles[job_id] = h
        return h

    st = tmp_path / "st"
    # Long poll interval keeps manual `poll_once()` deterministic with zero watcher races.
    with Supervisor(
        st, max_runners=1, poll_interval_seconds=60.0, workflows={"demo": wf}, spawner=_spawner
    ) as sup:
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

        # Resuming before a failed handle is reaped must not let the stale exit code re-fail it.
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
            wait_json=waits.QuestionsWait(
                questions=(waits.Question(prompt="stale?"),)
            ).model_dump_json(),
        )

    # Restart finalizes the dead abandoning job and schedules j4 despite its stale wait.
    with Supervisor(
        st, max_runners=3, poll_interval_seconds=60.0, workflows={"demo": wf}, spawner=_spawner
    ) as sup:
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


@pytest.mark.usefixtures("isolate_git_env")
def test_live_sse_wake_real_spawned_runner_and_sigterm_survival(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    repo = init_repo(tmp_path)
    port = _free_port()

    # Minimal stub `al` executable: returns availability on `options`, sleeps on `start` so the
    # real detached `stew-engine run` child stays live holding the job lock across SIGTERM.
    stub_al = tmp_path / "fake-al"
    stub_pid_file = tmp_path / "stub-al.pid"
    stub_al.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        "args = sys.argv[1:]\n"
        "if 'options' in args:\n"
        "    print(json.dumps({'agents': [{'agent': name, 'available': True, "
        "'pricing': {'kind': 'provider_reported', 'provider_reported': True}, "
        "'session_mcp_servers': {'supported': True}, 'session_skills': {'supported': True}} "
        "for name in ('antigravity', 'claude', 'codex')]}))\n"
        "    sys.exit(0)\n"
        "if 'quota' in args:\n"
        "    print(json.dumps({'schema_version': 1, 'results': []}))\n"
        "    sys.exit(0)\n"
        f"open({str(stub_pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    stub_al.chmod(stub_al.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["STEW_ENGINE_AGENT_LAYER_EXECUTABLE"] = str(stub_al)
    server = subprocess.Popen(
        [
            sys.executable,
            "-P",
            "-m",
            "castle_steward_engine",
            "--state-dir",
            str(state_dir),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--poll-interval",
            "0.05",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
    )
    sse_events: list[str] = []
    sse_ready = threading.Event()
    sse_closed = threading.Event()

    def _read_sse() -> None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/events", timeout=15) as resp:
                for raw in resp:
                    line = raw.decode("utf-8").strip()
                    if line.startswith("event: "):
                        name = line.removeprefix("event: ")
                        sse_events.append(name)
                        if name == "ready":
                            sse_ready.set()
        except OSError:
            pass
        finally:
            sse_closed.set()

    sse_thread = threading.Thread(target=_read_sse, daemon=True)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.05)
        else:
            raise AssertionError("serve did not become healthy in time")

        sse_thread.start()
        assert sse_ready.wait(timeout=5.0), "SSE stream did not emit ready"

        # POST /api/jobs triggers live SSE wake AND spawns a real detached `stew-engine run` child.
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/jobs",
            data=json.dumps(
                {
                    "workflow": "code",
                    "input": {"task": "smoke", "checkout": str(repo)},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 201
            job_id = UUID(json.loads(r.read())["job_id"])

        # Verify live SSE push arrived on the open stream and real runner reached `fake-al`.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if "job_created" in sse_events and stub_pid_file.is_file():
                break
            time.sleep(0.05)
        assert "job_created" in sse_events
        assert stub_pid_file.is_file() and JobDir(state_dir).is_running(job_id)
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
        sse_thread.join(timeout=2.0)


def test_dashboard_static_ui_and_api_404(tmp_path: Path) -> None:
    with Supervisor(
        tmp_path / "state",
        max_runners=4,
        workflows={"demo": _wait_workflow()},
        poll_interval_seconds=60.0,
        spawner=lambda _job_id: _FakeHandle(rc=0),
    ) as sup:
        client = TestClient(
            create_app(sup, settings=ServeSettings()), base_url="http://127.0.0.1:8420"
        )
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
        Supervisor(
            tmp_path / "state",
            max_runners=1,
            workflows={"demo": _wait_workflow()},
            poll_interval_seconds=60.0,
            spawner=lambda _job_id: _FakeHandle(rc=0),
        ) as sup,
        pytest.raises(EngineError, match="make ui-build"),
    ):
        create_app(sup, settings=ServeSettings())


def test_devices_crud_cors_and_tailscale_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from castle_steward_engine.errors import EngineError, InvalidDeviceError
    from castle_steward_engine.urls import normalize_device_url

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

    fake_ts = tmp_path / "tailscale"
    fake_ts.write_text(
        "#!/bin/sh\n"
        'cat <<"EOF"\n'
        '{"Peer":{"1":{"HostName":"laptop","DNSName":"laptop.example.ts.net.","OS":"macOS","Online":true},'
        '"2":{"HostName":"phone","DNSName":"phone.example.ts.net.","OS":"iOS","Online":true},'
        '"3":{"HostName":"desktop","DNSName":"desktop.example.ts.net.","OS":"macOS","Online":false}}}\n'
        "EOF\n",
        encoding="utf-8",
    )
    fake_ts.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")

    with Supervisor(
        tmp_path / "state",
        max_runners=4,
        workflows={"demo": _wait_workflow()},
        poll_interval_seconds=60.0,
        spawner=lambda _job_id: _FakeHandle(rc=0),
    ) as sup:
        # Startup rejects wildcard origins and invalid regexes.
        with pytest.raises(EngineError, match="Wildcard"):
            create_app(sup, settings=ServeSettings(allowed_origins=("*",)))
        with pytest.raises(EngineError, match="Invalid --allow-origin-regex"):
            create_app(sup, settings=ServeSettings(allowed_origin_regex="[unclosed"))

        # Default settings keep CORS disabled.
        no_cors = TestClient(
            create_app(sup, settings=ServeSettings()), base_url="http://127.0.0.1:8420"
        )
        assert (
            "access-control-allow-origin"
            not in no_cors.get(
                "/api/health", headers={"Origin": "https://hub.example.ts.net"}
            ).headers
        )

        # Opt-in CORS (normalizing trailing slash) + preflight + cross-origin POST + CRUD.
        settings = ServeSettings(
            device_name="workstation",
            allowed_origins=("https://hub.example.ts.net/",),
            allowed_origin_regex=r"^https://[a-z0-9-]+\.example\.ts\.net$",
        )
        client = TestClient(create_app(sup, settings=settings), base_url="http://127.0.0.1:8420")
        preflight = client.options(
            "/api/devices",
            headers={
                "Origin": "https://hub.example.ts.net",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "https://hub.example.ts.net"
        bad_cors = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
        assert "access-control-allow-origin" not in bad_cors.headers

        assert client.get("/api/devices").json() == {"self": {"name": "workstation"}, "devices": []}
        assert client.get("/api/devices/discover").json()["peers"] == [
            {"name": "laptop", "url": "https://laptop.example.ts.net", "online": True},
            {"name": "desktop", "url": "https://desktop.example.ts.net", "online": False},
        ]

        assert (
            client.post(
                "/api/devices", json={"name": "Bad", "url": "https://x.ts.net/sub"}
            ).status_code
            == 422
        )
        created = client.post(
            "/api/devices",
            json={"name": "Laptop", "url": "https://laptop.example.ts.net:443/"},
            headers={"Origin": "https://hub.example.ts.net"},
        )
        assert created.status_code == 201
        assert created.headers.get("access-control-allow-origin") == "https://hub.example.ts.net"
        dev = created.json()
        assert dev["url"] == "https://laptop.example.ts.net"
        assert dev["updated_at"] == dev["created_at"]
        assert (
            client.post(
                "/api/devices", json={"name": "Dup", "url": "https://laptop.example.ts.net"}
            ).status_code
            == 409
        )

        # Registered peer disappears from discovery.
        assert [p["name"] for p in client.get("/api/devices/discover").json()["peers"]] == [
            "desktop"
        ]

        # Non-dict JSON from tailscale degrades cleanly instead of raising 500.
        fake_ts.write_text("#!/bin/sh\necho '[]'\n", encoding="utf-8")
        assert client.get("/api/devices/discover").json() == {"peers": []}

        # DELETE requires JSON Content-Type (CSRF middleware) and removes cleanly.
        assert (
            client.request(
                "DELETE",
                f"/api/devices/{dev['device_id']}",
                content=b"{}",
                headers={"Content-Type": "application/json"},
            ).status_code
            == 200
        )
        assert (
            client.request(
                "DELETE",
                f"/api/devices/{dev['device_id']}",
                content=b"{}",
                headers={"Content-Type": "application/json"},
            ).status_code
            == 404
        )
        assert client.get("/api/devices").json()["devices"] == []


def test_get_job_artifact_serves_canonical_and_rejects_unsafe(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("do not leak", encoding="utf-8")

    with Supervisor(tmp_path / "st", max_runners=1, poll_interval_seconds=60.0) as sup:
        job_id = sup.store.create_job(
            UUID("00000000-0000-4000-8000-000000000042"),
            workflow="ship",
            input_json="{}",
        ).job_id
        art_dir = sup.store.artifacts_dir(job_id)
        (art_dir / "merge-context-a1.md").write_text("# Context\nok", encoding="utf-8")
        (art_dir / "link.md").symlink_to(secret)
        app = create_app(sup, settings=ServeSettings())
        with TestClient(app, base_url="http://127.0.0.1") as client:
            ok = client.get(f"/api/jobs/{job_id}/artifacts/merge-context-a1.md")
            assert ok.status_code == 200 and ok.text == "# Context\nok"
            assert client.get(f"/api/jobs/{job_id}/artifacts/link.md").status_code == 404
            assert client.get(f"/api/jobs/{job_id}/artifacts/missing.md").status_code == 404
            assert client.get(f"/api/jobs/{job_id}/artifacts/..%5Csecret.txt").status_code == 400
            assert client.get(f"/api/jobs/{job_id}/artifacts/..%2Fsecret.txt").status_code == 404


def test_supervisor_other_version_spawning_and_isolation(tmp_path: Path) -> None:
    from contextlib import closing
    from typing import Any

    from castle_steward_engine.status import TurnStatus
    from castle_steward_engine.store import Store, TurnRecord

    st, wf, spawned = tmp_path / "st", _wait_workflow(), []

    def _mk(s: Store, w: str = "gone", ver: str | None = "1.0.0", inp: str = "{}") -> UUID:
        return s.create_job(uuid4(), workflow=w, input_json=inp, engine_version=ver).job_id

    def _sup(path: Path, **kw: Any) -> Supervisor:
        return Supervisor(path, poll_interval_seconds=60.0, workflows={"demo": wf}, **kw)

    def _spawn(job_id: UUID) -> _FakeHandle:
        spawned.append(job_id)
        return _FakeHandle()

    with closing(Store(st)) as store:
        open_j = _mk(store, "demo", "2.0.0", '{"name":"a"}')
        other_ver = _mk(store)

    with _sup(
        st, max_runners=16, spawner=_spawn, installed_version="2.0.0", install_root=tmp_path / "i"
    ) as sup:
        assert set(spawned) == {open_j, other_ver}

        w_json = waits.QuestionsWait(questions=(waits.Question(prompt="Q?"),)).model_dump_json()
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
                    job_id=jid, wait_id=wid, node="ask", task_id="t", ordinal=idx, wait_json=w_json
                )
                if answered:
                    sup.store.record_reply(
                        jid, wid, '{"type":"questions","answers":[{"text":"ok"}]}'
                    )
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
    stub_py.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{invoked}"\n', encoding="utf-8")
    stub_py.chmod(0o755)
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
        a, b, c = [
            store.create_job(uuid4(), workflow="demo", input_json="{}").job_id for _ in range(3)
        ]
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


def test_dispatch_http_api_routes_security_and_errors(tmp_path: Path) -> None:
    repo, plain, file_al, link_al = (tmp_path / n for n in ("repo", "no-al", "file-al", "link-al"))
    (repo / ".agent-layer").mkdir(parents=True)
    for d in (plain, file_al, link_al):
        d.mkdir()
    (file_al / ".agent-layer").write_text("x", encoding="utf-8")
    (link_al / ".agent-layer").symlink_to(repo / ".agent-layer")
    reg_file = tmp_path / "file.txt"
    reg_file.write_text("hi", encoding="utf-8")

    prompt_log, cancel_log, stub_al = tmp_path / "p.log", tmp_path / "c.log", tmp_path / "stub-al"
    stub_al.write_text(
        f"#!{sys.executable}\nimport json, os, stat, sys, time\nfrom pathlib import Path\n"
        f"args, plog, clog = sys.argv[1:], Path({str(prompt_log)!r}), Path({str(cancel_log)!r})\n"
        "sub = args[2]\nemit = lambda o: print(json.dumps(o))\n"
        "if sub == 'options':\n"
        "    emit({'agents': [{'agent': 'codex', 'available': True, "
        "'session_mcp_servers': {'supported': True}, 'session_skills': {'supported': True}}]})\n"
        "elif sub == 'quota': emit({'schema_version': 1, 'results': []})\n"
        "elif sub == 'reserve':\n"
        "    if '--continue' in args:\n"
        "        h = args[args.index('--continue') + 1]\n"
        "        if h == 'gone': sys.exit(87)\n"
        "        emit({'handle': h, 'invocation_id': 'inv-c1', 'state': 'reserved'})\n"
        "    else: emit({'handle': 'h-1', 'invocation_id': 'inv-1', 'state': 'reserved'})\n"
        "elif sub in ('start', 'continue'):\n"
        "    pf = args[args.index('--prompt-file') + 1]\n"
        "    assert stat.S_IMODE(os.stat(pf).st_mode) == 0o600\n"
        "    if sub == 'start': assert '--mcp-config' not in args\n"
        "    with plog.open('a') as f: f.write(f'{pf}\\t{Path(pf).read_text()}\\n')\n"
        "    res = args[args.index('--reservation') + 1]\n"
        "    if res == 'h-fail': print('boom', file=sys.stderr); sys.exit(70)\n"
        "    if res in ('h-dup', 'inv-cdup'): sys.exit(82)\n"
        "    emit({'handle': 'h-1', 'invocation_id': 'inv-1' if sub == 'start' else res, "
        "'state': 'running'})\n"
        "elif sub == 'inspect':\n"
        "    emit({'handle': 'h-1', 'invocation_id': args[-1], 'state': 'running'})\n"
        "elif sub == 'wait':\n"
        "    if args[3] == 'inv-slow': time.sleep(30)\n"
        "    emit({'handle': 'h-1', 'invocation_id': args[3], 'state': 'completed', "
        "'termination_confirmed': True, 'condition_met': True})\n"
        "elif sub == 'output':\n"
        "    art, off = args[args.index('--artifact') + 1], int(args[args.index('--offset') + 1])\n"
        "    emit({'handle': 'h-1', 'invocation_id': args[3], 'artifact': art, "
        "'content': f'{art}@{off}', 'truncated': False, 'offset': off, 'next_offset': off + 5, "
        "'size_bytes': 20, 'state': 'completed', 'termination_confirmed': True})\n"
        "elif sub == 'cancel':\n"
        "    with clog.open('a') as f: f.write(args[-1] + '\\n')\n"
        "    emit({'handle': 'h-1', 'invocation_id': args[-1], 'state': 'cancelled', "
        "'termination_confirmed': True})\n",
        encoding="utf-8",
    )
    stub_al.chmod(0o755)
    dispatch_client = AgentLayer(str(stub_al))
    origin_ok = "https://hub.example.ts.net"
    settings = ServeSettings(poll_interval_seconds=60.0, allowed_origins=(origin_ok,))
    with Supervisor(
        tmp_path / "st",
        max_runners=1,
        poll_interval_seconds=60.0,
        workflows={"demo": _wait_workflow()},
    ) as sup:
        app = create_app(sup, settings=settings, dispatch_client=dispatch_client)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            wd = str(repo)
            pre = client.options(
                "/api/dispatch/start",
                headers={
                    "Origin": origin_ok,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert pre.status_code == 403 and "access-control-allow-origin" not in pre.headers
            for origin in (origin_ok, "null", ""):
                r = client.post(
                    "/api/dispatch/options", json={"workdir": wd}, headers={"Origin": origin}
                )
                assert r.status_code == 403 and r.json()["error"] == "DispatchOriginError"
                assert "access-control-allow-origin" not in r.headers
            assert (
                client.get("/api/health", headers={"Origin": origin_ok}).headers[
                    "access-control-allow-origin"
                ]
                == origin_ok
            )
            assert (
                client.post(
                    "/api/dispatch/options", content="{}", headers={"content-type": "text/plain"}
                ).status_code
                == 415
            )

            start_base = {
                "workdir": wd,
                "reservation_handle": "h-1",
                "invocation_id": "inv-1",
                "agent": {"agent": "codex"},
                "prompt": "hello start",
            }
            for path, body in (
                ("/api/dispatch/options", {"workdir": "relative/dir"}),
                ("/api/dispatch/options", {"workdir": str(tmp_path / "missing")}),
                ("/api/dispatch/options", {"workdir": str(reg_file)}),
                ("/api/dispatch/options", {"workdir": str(plain)}),
                ("/api/dispatch/options", {"workdir": str(file_al)}),
                ("/api/dispatch/options", {"workdir": str(link_al)}),
                ("/api/dispatch/options", {"workdir": wd, "extra": 1}),
                ("/api/dispatch/wait", {"workdir": wd, "invocation_id": "i", "timeout_seconds": 0}),
                (
                    "/api/dispatch/wait",
                    {"workdir": wd, "invocation_id": "i", "timeout_seconds": 61},
                ),
                (
                    "/api/dispatch/wait",
                    {"workdir": wd, "invocation_id": "i", "timeout_seconds": True},
                ),
                ("/api/dispatch/output", {"workdir": wd, "invocation_id": "i", "offset": -1}),
                ("/api/dispatch/output", {"workdir": wd, "invocation_id": "i", "artifact": "raw"}),
                ("/api/dispatch/start", {**start_base, "allowed_skills": ["a", "a"]}),
            ):
                assert client.post(path, json=body).status_code == 422, (path, body)

            assert "codex" in client.post("/api/dispatch/options", json={"workdir": wd}).json()
            assert client.post("/api/dispatch/quota", json={"workdir": wd}).json() == {
                "by_agent": {},
                "by_model": {},
            }
            assert (
                client.post("/api/dispatch/reserve", json={"workdir": wd}).json()["handle"] == "h-1"
            )
            assert (
                client.post("/api/dispatch/reserve", json={"workdir": wd, "handle": "h-1"}).json()[
                    "invocation_id"
                ]
                == "inv-c1"
            )
            gone = client.post("/api/dispatch/reserve", json={"workdir": wd, "handle": "gone"})
            assert gone.status_code == 409 and gone.json()["provider_acceptance_unknown"] is True

            assert client.post("/api/dispatch/start", json=start_base).json()["state"] == "running"
            dup = client.post(
                "/api/dispatch/start", json={**start_base, "reservation_handle": "h-dup"}
            )
            assert dup.status_code == 200 and dup.json()["invocation_id"] == "inv-1"
            fail = client.post(
                "/api/dispatch/start", json={**start_base, "reservation_handle": "h-fail"}
            )
            assert fail.status_code == 502 and fail.json()["returncode"] == 70

            cont = {"workdir": wd, "handle": "h-1", "reservation_id": "inv-c1", "prompt": "next"}
            assert (
                client.post("/api/dispatch/continue", json=cont).json()["invocation_id"] == "inv-c1"
            )
            cdup = client.post(
                "/api/dispatch/continue", json={**cont, "reservation_id": "inv-cdup"}
            )
            assert cdup.status_code == 200 and cdup.json()["invocation_id"] == "inv-cdup"
            logged = [ln.split("\t", 1) for ln in prompt_log.read_text().splitlines()]
            assert len(logged) == 5 and all(not Path(pf).exists() for pf, _ in logged)

            assert (
                client.post(
                    "/api/dispatch/inspect", json={"workdir": wd, "invocation_id": "inv-1"}
                ).json()["state"]
                == "running"
            )
            assert (
                client.post(
                    "/api/dispatch/wait",
                    json={"workdir": wd, "invocation_id": "inv-1", "condition": "terminal"},
                ).json()["condition_met"]
                is True
            )
            timed = client.post(
                "/api/dispatch/wait",
                json={"workdir": wd, "invocation_id": "inv-slow", "timeout_seconds": 1},
            )
            assert timed.status_code == 200 and timed.json()["condition_met"] is False
            assert not cancel_log.exists()
            assert client.post(
                "/api/dispatch/output",
                json={"workdir": wd, "invocation_id": "inv-1", "artifact": "events", "offset": 5},
            ).json() == {"content": "events@5", "offset": 5, "next_offset": 10, "size_bytes": 20}
            assert (
                client.post(
                    "/api/dispatch/cancel", json={"workdir": wd, "invocation_id": "inv-1"}
                ).json()["state"]
                == "cancelled"
            )

            sup.drain("9.9.9")
            assert client.post("/api/dispatch/options", json={"workdir": wd}).status_code == 200
            assert sup.store.list_jobs() == []
            dispatch_client.detach()
            detached = client.post(
                "/api/dispatch/wait", json={"workdir": wd, "invocation_id": "inv-1"}
            )
            assert detached.status_code == 503 and detached.json()["error"] == "WaitDetachedError"
