"""Behavioral tests for `Supervisor`, Starlette HTTP/SSE API, security guards, and SIGTERM."""

from __future__ import annotations

import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, ConfigDict
from starlette.testclient import TestClient

from castle_steward_engine import (
    END,
    Graph,
    JobDir,
    JobLabel,
    Phase,
    ServeSettings,
    Supervisor,
    SupervisorBusyError,
    Workflow,
    waits,
)
from castle_steward_engine.serve import create_app, validate_bind_host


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
        ask=lambda s: waits.TextWait(question=f"Approve {s.input.name}?", version="v1"),
        then=lambda _s, reply: {"answer": reply.text},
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


def test_http_api_lifecycle_security_and_sse_replay(tmp_path: Path) -> None:
    wf = _wait_workflow()
    spawned: list[UUID] = []

    def _inline_spawner(job_id: UUID) -> _FakeHandle:
        spawned.append(job_id)
        sup.engine.run(job_id)
        return _FakeHandle(rc=0)

    settings = ServeSettings(poll_interval_seconds=0.05)
    sup = Supervisor(
        tmp_path / "st",
        max_runners=4,
        poll_interval_seconds=0.05,
        workflows={"demo": wf},
        spawner=_inline_spawner,
    )
    app, _shutdown_sse = create_app(
        sup, settings=settings, manage_supervisor=True, sse_replay_batch_size=2
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        # Single-instance supervisor lock rejects a second daemon on the same state_dir.
        with pytest.raises(SupervisorBusyError):
            Supervisor(tmp_path / "st", max_runners=1, poll_interval_seconds=0.1)

        assert client.get("/api/health").json()["status"] == "ok"
        assert "code-and-ship" in {
            w["name"] for w in client.get("/api/workflows").json()["workflows"]
        }

        # Security guards: TrustedHost (400), non-JSON POST (415), extra query params (422).
        assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
        assert (
            client.post(
                "/api/jobs", content="{}", headers={"content-type": "text/plain"}
            ).status_code
            == 415
        )
        assert client.get("/api/jobs?bogus=1").status_code == 422

        # Create job -> spawns immediately -> pauses at wait -> visible in /api/jobs & /api/waits.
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
            json={"value": {"text": "go"}, "version": "wrong"},
        )
        assert stale.status_code == 409
        replied = client.post(
            f"/api/jobs/{job_id}/waits/{wait_id}/reply",
            json={"value": {"text": "go"}, "version": "v1"},
        )
        assert replied.status_code == 200 and replied.json()["phase"] == "completed"
        assert replied.json()["state"]["answer"] == "go"
        assert client.get("/api/waits").json()["waits"] == []

        # Per-job events pagination and unknown job 404.
        ev_all = client.get(f"/api/jobs/{job_id}/events").json()["events"]
        assert ev_all[0]["type"] == "job_created" and ev_all[-1]["type"] == "job_completed"
        ev_page = client.get(f"/api/jobs/{job_id}/events?after_seq=1&limit=2").json()["events"]
        assert [e["seq"] for e in ev_page] == [2, 3]
        assert client.get(f"/api/jobs/{uuid4()}").status_code == 404

        # Control endpoints on a paused job (pause / resume / abandon).
        j2_id = sup.engine.start("demo", {"name": "beta"}).job_id
        assert client.post(f"/api/jobs/{j2_id}/pause", json={}).json()["phase"] == "paused"
        assert client.post(f"/api/jobs/{j2_id}/abandon", json={}).json()["phase"] == "abandoned"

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
        with client.stream("GET", "/api/events", headers={"Last-Event-ID": "not-an-int"}) as stream:
            for line in stream.iter_lines():
                reset_lines.append(line)
                if line.startswith("data: "):
                    break
        reset_body = "\n".join(reset_lines)
        assert "event: reset" in reset_body and "malformed_last_event_id" in reset_body


def test_supervisor_max_runners_crash_recording_and_startup_reconcile(tmp_path: Path) -> None:
    wf = _wait_workflow()
    handles: dict[UUID, _FakeHandle] = {}

    def _spawner(job_id: UUID) -> _FakeHandle:
        h = _FakeHandle(rc=None)
        handles[job_id] = h
        return h

    st = tmp_path / "st"
    with Supervisor(
        st, max_runners=1, poll_interval_seconds=0.05, workflows={"demo": wf}, spawner=_spawner
    ) as sup:
        j1 = UUID(sup.create_job("demo", {"name": "one"}).job_id.hex)
        j2 = UUID(sup.create_job("demo", {"name": "two"}).job_id.hex)
        # Respects max_runners=1: j1 spawned, j2 waits for slot.
        assert list(handles) == [j1]

        # Non-zero runner exit records FAILED + JobFailedEvent and does NOT spin-retry j1;
        # freeing the slot schedules j2 FIFO.
        handles[j1].rc = 137
        sup.poll_once()
        st1 = sup.engine.inspect(j1)
        assert st1.phase == Phase.FAILED and "137" in (st1.last_error or "")
        assert list(handles) == [j1, j2]

        # Abandon j2 and reap it to free the slot, then resume j1 -> j1 spawns cleanly.
        sup.abandon(j2)
        handles[j2].rc = 0
        sup.poll_once()
        sup.resume(j1)
        assert handles[j1].rc is None

    # Dead abandoning runner (desired_state=abandoned, ended_at=None, unlocked) finalizes on start.
    with Supervisor(
        st, max_runners=1, poll_interval_seconds=0.05, workflows={"demo": wf}, spawner=_spawner
    ) as sup:
        j3 = sup.engine.start("demo", {"name": "three"}).job_id
        sup.store.transition_desired_state(
            j3,
            sup.engine.inspect(j3).desired_state.ABANDONED,
            allowed_from=(sup.engine.inspect(j3).desired_state,),
        )
    with Supervisor(
        st, max_runners=1, poll_interval_seconds=0.05, workflows={"demo": wf}, spawner=_spawner
    ) as sup:
        assert sup.engine.inspect(j3).phase == Phase.ABANDONED


def test_bind_host_guard_and_settings_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    validate_bind_host("127.0.0.1", allow_non_loopback=False)
    validate_bind_host("::1", allow_non_loopback=False)
    validate_bind_host("localhost", allow_non_loopback=False)
    with pytest.raises(ValueError, match="allow-non-loopback"):
        validate_bind_host("0.0.0.0", allow_non_loopback=False)
    validate_bind_host("0.0.0.0", allow_non_loopback=True)

    monkeypatch.setenv("STEW_ENGINE_SERVE_PORT", "9001")
    monkeypatch.setenv("STEW_ENGINE_SERVE_MAX_RUNNERS", "4")
    assert ServeSettings().port == 9001
    assert ServeSettings(port=9002).port == 9002 and ServeSettings(port=9002).max_runners == 4


def test_serve_sigterm_exits_promptly_while_detached_runner_survives(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    port = _free_port()
    job_id = uuid4()

    # Hold a real per-job flock in a separate detached process (simulating an active `run` child).
    holder_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from uuid import UUID\n"
        "from castle_steward_engine import JobDir\n"
        "d = JobDir(Path(sys.argv[1]))\n"
        "with d.job_lock(UUID(sys.argv[2])):\n"
        "    print('LOCKED', flush=True)\n"
        "    time.sleep(30)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(state_dir), str(job_id)],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    server: subprocess.Popen[bytes] | None = None
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "LOCKED"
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
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        url = f"http://127.0.0.1:{port}/api/health"
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                time.sleep(0.05)
        else:
            raise AssertionError("serve did not become healthy in time")

        t0 = time.monotonic()
        server.send_signal(signal.SIGTERM)
        rc = server.wait(timeout=5.0)
        elapsed = time.monotonic() - t0
        assert rc == 0 and elapsed < 3.0
        # Detached runner survived SIGTERM untouched.
        assert holder.poll() is None and JobDir(state_dir).is_running(job_id)
    finally:
        if server is not None and server.poll() is None:
            server.kill()
            server.wait(timeout=5.0)
        holder.terminate()
        holder.wait(timeout=5.0)
