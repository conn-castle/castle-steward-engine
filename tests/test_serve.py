"""Behavioral tests for `Supervisor`, the HTTP/SSE API, security guards, and SIGTERM."""

from __future__ import annotations

import json
import os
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
from typing import Literal
from uuid import UUID, uuid4

import pytest
from pydantic import BaseModel, ConfigDict
from starlette.testclient import TestClient

from castle_steward_engine import (
    END,
    EngineError,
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
from castle_steward_engine.events import EventBase
from castle_steward_engine.serve import build_allowed_hosts, create_app, validate_bind_host
from castle_steward_engine.status import DesiredState
from tests.conftest import init_repo


class _DemoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str


class _DemoState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    input: _DemoInput
    answer: str = ""


class _RecordedFailure(EventBase):
    type: Literal["job_failed"] = "job_failed"
    error: str
    error_kind: Literal["rate_limit"] = "rate_limit"
    retry_after: str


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
            bad_query = client.get("/api/jobs?bogus=1&bogus=2")
            assert bad_query.status_code == 422
            assert bad_query.json() == {
                "error": "ValidationError",
                "message": "query.bogus: Extra inputs are not permitted",
            }
            json_headers = {"content-type": "application/json"}
            for body, message in (
                (b"{", "JSON decode error"),
                (b'"\xff"', "invalid Unicode"),
                (rb'{"workflow":"demo","input":{"name":"\ud800"}}', "valid Unicode"),
                # Decoders with a higher nesting limit reach request model validation.
                (b"[" * 100_000 + b"]" * 100_000, None),
            ):
                invalid_body = client.post("/api/jobs", content=body, headers=json_headers)
                error = invalid_body.json()
                assert invalid_body.status_code == 422, error
                assert error["error"] == "ValidationError"
                assert isinstance(error["message"], str) and error["message"]
                if message is not None:
                    assert message in error["message"]

            previous_limit = sys.get_int_max_str_digits()
            digit_limit = sys.int_info.default_max_str_digits
            sys.set_int_max_str_digits(digit_limit)
            try:
                oversized = client.post(
                    "/api/jobs", content=b"9" * (digit_limit + 1), headers=json_headers
                )
            finally:
                sys.set_int_max_str_digits(previous_limit)
            assert oversized.status_code == 422
            assert oversized.json() == {
                "error": "ValidationError",
                "message": "There was an error parsing the body",
            }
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
            assert client.get("/api/jobs/not-a-uuid").status_code == 404
            assert client.get(f"/api/jobs/{uuid4()}").status_code == 404

            recorded = sup.store.append_event(
                UUID(job_id), _RecordedFailure, error="Rate limited", retry_after="tomorrow"
            )
            events = client.get(f"/api/jobs/{job_id}/events").json()["events"]
            assert events[-1] == recorded.model_dump(mode="json")

            # Control endpoints on a paused job (pause / abandon).
            j2_id = sup.engine.start("demo", {"name": "beta"}).job_id
            pause_url = f"/api/jobs/{j2_id}/pause"
            assert client.post(pause_url).status_code == 415
            assert client.post(pause_url, json={"unexpected": True}).status_code == 422
            paused = client.post(pause_url, headers={"content-type": "application/json"})
            assert paused.status_code == 200 and paused.json()["phase"] == "paused"
            assert client.post(f"/api/jobs/{j2_id}/resume", json={}).json()["phase"] == "waiting"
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
                    f"/api/jobs/{j3_id}/waits/w-bad/reply", json={"value": {"text": "x"}}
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
            wait_json=waits.TextWait(question="stale?").model_dump_json(),
        )

    # Restart finalizes the dead abandoning job and prunes stale waits so j4 can schedule.
    with Supervisor(
        st, max_runners=2, poll_interval_seconds=60.0, workflows={"demo": wf}, spawner=_spawner
    ) as sup:
        assert sup.engine.inspect(j3).phase == Phase.ABANDONED
        assert sup.store.list_unanswered_waits(j4) == [] and j4 in handles
        # Incompatible active job (workflow removed) makes startup fail loudly.
        sup.engine.start("demo", {"name": "active"})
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
        "    print(json.dumps({'agents': [{'agent': 'antigravity', 'available': True, "
        "'model': {'suggestions': ['gemini-4-neon-high']}, "
        "'session_mcp_servers': {'supported': True}}]}))\n"
        "    sys.exit(0)\n"
        "if 'quota' in args:\n"
        "    print(json.dumps({'agents': []}))\n"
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


def test_dashboard_static_ui_api_404_and_openapi(tmp_path: Path) -> None:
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
        assert root.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in root.headers["content-security-policy"]
        assert "/app.js" in root.text
        assert "/styles.css" in root.text

        css = client.get("/styles.css")
        assert css.status_code == 200 and "text/css" in css.headers["content-type"]

        for js_path in ("/app.js", "/dag.js"):
            js = client.get(js_path)
            assert js.status_code == 200 and "javascript" in js.headers["content-type"]

        missing = client.get("/api/nonexistent")
        assert missing.status_code == 404
        assert missing.json()["error"] == "HTTPException"
        assert client.head("/api/health").status_code == 200

        response = client.get("/openapi.json")
        assert response.status_code == 200
        paths = response.json()["paths"]
        schemas = response.json()["components"]["schemas"]
        jobs = paths["/api/jobs"]
        assert {p["name"] for p in jobs["get"]["parameters"]} == {
            "phase",
            "group",
            "workflow",
            "limit",
            "offset",
        }
        assert jobs["post"]["requestBody"]["required"]
        assert schemas["CreateJobRequest"]["additionalProperties"] is False
        assert "201" in jobs["post"]["responses"]
        error_ref = jobs["post"]["responses"]["422"]["content"]["application/json"]["schema"]
        assert error_ref["$ref"] == "#/components/schemas/ErrorResponse"
        assert set(schemas["ErrorResponse"]["required"]) == {"error", "message"}
        assert all(name[0].isupper() for name in schemas)
        for method, path in (
            ("delete", "/api/devices/{device_id}"),
            ("post", "/api/jobs/{job_id}/pause"),
            ("post", "/api/jobs/{job_id}/resume"),
            ("post", "/api/jobs/{job_id}/abandon"),
            ("post", "/api/jobs/{job_id}/waits/{wait_id}/open-review"),
        ):
            request_body = paths[path][method]["requestBody"]
            assert not request_body.get("required", False)
            schema = request_body["content"]["application/json"]["schema"]
            assert schema["default"] == {}
            body_schema = schemas[schema["$ref"].split("/")[-1]]
            assert body_schema["properties"] == {} and body_schema["additionalProperties"] is False
        history = paths["/api/jobs/{job_id}/events"]["get"]["responses"]["200"]["content"]
        assert set(history) == {"application/json"}
        stream = paths["/api/events"]["get"]["responses"]["200"]["content"]
        assert set(stream) == {"text/event-stream"}
        assert "HTTPValidationError" not in schemas


def test_devices_crud_cors_and_tailscale_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from castle_steward_engine.errors import EngineError
    from castle_steward_engine.store import normalize_device_url

    # URL normalization: lowercase host, strip default ports, reject invalid hosts/backslashes.
    assert (
        normalize_device_url("HTTPS://Laptop.Example.TS.NET:443/")
        == "https://laptop.example.ts.net"
    )
    assert normalize_device_url("http://127.0.0.1:80/") == "http://127.0.0.1"
    assert normalize_device_url("http://127.0.0.1:8420/") == "http://127.0.0.1:8420"
    for bad in ("https://exa<mple.com", r"https://host\evil", "https://x.ts.net/sub", "*"):
        with pytest.raises(ValueError):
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
