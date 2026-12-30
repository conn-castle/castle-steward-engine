"""Unit tests for auto-updater, version pruner, review deferral, and breaking-epoch drain."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import jwt
import pytest
from pydantic import ValidationError
from starlette.testclient import TestClient

from castle_steward_engine import (
    END,
    Graph,
    JobLabel,
    ServeSettings,
    Supervisor,
    Workflow,
    retry,
    waits,
)
from castle_steward_engine import install as inst
from castle_steward_engine.errors import EngineDrainingError, EngineError
from castle_steward_engine.review_bridge import ReviewBridge, _Session
from castle_steward_engine.serve import create_app
from castle_steward_engine.update import ReleaseInfo, Updater
from castle_steward_engine.version import SCHEMA_EPOCH
from tests.conftest import (
    DemoInput,
    DemoState,
    LocalReleaseServer,
    add_job,
    make_test_wheel,
    write_app_key,
)


def _wf() -> Workflow:
    g: Graph[DemoState] = Graph()
    g.wait(
        "ask",
        ask=lambda s: waits.QuestionsWait(questions=(waits.Question(prompt=s.input.items[0]),)),
        then=lambda _s, _r: {},
    ).entry("ask").edge("ask", END)
    return Workflow(
        name="demo",
        input=DemoInput,
        state=DemoState,
        graph=g,
        label=lambda i: JobLabel(group="g", title=i.items[0]),
    )


def _wheel_with_sha(dest: Path, ver: str) -> tuple[Path, str]:
    path = make_test_wheel(dest, ver)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _seed(root: Path, ver: str, *, epoch: int = SCHEMA_EPOCH) -> str:
    py = root / "versions" / ver / "venv/bin/python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(
        f"#!/bin/sh\nprintf '%s\\n' '{json.dumps({'version': ver, 'schema_epoch': epoch})}'\n"
    )
    py.chmod(0o755)
    return ver


def _sup(tmp_path: Path, root: Path) -> Supervisor:
    return Supervisor(
        tmp_path / "state",
        max_runners=4,
        poll_interval_seconds=60.0,
        workflows={"demo": _wf()},
        spawner=lambda _j: type("_D", (), {"poll": lambda self: 0})(),
        installed_version="1.0.0",
        install_root=root,
    )


def _pending_wait(sup: Supervisor) -> tuple[UUID, str]:
    job_id = sup.engine.start("demo", {"items": ["q"]}).job_id
    sup.engine.run(job_id)
    return job_id, sup.engine.inspect(job_id).pending_waits[0].wait_id


def test_updater_guardrails_reject_cache_review_wake_and_pruner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises((ValidationError, EngineError)):
        ServeSettings(release_url="http://example.com/releases/latest")

    for tag in ("", "v.hidden", "v../1.0.0", "v1/2"):
        with pytest.raises(EngineError, match="Invalid engine version"):
            ReleaseInfo.from_github_json(json.dumps({"tag_name": tag}).encode())

    root, whl_dir = tmp_path / "install", tmp_path / "wheels"
    whl_dir.mkdir()
    for ver in ("0.7.0", "0.8.0", "1.0.0", "1.1.0+extra+bbbbbbbbbbbb"):
        _seed(root, ver)
    (root / "versions/.staging-leftover").mkdir()
    inst.activate_version(root, "1.1.0+extra+bbbbbbbbbbbb")
    inst.activate_version(root, "1.0.0")  # rolled back: current=1.0.0, previous=1.1.0+extra+...

    install_calls, epochs = 0, {"1.2.0": SCHEMA_EPOCH, "0.6.0": SCHEMA_EPOCH - 1}

    def _fake_install(d: Path, *, wheel_path: Path, **_kw: Any) -> tuple[str, bool]:
        nonlocal install_calls
        install_calls += 1
        ver = inst._inspect_wheel(wheel_path)[0]
        return _seed(d, ver, epoch=epochs.get(ver, SCHEMA_EPOCH)), True

    monkeypatch.setattr(inst, "install_wheel", _fake_install)
    sleeps: list[float] = []
    monkeypatch.setattr(retry, "interruptible_sleep", lambda delay, _stop: sleeps.append(delay))
    srv = LocalReleaseServer()
    try:
        restarted = threading.Event()
        with _sup(tmp_path, root) as sup:
            add_job(sup.store, engine_version="0.8.0")
            bridge = ReviewBridge(sup)
            updater = Updater(
                install_root=root,
                running_version="1.0.0",
                supervisor=sup,
                review_bridge=bridge,
                release_url=f"{srv.base_url}/releases/latest",
                interval_seconds=60.0,
                on_restart=restarted.set,
            )

            srv.publish("1.1.0", *_wheel_with_sha(whl_dir, "1.1.0"))
            srv.fail_next["/releases/latest"] = 403
            with pytest.raises(EngineError, match="HTTP 403"):
                updater.tick()
            assert sleeps == []
            srv.fail_next["/releases/latest"] = 503
            sup.drain("9.9.9")
            assert updater.tick() is False and sup.draining_for is None
            assert inst.read_link_version(root, "current") == "1.0.0"
            assert {p.name for p in (root / "versions").iterdir()} == {
                "1.0.0",
                "1.1.0+extra+bbbbbbbbbbbb",
                "0.8.0",
            }

            w12, sha12 = _wheel_with_sha(whl_dir, "1.2.0")
            srv.publish("1.2.0", w12, "0" * 64, etag='"v1.2.0-bad"')
            srv.fail_next[f"/wheels/{w12.name}"] = (429, {"Retry-After": "60"})
            for error in ("HTTP 429", "SHA-256 mismatch"):
                with pytest.raises(EngineError, match=error):
                    updater.tick()
            assert sleeps == [5]
            assert not (root / "versions/1.2.0").exists()

            srv.publish("0.6.0", *_wheel_with_sha(whl_dir, "0.6.0"))
            with caplog.at_level("ERROR", logger="castle_steward_engine.update"):
                assert updater.tick() is False and updater.tick() is False
            assert "older than running epoch" in caplog.text and install_calls == 1

            # A review session on a pending wait defers cutover and names primary/alternate diffs.
            # Stale auto-cutover defers when manual update changes `current`.
            key, sess = (*_pending_wait(sup), False), _Session(kind="code")
            alt_key, alt_sess = (key[0], key[1], True), _Session(kind="code")
            bridge._sessions[key] = sess
            bridge._sessions[alt_key] = alt_sess
            srv.publish("1.2.0", w12, sha12)
            with caplog.at_level("INFO", logger="castle_steward_engine.update"):
                assert updater.tick() is False
            assert (root / "versions/1.2.0/venv/bin/python").is_file()
            assert (
                f"review sessions are active: {key[0]}/{key[1]}, {key[0]}/{key[1]} (alternate)"
                in caplog.text
            )
            _seed(root, "1.0.0+extra+manual")
            inst.activate_version(root, "1.0.0+extra+manual")
            bridge._drop(key, sess)
            bridge._drop(alt_key, alt_sess)
            assert updater.tick() is False and not restarted.is_set()
            assert inst.read_link_version(root, "current") == "1.0.0+extra+manual"

            # Drain state clears immediately when `current` changes during cutover.
            inst.activate_version(root, "1.0.0")
            epochs["2.0.0"] = SCHEMA_EPOCH + 1
            srv.publish("2.0.0", *_wheel_with_sha(whl_dir, "2.0.0"))
            orig_cutover = sup.cutover
            monkeypatch.setattr(
                sup,
                "cutover",
                lambda act, *, require_idle=True: (
                    inst.activate_version(root, "1.0.0+extra+manual"),
                    orig_cutover(act, require_idle=require_idle),
                )[1],
            )
            assert updater.tick() is False and sup.draining_for is None
            monkeypatch.setattr(sup, "cutover", orig_cutover)

            # Stop signaled during stale-session pruning aborts cutover instead of activating.
            inst.activate_version(root, "1.0.0")
            srv.publish("1.2.0", w12, sha12)
            orig_prune = bridge.prune_stale_sessions

            def _prune_then_stop() -> None:
                orig_prune()
                updater._stop_event.set()

            monkeypatch.setattr(bridge, "prune_stale_sessions", _prune_then_stop)
            assert updater.tick() is False and not restarted.is_set()
            assert inst.read_link_version(root, "current") == "1.0.0"
            updater._stop_event.clear()
            monkeypatch.setattr(bridge, "prune_stale_sessions", orig_prune)

            # Active review session defers cutover; closing review wakes updater via Supervisor.
            # A session whose wait was already answered is pruned instead of deferring cutover.
            inst.activate_version(root, "1.0.0")
            srv.publish("1.2.0", w12, sha12)
            stale = (*_pending_wait(sup), False)
            bridge._sessions[stale] = _Session(kind="code")
            bridge._sessions[key] = sess
            assert updater.tick() is False and not restarted.is_set()
            sup.engine.reply(*stale[:2], waits.QuestionsReply(answers=(waits.Answer(text="a"),)))
            updater.start()
            try:
                bridge._drop(key, sess)
                assert restarted.wait(timeout=5.0)
                assert inst.read_link_version(root, "current") == "1.2.0"
                assert bridge.active_sessions() == []
            finally:
                updater.stop()
    finally:
        srv.close()


def test_breaking_epoch_drain_409_force_active_runner_and_cutover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, whl_dir = tmp_path / "install", tmp_path / "wheels"
    whl_dir.mkdir()
    _seed(root, "1.0.0")
    inst.activate_version(root, "1.0.0")
    monkeypatch.setattr(
        inst,
        "install_wheel",
        lambda d, *, wheel_path, **_kw: (
            _seed(d, inst._inspect_wheel(wheel_path)[0], epoch=SCHEMA_EPOCH + 1),
            True,
        ),
    )

    srv = LocalReleaseServer()
    try:
        srv.publish("2.0.0", *_wheel_with_sha(whl_dir, "2.0.0"))
        restarted = threading.Event()
        with _sup(tmp_path, root) as sup:
            bridge = ReviewBridge(sup)
            updater = Updater(
                install_root=root,
                running_version="1.0.0",
                supervisor=sup,
                review_bridge=bridge,
                release_url=f"{srv.base_url}/releases/latest",
                interval_seconds=60.0,
                on_restart=restarted.set,
            )
            with TestClient(
                create_app(sup, settings=ServeSettings(), review_bridge=bridge, updater=updater),
                base_url="http://127.0.0.1",
            ) as client:
                j1 = client.post(
                    "/api/jobs", json={"workflow": "demo", "input": {"items": ["a"]}}
                ).json()["job_id"]
                updater.start()
                try:
                    deadline = time.monotonic() + 5.0
                    while sup.draining_for != "2.0.0" and time.monotonic() < deadline:
                        time.sleep(0.02)
                    assert client.get("/api/health").json()["draining_for"] == "2.0.0"

                    # A manual poll bypasses the minute-long interval but respects Retry-After.
                    srv.fail_next["/releases/latest"] = (429, {"Retry-After": "60"})
                    accepted = client.post("/api/updates/check", json={})
                    assert accepted.status_code == 202
                    assert accepted.json() == {"status": "scheduled", "delay_seconds": 0.0}
                    deadline = time.monotonic() + 5.0
                    while not (delay := updater.check_now()) and time.monotonic() < deadline:
                        time.sleep(0.02)
                    assert 50 < delay <= 60

                    assert (
                        client.post(
                            "/api/jobs", json={"workflow": "demo", "input": {"items": ["b"]}}
                        ).status_code
                        == 409
                    )
                    j2 = client.post(
                        "/api/jobs",
                        json={"workflow": "demo", "input": {"items": ["b"]}, "force": True},
                    ).json()["job_id"]
                    assert sup.store.get_job(UUID(j2)).engine_version == "1.0.0"

                    rc: int | None = None
                    with sup._cond:
                        sup._active[uuid4()] = type("_R", (), {"poll": lambda self: rc})()
                    assert client.post(f"/api/jobs/{j1}/abandon", json={}).status_code == 200
                    assert client.post(f"/api/jobs/{j2}/abandon", json={}).status_code == 200
                    sup.poll_once()
                    time.sleep(0.05)
                    assert not restarted.is_set()

                    rc = 0
                    sup.poll_once()
                    assert restarted.wait(timeout=5.0)
                    assert srv.not_modified_count == 0  # No poll ran during the backoff.
                    assert inst.read_link_version(root, "current") == "2.0.0"
                    with pytest.raises(EngineDrainingError, match="shutting down"):
                        sup.create_job("demo", {"items": ["late"]}, force=True)
                finally:
                    updater.stop()
    finally:
        srv.close()


def test_extra_wheel_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    root, key_file, plugin = tmp_path / "install", tmp_path / "app.pem", tmp_path / "plugin.whl"
    public_key = write_app_key(key_file)
    latest = "/repos/acme/plugin/releases/latest"
    failure: Exception | None = None
    epoch = SCHEMA_EPOCH

    def fake_uv(step: str, cmd: list[str], **_kw: Any) -> str:
        if step == "Virtual environment creation":
            python = Path(cmd[-1]) / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
        if step == "Engine version check":
            [wheel] = (Path(cmd[0]).parents[2] / "engine-wheel").iterdir()
            version = inst._inspect_wheel(wheel)[0]
            return json.dumps(dict(version=version, schema_epoch=epoch, extra_wheel_pinning=True))
        if step == "Workflow discovery" and failure:
            raise failure
        return ""

    def publish(content: str) -> str:
        plugin.write_text(content)
        sha = hashlib.sha256(plugin.read_bytes()).hexdigest()
        extra.publish(f"tag/{content}", plugin, sha)
        return sha[:12]

    def updater() -> Updater:
        return Updater(
            install_root=root,
            running_version=current(),
            supervisor=sup,
            review_bridge=ReviewBridge(sup),
            on_restart=lambda: None,
            release_url=f"{engine.base_url}/releases/latest",
            extra_wheel_release_url=f"{extra.base_url}{latest}",
            extra_wheel_github_app_id="Iv1.app",
            extra_wheel_github_app_private_key_file=key_file,
        )

    def current() -> str:
        return (root / "current").readlink().name

    monkeypatch.setattr(inst, "_run_cmd", fake_uv)
    with (
        closing(LocalReleaseServer()) as engine,
        closing(LocalReleaseServer()) as extra,
        _sup(tmp_path, root) as sup,
    ):
        plugin.write_text("a")
        wheel, sha = _wheel_with_sha(tmp_path, "1.0.0")
        running, _ = inst.install_and_activate(root, wheel_path=wheel, extra_wheel=plugin)
        engine.publish("1.0.0", wheel, sha)

        # Only the extra wheel changes. Redirect its API download to the other server. The first
        # token is about to expire, so the download needs a new one but not a second lookup.
        extra.token_lifetime = timedelta(minutes=4)
        second = publish("b")
        engine.wheels[plugin.name] = plugin.read_bytes()
        cdn = f"/wheels/{plugin.name}"
        extra.fail_next["/assets/plugin.whl"] = (302, {"Location": engine.base_url + cdn})
        assert updater().tick() and current() == f"1.0.0+extra+{second}"
        grant = "/app/installations/7/access_tokens"
        assert [path for path, _ in extra.requests] == [
            "/repos/acme/plugin/installation",
            grant,
            latest,
            grant,
            "/assets/plugin.whl",
        ]
        lookup, first_grant, metadata, second_grant, api = (
            headers["Authorization"].removeprefix("Bearer ") for _, headers in extra.requests
        )
        assert (metadata, api) == ("ghs_1", "ghs_2")
        for app_jwt in (lookup, first_grant, second_grant):
            claims = jwt.decode(app_jwt, public_key, algorithms=["RS256"], issuer="Iv1.app")
            assert claims["exp"] - claims["iat"] == 360
        scope = {"repositories": ["plugin"], "permissions": {"contents": "read"}}
        assert extra.token_requests == [scope, scope]
        assert extra.requests[-1][1]["Accept"] == "application/octet-stream"
        extra.token_lifetime = timedelta(hours=1)
        assert [path for path, _ in engine.requests] == ["/releases/latest", cdn]
        assert "Accept" not in engine.requests[-1][1]

        # Rollback and smoke failure each block only the exact pair, even across a failed poll.
        inst.rollback_version(root)
        active = updater()
        assert not active.tick()
        third = publish("c")
        failure = EngineError("plugin import failed")
        with pytest.raises(EngineError, match="plugin import failed"):
            active.tick()
        failure = None
        extra.fail_next[latest] = 404
        assert not active.tick() and not active.tick() and current() == running
        assert extra.not_modified_count

        # That updater reused one token throughout. A rejected token is replaced.
        assert len(extra.token_requests) == 3
        extra.fail_next[latest] = 401
        assert not active.tick() and len(extra.token_requests) == 4
        path, headers = extra.requests[-1]
        assert (path, headers["Authorization"]) == (latest, "Bearer ghs_4")

        # A new Engine can retry the rejected extra. Both update in the same cycle.
        engine.publish("1.1.0", *_wheel_with_sha(tmp_path, "1.1.0"))
        assert active.tick() and current() == f"1.1.0+extra+{third}"

        # After rolling both back, one failed poll must not bring the other half back.
        inst.rollback_version(root)
        for feed, path in ((engine, "/releases/latest"), (extra, latest)):
            feed.fail_next[path] = 404
            assert not updater().tick() and current() == running
        inst.rollback_version(root)

        # The extra wheel can update while the Engine feed is down.
        fourth = publish("d")
        engine.fail_next["/releases/latest"] = 404
        assert updater().tick() and current() == f"1.1.0+extra+{fourth}"

        # Rate limits on both feeds keep the drain and the longer backoff, without sleeping.
        epoch += 1
        add_job(sup.store)
        active = updater()
        draining = f"1.1.0+extra+{publish('e')}"
        assert not active.tick() and sup.draining_for == draining
        engine.fail_next["/releases/latest"] = (429, {"Retry-After": "60"})
        extra.fail_next[latest] = (429, {"Retry-After": "5"})
        assert not active.tick() and sup.draining_for == draining
        assert active.check_now() > 50

        # A new Engine updates with the running extra wheel while the extra feed is down.
        active = updater()
        engine.publish("1.2.0", *_wheel_with_sha(tmp_path, "1.2.0"))
        extra.fail_next[latest] = 404
        assert not active.tick() and sup.draining_for == f"1.2.0+extra+{fourth}"
        assert "Extra-wheel release check failed (HTTP 404)" in caplog.text

        # The token stays on its feed's origin. The failed download ends the outdated drain.
        publish("f")
        extra.payload["assets"][0]["url"] = f"{engine.base_url}/assets/plugin.whl"
        with pytest.raises(EngineError, match="Refusing to send the release token"):
            active.tick()
        assert all("Authorization" not in headers for _, headers in engine.requests)
        assert not sup.draining_for

        # A failed install waits for a new release or a manual check.
        draining = f"1.2.0+extra+{publish('g')}"
        failure = OSError("disk full")
        with pytest.raises(OSError, match="disk full"):
            active.tick()
        failure = None
        assert not active.tick() and not sup.draining_for
        active.check_now()
        active.start()
        deadline = time.monotonic() + 5
        while sup.draining_for != draining and time.monotonic() < deadline:
            time.sleep(0.02)
        active.stop()
        assert sup.draining_for == draining

        # Logs never contain credentials, even when GitHub returns a malformed token.
        extra.token_prefix = "ghs_\n"
        updater().tick()
        assert "GitHub App token request returned invalid JSON" in caplog.text
        assert "ghs_" not in caplog.text and lookup not in caplog.text
