"""Unit tests for auto-updater, version pruner, review deferral, and breaking-epoch drain."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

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
from tests.conftest import DemoInput, DemoState, LocalReleaseServer, add_job, make_test_wheel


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
    for ver in ("0.7.0", "0.8.0", "1.0.0", "1.1.0"):
        _seed(root, ver)
    (root / "versions/.staging-leftover").mkdir()
    inst.activate_version(root, "1.1.0")
    inst.activate_version(root, "1.0.0")  # rolled back: current=1.0.0, previous=1.1.0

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
                "1.1.0",
                "0.8.0",
            }

            w12, sha12 = _wheel_with_sha(whl_dir, "1.2.0")
            srv.publish("1.2.0", w12, "0" * 64, etag='"v1.2.0-bad"')
            srv.fail_next[f"/wheels/{w12.name}"] = (429, {"Retry-After": "60"})
            with pytest.raises(EngineError, match="SHA-256 mismatch"):
                updater.tick()
            assert sleeps == [5, 60]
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
                create_app(sup, settings=ServeSettings(), review_bridge=bridge),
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
                    assert inst.read_link_version(root, "current") == "2.0.0"
                    with pytest.raises(EngineDrainingError, match="shutting down"):
                        sup.create_job("demo", {"items": ["late"]}, force=True)
                finally:
                    updater.stop()
    finally:
        srv.close()


def test_extra_wheel_feed_updates_with_engine_and_respects_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    failure: Exception | None = None
    epoch = SCHEMA_EPOCH

    def _fake_uv(step: str, cmd: list[str], **_kw: Any) -> str:
        if step == "Virtual environment creation":
            python = Path(cmd[-1]) / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
        elif step == "Engine version check":
            [wheel] = (Path(cmd[0]).parents[2] / "engine-wheel").iterdir()
            ver = wheel.name.split("-")[1]
            info = {"version": ver, "schema_epoch": epoch, "extra_wheel_pinning": True}
            return json.dumps(info)
        elif step == "Workflow discovery" and failure is not None:
            raise failure
        return ""

    monkeypatch.setattr(inst, "_run_cmd", _fake_uv)
    root, token = tmp_path / "install", tmp_path / "token"
    token.write_text("s3cret\n")
    token.chmod(0o600)
    plugin = tmp_path / "plugin-1.0-py3-none-any.whl"
    engine, extra = LocalReleaseServer(), LocalReleaseServer()

    def _publish_extra(content: str) -> str:
        plugin.write_text(content)
        sha = hashlib.sha256(plugin.read_bytes()).hexdigest()
        extra.publish(f"plugin/{content}", plugin, sha)
        return sha[:12]

    fp_a = _publish_extra("a")
    running = inst.ensure_installed(
        root,
        wheel_path=make_test_wheel(tmp_path, "1.0.0"),
        extra_wheel=inst._read_extra_wheel(plugin),
    )
    inst.activate_version(root, running)
    try:
        with _sup(tmp_path, root) as sup:

            def _updater() -> Updater:
                return Updater(
                    install_root=root,
                    running_version=inst.read_link_version(root, "current") or "",
                    supervisor=sup,
                    review_bridge=ReviewBridge(sup),
                    release_url=f"{engine.base_url}/releases/latest",
                    extra_wheel_release_url=f"{extra.base_url}/releases/latest",
                    extra_wheel_release_token_file=token,
                    on_restart=lambda: None,
                )

            # Extra-only: reuse the cached Engine wheel; drop credentials when leaving the origin.
            engine.publish("1.0.0", *_wheel_with_sha(tmp_path, "1.0.0"))
            fp_b = _publish_extra("b")
            engine.wheels[plugin.name] = plugin.read_bytes()
            cdn = {"Location": f"{engine.base_url}/wheels/{plugin.name}"}
            extra.fail_next[f"/assets/{plugin.name}"] = (302, cdn)
            assert _updater().tick() is True
            assert inst.read_link_version(root, "current") == f"1.0.0+extra+{fp_b}"
            (_, api), (_, cdn_request) = extra.requests[-1], engine.requests[-1]
            assert (api["Authorization"], api["Accept"]) == (
                "Bearer s3cret",
                "application/octet-stream",
            )
            assert cdn_request["Authorization"] is None and cdn_request["Accept"] is None
            assert [path for path, _ in engine.requests] == [
                "/releases/latest",
                f"/wheels/{plugin.name}",
            ]

            # A rollback skips only that exact pair. A failed pair is tried once, even if a poll
            # fails in between.
            inst.rollback_version(root)
            updater = _updater()
            assert updater.tick() is False
            fp_c, failure = _publish_extra("c"), EngineError("plugin import failed")
            with pytest.raises(EngineError, match="plugin import failed"):
                updater.tick()
            failure = None
            extra.fail_next["/releases/latest"] = 404
            assert updater.tick() is False and updater.tick() is False
            assert inst.read_link_version(root, "current") == f"1.0.0+extra+{fp_a}"

            # A failing feed keeps the running wheel, not the last release it advertised.
            engine.publish("1.1.0", *_wheel_with_sha(tmp_path, "1.1.0"))
            extra.fail_next["/releases/latest"] = 404
            assert updater.tick() is True
            assert inst.read_link_version(root, "current") == f"1.1.0+extra+{fp_a}"
            assert "Extra-wheel release check failed (HTTP 404)" in caplog.text
            # The rejected extra wheel is retried with a new Engine; both update together.
            engine.publish("1.2.0", *_wheel_with_sha(tmp_path, "1.2.0"))
            assert _updater().tick() is True
            assert inst.read_link_version(root, "current") == f"1.2.0+extra+{fp_c}"
            fp_d = _publish_extra("d")
            engine.fail_next["/releases/latest"] = 404
            assert _updater().tick() is True
            assert inst.read_link_version(root, "current") == f"1.2.0+extra+{fp_d}"

            # A failed poll keeps a draining pair, but a new Engine pairs with the running extra
            # wheel. A replacement that fails to stage ends the drain.
            epoch += 1
            add_job(sup.store)
            updater, draining = _updater(), f"1.2.0+extra+{_publish_extra('e')}"
            assert updater.tick() is False and sup.draining_for == draining
            extra.fail_next["/releases/latest"] = 404
            assert updater.tick() is False and sup.draining_for == draining
            engine.publish("1.3.0", *_wheel_with_sha(tmp_path, "1.3.0"))
            extra.fail_next["/releases/latest"] = 404
            assert updater.tick() is False
            assert sup.draining_for == f"1.3.0+extra+{fp_d}"
            _publish_extra("f")
            failure = OSError("disk full")
            with pytest.raises(OSError, match="disk full"):
                updater.tick()
            failure = None
            assert not sup.draining_for
            assert updater.tick() is False and not sup.draining_for

            # Release metadata cannot direct the token to another origin.
            _publish_extra("g")
            extra.payload["assets"][0]["url"] = f"{engine.base_url}/assets/{plugin.name}"
            with pytest.raises(EngineError, match="Refusing to send the release token"):
                _updater().tick()
            assert all("Authorization" not in headers for _, headers in engine.requests)
            assert "s3cret" not in caplog.text
    finally:
        engine.close()
        extra.close()
