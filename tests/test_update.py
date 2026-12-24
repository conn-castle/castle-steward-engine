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
    _retry,
    waits,
)
from castle_steward_engine import install as inst
from castle_steward_engine.errors import EngineDrainingError, EngineError
from castle_steward_engine.review_bridge import ReviewBridge
from castle_steward_engine.serve import create_app
from castle_steward_engine.update import Updater
from castle_steward_engine.version import SCHEMA_EPOCH
from tests.conftest import DemoInput, DemoState, LocalReleaseServer, make_test_wheel


def _wf(patch_file: Path | None = None) -> Workflow:
    g: Graph[DemoState] = Graph()
    g.wait(
        "ask",
        ask=(
            (
                lambda _s: waits.CodeReviewWait(
                    question="Review patch", diff=waits.PatchFile(path=patch_file)
                )
            )
            if patch_file is not None
            else (
                lambda s: waits.QuestionsWait(questions=(waits.Question(prompt=s.input.items[0]),))
            )
        ),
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


def _install_fake_code_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[str]]:
    patch_file = tmp_path / "demo.patch"
    patch_file.write_text("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n", encoding="utf-8")
    fake_code = tmp_path / "request-human-code-review/scripts/code_review.py"
    fake_code.parent.mkdir(parents=True, exist_ok=True)
    fake_code.write_text(
        "import json, sys, time\n"
        "if 'start' in sys.argv:\n"
        "    print(json.dumps({'url': 'http://127.0.0.1:19991/s1/', 'session': 's1'}))\n"
        "else:\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )
    cancelled: list[str] = []
    monkeypatch.setattr("castle_steward_engine.review_bridge._SOURCE_TOOLS_DIR", tmp_path)
    monkeypatch.setattr("castle_steward_engine.review_bridge._cancel_code_review", cancelled.append)
    return patch_file, cancelled


def _sup(tmp_path: Path, root: Path, *, patch_file: Path | None = None) -> Supervisor:
    sup_box: list[Supervisor] = []

    def _spawner(job_id: UUID) -> Any:
        if patch_file is not None:
            sup_box[0].engine.run(job_id)
        return type("_D", (), {"poll": lambda self: 0})()

    sup = Supervisor(
        tmp_path / "state",
        max_runners=4,
        poll_interval_seconds=60.0,
        workflows={"demo": _wf(patch_file)},
        spawner=_spawner,
        installed_version="1.0.0",
        install_root=root,
    )
    sup_box.append(sup)
    return sup


def test_updater_guardrails_reject_cache_review_wake_and_pruner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises((ValidationError, EngineError)):
        ServeSettings(release_url="http://example.com/releases/latest")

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
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda delay, _stop: sleeps.append(delay))
    patch_file, _cancelled = _install_fake_code_review(tmp_path, monkeypatch)
    srv = LocalReleaseServer()
    try:
        restarted = threading.Event()
        with _sup(tmp_path, root, patch_file=patch_file) as sup:
            sup.store.create_job(uuid4(), workflow="demo", input_json="{}", engine_version="0.8.0")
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
            with pytest.raises(EngineError, match="SHA-256 mismatch"):
                updater.tick()
            assert sleeps == [5, 60]
            assert not (root / "versions/1.2.0").exists()

            srv.publish("0.6.0", *_wheel_with_sha(whl_dir, "0.6.0"))
            with caplog.at_level("ERROR", logger="castle_steward_engine.update"):
                assert updater.tick() is False and updater.tick() is False
            assert "older than running epoch" in caplog.text and install_calls == 1

            # Live review session defers cutover and logs which session is holding it;
            # stale auto-cutover defers when manual update changes `current`.
            rjob = sup.create_job("demo", {"items": ["r1"]})
            rwid = rjob.pending_waits[0].wait_id
            bridge.open_review(rjob.job_id, rwid)
            srv.publish("1.2.0", w12, sha12)
            caplog.clear()
            with caplog.at_level("INFO", logger="castle_steward_engine.update"):
                assert updater.tick() is False
            assert (root / "versions/1.2.0/venv/bin/python").is_file()
            expected_msg = (
                "Deferring upgrade to 1.2.0 while 1 active review session(s) are open: "
                f"code {rjob.job_id}/{rwid}"
            )
            assert expected_msg in caplog.text
            _seed(root, "1.0.0+extra+manual")
            inst.activate_version(root, "1.0.0+extra+manual")
            bridge.close_wait(rjob.job_id, rwid)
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

            # Active review session defers cutover; closing review wakes updater via Supervisor.
            inst.activate_version(root, "1.0.0")
            srv.publish("1.2.0", w12, sha12)
            bridge.open_review(rjob.job_id, rwid)
            assert updater.tick() is False and not restarted.is_set()
            updater.start()
            try:
                bridge.close_wait(rjob.job_id, rwid)
                assert restarted.wait(timeout=5.0)
                assert inst.read_link_version(root, "current") == "1.2.0"
            finally:
                updater.stop()
                bridge.close()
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


def test_updater_reconciles_stale_review_sessions_without_blocking_cutover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whl_dir = tmp_path / "wheels"
    whl_dir.mkdir()
    patch_file, cancelled = _install_fake_code_review(tmp_path, monkeypatch)

    srv = LocalReleaseServer()
    try:
        srv.publish("1.2.0", *_wheel_with_sha(whl_dir, "1.2.0"))
        for case in ("answered", "abandoned", "ended"):
            case_dir = tmp_path / case
            root = case_dir / "install"
            _seed(root, "1.0.0")
            _seed(root, "1.2.0")
            inst.activate_version(root, "1.0.0")
            cancelled.clear()
            with _sup(case_dir, root, patch_file=patch_file) as sup:
                bridge = ReviewBridge(sup)
                try:
                    job = sup.create_job("demo", {"items": [case]})
                    wid = job.pending_waits[0].wait_id
                    bridge.open_review(job.job_id, wid)
                    restarted = threading.Event()
                    updater = Updater(
                        install_root=root,
                        running_version="1.0.0",
                        supervisor=sup,
                        review_bridge=bridge,
                        release_url=f"{srv.base_url}/releases/latest",
                        interval_seconds=60.0,
                        on_restart=restarted.set,
                    )
                    if case == "abandoned":
                        sup.abandon(job.job_id)
                    else:
                        sup.engine.reply(job.job_id, wid, waits.CodeReviewReply(approved=True))
                        if case == "ended":
                            sup.engine.run(job.job_id)
                    assert updater.tick() is True, case
                    assert restarted.is_set(), case
                    assert inst.read_link_version(root, "current") == "1.2.0", case
                    assert bridge.active_sessions() == (), case
                    assert cancelled == ["http://127.0.0.1:19991/s1/"], case
                finally:
                    bridge.close()
    finally:
        srv.close()
