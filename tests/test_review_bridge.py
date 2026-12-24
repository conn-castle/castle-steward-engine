"""Behavioral tests for `ReviewBridge` and `POST /api/jobs/{id}/waits/{wait_id}/open-review`."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, ValidationError
from starlette.testclient import TestClient

from castle_steward_engine import (
    END,
    Graph,
    JobLabel,
    Phase,
    ServeSettings,
    Supervisor,
    Workflow,
    waits,
)
from castle_steward_engine.errors import JobStateError, UnknownWaitError
from castle_steward_engine.events import JobWarningEvent
from castle_steward_engine.review_bridge import (
    ActiveReviewSession,
    ReviewBridge,
    ReviewKind,
    ReviewSessionState,
)
from castle_steward_engine.serve import create_app


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    target: str


class _State(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    input: _Input
    approved: bool = False
    comments: int = 0


class _DoneHandle:
    def poll(self) -> int:
        return 0


def _wait_for_completed(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["phase"] == Phase.COMPLETED:
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach COMPLETED within {timeout}s")


def test_open_review_bridges_code_html_external_link_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_file = tmp_path / "demo.patch"
    patch_file.write_text("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n", encoding="utf-8")
    full = waits.CommitDiff(repo=tmp_path, base="main", head="topic", label="Full Diff")
    html_file = tmp_path / "page.html"
    html_file.write_text("<h1>Hello</h1>", encoding="utf-8")
    gate_file = tmp_path / "release.gate"
    alt_gate = tmp_path / "alt.gate"
    exited_file = tmp_path / "orphan.exited"
    stop_file = tmp_path / "orphan.stop"

    fake_code = tmp_path / "request-human-code-review/scripts/code_review.py"
    fake_code.parent.mkdir(parents=True)
    fake_code.write_text(
        "import json, os, secrets, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"gate, alt_gate = Path({str(gate_file)!r}), Path({str(alt_gate)!r})\n"
        f"exited, stop = Path({str(exited_file)!r}), Path({str(stop_file)!r})\n"
        "if 'start' in sys.argv:\n"
        "    assert '--return-url=http://127.0.0.1:8420/#job=' in ' '.join(sys.argv)\n"
        "    job = next(a.split('#job=')[1] for a in sys.argv if a.startswith('--return-url='))\n"
        "    commit = '--head=topic' in sys.argv\n"
        "    sequence = [a for a in sys.argv if a.startswith('--review-sequence')]\n"
        "    interactive = commit and '--read-only' not in sys.argv\n"
        "    assert sequence == ([f'--review-sequence={job}'] if interactive else [])\n"
        "    if '--read-only' in sys.argv:\n"
        "        sid = f'ro-{secrets.token_hex(4)}'\n"
        "        print(json.dumps({'url': f'http://127.0.0.1:19993/{sid}/', "
        "'session': sid, 'files': 1}))\n"
        "    else:\n"
        "        sid = 'sess-alt' if commit else 'sess1'\n"
        "        print(json.dumps({'url': f'http://127.0.0.1:19991/{sid}/', "
        "'session': sid, 'files': 1}))\n"
        "elif 'result' in sys.argv and '--wait' in sys.argv:\n"
        "    sid = sys.argv[sys.argv.index('result') + 1]\n"
        "    watch = alt_gate if sid == 'sess-alt' else gate\n"
        "    while not watch.exists(): time.sleep(0.02)\n"
        "    mode = watch.read_text()\n"
        "    if mode == 'orphan_exit':\n"
        "        child = (\n"
        "            'import os, time\\n'\n"
        "            'from pathlib import Path\\n'\n"
        "            'ppid = int(os.environ[\"ORIG_PPID\"])\\n'\n"
        "            'end = time.monotonic() + 5\\n'\n"
        "            'while os.getppid() == ppid and time.monotonic() < end:\\n'\n"
        "            '    time.sleep(0.01)\\n'\n"
        "            f'Path({str(exited)!r}).write_text(\"1\")\\n'\n"
        "            f'stop = Path({str(stop)!r})\\n'\n"
        "            'while not stop.exists() and time.monotonic() < end:\\n'\n"
        "            '    time.sleep(0.02)\\n'\n"
        "        )\n"
        "        subprocess.Popen([sys.executable, '-c', child], "
        "env={**os.environ, 'ORIG_PPID': str(os.getpid())})\n"
        "        sys.exit(0)\n"
        "    if mode == 'fail': sys.exit('unrecognized arguments: --wait')\n"
        "    if mode == 'expired': print(json.dumps({'status': 'expired'}))\n"
        "    if mode != 'go': sys.exit(0)\n"
        "    print(json.dumps({\n"
        "        'status': 'submitted', 'approved': True, 'summary': 'Clean',\n"
        "        'comments': [\n"
        "            {'scope': 'general', 'path': None, 'body': 'Nice'},\n"
        "            {'scope': 'inline', 'path': 'a.py', 'side': 'new', "
        "'start_line': 1, 'body': 'LGTM'},\n"
        "        ],\n"
        "    }))\n",
        encoding="utf-8",
    )

    fake_html = tmp_path / "request-human-html-review/scripts/html_review.mjs"
    fake_html.parent.mkdir(parents=True)
    fake_html.write_text(
        "import { writeFileSync } from 'node:fs';\n"
        "const args = process.argv.slice(2);\n"
        "const out = args[args.indexOf('--output') + 1];\n"
        "const ready = args[args.indexOf('--ready-json') + 1];\n"
        "if (!args.includes('--verdict') || !args.includes('--no-open') || !ready) {\n"
        "  process.exit(9);\n"
        "}\n"
        "writeFileSync(ready, JSON.stringify({ url: 'http://127.0.0.1:19992/page.html' }));\n"
        "setTimeout(() => {\n"
        "  writeFileSync(out, JSON.stringify({\n"
        "    approved: false, summary: 'Fix title',\n"
        "    comments: [{\n"
        "      comment: 'Too small', page_url: '/page.html',\n"
        "      element: { css_selector: 'h1' },\n"
        "      iframe_path: [{ css_selector: 'iframe#child' }],\n"
        "      selection: { selected_text: 'Hello' },\n"
        "    }],\n"
        "  }));\n"
        "  process.exit(0);\n"
        "}, 40);\n",
        encoding="utf-8",
    )

    code_g: Graph[_State] = Graph()
    code_g.wait(
        "cr",
        ask=lambda s: waits.CodeReviewWait(
            question="Review patch",
            diff=waits.PatchFile(
                path=patch_file if s.input.target == "dual" else Path(s.input.target),
                label="Since Last Round" if s.input.target == "dual" else None,
            ),
            alternate_diff=full if s.input.target == "dual" else None,
            version="v1",
        ),
        then=lambda _s, r: {"approved": r.approved, "comments": len(r.comments)},
    ).entry("cr").edge("cr", END)

    html_g: Graph[_State] = Graph()
    html_g.wait(
        "hr",
        ask=lambda s: waits.HtmlReviewWait(
            question="Review html",
            page=waits.Link(url=AnyHttpUrl(s.input.target))
            if s.input.target.startswith("http")
            else waits.File(path=Path(s.input.target)),
            version="v1",
        ),
        then=lambda _s, r: {"approved": r.approved, "comments": len(r.comments)},
    ).entry("hr").edge("hr", END)

    text_g: Graph[_State] = Graph()
    text_g.wait(
        "tx",
        ask=lambda _s: waits.QuestionsWait(questions=(waits.Question(prompt="Say hi"),)),
        then=lambda _s, _r: {},
    ).entry("tx").edge("tx", END)

    workflows = {
        "cr": Workflow(
            name="cr",
            input=_Input,
            state=_State,
            graph=code_g,
            label=lambda _: JobLabel(group="g"),
            diff=lambda s: (
                full if s.input.target == "dual" else waits.PatchFile(path=Path(s.input.target))
            ),
        ),
        "hr": Workflow(
            name="hr", input=_Input, state=_State, graph=html_g, label=lambda _: JobLabel(group="g")
        ),
        "tx": Workflow(
            name="tx", input=_Input, state=_State, graph=text_g, label=lambda _: JobLabel(group="g")
        ),
    }
    sup_box: list[Supervisor] = []

    def _spawner(job_id: UUID) -> _DoneHandle:
        sup_box[0].engine.run(job_id)
        return _DoneHandle()

    monkeypatch.setattr("castle_steward_engine.review_bridge._SOURCE_TOOLS_DIR", tmp_path)
    with Supervisor(
        tmp_path / "state",
        max_runners=4,
        workflows=workflows,
        poll_interval_seconds=60.0,
        spawner=_spawner,
    ) as sup:
        sup_box.append(sup)
        bridge = ReviewBridge(sup)
        with TestClient(
            create_app(sup, settings=ServeSettings(), review_bridge=bridge),
            base_url="http://127.0.0.1:8420",
        ) as client:
            headers = {"Origin": "http://127.0.0.1:8420"}

            # 1. CodeReviewWait: idempotent open + auto-reply after watcher completes
            assert bridge.active_sessions() == ()
            cj = client.post(
                "/api/jobs", json={"workflow": "cr", "input": {"target": str(patch_file)}}
            ).json()
            cwid = cj["pending_waits"][0]["wait_id"]
            r1 = client.post(
                f"/api/jobs/{cj['job_id']}/waits/{cwid}/open-review", json={}, headers=headers
            )
            r2 = client.post(
                f"/api/jobs/{cj['job_id']}/waits/{cwid}/open-review", json={}, headers=headers
            )
            assert r1.status_code == 200 and r1.json() == r2.json() == {
                "url": "http://127.0.0.1:19991/sess1/"
            }
            assert bridge.active_sessions() == (
                ActiveReviewSession(
                    job_id=UUID(cj["job_id"]),
                    wait_id=cwid,
                    kind=ReviewKind.CODE,
                    alternate=False,
                    state=ReviewSessionState.OPEN,
                ),
            )
            gate_file.write_text("go", encoding="utf-8")
            _wait_for_completed(client, cj["job_id"])
            deadline = time.monotonic() + 5.0
            while bridge.active_sessions() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert bridge.active_sessions() == ()
            st_c = sup.engine.read_checkpoint_state(UUID(cj["job_id"]))
            assert st_c is not None and st_c["approved"] is True and st_c["comments"] == 2

            # 1b. Concurrent dual-diff open + auto-close on alternate submit and on /reply
            cancelled: list[str] = []
            monkeypatch.setattr(
                "castle_steward_engine.review_bridge._cancel_code_review", cancelled.append
            )
            gate_file.unlink()
            dj = client.post(
                "/api/jobs", json={"workflow": "cr", "input": {"target": "dual"}}
            ).json()
            dwid = dj["pending_waits"][0]["wait_id"]
            open_url = f"/api/jobs/{dj['job_id']}/waits/{dwid}/open-review"
            jh = {**headers, "Content-Type": "application/json"}
            assert client.post(open_url, content=b"{", headers=jh).status_code == 422
            ri = client.post(open_url, headers=jh)
            rf = client.post(open_url, json={"alternate": True}, headers=headers)
            assert ri.json() == {"url": "http://127.0.0.1:19991/sess1/"}
            assert rf.json() == {"url": "http://127.0.0.1:19991/sess-alt/"}
            assert [s.alternate for s in bridge.active_sessions()] == [False, True]
            alt_gate.write_text("go", encoding="utf-8")
            _wait_for_completed(client, dj["job_id"])
            deadline = time.monotonic() + 5.0
            while bridge.active_sessions() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert bridge.active_sessions() == () and cancelled == ["http://127.0.0.1:19991/sess1/"]
            cancelled.clear()

            # /reply cancels open review sessions; single-diff wait rejects alternate=True
            dj2 = client.post(
                "/api/jobs", json={"workflow": "cr", "input": {"target": str(patch_file)}}
            ).json()
            dwid2 = dj2["pending_waits"][0]["wait_id"]
            open2 = f"/api/jobs/{dj2['job_id']}/waits/{dwid2}/open-review"
            assert client.post(open2, json={"alternate": True}, headers=headers).status_code == 400
            assert client.post(open2, headers=jh).status_code == 200
            reply_body = {"value": {"type": "code_review", "approved": True, "comments": []}}
            assert (
                client.post(
                    f"/api/jobs/{dj2['job_id']}/waits/{dwid2}/reply", json=reply_body
                ).status_code
                == 200
            )
            assert bridge.active_sessions() == () and cancelled == ["http://127.0.0.1:19991/sess1/"]

            # 2. HtmlReviewWait (File): launches html_review.mjs and submits mapped HtmlReviewReply
            hj = client.post(
                "/api/jobs", json={"workflow": "hr", "input": {"target": str(html_file)}}
            ).json()
            hwid = hj["pending_waits"][0]["wait_id"]
            hr = client.post(
                f"/api/jobs/{hj['job_id']}/waits/{hwid}/open-review", json={}, headers=headers
            )
            assert hr.status_code == 200 and hr.json()["url"] == "http://127.0.0.1:19992/page.html"
            _wait_for_completed(client, hj["job_id"])
            st_h = sup.engine.read_checkpoint_state(UUID(hj["job_id"]))
            assert st_h is not None and st_h["approved"] is False and st_h["comments"] == 1

            # 3. External non-loopback Link returns URL directly; QuestionsWait returns 400
            lj = client.post(
                "/api/jobs",
                json={"workflow": "hr", "input": {"target": "https://example.com/demo"}},
            ).json()
            lwid = lj["pending_waits"][0]["wait_id"]
            lr = client.post(
                f"/api/jobs/{lj['job_id']}/waits/{lwid}/open-review", json={}, headers=headers
            )
            assert lr.status_code == 200 and lr.json() == {"url": "https://example.com/demo"}

            tj = client.post("/api/jobs", json={"workflow": "tx", "input": {"target": "x"}}).json()
            twid = tj["pending_waits"][0]["wait_id"]
            assert (
                client.post(
                    f"/api/jobs/{tj['job_id']}/waits/{twid}/open-review", json={}
                ).status_code
                == 400
            )
            assert (
                client.post(
                    f"/api/jobs/{tj['job_id']}/waits/missing/open-review", json={}
                ).status_code
                == 404
            )
            assert (
                client.post(
                    f"/api/jobs/{cj['job_id']}/waits/{cwid}/open-review", json={}
                ).status_code
                == 409
            )

            # 4. On-demand view-only diff uses --read-only, refreshes per click, rejects diff-less
            assert cj["diff"]["type"] == "patch" and tj["diff"] is None
            d1 = client.post(f"/api/jobs/{cj['job_id']}/open-diff", json={}, headers=headers)
            d2 = client.post(f"/api/jobs/{cj['job_id']}/open-diff", json={}, headers=headers)
            assert d1.status_code == 200 and d2.status_code == 200
            u1, u2 = d1.json()["url"], d2.json()["url"]
            assert u1.startswith("http://127.0.0.1:19993/ro-") and u2 != u1
            readonly = client.post(f"/api/jobs/{dj['job_id']}/open-diff", json={}, headers=headers)
            assert readonly.json()["url"].startswith("http://127.0.0.1:19993/ro-")
            assert bridge.active_sessions() == ()
            assert client.post(f"/api/jobs/{tj['job_id']}/open-diff", json={}).status_code == 400

            # 5. Idle expiry and abandoning stay quiet; /abandon closes open sessions immediately.
            # A failed result --wait warns, cancels the stale server, and keeps the wait pending.
            for gate, abandon, warns in (
                ("expired", False, False),
                ("go", True, False),
                ("fail", False, True),
            ):
                gate_file.unlink(missing_ok=True)
                cancelled.clear()
                fj = client.post(
                    "/api/jobs", json={"workflow": "cr", "input": {"target": str(patch_file)}}
                ).json()
                fwid = fj["pending_waits"][0]["wait_id"]
                open_url = f"/api/jobs/{fj['job_id']}/waits/{fwid}/open-review"
                assert client.post(open_url, json={}, headers=headers).status_code == 200
                if abandon:
                    abandon_url = f"/api/jobs/{fj['job_id']}/abandon"
                    assert client.post(abandon_url, json={}).status_code == 200
                    assert bridge.active_sessions() == ()
                    assert cancelled == ["http://127.0.0.1:19991/sess1/"]
                else:
                    gate_file.write_text(gate)
                    deadline = time.monotonic() + 5.0
                    while bridge.active_sessions() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    assert bridge.active_sessions() == ()
                events = sup.engine.events(UUID(fj["job_id"]))
                warnings = [e for e in events if isinstance(e, JobWarningEvent)]
                assert [(w.code, w.details) for w in warnings] == (
                    [("review_collect_failed", {"wait_id": fwid})] if warns else []
                ), gate
                if warns:
                    assert warnings[0].message.startswith("Code review feedback was not recorded")
                    assert "unrecognized arguments: --wait" in warnings[0].message
                    assert cancelled == ["http://127.0.0.1:19991/sess1/"]
                if not abandon:
                    job = client.get(f"/api/jobs/{fj['job_id']}").json()
                    assert job["pending_waits"][0]["wait_id"] == fwid

            # 5b. Out-of-band answered waits, abandoned jobs, and exited backing processes are
            # pruned by `active_sessions()` and do not leave stale entries stuck in memory.
            monkeypatch.setattr(
                "castle_steward_engine.review_bridge._EXITED_WATCHER_GRACE_SECONDS", 0.05
            )
            for stale_case in ("answered", "abandoned", "exited"):
                gate_file.unlink(missing_ok=True)
                exited_file.unlink(missing_ok=True)
                stop_file.unlink(missing_ok=True)
                cancelled.clear()
                rj = client.post(
                    "/api/jobs", json={"workflow": "cr", "input": {"target": str(patch_file)}}
                ).json()
                rjid, rwid = UUID(rj["job_id"]), rj["pending_waits"][0]["wait_id"]
                ropen = f"/api/jobs/{rjid}/waits/{rwid}/open-review"
                assert client.post(ropen, json={}, headers=headers).status_code == 200
                try:
                    if stale_case == "answered":
                        sup.engine.reply(rjid, rwid, waits.CodeReviewReply(approved=True))
                    elif stale_case == "abandoned":
                        sup.abandon(rjid)
                    else:
                        gate_file.write_text("orphan_exit")
                        deadline = time.monotonic() + 5.0
                        while not exited_file.exists() and time.monotonic() < deadline:
                            time.sleep(0.02)
                        assert exited_file.exists()
                    assert bridge.active_sessions() == (), stale_case
                    assert cancelled == ["http://127.0.0.1:19991/sess1/"], stale_case
                    if stale_case == "exited":
                        gate_file.unlink(missing_ok=True)
                        assert client.post(ropen, json={}, headers=headers).status_code == 200
                        assert len(bridge.active_sessions()) == 1
                        bridge.close_wait(rjid, rwid)
                finally:
                    stop_file.write_text("1")

            # 5c. Settling watchers (slow/failing reply or answered-but-still-settling dual diff)
            # stay active past the post-exit grace window, preserve warnings, and serialize reopen.
            orig_reply = sup.reply

            def _verify_settling(*, fail_reply: bool) -> None:
                gate_file.unlink(missing_ok=True)
                alt_gate.unlink(missing_ok=True)
                cancelled.clear()
                started, mid_answered, release = (
                    threading.Event(),
                    threading.Event(),
                    threading.Event(),
                )
                release_answer = threading.Event()
                target = str(patch_file) if fail_reply else "dual"
                sj = client.post(
                    "/api/jobs", json={"workflow": "cr", "input": {"target": target}}
                ).json()
                sjid, swid = UUID(sj["job_id"]), sj["pending_waits"][0]["wait_id"]
                sopen = f"/api/jobs/{sjid}/waits/{swid}/open-review"
                assert client.post(sopen, json={}, headers=headers).status_code == 200
                if not fail_reply:
                    assert (
                        client.post(sopen, json={"alternate": True}, headers=headers).status_code
                        == 200
                    )

                def _slow_reply(
                    jid: UUID, wid: str, val: Any, *, version: str | None = None
                ) -> Any:
                    started.set()
                    release_answer.wait(timeout=5.0)
                    if fail_reply:
                        raise RuntimeError("database is locked")
                    sup.engine.reply(jid, wid, val, version=version)
                    mid_answered.set()
                    release.wait(timeout=5.0)
                    return sup._spawn_and_inspect(jid)

                monkeypatch.setattr(sup, "reply", _slow_reply)
                (gate_file if fail_reply else alt_gate).write_text("go")
                assert started.wait(timeout=5.0)
                time.sleep(0.08)  # Exceed `_EXITED_WATCHER_GRACE_SECONDS` (0.05s).
                expected = ActiveReviewSession(
                    job_id=sjid,
                    wait_id=swid,
                    kind=ReviewKind.CODE,
                    alternate=not fail_reply,
                    state=ReviewSessionState.SETTLING,
                )
                if fail_reply:
                    assert bridge.active_sessions() == (expected,)

                reopen_out: list[str | Exception] = []

                def _reopen() -> None:
                    try:
                        reopen_out.append(
                            bridge.open_review(
                                sjid,
                                swid,
                                alternate=not fail_reply,
                                return_url=f"http://127.0.0.1:8420/#job={sjid}",
                            )
                        )
                    except Exception as exc:
                        reopen_out.append(exc)

                reopen_thread = threading.Thread(target=_reopen)
                reopen_thread.start()
                time.sleep(0.05)
                assert reopen_thread.is_alive()  # Waits out settling watcher instead of clobbering.
                gate_file.unlink(missing_ok=True)
                release_answer.set()
                if not fail_reply:
                    assert mid_answered.wait(timeout=5.0)
                    # Wait is now answered in DB while watcher is still settling: keep `sess-alt`
                    # active and uncancelled while pruning only the sibling `sess1`.
                    assert bridge.active_sessions() == (expected,)
                    assert cancelled == ["http://127.0.0.1:19991/sess1/"]
                    release.set()
                reopen_thread.join(timeout=5.0)
                assert not reopen_thread.is_alive()
                monkeypatch.setattr(sup, "reply", orig_reply)

                if fail_reply:
                    assert reopen_out == ["http://127.0.0.1:19991/sess1/"]
                    warnings = [
                        e for e in sup.engine.events(sjid) if isinstance(e, JobWarningEvent)
                    ]
                    assert [(w.code, w.details) for w in warnings] == [
                        ("review_collect_failed", {"wait_id": swid})
                    ]
                    bridge.close_wait(sjid, swid)
                else:
                    assert len(reopen_out) == 1 and isinstance(
                        reopen_out[0], (UnknownWaitError, JobStateError)
                    )
                    deadline = time.monotonic() + 5.0
                    while bridge.active_sessions() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    assert bridge.active_sessions() == ()
                    assert cancelled == ["http://127.0.0.1:19991/sess1/"]

            _verify_settling(fail_reply=True)
            _verify_settling(fail_reply=False)

            # 6. Failing launcher maps to 502 on retry; missing runtime maps to 503.
            fake_code.write_text("#!/usr/bin/env python3\nimport sys; sys.exit(1)\n")
            assert client.post(open_url, json={}).status_code == 502
            hj2 = client.post(
                "/api/jobs", json={"workflow": "hr", "input": {"target": str(html_file)}}
            ).json()
            hwid2 = hj2["pending_waits"][0]["wait_id"]
            monkeypatch.setattr("castle_steward_engine.review_bridge.shutil.which", lambda _n: None)
            assert (
                client.post(
                    f"/api/jobs/{hj2['job_id']}/waits/{hwid2}/open-review", json={}
                ).status_code
                == 503
            )


def test_code_review_wait_alternate_diff_validation(tmp_path: Path) -> None:
    p1, p2 = tmp_path / "a.patch", tmp_path / "b.patch"
    for kwargs in (
        {"diff": waits.PatchFile(path=p1), "alternate_diff": waits.PatchFile(path=p2, label="B")},
        {
            "diff": waits.PatchFile(path=p1, label="Full"),
            "alternate_diff": waits.PatchFile(path=p2, label="full"),
        },
        {
            "diff": waits.PatchFile(path=p1, label="A"),
            "alternate_diff": waits.PatchFile(path=p1, label="B"),
        },
    ):
        with pytest.raises(ValidationError):
            waits.CodeReviewWait(question="Review", **kwargs)  # type: ignore[arg-type]
