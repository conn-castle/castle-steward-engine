"""Behavioral tests for `ReviewBridge` and `POST /api/jobs/{id}/waits/{wait_id}/open-review`."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, ValidationError
from starlette.testclient import TestClient

from castle_steward_engine import Phase, ServeSettings, Supervisor
from castle_steward_engine.review_bridge import ActiveReviewSession, ReviewBridge, _Session
from castle_steward_engine.sdk import waits
from castle_steward_engine.sdk.events import JobWarningEvent
from castle_steward_engine.sdk.graph import END, Graph
from castle_steward_engine.sdk.job import JobLabel
from castle_steward_engine.sdk.workflow import Workflow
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


def _install_tools(tmp_path: Path) -> Path:
    fake_code = tmp_path / "request-human-code-review/scripts/code_review.py"
    fake_code.parent.mkdir(parents=True)
    fake_code.write_text("""
import json, secrets, sys, time
from pathlib import Path

args = sys.argv
if 'start' in args:
    assert '--return-url=http://127.0.0.1:8420/#job=' in ' '.join(args)
    job = next(a.split('#job=')[1] for a in args if a.startswith('--return-url='))
    commit, readonly = '--head=topic' in args, '--read-only' in args
    sequence = [a for a in args if a.startswith('--review-sequence')]
    assert sequence == ([f'--review-sequence={job}'] if commit and not readonly else [])
    sid = 'sess-alt' if commit else 'sess1'
    if '--marks-only' in args:
        assert '--review-base=original' in args and '--merge-base' in args
        sid = 'marks'
    if readonly:
        sid = f'ro-{secrets.token_hex(4)}'
    url = f'http://127.0.0.1:{19993 if readonly else 19991}/{sid}/'
    print(json.dumps(dict(url=url, session=sid, files=1)))
elif 'result' in args and '--wait' in args:
    sid = args[args.index('result') + 1]
    watch = Path(__file__).parents[2] / ('alt.gate' if sid == 'sess-alt' else 'release.gate')
    while not watch.exists() or not (status := watch.read_text()):
        time.sleep(0.02)
    if status == 'fail':
        sys.exit('unrecognized arguments: --wait')
    if status == 'expired':
        print(json.dumps({'status': 'expired'}))
    if status == 'go':
        comments = [
            dict(scope='general', path=None, body='Nice'),
            dict(scope='inline', path='a.py', side='new', start_line=1, body='LGTM'),
        ]
        result = dict(status='submitted', approved=True, summary='Clean', comments=comments)
        print(json.dumps(result))
""")
    fake_html = tmp_path / "request-human-html-review/scripts/html_review.mjs"
    fake_html.parent.mkdir(parents=True)
    fake_html.write_text("""
import { writeFileSync } from 'node:fs';
const args = process.argv.slice(2);
const out = args[args.indexOf('--output') + 1];
const ready = args[args.indexOf('--ready-json') + 1];
if (!args.includes('--verdict') || !args.includes('--no-open') || !ready) process.exit(9);
writeFileSync(ready, JSON.stringify({ url: 'http://127.0.0.1:19992/page.html' }));
setTimeout(() => {
  const comment = {
    comment: 'Too small', page_url: '/page.html', element: { css_selector: 'h1' },
    iframe_path: [{ css_selector: 'iframe#child' }], selection: { selected_text: 'Hello' },
  };
  const verdict = { approved: false, summary: 'Fix title', comments: [comment] };
  writeFileSync(out, JSON.stringify(verdict));
  process.exit(0);
}, 40);
""")
    return fake_code


def _workflows(tmp_path: Path) -> dict[str, Workflow]:
    patch_file = tmp_path / "demo.patch"
    patch_file.write_text("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n", encoding="utf-8")
    full = waits.CommitDiff(repo=tmp_path, base="main", head="topic", label="Full Diff")
    html_file = tmp_path / "page.html"
    html_file.write_text("<h1>Hello</h1>", encoding="utf-8")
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
        ask=lambda s: waits.QuestionsWait(
            questions=(waits.Question(prompt="Say hi"),),
            diff=full.model_copy(update={"merge_base": True, "review_base": "original"})
            if s.input.target == "pr"
            else None,
        ),
        then=lambda _s, _r: {},
    ).entry("tx").edge("tx", END)

    def diff(s: _State) -> waits.CodeDiff:
        return full if s.input.target == "dual" else waits.PatchFile(path=Path(s.input.target))

    return {
        name: Workflow(
            name,
            _Input,
            _State,
            graph,
            label=lambda _: JobLabel(group="g"),
            diff=diff if name == "cr" else None,
        )
        for name, graph in (("cr", code_g), ("hr", html_g), ("tx", text_g))
    }


_PRIMARY = "http://127.0.0.1:19991/sess1/"
_ORIGIN = "http://127.0.0.1:8420"


class TestReviewBridge:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        self.script = _install_tools(tmp_path)
        self.patch = str(tmp_path / "demo.patch")
        self.html = str(tmp_path / "page.html")
        self.gate = tmp_path / "release.gate"
        self.alt_gate = tmp_path / "alt.gate"
        self.cancelled: list[str] = []
        monkeypatch.setattr("castle_steward_engine.review_bridge._SOURCE_TOOLS_DIR", tmp_path)
        monkeypatch.setattr(
            "castle_steward_engine.review_bridge._cancel_code_review", self.cancelled.append
        )

        def spawn(job_id: UUID) -> _DoneHandle:
            sup.engine.run(job_id)
            return _DoneHandle()

        with Supervisor(
            tmp_path / "state",
            max_runners=4,
            workflows=_workflows(tmp_path),
            poll_interval_seconds=60,
            spawner=spawn,
        ) as sup:
            self.sup = sup
            self.bridge = ReviewBridge(sup)
            app = create_app(sup, settings=ServeSettings(), review_bridge=self.bridge)
            with TestClient(app, base_url=_ORIGIN) as self.client:
                yield

    def start(self, workflow: str, target: str) -> tuple[UUID, str]:
        job = self.client.post(
            "/api/jobs", json={"workflow": workflow, "input": {"target": target}}
        ).json()
        jid, wid = UUID(job["job_id"]), job["pending_waits"][0]["wait_id"]
        self.diff = job["diff"]
        self.job_url = f"/api/jobs/{jid}"
        self.wait_url = f"{self.job_url}/waits/{wid}"
        self.open_url = self.wait_url + "/open-review"
        self.open_review = partial(
            self.client.post, self.open_url, json={}, headers={"Origin": _ORIGIN}
        )
        return jid, wid

    def wait_completed(self) -> None:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.client.get(self.job_url).json()["phase"] == Phase.COMPLETED:
                return
            time.sleep(0.05)
        pytest.fail(f"{self.job_url} did not complete within 5s")

    def wait_closed(self) -> None:
        deadline = time.monotonic() + 5
        while self.bridge.active_sessions() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not self.bridge.active_sessions()

    def test_patch_auto_reply_and_readonly_diff(self) -> None:
        assert not self.bridge.active_sessions()
        jid, wid = self.start("cr", self.patch)
        r1, r2 = self.open_review(), self.open_review()
        assert r1.status_code == 200 and r1.json() == r2.json() == {"url": _PRIMARY}
        assert self.bridge.active_sessions() == [
            ActiveReviewSession(job_id=jid, wait_id=wid, alternate=False)
        ]
        self.gate.write_text("go")
        self.wait_completed()
        self.wait_closed()
        state = self.sup.engine.read_checkpoint_state(jid)
        assert state is not None and state["approved"] is True and state["comments"] == 2
        assert self.client.post(self.open_url, json={}).status_code == 409
        assert self.diff["type"] == "patch"
        assert self.readonly_url() != self.readonly_url()
        assert not self.bridge.active_sessions()

    def readonly_url(self) -> str:
        response = self.client.post(
            self.job_url + "/open-diff", json={}, headers={"Origin": _ORIGIN}
        )
        assert response.status_code == 200
        url = response.json()["url"]
        assert url.startswith("http://127.0.0.1:19993/ro-")
        return url

    def test_alternate_submit_cancels_primary(self) -> None:
        self.start("cr", "dual")
        headers = {"Origin": _ORIGIN, "Content-Type": "application/json"}
        assert self.client.post(self.open_url, content=b"{", headers=headers).status_code == 422
        assert self.client.post(self.open_url, headers=headers).json() == {"url": _PRIMARY}
        assert self.open_review(json={"alternate": True}).json() == {
            "url": "http://127.0.0.1:19991/sess-alt/"
        }
        self.alt_gate.write_text("go")
        self.wait_completed()
        self.wait_closed()
        assert self.cancelled == [_PRIMARY]
        self.readonly_url()
        assert not self.bridge.active_sessions()

    def test_single_diff_manual_reply(self) -> None:
        self.start("cr", self.patch)
        assert self.open_review(json={"alternate": True}).status_code == 400
        headers = {"Origin": _ORIGIN, "Content-Type": "application/json"}
        assert self.client.post(self.open_url, headers=headers).status_code == 200
        body = {"value": {"type": "code_review", "approved": True, "comments": []}}
        assert self.client.post(self.wait_url + "/reply", json=body).status_code == 200
        assert not self.bridge.active_sessions() and self.cancelled == [_PRIMARY]

    def test_html_feedback(self) -> None:
        jid, _ = self.start("hr", self.html)
        response = self.open_review()
        assert (
            response.status_code == 200
            and response.json()["url"] == "http://127.0.0.1:19992/page.html"
        )
        self.wait_completed()
        state = self.sup.engine.read_checkpoint_state(jid)
        assert state is not None and state["approved"] is False and state["comments"] == 1

    def test_external_link(self) -> None:
        url = "https://example.com/demo"
        self.start("hr", url)
        response = self.open_review()
        assert response.status_code == 200 and response.json() == {"url": url}

    def test_question_diff_tracks_marks_without_reply(self) -> None:
        jid, _ = self.start("tx", "pr")
        assert self.open_review().json() == {"url": "http://127.0.0.1:19991/marks/"}
        self.gate.write_text("fail")
        self.wait_closed()
        (warning,) = [e for e in self.sup.engine.events(jid) if isinstance(e, JobWarningEvent)]
        assert "Reopen the diff" in warning.message and "submit" not in warning.message
        assert self.client.get(self.job_url).json()["pending_waits"]

    def test_questions_have_no_review_or_diff(self) -> None:
        self.start("tx", "x")
        assert self.diff is None
        for url, status in [
            (self.open_url, 400),
            (self.job_url + "/waits/missing/open-review", 404),
            (self.job_url + "/open-diff", 400),
        ]:
            assert self.client.post(url, json={}).status_code == status

    @pytest.mark.parametrize(
        "gate,abandon,warns",
        [("expired", False, False), ("go", True, False), ("fail", False, True)],
    )
    def test_collection(self, gate: str, abandon: bool, warns: bool) -> None:
        jid, wid = self.start("cr", self.patch)
        assert self.open_review().status_code == 200
        if abandon:
            assert self.client.post(self.job_url + "/abandon", json={}).status_code == 200
        self.gate.write_text(gate)
        self.wait_closed()
        warnings = [e for e in self.sup.engine.events(jid) if isinstance(e, JobWarningEvent)]
        assert [(w.code, w.details) for w in warnings] == (
            [("review_collect_failed", {"wait_id": wid})] if warns else []
        )
        if not abandon:
            assert self.client.get(self.job_url).json()["pending_waits"][0]["wait_id"] == wid
        if warns:
            assert warnings[0].message.startswith("Code review feedback was not recorded")
            assert "unrecognized arguments: --wait" in warnings[0].message
            assert self.cancelled == [_PRIMARY]
            self.script.write_text("import sys; sys.exit(1)")
            assert self.client.post(self.open_url, json={}).status_code == 502

    def test_missing_runtime(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.start("hr", self.html)
        monkeypatch.setattr("castle_steward_engine.review_bridge.shutil.which", lambda _n: None)
        assert self.client.post(self.open_url, json={}).status_code == 503

    @pytest.mark.parametrize("stale", ["answered", "abandoned", "failed"])
    def test_prune(self, stale: str) -> None:
        sup, bridge = self.sup, self.bridge
        jid, wid = self.start("cr", self.patch)
        assert self.open_review().status_code == 200
        assert len(bridge.active_sessions()) == 1
        if stale == "answered":
            sup.reply(jid, wid, waits.CodeReviewReply(approved=True))
        elif stale == "abandoned":
            sup.abandon(jid)
        else:
            sup.store.set_last_error(jid, "transient failure")
        bridge.prune_stale_sessions()
        if stale == "failed":
            assert bridge.active_sessions() == [
                ActiveReviewSession(job_id=jid, wait_id=wid, alternate=False)
            ]
            assert self.cancelled == []
            with patch.object(sup.store, "get_job", side_effect=RuntimeError("database is locked")):
                bridge.prune_stale_sessions()
                assert len(bridge.active_sessions()) == 1
            bridge.close_wait(jid, wid)
        else:
            assert bridge.active_sessions() == [], stale
            assert self.cancelled == [_PRIMARY], stale

    def test_prune_missing(self) -> None:
        bridge = self.bridge
        missing_key = (uuid4(), "w-missing", False)
        bridge._sessions[missing_key] = _Session(kind="code", url="http://127.0.0.1:19991/missing/")
        bridge.prune_stale_sessions()
        assert bridge.active_sessions() == []
        assert self.cancelled == ["http://127.0.0.1:19991/missing/"]

    def test_prune_during_submit_only_closes_sibling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sup, bridge = self.sup, self.bridge
        mid_answered, release_settle = threading.Event(), threading.Event()
        job_id, wait_id = self.start("cr", "dual")
        assert self.open_review().status_code == 200
        assert self.open_review(json={"alternate": True}).status_code == 200

        def _mid_settle_reply(jid: UUID, wid: str, val: Any, *, version: str | None = None) -> Any:
            sup.engine.reply(jid, wid, val, version=version)
            mid_answered.set()
            release_settle.wait(timeout=5.0)
            return sup._spawn_and_inspect(jid)

        monkeypatch.setattr(sup, "reply", _mid_settle_reply)
        self.alt_gate.write_text("go")
        assert mid_answered.wait(timeout=5.0)
        bridge.prune_stale_sessions()
        assert bridge.active_sessions() == [
            ActiveReviewSession(job_id=job_id, wait_id=wait_id, alternate=True)
        ]
        assert self.cancelled == [_PRIMARY]
        release_settle.set()
        self.wait_closed()
        assert self.cancelled == [_PRIMARY]


@pytest.mark.parametrize(
    "first,second,same_path", [(None, "B", False), ("Full", "full", False), ("A", "B", True)]
)
def test_code_review_wait_alternate_diff_validation(
    tmp_path: Path, first: str | None, second: str, same_path: bool
) -> None:
    with pytest.raises(ValidationError):
        waits.CodeReviewWait(
            question="Review",
            diff=waits.PatchFile(path=tmp_path / "a.patch", label=first),
            alternate_diff=waits.PatchFile(
                path=tmp_path / ("a.patch" if same_path else "b.patch"), label=second
            ),
        )
