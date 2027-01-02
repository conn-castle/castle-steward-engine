"""End-to-end tests for coding setup, review loop, simplify pass, human review, and routing."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from castle_steward_coding import (
    AgentProfiles,
    CodeAndShipState,
    CodeInput,
    CodeState,
    RoleSkills,
    worktree,
)
from castle_steward_coding import retrospective as coding_retrospective
from castle_steward_coding import setup as coding_setup
from castle_steward_coding.cleanup.prompts import update_waves_prompt
from castle_steward_coding.cleanup.state import (
    CleanupOutcome,
    CleanupPhase,
    CleanupState,
    CleanupWave,
)
from castle_steward_coding.cleanup.summaries import merged_prs
from castle_steward_coding.cleanup.tools import CleanupItem
from castle_steward_coding.github import DiffStats, MergeResult
from castle_steward_coding.models import PrAttempt, PullRequest
from castle_steward_coding.stats import CodingWorkflowStats, coding_stats
from castle_steward_coding.tools import TaskCheck
from castle_steward_engine import PendingWait, TurnFailedError
from castle_steward_engine.sdk import waits
from castle_steward_engine.sdk.events import NodeSummary
from castle_steward_engine.sdk.graph import END, Graph
from castle_steward_engine.sdk.job import AgentLayerAccess, ChildResult, JobInfo
from castle_steward_engine.sdk.providers import (
    AgentLayerInspect,
    AgentSpec,
    AvailableAgent,
    QuotaReading,
    QuotaSnapshot,
    ReadinessOption,
)
from castle_steward_engine.sdk.workflow import Workflow
from castle_steward_engine.supervisor import Supervisor
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeTurnContext,
    FakeTurnOutcome,
    fake_options,
)
from tests._fake_gh_cli import gh_tcomment
from tests.coding_fakes import (
    AGENTS_WITH_SKILLS,
    AGENTS_WITHOUT_SKILLS,
    MANUAL_LOW,
    WORKFLOWS,
    base_input,
    coder_session,
    coding_engine,
    coding_handler,
    coding_job,
    expect_wait,
    fake_al,
    fresh_orchestrators,
    gh_pr_state,
    gh_thread,
    install_fake_gh,
    job_warnings,
    manual_setup_payload,
    node_summaries,
    pr_resp,
    quota_snap,
    reply_choice,
    respond_all,
    reviewer_sessions,
    run_error,
    start_error,
)
from tests.conftest import commit as _commit
from tests.conftest import fake_inspect, priced_agent
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo
from tests.conftest import init_repo_with_origin as _init_repo_with_origin
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")


def test_setup_filters_session_mcp_pricing_approvals_and_unignored_mirror(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    al = fake_al(
        lambda _c: None,
        available_agents={**AGENTS_WITH_SKILLS, "legacy": AvailableAgent(agent="legacy")},
        quota=QuotaSnapshot(by_agent={"muse": QuotaReading(blocked=True)}),
    )
    with coding_engine(tmp_path, al) as eng:
        raw_legacy = base_input(repo, orchestrator=AgentSpec(agent="legacy"))
        start_error(eng, "code-and-ship", raw_legacy, "session_mcp")
        unpriced = AgentSpec(agent="muse", model="muse-wonder-full-1.0")
        manual = manual_setup_payload()
        manual["reviewers"][1]["model"] = unpriced.model
        for raw in (base_input(repo, orchestrator=unpriced), base_input(repo, manual_setup=manual)):
            start_error(eng, "code", raw, r"muse/muse-wonder-full-1\.0.*estimated")

        approval_err = r'approvals.mode = "all".*mode = "yolo".*approvals.*config.toml.*al sync'
        trust = ReadinessOption(ready=False, reason="trust missing", fix="trust checkout")
        admitted = eng.start("code", base_input(repo)).job_id
        for mode, avail, error in (
            ("all", True, approval_err),
            (None, True, "approvals.mode.*missing.*yolo"),
            ("yolo", True, "trust missing.*trust checkout"),
            ("yolo", False, "trust missing.*trust checkout"),
        ):
            agents = {"codex": AGENTS_WITH_SKILLS["codex"]} if avail else {}
            al.discovery = fake_options(agents, approvals_mode=mode, codex_trust=trust)
            assert str(repo) in start_error(eng, "code", base_input(repo), error)
            with pytest.raises(ValueError, match=error):  # Setup repeats the check.
                eng.run(admitted)
    assert not al.calls and not (repo / ".agent-layer/worktrees").exists()

    unignored = _init_worktree(tmp_path, "unignored", gitignore_path=None)
    al_un = fake_al(
        lambda _c: pytest.fail("agent must not run"),
        available_agents={
            "antigravity": AGENTS_WITH_SKILLS["antigravity"],
            "claude": AGENTS_WITH_SKILLS["claude"],
            "other": priced_agent(agent="other", session_skills=True),
            "muse": AvailableAgent(agent="muse", session_mcp=False),
        },
    )
    with coding_engine(tmp_path / "st-un", al_un) as eng:
        start_error(eng, "code-and-ship", base_input(unignored), "not gitignored")
    assert not (unignored / ".agent-layer").exists() and not al_un.calls
    assert _git(unignored, "status", "--porcelain") == ""


def test_nonblocking_reviews_reach_merge_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, gitignore_path=".agent-layer/.gitignore", gitignore="/cache/\n")
    baseline = _git(repo, "rev-parse", "HEAD")
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(3))
    override_orch = AgentSpec(agent="claude", model="opus", reasoning_effort="high")
    review_ok = {"summary": "lgtm", "non_blocking_findings": ["code nit"]}
    al = fake_al(gh=gh, difficulty="medium", commit_file="clean.py", submit_code_review=review_ok)
    unpriced = AgentSpec(agent="muse", model="muse-wonder-full-1.0")
    monkeypatch.setattr(coding_retrospective, "RATERS", (("extra", unpriced),))
    raw = base_input(repo, orchestrator=override_orch, config={"allow_unattended_merge": True})
    with coding_job(tmp_path, "code-and-ship", raw, al) as (eng, jid):
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        data = cast(dict[str, Any], st.state)
        assert any(
            "muse/muse-wonder-full-1.0" in e.message
            for e in job_warnings(eng, jid, "pr_retrospective_skipped")
        )
        revs = CodeAndShipState.model_validate(data).code_reviews
        assert all(r.approved and r.non_blocking_findings == ("code nit",) for r in revs)
        assert "code nit" in (eng.store.artifacts_dir(jid) / "merge-context-a1.md").read_text()
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
        assert (repo / ".agent-layer/.gitignore").is_file()
        assert len(data["revisions"]) == 1 and data["revisions"][0]["base_sha"] == baseline
        coder = [(c.expects_tool, c.expects_check) for c in al.calls if c.role == "coder"]
        assert coder == [(None, "commit"), (None, "pr")]
        orch = [c for c in al.calls if c.role == "orchestrator"]
        assert [c.expects_tool for c in orch] == ["submit_assessment", "submit_gate_decision"]
        assert all(c.agent == override_orch for c in orch)


def test_local_review_rechecks_fixes(tmp_path: Path) -> None:
    unpriced = AgentSpec(agent="muse", model="muse-wonder-full-1.0")
    repo = _init_worktree(tmp_path, "code", gitignore_path=None)
    heads: list[str] = []

    al = fake_al(
        heads=heads,
        submit_code_review=lambda _: (
            {"summary": "ok"}
            if len(heads) >= 2
            else {"summary": "needs guard", "blocking_findings": ["missing guard"]}
        ),
        quota=QuotaSnapshot(by_agent={"muse": QuotaReading(blocked=True)}),
    )
    config = {"routing": {"profiles": {"muse": unpriced}}}
    with coding_job(tmp_path, "code", base_input(repo, config=config), al) as (eng, jid):
        result = eng.run(jid)
        state = CodeState.model_validate(result.state)
        assert result.phase == "completed" and len(state.revisions) == 1
        assert state.revisions[0].head_sha == heads[-1] and len(state.code_reviews) == 4
        assert state.code_reviews_clean(head_sha=heads[-1])
        assert state.revisions[0].review_rounds == 2 and not state.review_escalations
        assert not (repo / ".agent-layer").exists()
        assert not any(c.expects_tool == "submit_gate_decision" for c in al.calls)
        for first, second in reviewer_sessions(al):
            assert "## Previous blocking findings" not in first.prompt
            assert "missing guard — fixed" in second.prompt
        ws = CodingWorkflowStats.model_validate(eng.stats()[0].workflow_stats)
        assert (ws.pr_number, ws.pr_merged, ws.stage1_review_rounds) == (None, False, 2)
        assert (ws.stage1_findings.blocking, ws.stage1_findings.fixed) == (2, 2)


def test_review_retry_instructions_expire_before_shipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r_esc = _init_worktree(tmp_path, "esc")
    gh = install_fake_gh(tmp_path / "gh-esc", monkeypatch, gh_pr_state(88))
    heads: list[str] = []
    docs: list[str] = []

    def _on_commit(ctx: FakeTurnContext) -> None:
        if not ctx.active_turn.context["require_new_commit"]:
            assert "- Retry note\n  note-1" in ctx.prompt
            assert "- Final instructions\n  ship tweak" in ctx.prompt
            assert ctx.prompt.index("note-1") < ctx.prompt.index("ship tweak")
            assert ctx.active_turn.context["baseline"] == heads[3]
        else:
            assert "note-1" not in ctx.prompt
            heads.append(_commit(r_esc, "a.py", f"v = {len(heads) + 1}\n", "impl"))
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_review(ctx: FakeTurnContext) -> dict[str, Any]:
        if len(heads) == 2:
            assert "## Human instructions\n\nnote-1" in ctx.prompt
        else:
            assert all(s not in ctx.prompt for s in ("note-1", "ship tweak"))
        finding = "x" if len(heads) <= 3 else "y"
        return {"summary": "r", "blocking_findings": [finding]}

    al = fake_al(
        gh=gh,
        heads=heads,
        commit_file="a.py",
        commit=_on_commit,
        submit_code_review=_on_review,
        gate_docs=docs,
        gates=(("request_changes", "g1"), ("request_human_approval", "g2")),
    )
    cfg = {"allow_unattended_merge": True, "max_code_review_rounds": 1, "simplify_min_lines": 0}
    with coding_job(tmp_path, "code-and-ship", base_input(r_esc, config=cfg), al) as (eng, jid):
        seen_versions: set[str] = set()
        steps = (("retry", "note-1"), ("retry", None), ("proceed_with_instructions", "ship tweak"))
        for choice, text in steps:
            w = expect_wait(eng.run(jid), "escalate_code_review_stuck", escalation=True)
            assert isinstance(w.wait, waits.QuestionsWait)
            assert not w.wait.questions[0].allow_other and not w.wait.links
            assert "1-round limit" in w.wait.questions[0].prompt
            assert "(up to 1 more round)" in w.wait.questions[0].options[0].label
            assert w.wait.version and w.wait.version not in seen_versions
            assert w.wait.meta[0].endswith(f"..{heads[-1][:12]}")
            seen_versions.add(w.wait.version)
            reply_choice(eng, jid, w, choice, text, version=w.wait.version)

        aw = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
        assert aw.wait.subject and "#88" in (aw.wait.subject.label or "")
        dmap = {d.label: d.body for d in aw.wait.details}
        assert "x — fixed" in dmap["Unresolved findings (2)"]
        assert not any(k.startswith("Deferred") for k in dmap)
        reply_choice(eng, jid, aw, "merge", version=aw.wait.version)
        done = eng.run(jid)
        rev = cast(dict[str, Any], done.state)["revisions"][0]
        assert done.phase == "completed" and gh.read()["state"] == "MERGED"
        assert rev["review_rounds"] == 1 and rev["post_simplify_diff"]

    for i, call in enumerate(
        (c for c in al.calls if c.expects_tool == "submit_review_response"), 1
    ):
        assert ("note-1" in call.prompt) is (i == 1)
        assert ("ship tweak" in call.prompt and "note-1" not in call.prompt) is (i == 3)
    (resolution,) = [c.prompt for c in al.calls if c.expects_tool == "submit_pr_resolution"]
    assert "note-1" not in resolution and heads[-2] in resolution
    for i, (doc, sha) in enumerate(zip(docs, heads[-2:], strict=True)):
        assert "Code Review Escalation History" not in doc
        assert "## Human-Accepted Unresolved Findings" in doc and "x — fixed" in doc
        assert (
            f"proceed to commit `{sha}`" in doc and "Human instructions: ship tweak" in doc
        ) is (i == 0)


@pytest.mark.parametrize(
    ("choice_id", "note", "turns_after"),
    [("abort", None, 0), ("proceed", None, 1), ("proceed_with_instructions", "final touch", 2)],
)
def test_review_limit_choices(
    tmp_path: Path, choice_id: str, note: str | None, turns_after: int
) -> None:
    repo = _init_worktree(tmp_path)
    heads: list[str] = []

    def defer(ctx: FakeTurnContext) -> dict[str, Any]:
        assert "final touch" in ctx.prompt
        return respond_all(ctx, "deferred", reason="ok")

    al = fake_al(
        heads=heads,
        submit_code_review={"summary": "r", "blocking_findings": ["x"]},
        submit_review_response=defer,
    )
    raw = base_input(repo, config={"max_code_review_rounds": 1, "simplify_min_lines": 0})
    with coding_job(tmp_path, "code", raw, al) as (eng, jid):
        pending = expect_wait(eng.run(jid), "escalate_code_review_stuck", escalation=True)
        assert isinstance(pending.wait, waits.QuestionsWait)
        q0 = pending.wait.questions[0]
        assert not q0.allow_other and q0.options[1].label == "Proceed without further local review"
        assert q0.options[1].note is waits.NotePolicy.NONE
        assert q0.options[3].note is waits.NotePolicy.NONE
        n_before = len(al.calls)
        reply_choice(eng, jid, pending, choice_id, note)
        done = eng.run(jid)
        state = CodeState.model_validate(done.state)
        assert done.phase == "completed" and len(al.calls) == n_before + turns_after
        stats = CodingWorkflowStats.model_validate(done.workflow_stats)
        assert bool(stats.stop_reason) == (choice_id == "abort")
        assert state.review_escalations[-1].action == choice_id
        assert state.revisions[0].head_sha == heads[-1]
        assert (state.revisions[0].post_simplify_diff is not None) is (choice_id != "abort")
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()


def test_code_review_still_blocking_deferrals_and_pr_wait_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, "acct")
    gh = install_fake_gh(
        tmp_path / "gh-acct", monkeypatch, gh_pr_state(61, flip_dirty_on_views=[5])
    )
    docs: list[str] = []
    addressed = 0
    rev_handles: list[str] = []
    declined_ids: list[str] = []

    def _on_review(ctx: FakeTurnContext) -> dict[str, Any]:
        rev_handles.append(ctx.handle)
        is_first = ctx.handle == rev_handles[0]
        open_ids = cast(list[str], ctx.active_turn.context["open_finding_ids"])
        if addressed == 0:
            assert "## Previous blocking findings" not in ctx.prompt and not open_ids
            bf = ["recheck-fix", "acc-defer", "no-fix"] if is_first else ["r1-only"]
            extra = {"non_blocking_findings": ["r1-nit"]} if is_first else {}
            return {"summary": "r1", "blocking_findings": bf, **extra}
        assert "acc-defer — deferred: follow-up" in ctx.prompt
        assert "no-fix — disagreed: out of scope" in ctx.prompt
        if addressed == 1:
            assert "## Findings the coder declined" in ctx.prompt
            for d_id in declined_ids:
                assert d_id not in open_ids
                bad = {"summary": "bad", "still_blocking": [d_id]}
                assert ctx.call_tool("submit_code_review", bad).is_error
            if is_first:
                assert "recheck-fix — fixed" in ctx.prompt and "r1-only" not in ctx.prompt
                assert len(open_ids) == 1
                return {"summary": "r2", "still_blocking": open_ids}
            assert "r1-only — fixed" in ctx.prompt and "recheck-fix" not in ctx.prompt
            return {"summary": "ok"}
        else:
            if is_first:
                assert "recheck-fix — fixed" in ctx.prompt
            else:
                assert "## Previous blocking findings" not in ctx.prompt and not open_ids
            return {"summary": "clean"}

    def _on_addr(ctx: FakeTurnContext) -> dict[str, Any]:
        nonlocal addressed
        addressed += 1
        fids = cast(list[str], ctx.active_turn.context["finding_ids"])
        _commit(repo, "f.py", f"v = {addressed + 1}\n", f"addr {addressed}")
        replies = respond_all(ctx)
        if addressed == 1:
            assert "r1-nit" not in ctx.prompt and len(fids) == 4
            for text, disposition, reason in (
                ("acc-defer", "deferred", "follow-up"),
                ("no-fix", "disagreed", "out of scope"),
            ):
                (response,) = [
                    r for r in replies["responses"] if f"[{r['finding_id']}] {text}" in ctx.prompt
                ]
                declined_ids.append(response["finding_id"])
                response.update(disposition=disposition, reason=reason)
        else:
            assert len(fids) == 1 and "recheck-fix" in ctx.prompt
        return replies

    al = fake_al(
        gh=gh,
        submit_code_review=_on_review,
        submit_review_response=_on_addr,
        gates=(("request_human_approval", "g1"), ("escalate", "g2")),
        gate_docs=docs,
    )
    raw = base_input(repo, config={"allow_unattended_merge": True})
    with coding_job(tmp_path, "code-and-ship", raw, al) as (eng, jid):
        w1 = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
        assert w1.wait.subject and "#61" in (w1.wait.subject.label or "")
        assert "/pr/61" in str(w1.wait.subject.url) and w1.wait.context and "g1" in w1.wait.context
        d1 = {d.label: d.body for d in w1.wait.details}
        assert "acc-defer" in d1["Deferred (1)"] and "no-fix" in d1["Disagreements (1)"]
        assert "recheck-fix" in d1["Fixed (2)"] and "r1-only" in d1["Fixed (2)"]
        assert any(
            isinstance(r, waits.Artifact) and r.name == "merge-context-a1.md" for r in w1.wait.links
        )
        reply_choice(eng, jid, w1, "merge")
        w2 = expect_wait(eng.run(jid), "ask_pr_decision", escalation=True)
        assert w2.wait.context and "g2" in w2.wait.context
        reply_choice(eng, jid, w2, "stop")
        done = eng.run(jid)
        assert done.phase == "completed" and gh.read()["state"] == "OPEN"
        for doc in docs:
            assert (
                "## Deferred Code Review Findings" in doc
                and "acc-defer — deferred: follow-up" in doc
            )
            assert (
                "## Disagreed Code Review Findings" in doc
                and "no-fix — disagreed: out of scope" in doc
            )
            assert "recheck-fix" not in doc
        reloaded = CodeAndShipState.model_validate(done.state)
        assert {d.text for d in reloaded.deferred_findings()} == {"acc-defer"}
        d = node_summaries(eng, jid)
        assert "2 fixed · 1 deferred · 1 disagreed" in (d["address_review"][0].summary or "")
        assert [s.summary for s in d["collect_code_reviews"]] == [
            "0/2 approved · 4 blocking",
            "1/2 approved · 1 blocking",
            "2/2 approved",
        ]
        assert [s.summary for s in d["merge_gate"]] == [
            "**request human approval**",
            "**escalate**",
        ]


def _review_diff(pending: PendingWait, base: str, head: str) -> None:
    assert isinstance(pending.wait, waits.CodeReviewWait)
    diff = pending.wait.diff
    assert isinstance(diff, waits.CommitDiff) and (diff.base, diff.head) == (base, head)


@pytest.mark.parametrize("case", ["off", "approve", "decline", "comment"])
def test_human_code_review_without_new_commits(tmp_path: Path, case: str) -> None:
    repo = _init_worktree(tmp_path, gitignore_path=None)
    base = _git(repo, "rev-parse", "HEAD")

    def no_change(ctx: FakeTurnContext) -> dict[str, Any]:
        assert '"approved": true' in ctx.prompt
        return {"summary": "No code change needed"}

    if case == "decline":
        al = fake_al(
            submit_code_review={"summary": "review", "blocking_findings": ["nit"]},
            submit_review_response=lambda ctx: respond_all(ctx, "disagreed", reason="not a bug"),
        )
    else:
        al = fake_al(submit_human_review_response=no_change)
    raw = base_input(repo, config={"require_human_code_review": case != "off"})
    with coding_job(tmp_path, "code", raw, al) as (eng, jid):
        result = eng.run(jid)
        if case != "off":
            w = expect_wait(result, "human_code_review", waits.CodeReviewWait, escalation=False)
            _review_diff(w, base, _git(repo, "rev-parse", "HEAD"))
            if case == "decline":
                assert any(
                    d.label.startswith("Disagreed findings (") and "not a bug" in d.body
                    for d in w.wait.details
                )
            reply = (
                {"approved": True, "summary": "nit"} if case == "comment" else {"approved": True}
            )
            eng.reply(jid, w.wait_id, reply, version=w.wait.version)
            result = eng.run(jid)
        assert result.phase == "completed" and not result.pending_waits
    tools = [c.expects_tool for c in al.calls]
    assert ("submit_human_review_response" in tools) == (case == "comment")
    assert "submit_human_follow_up_triage" not in tools


@pytest.mark.parametrize("recheck", [False, True], ids=["rename", "rewrite"])
def test_human_code_review_comments_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recheck: bool
) -> None:
    repo = _init_worktree(tmp_path)
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(55))
    heads: list[str] = []
    ctx_docs: list[str] = []

    def _on_human_resp(ctx: FakeTurnContext) -> dict[str, Any]:
        assert '"path": "app.py"' in ctx.prompt and "rename var" in ctx.prompt
        (repo / "dirty.txt").write_text("x\n", encoding="utf-8")
        assert ctx.call_tool("submit_human_review_response", {"summary": "dirty"}).is_error
        (repo / "dirty.txt").unlink()
        heads.append(_commit(repo, "app.py", "v = 2\n", "follow-up"))
        return {"summary": "Renamed variable"}

    reason = "rewrote core logic" if recheck else "local rename only"
    triage = {"needs_code_review": recheck, "needs_human_review": recheck, "reason": reason}
    al = fake_al(
        gh=gh,
        commit_file="app.py",
        heads=heads,
        submit_human_review_response=_on_human_resp,
        submit_human_follow_up_triage=triage,
        gate_docs=ctx_docs,
        gates=("merge",) if recheck else ("request_changes", "merge"),
    )
    cfg = {"allow_unattended_merge": True, "require_human_code_review": True}
    with coding_job(tmp_path, "code-and-ship", base_input(repo, config=cfg), al) as (eng, jid):
        w1 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        comment = {"path": "app.py", "side": "new", "start_line": 1, "body": "rename var"}
        eng.reply(
            jid, w1.wait_id, {"approved": True, "comments": [comment]}, version=w1.wait.version
        )
        p2 = eng.run(jid)
        if recheck:
            w2 = expect_wait(p2, "human_code_review", waits.CodeReviewWait)
            _review_diff(w2, heads[0], heads[1])
            assert w2.wait.context and "Renamed variable" in w2.wait.context
            assert "rewrote core logic" in w2.wait.context
            eng.reply(jid, w2.wait_id, {"approved": True}, version=w2.wait.version)
            p2 = eng.run(jid)
        assert p2.phase == "completed" and gh.read()["state"] == "MERGED"
        assert ("## Human Code Review Follow-Up" in ctx_docs[0]) is (not recheck)
        if not recheck:
            assert "follow-up triage skipped automated re-review" in ctx_docs[0]
            assert len(ctx_docs) == 2
            for doc in ctx_docs:
                assert "## Human Code Review Follow-Up" in doc and f"{heads[0]}..{heads[1]}" in doc
                assert "without being re-shown to the human" in doc
        coder_session(al)
        fresh_orchestrators(al)
        delta = f"{heads[0]}..{heads[1]}"
        (triage_prompt,) = [
            c.prompt for c in al.calls if c.expects_tool == "submit_human_follow_up_triage"
        ]
        assert all(t in triage_prompt for t in (delta, "Renamed variable", "rename var"))
        if recheck:
            for _, second in reviewer_sessions(al):
                assert delta in second.prompt
        d = node_summaries(eng, jid)
        expected_ahr = NodeSummary(
            summary=f"`{heads[1][:7]}` · `1 file, +1 / -1`", body="Renamed variable"
        )
        assert d["address_human_review"] == [expected_ahr]
        yn = "yes" if recheck else "no"
        expected_triage = f"Needs automated code review: {yn} · Needs human review: {yn}"
        assert d["triage_human_follow_up"][0].summary == expected_triage
        assert [s.summary for s in d["simplify_gate"]] == [
            "`1 file, +1 / -0` (1 added vs >50) · skipped",
            "skipped (runs only on the first revision)",
        ][: 1 + recheck]


def test_requested_changes_require_human_review_after_round_limit(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "hcr-cap", gitignore_path=None)
    heads: list[str] = []

    def _cap_human(ctx: FakeTurnContext) -> dict[str, Any]:
        heads.append(_commit(repo, "f.py", "v = 2\n", "human-fix"))
        return {"summary": "Added guard"}

    waive = {
        "needs_code_review": True,
        "needs_human_review": False,
        "reason": "agent tried to waive",
    }
    al = fake_al(
        heads=heads,
        submit_code_review=lambda _: {
            "summary": "r",
            "blocking_findings": [] if len(heads) == 1 else ["x"],
        },
        submit_human_review_response=_cap_human,
        submit_human_follow_up_triage=waive,
    )
    cfg = {
        "require_human_code_review": True,
        "max_code_review_rounds": 3,
        "max_follow_up_review_rounds": 2,
        "simplify_min_lines": 1,
    }
    with coding_job(tmp_path, "code", base_input(repo, config=cfg), al) as (eng, jid):
        w1 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        eng.reply(jid, w1.wait_id, {"approved": False, "summary": "add guard"})
        ws = expect_wait(eng.run(jid), "escalate_code_review_stuck", escalation=True)
        assert isinstance(ws.wait, waits.QuestionsWait)
        assert "2-round limit" in ws.wait.questions[0].prompt
        assert "(up to 2 more rounds)" in ws.wait.questions[0].options[0].label
        assert any(s.label == "2/2 rounds" for s in ws.wait.stats)
        reply_choice(eng, jid, ws, "proceed")
        w2 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        _review_diff(w2, heads[0], heads[-1])
        assert w2.wait.context and "Added guard" in w2.wait.context
        assert "agent tried to waive" not in w2.wait.context
        eng.reply(jid, w2.wait_id, {"approved": True})
        assert eng.run(jid).phase == "completed"
        expected = "Needs automated code review: yes · Needs human review: yes"
        assert node_summaries(eng, jid)["triage_human_follow_up"][0].summary == expected


def test_human_review_without_commit_repeats_original_diff(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, gitignore_path=None)
    base = _git(repo, "rev-parse", "HEAD")
    al = fake_al(submit_human_review_response={"summary": "Already guarded upstream"})
    raw = base_input(repo, config={"require_human_code_review": True})
    with coding_job(tmp_path, "code", raw, al) as (eng, jid):
        w1 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        eng.reply(jid, w1.wait_id, {"approved": False, "summary": "why no guard?"})
        w2 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        _review_diff(w2, base, _git(repo, "rev-parse", "HEAD"))
        assert w2.wait.version != w1.wait.version and w2.wait.context
        assert "No new commits" in w2.wait.context and "Already guarded upstream" in w2.wait.context
        assert all(c.expects_tool != "submit_human_follow_up_triage" for c in al.calls)
        assert all(c.allowed_skills == (None if c.is_continue else ()) for c in al.calls)
        eng.reply(jid, w2.wait_id, {"approved": True}, version=w2.wait.version)
        assert eng.run(jid).phase == "completed"
        assert node_summaries(eng, jid)["address_human_review"] == [
            NodeSummary(summary="no new commits", body="Already guarded upstream")
        ]


def test_agent_layer_preflight(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "preflight", gitignore_path=None)
    base = fake_inspect("lint")
    rules, personal = base.instructions
    without_skills = tuple(e.model_copy(update={"status": "excluded"}) for e in base.skills)
    proj_rule = rules.model_copy(update={"scope": "project"})
    cases: list[tuple[dict[str, Any], str]] = [
        ({"instructions": (rules,)}, "rules-personal.md: missing"),
        (
            {
                "instructions": (
                    proj_rule,
                    rules.model_copy(update={"status": "shadowed"}),
                    personal,
                )
            },
            "rules.md: project active, user shadowed",
        ),
        (
            {"instructions": (rules.model_copy(update={"status": "excluded"}), personal)},
            "rules.md: user excluded",
        ),
        ({"instructions": (proj_rule, personal)}, "rules.md: project active"),
        ({"skills": ()}, "lint: missing.*playwright: missing"),
        ({"skills": without_skills}, "lint: project excluded.*playwright: user excluded"),
        *[
            (
                {"user_config": base.user_config.model_copy(update={"status": s, "path": None})},
                rf"user_config.status={s}\): enable Agent Layer User Config",
            )
            for s in ("missing", "disabled_by_env", "disabled_by_project")
        ],
    ]
    job = base_input(repo, config={"allowed_skills": {"reviewer": ["lint"]}})
    for i, (changes, pattern) in enumerate(cases):
        al = FakeAgentLayer(WORKFLOWS, Mock(), inspect=base.model_copy(update=changes))
        with coding_engine(tmp_path / str(i), al) as eng:
            start_error(eng, "code", job, pattern)
        assert not al.calls

    with coding_engine(tmp_path, FakeAgentLayer(WORKFLOWS, Mock())) as eng:  # Cannot inspect
        start_error(eng, "cleanup", {"checkout": repo}, "cannot share")


def test_cleanup_checks_agent_layer_at_start_and_in_its_worktree(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)

    def inspect(path: Path) -> AgentLayerInspect:
        return fake_inspect(*(["lint"] if path == repo else []))

    al = FakeAgentLayer(WORKFLOWS, Mock(), inspect=inspect, available_agents=AGENTS_WITHOUT_SKILLS)
    config = {
        "orchestrator": OPUS_HIGH,
        "allowed_skills": {"orchestrator": None, "coder": ["lint"]},
    }
    raw = {"checkout": repo, "config": config}
    with coding_engine(tmp_path, al) as eng:
        start_error(eng, "cleanup", raw, "or choose a different orchestrator")
        al.discovery = fake_options(AGENTS_WITH_SKILLS)
        run_error(eng, "cleanup", raw, ValueError, "cleanup-.* lint: missing")
        run_error(eng, "code", base_input(repo, config=config), ValueError, "lint: missing")
        assert not al.calls


@pytest.mark.parametrize("ship", [False, True])
def test_resolve_setup_requires_a_routable_team(tmp_path: Path, ship: bool) -> None:
    repo = _init_repo(tmp_path)
    resolve = coding_setup.step_resolve_code_setup
    state_type = CodeAndShipState if ship else CodeState
    state = state_type(input=CodeInput(task="Add feature", checkout=repo))
    al = Mock(spec=AgentLayerAccess)
    job = Mock(spec=JobInfo, agent_layer=al)
    al.inspect.return_value = fake_inspect()
    agents = {n: a for n, a in AGENTS_WITH_SKILLS.items() if n != "muse"}
    al.discover.return_value = fake_options(agents, codex_trust=ReadinessOption(ready=True))
    blocked = QuotaReading(blocked=True, status="unavailable", reason="missing_credentials")
    al.quota.return_value = QuotaSnapshot(by_agent={"antigravity": blocked})
    with pytest.raises(
        ValueError, match=r"antigravity: quota-blocked .*unavailable, missing_credentials"
    ):
        resolve(state, job)
    al.quota.assert_called_once_with(repo)

    al.quota.return_value = QuotaSnapshot()
    assert resolve(state, job)["setup"].orchestrator

    manual = manual_setup_payload()
    carbon = {"agent": "antigravity", "model": "gemini-4-carbon-high"}
    manual["reviewers"] = [manual["orchestrator"], carbon]
    al.quota.return_value = QuotaSnapshot(
        by_agent={"antigravity": blocked},
        by_model={"antigravity": {carbon["model"]: QuotaReading()}},
    )
    st_m = state_type.model_validate({"input": base_input(repo, manual_setup=manual)})
    assert resolve(st_m, job)["assignment"].reviewers[1].agent.model == carbon["model"]

    agents["claude"] = AGENTS_WITHOUT_SKILLS["claude"]
    al.discover.return_value = fake_options(agents)
    al.quota.return_value = quota_snap(claude=(False, 0.1))
    st_s = state_type.model_validate(
        {"input": base_input(repo, config={"allowed_skills": {"coder": None}})}
    )
    assert resolve(st_s, job)["setup"].orchestrator


def test_role_skills_validation_routing_and_fail_fast(tmp_path: Path) -> None:
    for bad in ({"coder": [" s1"]}, {"coder": ["a\x00b"]}, {"coder": ["a", "a"]}, {"x": ["a"]}):
        with pytest.raises(ValidationError):
            RoleSkills.model_validate(bad)

    repo = _init_worktree(tmp_path, "skills", gitignore_path=None)
    no_sec = {
        n: i.model_copy(update={"session_skills": n != "muse"})
        for n, i in AGENTS_WITHOUT_SKILLS.items()
    }
    quota = QuotaSnapshot(
        by_agent={"muse": QuotaReading(status="unavailable", reason="timeout", blocked=False)}
    )
    al_sc = fake_al(project_skills=("s0", "s1", "s2"), available_agents=no_sec, quota=quota)
    cfg = {"allowed_skills": {"orchestrator": ["s0"], "coder": ["s1", "s2"], "reviewer": []}}
    with coding_engine(tmp_path, al_sc) as eng:
        done = eng.run(eng.start("code", base_input(repo, config=cfg)).job_id)
        assert done.phase == "completed"
        state = CodeState.model_validate(done.state)
    assert state.assignment is not None
    cands = {c.profile: c for c in state.assignment.candidates}
    assert cands["muse"].available == no_sec["muse"]
    assert cands["muse"].quota == QuotaReading(status="unavailable", reason="timeout")
    starts = [(c.role, c.allowed_skills) for c in al_sc.calls if not c.is_continue]
    assert all(c.agent.agent != "muse" for c in al_sc.calls)
    assert ("orchestrator", ("s0",)) in starts and ("coder", ("s1", "s2")) in starts
    assert sum(1 for role, sk in starts if role == "reviewer" and sk == ()) == 2

    all_skills = dict.fromkeys(("orchestrator", "coder", "reviewer"))
    two_capable = {
        n: i.model_copy(update={"session_skills": n in ("claude", "codex")})
        for n, i in AGENTS_WITHOUT_SKILLS.items()
    }
    fail_cases = [
        (role, AGENTS_WITHOUT_SKILLS, all_skills | {role: sk}, r"session_skills.*agent-layer")
        for role, sk in (("orchestrator", []), ("coder", ["s1"]), ("reviewer", []))
    ] + [("pool", two_capable, {"orchestrator": None}, r"antigravity: missing.*muse: missing")]
    for name, agents, allowed_skills, pattern in fail_cases:
        al_f = fake_al(project_skills=("s1",), available_agents=agents)
        with coding_engine(tmp_path / f"f-{name}", al_f) as eng:
            raw = base_input(repo, config={"allowed_skills": allowed_skills})
            start_error(eng, "code", raw, pattern)
        assert not al_f.calls

    null_repo = _init_worktree(tmp_path, "skills-null", gitignore_path=None)
    al_null = fake_al(available_agents=AGENTS_WITHOUT_SKILLS)
    with coding_engine(tmp_path / "null", al_null) as eng:
        raw = base_input(null_repo, config={"allowed_skills": all_skills})
        assert eng.run(eng.start("code", raw).job_id).phase == "completed"
    assert al_null.calls and all(c.allowed_skills is None for c in al_null.calls)


def test_mid_run_reviewer_quota_block_hands_off_findings(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "fallback")
    heads: list[str] = []
    seen_prior: list[tuple[str, list[str]]] = []

    def quota(_wd: Path | None) -> QuotaSnapshot:
        muse = (True, None) if len(heads) > 1 else (False, 0.8)
        return quota_snap(claude=(False, 0.2), antigravity=(False, 0.3), muse=muse)

    def on_review(ctx: FakeTurnContext) -> dict[str, Any]:
        pids = list(cast(list[str], ctx.active_turn.context.get("open_finding_ids", [])))
        seen_prior.append((ctx.agent.agent, pids))
        findings = ["fix edge"] if len(heads) == 1 and ctx.agent.agent == "muse" else []
        return {"summary": "ok", "blocking_findings": findings}

    al = fake_al(
        difficulty="medium",
        commit_file="a.py",
        heads=heads,
        submit_code_review=on_review,
        quota=quota,
    )
    with coding_job(tmp_path, "code", base_input(repo), al) as (eng, jid):
        st = eng.run(jid)
        reloaded = CodeState.model_validate(cast(dict[str, Any], st.state))
        assert st.phase == "completed" and reloaded.assignment is not None
        assert [r.profile for r in reloaded.assignment.reviewers] == ["opus_high", "neon_high"]
        assert any(agent == "antigravity" and pids for agent, pids in seen_prior)
        assert job_warnings(eng, jid, "reviewer_reassigned")
    assert [c.agent.agent for c in al.calls if c.role == "reviewer"].count("muse") == 1


@pytest.mark.parametrize(
    ("difficulty", "failed_agent", "quota", "expected_reviewers"),
    [
        pytest.param(
            "medium",
            "claude",
            quota_snap(claude=(False, 0.2), antigravity=(False, 0.3), muse=(False, 0.8)),
            ("muse", "neon_high"),
            id="replace-and-retry",
        ),
        pytest.param(
            "high",
            "muse",
            quota_snap(claude=(False, 0.6), muse=(False, 0.2)),
            ("astra_medium", "neon_high"),
            id="drop-to-two",
        ),
        pytest.param(
            "medium",
            "claude",
            quota_snap(claude=(False, 0.2), antigravity=(True, None), muse=(False, 0.3)),
            None,
            id="fail-below-two",
        ),
    ],
)
def test_runtime_reviewer_failure_recovery(
    tmp_path: Path,
    difficulty: str,
    failed_agent: str,
    quota: QuotaSnapshot,
    expected_reviewers: tuple[str, ...] | None,
) -> None:
    repo = _init_worktree(tmp_path, "reviewer-failure")
    al = fake_al(difficulty=difficulty, failed_reviewer=failed_agent, quota=quota)
    with coding_engine(tmp_path, al) as eng:
        if expected_reviewers is None:
            run_error(eng, "code", base_input(repo), TurnFailedError, "API error 429")
            return
        done = eng.run(eng.start("code", base_input(repo)).job_id)
    state = CodeState.model_validate(done.state)
    assert done.phase == "completed" and state.assignment is not None
    assert tuple(r.profile for r in state.assignment.reviewers) == expected_reviewers
    assert sorted(r.reviewer for r in state.code_reviews) == sorted(expected_reviewers)
    assert [f.agent.agent for f in state.review_failures] == [failed_agent]
    assert state.revisions[0].review_rounds == 1
    actual = sorted(c.agent.agent for c in al.calls if c.role == "reviewer")
    assert actual == sorted([failed_agent, *(r.agent.agent for r in state.assignment.reviewers)])


@pytest.mark.parametrize(
    ("before", "after", "review_failure", "manual", "expected"),
    [
        ((), (), None, False, "fable_high"),
        (("fable_high",), (), None, False, "fable_high"),
        ((), ("fable_high",), None, False, "astra_high"),
        ((), (), "claude", False, "astra_high"),
        ((), ("astra_high",), "claude", False, "neon_high"),
        ((), ("fable_high", "astra_high", "neon_high"), None, False, "No usable simplifier"),
        ((), ("fable_high",), None, True, "is quota-blocked"),
    ],
)
def test_simplify_gate_rechecks_simplifier(
    tmp_path: Path,
    before: tuple[str, ...],
    after: tuple[str, ...],
    review_failure: str | None,
    manual: bool,
    expected: str,
) -> None:
    repo = _init_worktree(tmp_path, "simplifier-recheck")

    def quota(_wd: Path | None) -> QuotaSnapshot:
        names = after if (repo / "f.py").exists() else before
        specs = [AgentProfiles().entry(n)[1] for n in names]
        blocked = {s.agent: {str(s.model): QuotaReading(blocked=True)} for s in specs}
        return quota_snap(claude=(False, 0.2)).model_copy(update={"by_model": blocked})

    al = fake_al(failed_reviewer=review_failure, quota=quota)
    job = base_input(repo, config={"simplify_min_lines": 0})
    if manual:
        job["manual_setup"] = manual_setup_payload(
            assessment=MANUAL_LOW, simplifier=AgentProfiles().fable_high.model_dump()
        )
    with coding_job(tmp_path, "code", job, al) as (eng, jid):
        with pytest.raises(ValueError, match=expected) if " " in expected else nullcontext():
            eng.run(jid)
        warnings = job_warnings(eng, jid, "simplifier_reassigned")
    coder_after = [c.agent for c in al.calls if c.role == "coder"][1:]
    assert coder_after == ([] if " " in expected else [AgentProfiles().entry(expected)[1]])
    want_warn = bool(before or after or review_failure) and " " not in expected
    assert bool(warnings) is want_warn


def test_explicit_resume_retries_failed_reviewers(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "resume-failed-reviewers")
    restored = False
    quota = quota_snap(claude=(False, 0.3), antigravity=(False, 0.2), muse=(False, 1.5))

    def on_review(ctx: FakeTurnContext) -> FakeTurnOutcome | dict[str, Any]:
        if ctx.agent.agent != "antigravity" and not restored:
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error=f"{ctx.agent.agent} credentials expired",
            )
        return {"summary": "ok"}

    al = fake_al(difficulty="medium", submit_code_review=on_review, quota=quota)
    with coding_job(tmp_path, "code", base_input(repo), al) as (eng, jid):
        for _ in range(2):
            with pytest.raises(TurnFailedError, match="muse credentials expired"):
                eng.run(jid)
        eng.resume(jid)
        with pytest.raises(TurnFailedError, match="claude credentials expired"):
            eng.run(jid)
        restored = True
        eng.resume(jid)
        done = eng.run(jid)
    state = CodeState.model_validate(done.state)
    assert done.phase == "completed" and state.assignment is not None
    assert [r.profile for r in state.assignment.reviewers] == ["neon_high", "opus_high"]
    assert [f.agent.agent for f in state.review_failures] == ["claude", "muse", "muse", "claude"]
    assert state.reviewer_session("opus_high") == "reviewer:opus_high:retry-2"
    rev_agents = [c.agent.agent for c in al.calls if c.role == "reviewer"]
    assert sorted(rev_agents[:2]) == ["antigravity", "claude"]
    assert rev_agents[2:] == ["muse", "muse", "claude", "claude"]


@pytest.mark.parametrize(
    ("name", "lines", "deleted", "review_lines", "summaries"),
    [
        ("small", 50, 120, 0, ["`1 file, +50 / -120` (50 added vs >50) · skipped"]),
        ("noop", 51, 0, 0, ["`1 file, +51 / -0` (51 added vs >50) · → simplify", "unchanged"]),
        (
            "trim",
            30,
            0,
            30,
            ["`2 files, +60 / -0` (60 added vs >50) · → simplify", "`1 file, +1 / -30`"],
        ),
    ],
)
def test_simplify_pass_threshold_and_behavior(
    tmp_path: Path, name: str, lines: int, deleted: int, review_lines: int, summaries: list[str]
) -> None:
    repo = _init_worktree(tmp_path, name, gitignore_path=None)
    if deleted:
        _commit(repo, "feat.py", "old\n" * deleted, "baseline")
    lock, rev_heads, simp_agents, pre_head = threading.Lock(), [], [], ""

    def _on_commit(ctx: FakeTurnContext) -> None:
        nonlocal pre_head
        if ctx.active_turn.context["require_new_commit"]:
            body = "".join(f"x_{i} = {i}\n" for i in range(lines))
            pre_head = _commit(repo, "feat.py", body, "impl")
        else:
            simp_agents.append(ctx.agent)
            if name == "trim":
                _commit(repo, "feat.py", "x = 1\n", "simplify")
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_review(ctx: FakeTurnContext) -> dict[str, Any]:
        with lock:
            rev_heads.append(_git(repo, "rev-parse", "HEAD"))
            if len(rev_heads) == 1:
                if name == "noop":
                    _git(repo, "switch", "--detach", "HEAD")
                if review_lines:
                    return {"summary": "expand", "blocking_findings": ["add"]}
        return {"summary": "clean"}

    def _on_addr(ctx: FakeTurnContext) -> dict[str, Any]:
        nonlocal pre_head
        body = "".join(f"y_{i} = {i}\n" for i in range(review_lines))
        pre_head = _commit(repo, "extra.py", body, "addr")
        return respond_all(ctx)

    al = fake_al(commit=_on_commit, submit_code_review=_on_review, submit_review_response=_on_addr)
    with coding_job(tmp_path, "code", base_input(repo), al) as (eng, jid):
        st = eng.run(jid)
        assert st.phase == "completed"
        if name == "noop":
            assert _git(repo, "branch", "--show-current") == "feat/task"
            assert job_warnings(eng, jid, "review_worktree_reattached")
        sd = cast(dict[str, Any], st.state)
        final_head = sd["revisions"][0]["head_sha"]
        assert sd["revisions"][0]["pre_simplify_sha"] == pre_head
        assert rev_heads[-1] == pre_head
        assigned = AgentSpec.model_validate(sd["assignment"]["simplifier"])
        assert assigned in (AgentProfiles().fable_high, AgentProfiles().astra_high)
        assert all(a == assigned for a in simp_agents)
        stats = CodingWorkflowStats.model_validate(eng.stats()[0].workflow_stats)
        assert stats.simplifier_model == assigned.model
        d = node_summaries(eng, jid)
        assert [s.summary for s in (*d["simplify_gate"], *d.get("simplify_pass", []))] == summaries
    assert len(simp_agents) == len(summaries) - 1
    assert (final_head != pre_head) is (name == "trim")
    if name == "small":
        assert stats.post_simplify_diff is None and stats.commit_count == 1
        assert (
            stats.pre_simplify_diff == stats.final_diff == DiffStats(files=1, added=50, deleted=120)
        )
    elif name == "noop":
        assert stats.post_simplify_diff == stats.pre_simplify_diff
    else:
        assert stats.pre_simplify_diff == DiffStats(files=2, added=60, deleted=0)
        assert (
            stats.post_simplify_diff == stats.final_diff == DiffStats(files=2, added=31, deleted=0)
        )
        assert (stats.commit_count, stats.stage1_review_rounds) == (3, 2)
        assert (stats.stage1_findings.blocking, stats.stage1_findings.fixed) == (1, 1)


def test_manual_setup_runs_exact_team_without_coordination_or_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "STEW_ENGINE_CODING_ORCHESTRATOR", '{"agent": "muse", "model": "muse-wonder-1.0"}'
    )
    repo, _ = _init_repo_with_origin(tmp_path, "manual-ship")
    gh = install_fake_gh(
        tmp_path / "gh-manual", monkeypatch, gh_pr_state(55, headRefName="feat/manual-job")
    )
    simplifier = {"agent": "antigravity", "model": "gemini-4-carbon-high"}
    manual, quota = manual_setup_payload(simplifier=simplifier), quota_snap(muse=(True, None))
    al = fake_al(gh=gh, project_skills=("s0", "s1"), quota=lambda _wd: quota)
    with coding_engine(tmp_path, al) as eng:
        cfg = {
            "allow_unattended_merge": True,
            "simplify_min_lines": 0,
            "allowed_skills": {"orchestrator": ["s0"], "coder": ["s1"], "reviewer": []},
        }
        jid = eng.start("code-and-ship", base_input(repo, manual_setup=manual, config=cfg)).job_id
        with pytest.raises(ValueError, match=r"reviewers\[1\]: .*quota-blocked"):
            eng.run(jid)
        assert not al.calls and not (repo / ".agent-layer/worktrees").exists()
        quota = QuotaSnapshot()
        eng.resume(jid)
        assert eng.run(jid).phase == "completed"
        sums = node_summaries(eng, jid)
        assert "coordinate" not in sums and "assign_agents" not in sums
        prefix = "Manual · `medium` · `feat/manual-job` · Orchestrator: opus"
        assert (sums["resolve_setup"][0].summary or "").startswith(prefix)

    def starts(role: str) -> set[tuple[str | None, AgentSpec, tuple[str, ...] | None]]:
        return {
            (c.expects_tool, c.agent, c.allowed_skills)
            for c in al.calls
            if c.role == role and not c.is_continue
        }

    assert starts("orchestrator") == {
        ("submit_gate_decision", AgentSpec.model_validate(manual["orchestrator"]), ("s0",))
    }
    assert {(a, s) for _, a, s in starts("coder")} == {
        (AgentSpec.model_validate(manual["coder"]), ("s1",)),
        (AgentSpec.model_validate(simplifier), ("s1",)),
    }
    assert {(a, s) for _, a, s in starts("reviewer")} == {
        (AgentSpec.model_validate(r), ()) for r in manual["reviewers"]
    }


def test_manual_team_branch_changes_and_reviewer_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _init_worktree(tmp_path, "manual-code", gitignore_path=None)
    reviewed_by, quota_calls = [], 0
    heads: list[str] = []

    def _code_quota(_wd: Path | None) -> QuotaSnapshot:
        nonlocal quota_calls
        quota_calls += 1
        return quota_snap(muse=(True, None)) if heads else QuotaSnapshot()

    def _on_review(ctx: FakeTurnContext) -> FakeTurnOutcome | dict[str, Any]:
        reviewed_by.append(ctx.agent.agent)
        if reviewed_by.count("muse") == 1 and ctx.agent.agent == "muse":
            return FakeTurnOutcome(state="failed", error="provider 503")
        return {"summary": "ok"}

    al_code = fake_al(heads=heads, submit_code_review=_on_review, quota=_code_quota)
    with coding_engine(tmp_path, al_code) as eng:
        mismatched = base_input(wt, manual_setup=manual_setup_payload())
        start_error(eng, "code", mismatched, "conflicts with linked worktree branch 'feat/task'")
        assert not al_code.calls and quota_calls == 0

        assessment = {**manual_setup_payload()["assessment"], "branch_name": "feat/task"}
        raw2 = base_input(
            wt,
            manual_setup=manual_setup_payload(assessment=assessment),
            config={"simplify_min_lines": 0},
        )
        jid2 = eng.start("code", raw2).job_id
        real_should_create, switched = worktree.should_create_worktree, False

        def _switch_before_prepare(path: Path, base_branch: str | None) -> bool:
            nonlocal switched
            res = real_should_create(path, base_branch)
            if quota_calls == 1 and not switched:
                switched = True
                _git(wt, "checkout", "-b", "feat/switched")
            return res

        with (
            monkeypatch.context() as patch,
            pytest.raises(
                ValueError, match="conflicts with linked worktree branch 'feat/switched'"
            ),
        ):
            patch.setattr(worktree, "should_create_worktree", _switch_before_prepare)
            eng.run(jid2)
        assert not al_code.calls
        _git(wt, "checkout", "feat/task")
        eng.resume(jid2)
        with pytest.raises(TurnFailedError, match="provider 503"):
            eng.run(jid2)
        eng.resume(jid2)
        done = eng.run(jid2)
        sums2 = node_summaries(eng, jid2)
        assert done.phase == "completed" and "simplify_pass" not in sums2
        assert "Simplify: off" in (sums2["resolve_setup"][0].summary or "")
        expected_gate = NodeSummary(summary="`1 file, +1 / -0` · skipped (no simplifier assigned)")
        assert sums2["simplify_gate"] == [expected_gate]
        state = CodeState.model_validate(done.state)
        assert state.assignment and not state.review_failures
        assert [r.agent.agent for r in state.assignment.reviewers] == ["antigravity", "muse"]
    assert sorted(reviewed_by) == ["antigravity", "muse", "muse"]


@pytest.mark.parametrize("workflow", ["code", "cleanup-task"])
def test_coding_wait_gatekeeper_reviews_questions_and_html_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: str
) -> None:
    repo = _init_worktree(tmp_path, "gk", gitignore_path=None)
    cleanup = workflow == "cleanup-task"
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(15)) if cleanup else None
    if cleanup:
        policy = tmp_path / "coding-policies.toml"
        monkeypatch.setenv("STEW_ENGINE_CODING_POLICY_FILE", str(policy))
        policy.write_text(
            "[defaults]\nallow_unattended_merge = true\n"
            "[repos.gk-main]\nrequire_human_code_review = true\nallow_unattended_merge = false\n"
        )
    preview = repo / ".agent-layer/working/preview.html"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text("<h1>Before / After</h1>", encoding="utf-8")
    _commit(repo, ".gitignore", ".agent-layer/\n", "ignore working")
    requests: Iterator[tuple[str, dict[str, Any]]] = iter(
        [
            ("request_human_input", {"questions": [{"prompt": "Pick a layout?"}]}),
            (
                "request_human_html_review",
                {"question": "Check mobile layout", "page": {"type": "file", "path": str(preview)}},
            ),
        ]
    )
    default = coding_handler()

    def ask(ctx: FakeTurnContext) -> None:
        request = next(requests, None)
        if request is None:
            default(ctx)
        else:
            tool, payload = request
            assert not ctx.call_tool(tool, payload).is_error

    pr_questions = iter([{"questions": [{"prompt": "Apply to old jobs?"}]}])

    def resolve(ctx: FakeTurnContext) -> dict[str, Any] | None:
        if (question := next(pr_questions, None)) is not None:
            assert not ctx.call_tool("request_human_input", question).is_error
            return None
        return {"responses": []}

    al = fake_al(
        gh=gh, commit=ask, submit_wait_review={"approved": True}, submit_pr_resolution=resolve
    )
    job_input = base_input(repo, config=None if cleanup else {"simplify_min_lines": 0})
    with coding_job(tmp_path, workflow, job_input, al) as (eng, jid):
        replies: list[dict[str, Any]] = [
            {"answers": [{"text": "Compact"}]},
            {"approved": True, "summary": "Drop subtitle."},
        ]
        for i, reply in enumerate(replies, 1):
            paused = eng.run(jid)
            reviews = [c for c in al.calls if c.expects_tool == "submit_wait_review"]
            assert paused.phase == "waiting" and len(reviews) == i
            coder = [c.agent.agent for c in al.calls if c.expects_check == "commit"][-1]
            review = reviews[-1]
            assert review.agent.agent in ("codex", "antigravity") and review.agent.agent != coder
            eng.reply(jid, paused.pending_waits[0].wait_id, reply)
        if cleanup:
            w = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
            eng.reply(jid, w.wait_id, {"approved": True}, version=w.wait.version)
            pending = eng.run(jid)
            assert CodingWorkflowStats.model_validate(pending.workflow_stats).stop_reason is None
            reply_choice(eng, jid, expect_wait(pending, "ask_pr_decision"), "fix", text="Use 5m.")
            follow_up = expect_wait(eng.run(jid), "resolve_pr_feedback", waits.QuestionsWait)
            eng.reply(jid, follow_up.wait_id, {"answers": [{"text": "New jobs only."}]})
            reply_choice(eng, jid, expect_wait(eng.run(jid), "ask_pr_decision"), "stop")
        done = eng.run(jid)
        assert done.phase == "completed"
        if cleanup:
            reason = CodingWorkflowStats.model_validate(done.workflow_stats).stop_reason
            assert reason and "PR #15 (https://example.test/pr/15) left open" in reason
    first, second, *later = (c.prompt for c in al.calls if c.expects_tool == "submit_wait_review")
    assert "opportunistic cleanup" not in first
    assert "Earlier human waits" not in first
    assert (
        "If the task and available evidence already support a clear choice, "
        "send it back for the agent to decide independently."
    ) in first
    assert "Pick a layout?" in first and "Task:\n" in first
    assert "Do not edit, create, or delete any files in the repository." in first
    assert "Do not inspect repository files" not in first
    assert all(
        f'"{f}"' not in first for f in ("links", "stats", "meta", "details", "is_escalation")
    )
    assert all(s in second for s in (str(preview), "Check mobile layout", '"page"', '"path"'))
    assert second.index("Request (JSON):") < second.index("Earlier human waits")
    assert all(s in second for s in ("Pick a layout?", "Answer: Compact"))
    if cleanup:
        (third,) = later
        assert all(s in third for s in ("[ask_pr_decision]", "Note: Use 5m.", "Drop subtitle."))
        assert "[human_code_review]" not in third
    waits_tokens = ("Answer: Compact", str(preview), "Drop subtitle.", '"approved": true')
    rev_prompts = [c.prompt for c in al.calls if c.expects_tool == "submit_code_review"]
    assert rev_prompts and all(all(t in p for t in waits_tokens) for p in rev_prompts)
    if not cleanup:
        (simp,) = [
            c.prompt
            for c in al.calls
            if c.expects_check == "commit" and c.prompt.startswith("Your task is to simplify")
        ]
        assert all(t in simp for t in (*waits_tokens, "supersede conflicting"))


def test_task_check_requires_stop_summary() -> None:
    with pytest.raises(ValidationError, match="summary is required"):
        TaskCheck(proceed=False)
    assert TaskCheck(proceed=True).summary is None


@pytest.mark.parametrize(("diff", "expect_check"), [("medium", False), ("high", True)])
def test_task_check_continues_assessment(tmp_path: Path, diff: str, expect_check: bool) -> None:
    repo = _init_worktree(tmp_path)
    al = fake_al(difficulty=diff)
    with coding_job(tmp_path, "code", base_input(repo), al) as (eng, jid):
        assert eng.run(jid).phase == "completed"
        assert not al.synced_workdirs
        checks = [c for c in al.calls if c.expects_tool == "submit_task_check"]
        assert bool(checks) is expect_check
        if expect_check:
            coord = next(c for c in al.calls if c.expects_tool == "submit_assessment")
            assert checks[0].is_continue and checks[0].handle == coord.handle
            assert "at least two of the following" in checks[0].prompt


@pytest.mark.parametrize(("choice", "expect_impl"), [("stop", False), ("proceed", True)])
def test_task_check_override(tmp_path: Path, choice: str, expect_impl: bool) -> None:
    summary = "Task bundles two unrelated changes; split it."
    repo, _ = _init_repo_with_origin(tmp_path, f"tc-{choice}")
    al = fake_al(difficulty="high", submit_task_check={"proceed": False, "summary": summary})
    with coding_job(tmp_path, "code", base_input(repo), al) as (eng, jid):
        paused = eng.run(jid)
        w = expect_wait(paused, "confirm_task_check", escalation=True)
        [preflight] = al.synced_workdirs
        assert not preflight.exists() and paused.diff is None
        assert paused.target_path == str(repo) and eng.store.get_job(jid).lock_path is None
        assert cast(dict[str, Any], paused.state).get("worktree") is None
        assert isinstance(w.wait, waits.QuestionsWait)
        assert w.wait.badge == waits.WaitBadge(label="Task Check", tone="warning")
        assert w.wait.context and summary in w.wait.context
        assert "stop this job and start over" in w.wait.context.lower()
        assert [o.id for o in w.wait.questions[0].options] == ["stop", "proceed"]
        reply_choice(eng, jid, w, choice)
        done = eng.run(jid)
        assert done.phase == "completed"
        assert not preflight.exists()
        assert (cast(dict[str, Any], done.state).get("worktree") is not None) is expect_impl
        stats = CodingWorkflowStats.model_validate(done.workflow_stats)
        assert stats.stop_reason == (None if expect_impl else f"stopped by task check: {summary}")
        assert any(c.expects_check == "commit" for c in al.calls) is expect_impl


def test_cleanup_pending_ci_preserves_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = base_input(_init_worktree(tmp_path), config={"readiness_timeout_seconds": 0})
    thread = gh_thread(gh_tcomment(101, "fix guard"))
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(7, review_threads=[thread]))

    def resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        _commit(ctx.workdir, "guard.py", "x = 1\n", "fix guard")
        gh.update(pending_views=100)
        return {"responses": [pr_resp("thread-101")]}

    al = fake_al(
        gh=gh, gates=[("request_human_approval", "Review risk.")], submit_pr_resolution=resolve
    )
    with coding_job(tmp_path, "cleanup-task", raw, al) as (eng, jid):
        w = expect_wait(eng.run(jid), "ask_pr_decision", escalation=True)
        assert "Review risk." in (w.wait.context or "")


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("check", "stopped by task check: too broad"),
        ("review", "blocking findings: loses data"),
        ("ci", "PR #7 (https://example.test/pr/7) left open, CI still pending"),
    ],
)
def test_cleanup_task_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, reason: str
) -> None:
    repo = _init_repo_with_origin(tmp_path)[0] if case == "check" else _init_worktree(tmp_path)
    gh = None
    if case == "check":
        al = fake_al(
            difficulty="high", submit_task_check={"proceed": False, "summary": "too broad"}
        )
    elif case == "review":
        al = fake_al(submit_code_review={"summary": "review", "blocking_findings": ["loses data"]})
    else:
        gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(7, pending_views=100))
        al = fake_al(gh=gh)
    raw = base_input(repo, config={"max_code_review_rounds": 1, "readiness_timeout_seconds": 0})
    with coding_job(tmp_path, "cleanup-task", raw, al) as (eng, jid):
        done = eng.run(jid)
    if case == "check":
        [preflight] = al.synced_workdirs
        assert not preflight.exists() and done.target_path == str(repo)
    assert done.phase == "completed" and (gh is None or gh.read()["state"] == "OPEN")
    stats = CodingWorkflowStats.model_validate(done.workflow_stats)
    assert stats.stop_reason and reason in stats.stop_reason
    assert stats.pr_number == (7 if case == "ci" else None)
    result = ChildResult(job_id=jid, phase="completed", workflow_stats=done.workflow_stats)
    outcome = CleanupOutcome.from_result(CleanupItem(id="1", title="Trim", task="Trim it"), result)
    wave = CleanupWave(cycle=1, phase=CleanupPhase.INTERFACES, outcomes=(outcome,))
    parent = CleanupState.model_validate(
        {
            "input": {"checkout": repo},
            "base_sha": "abc1234",
            "pending_waves": [[{"id": "2", "title": "Next", "task": "Next task"}]],
            "waves": [wave],
        }
    )
    assert stats.stop_reason in update_waves_prompt(parent)
    if case == "ci":
        assert (merged_prs([outcome]).body or "").count("PR #7") == 1


OPUS_HIGH = {"agent": "claude", "model": "opus", "reasoning_effort": "high"}


# In a plan, "|" separates waves, "m" merges a PR, "b" stops at task check.
# Updates list remaining waves of IDs ("|" separates waves, "*" edits title/task, "" drops all).
# Expected waves are the phase initial and merged PR count across all cycles.
@pytest.mark.parametrize(
    ("config", "plans", "updates", "expected_audits", "expected"),
    [
        (
            {"simplify_min_lines": 7},
            ["mb|m|m", "m|m", "m", "m"],
            ["4*|3", "3", ""],
            2,
            "i1 i1 i1 c1 i1 c1",
        ),
        ({"orchestrator": OPUS_HIGH}, ["m", "m", ""], [], 2, "i1 c1"),
        ({}, ["", ""], [], 1, ""),
        ({}, ["", "m", "b"], [], 2, "c1 i0"),
        ({}, ["b|m", "", ""], ["2"], 2, "i0 i1"),
    ],
    ids=["two-cycles-full", "cycle2-clean", "clean", "cycle2-stalled", "wave1-stalled"],
)
def test_cleanup_phases(
    tmp_path: Path,
    config: dict[str, Any],
    plans: list[str],
    updates: list[str],
    expected_audits: int,
    expected: str,
) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)
    inputs = {"checkout": repo, "base_branch": "main", "config": config}
    plan_iter, update_iter = iter(enumerate(plans, 1)), iter(updates)
    reports: list[Path] = []
    prompts: list[str] = []
    update_prompts: list[str] = []

    def child(state: CodeAndShipState, _job: JobInfo) -> dict[str, Any]:
        assert state.input.model_dump(exclude={"task", "title"}, exclude_none=True) == inputs
        name = state.input.title
        assert name is not None
        if name.startswith("b"):
            return {"task_check": TaskCheck(proceed=False, summary=f"{name} is too broad")}
        sha = _commit(repo, name, name, name)
        _git(repo, "push")
        merge = MergeResult(status="merged", pr_number=7, head_sha=sha)
        return {"pr": PullRequest(number=7, attempts=(PrAttempt(head_sha=sha, merge=merge),))}

    def agent(ctx: FakeTurnContext) -> None:
        tool = ctx.active_turn.expects_tool
        assert tool is not None
        payload: dict[str, Any] = {"summary": "Reviewed the repository."}
        if tool != "submit_wait_review":
            assert not _git(ctx.workdir, "status", "--porcelain")
            assert not _git(ctx.workdir, "branch", "--show-current")
            assert _git(ctx.workdir, "rev-parse", "HEAD") == _git(repo, "rev-parse", "main")
        if tool == "submit_wait_review":
            assert "cleanup tasks" in ctx.prompt
            payload = {"approved": True}
        elif tool == "submit_interface_audit":
            assert "# interface-audit" in ctx.prompt and "name: interface-audit" not in ctx.prompt
            assert "# Interface Audit Report Structure" in ctx.prompt
            assert ("# Interface Audit Update Workflow" in ctx.prompt) is bool(reports)
            report = Path(str(ctx.active_turn.context["report_path"]))
            assert (f"--update {report}`" in ctx.prompt) is bool(reports)
            if reports:
                assert report.read_text() == reports[-1].read_text()
                assert "Update the audit report" in ctx.call_tool(tool, payload).text
            else:
                assert "Write the audit report" in ctx.call_tool(tool, payload).text
            reports.append(report)
            report.write_text(f"audit-{len(reports)}")
            scratch = ctx.workdir / "scratch"
            scratch.write_text("left by an agent")
            assert "uncommitted changes" in ctx.call_tool(tool, payload).text
            scratch.unlink()
        elif tool == "submit_cleanup_plan" and not any(
            c.role == "wait_gatekeeper" for c in al.calls
        ):
            prompts.append(ctx.prompt)
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "Drop the shim?"}]})
            return
        elif tool == "submit_cleanup_plan":
            if not ctx.is_continue:
                prompts.append(ctx.prompt)
            phase_num, raw_plan = next(plan_iter)
            if phase_num % 2:
                assert f"Read the interface audit at `{reports[-1]}`" in prompts[-1]
            else:
                assert "Find anything in this repository that is unused" in prompts[-1]
            waves_payload: list[list[dict[str, Any]]] = []
            seq = 0
            for raw_wave in raw_plan.split("|") if raw_plan else []:
                wave_items: list[dict[str, Any]] = []
                for kind in raw_wave:
                    seq += 1
                    wave_items.append(
                        {"id": str(seq), "title": f"{kind}{phase_num}_{seq}", "task": "Simplify"}
                    )
                waves_payload.append(wave_items)
            payload["waves"] = waves_payload
            for name in ("README.md", "scratch"):  # The next wave must not see these
                (ctx.workdir / name).write_text("left by an agent")
        else:
            assert tool == "submit_wave_update" and ctx.is_continue
            update_prompts.append(ctx.prompt)
            # Rejects unknown, duplicate, and empty-wave submissions.
            raw_ids = ctx.active_turn.context["remaining_ids"]
            assert isinstance(raw_ids, list) and raw_ids
            first_id = str(raw_ids[0])
            for bad_waves, err in (
                ([[{"id": "999"}]], "Unknown task id"),
                ([[{"id": first_id}, {"id": first_id}]], "Duplicate task id"),
                ([[]], "must contain at least one task"),
            ):
                bad = ctx.call_tool(tool, {"summary": "Bad", "waves": bad_waves})
                assert bad.is_error and err in bad.text
            keep = next(update_iter)
            payload["waves"] = [
                [
                    {"id": tok[:-1], "title": "m1_4_updated", "task": "Trim remaining part only"}
                    if tok.endswith("*")
                    else {"id": tok}
                    for tok in raw_wave.split(",")
                ]
                for raw_wave in (keep.split("|") if keep else [])
            ]
        result = ctx.call_tool(tool, payload)
        assert not result.is_error, result.text

    graph: Graph[CodeAndShipState] = Graph()
    graph.step("work", child).entry("work").edge("work", END)
    stub = Workflow("cleanup-task", CodeInput, CodeAndShipState, graph, stats=coding_stats)

    def spawn(job_id: UUID) -> Mock:
        sup.engine.run(job_id)
        return Mock(**{"poll.return_value": 0})

    al = fake_al(agent)
    sup = Supervisor(
        tmp_path / "st",
        max_runners=1,
        poll_interval_seconds=60,
        agent_layer=al,
        workflows={**WORKFLOWS, stub.name: stub},
        spawner=spawn,
    )
    try:
        status = sup.create_job("cleanup", inputs)
        jid, wait = status.job_id, expect_wait(status, "plan_interfaces")
        sup.reply(jid, wait.wait_id, {"answers": [{"text": "Yes"}]})
        for _ in range(24):
            sup.poll_once()
        assert sup.inspect(jid).phase == "completed", sup.inspect(jid).last_error
        assert len(reports) == expected_audits and len(prompts) == len(plans)
        assert len(update_prompts) == len(updates)
        if plans[0] == "mb|m|m":
            assert "[1] m1_1 — merged (PR #7)" in update_prompts[0]
            assert "[2] b1_2 — stopped by task check: b1_2 is too broad" in update_prompts[0]
            assert "Inspect what changed in" in update_prompts[0]
            assert "Wave 1:" in update_prompts[0] and "Wave 2:" in update_prompts[0]
            assert "Wave 1:" in update_prompts[1]
            # Condense and cycle-2 interfaces both see earlier stopped/abandoned tasks.
            assert "- b1_2 — stopped by task check: b1_2 is too broad" in prompts[1]
            assert "- b1_2 — stopped by task check: b1_2 is too broad" in prompts[2]
        if plans[0] == "b|m":
            assert "No changes landed on the base branch" in update_prompts[0]
        recorded = node_summaries(sup.engine, jid)
        waves = CleanupState.model_validate(sup.engine.read_checkpoint_state(jid)).waves
        assert " ".join(f"{w.phase[0]}{len(w.merged)}" for w in waves) == expected
        if plans[0] == "mb|m|m":
            # Reordered item 4 got its edited title/task; item 3 stayed exact.
            assert waves[1].outcomes[0].item.id == "4"
            assert waves[1].outcomes[0].item.title == "m1_4_updated"
            assert waves[1].outcomes[0].item.task == "Trim remaining part only"
            assert waves[2].outcomes[0].item.id == "3"
            assert waves[2].outcomes[0].item.task == "Simplify"

            def groups(node: str):
                waves = next(s.groups for s in recorded[node] if s.groups)
                return [(w.label, [(i.id, i.title, i.body) for i in w.items]) for w in waves]

            assert groups("plan_interfaces") == [
                ("Wave 1 · 2 jobs", [("1", "m1_1", "Simplify"), ("2", "b1_2", "Simplify")]),
                ("Wave 2 · 1 job", [("3", "m1_3", "Simplify")]),
                ("Wave 3 · 1 job", [("4", "m1_4", "Simplify")]),
            ]
            assert groups("update_waves") == [
                ("Wave 2 · 1 job", [("4", "m1_4_updated", "Trim remaining part only")]),
                ("Wave 3 · 1 job", [("3", "m1_3", "Simplify")]),
            ]
        outcomes = [o for w in waves for o in w.outcomes]
        stopped = [o for o in outcomes if not o.pr_merged]
        for o in stopped:
            assert o.stop_reason == f"stopped by task check: {o.item.title} is too broad"
        assert {o.job_id for o in outcomes} == {
            j.job_id for j in sup.list_jobs() if j.parent_job_id == jid
        }
        assert not any(r.is_triage_follow_up or r.triage_follow_up_ids for r in sup.engine.stats())
        if chosen := config.get("orchestrator"):
            planners = [c for c in al.calls if c.role != "wait_gatekeeper"]
            assert all(c.agent == AgentSpec.model_validate(chosen) for c in planners)
        skills = {c.role: c.allowed_skills for c in al.calls if not c.is_continue}
        assert skills["cleanup_planner"] == ()
        assert skills["interface_auditor"] == ()
        # One continue for the human reply plus one per `update_waves` turn.
        assert sum(c.is_continue for c in al.calls) == 1 + len(updates)
        merged = [o.item.title for o in outcomes if o.pr_merged]
        finish = recorded["finish"][0]
        assert (finish.body or "").count("PR #7") == len(merged)
        assert all(title in (finish.body or "") for title in merged)
        assert len(_git(repo, "worktree", "list").splitlines()) == 1
    finally:
        sup.stop()


def test_cleanup_requires_stats_from_completed_jobs() -> None:
    item = CleanupItem(id="1", title="Trim", task="Trim it")
    jid = uuid4()
    abandoned = CleanupOutcome.from_result(item, ChildResult(job_id=jid, phase="abandoned"))
    assert abandoned.phase == "abandoned" and not abandoned.pr_merged
    with pytest.raises(ValueError, match=f"{jid} .* completed without workflow stats"):
        CleanupOutcome.from_result(item, ChildResult(job_id=jid, phase="completed"))
