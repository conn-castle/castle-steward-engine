"""End-to-end tests for coding setup, review loop, simplify pass, human review, and routing."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from castle_steward_coding import (
    AgentProfiles,
    CodeAndShipState,
    CodeInput,
    CodeState,
    CodingSettings,
    RoleSkills,
    worktree,
)
from castle_steward_coding import code as coding_code
from castle_steward_coding import retrospective as coding_retrospective
from castle_steward_coding.git_ops import DiffStats
from castle_steward_coding.models import CodingWorkflowStats
from castle_steward_coding.tools import TaskCheck
from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    DispatchAgentOption,
    DispatchOptions,
    Engine,
    NodeSummary,
    QuotaReading,
    QuotaSnapshot,
    ReadinessOption,
    TurnFailedError,
    events,
    waits,
)
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeTurnContext,
    FakeTurnOutcome,
    fake_options,
)
from tests.coding_fakes import (
    AGENTS_WITH_SKILLS,
    AGENTS_WITHOUT_SKILLS,
    ASSESS_LOW,
    WORKFLOWS,
    base_input,
    coding_engine,
    ctx_doc,
    expect_wait,
    failing_reviewer,
    fake_al,
    fix_all,
    gate_tool,
    gh_pr_state,
    install_fake_gh,
    make_coding_handler,
    manual_setup_payload,
    node_summaries,
    quota_snap,
    reply_choice,
    run_error,
)
from tests.conftest import commit as _commit
from tests.conftest import fake_inspect, priced_agent
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo
from tests.conftest import init_repo_with_origin as _init_repo_with_origin
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")


def test_setup_filters_session_mcp_pricing_approvals_and_unignored_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    al = fake_al(
        lambda _c: None,
        available_agents={**AGENTS_WITH_SKILLS, "legacy": AvailableAgent(agent="legacy")},
        quota=QuotaSnapshot(by_agent={"muse": QuotaReading(blocked=True)}),
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        raw_legacy = base_input(repo, orchestrator=AgentSpec(agent="legacy"))
        run_error(eng, "code-and-ship", raw_legacy, ValueError, "session_mcp")
        unpriced = AgentSpec(agent="muse", model="muse-wonder-full-1.0")
        for profile in ("hydrogen_xhigh", "muse"):
            raw = base_input(repo, config={"routing": {"profiles": {profile: unpriced}}})
            run_error(eng, "code", raw, ValueError, r"muse/muse-wonder-full-1\.0.*estimated")
        with monkeypatch.context() as patch:
            bad_rater = (("extra", AgentSpec(agent="muse", model="openai/muse-wonder-1.0")),)
            patch.setattr(coding_retrospective, "RATERS", bad_rater)
            run_error(eng, "code-and-ship", base_input(repo), ValueError, "muse/openai/muse-wonder")

        approval_err = r'approvals.mode = "all".*mode = "yolo".*approvals.*config.toml.*al sync'
        trust = ReadinessOption(ready=False, reason="trust missing", fix="trust checkout")
        for mode, avail, error in (
            ("all", True, approval_err),
            ("yolo", True, "trust missing.*trust checkout"),
            ("yolo", False, "trust missing.*trust checkout"),
        ):
            opt = DispatchAgentOption(agent="codex", available=avail, linked_worktree_trust=trust)
            al.discovery = DispatchOptions(approvals_mode=mode, agents=(opt,))
            assert str(repo) in str(run_error(eng, "code", base_input(repo), ValueError, error))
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
    with Engine(state_dir=tmp_path / "st-un", agent_layer=al_un, workflows=WORKFLOWS) as eng:
        run_error(eng, "code-and-ship", base_input(unignored), ValueError, r"not gitignored")
    assert not (unignored / ".agent-layer").exists() and not al_un.calls
    assert _git(unignored, "status", "--porcelain") == ""


def test_clean_code_reviews_and_local_code_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, gitignore_path=".agent-layer/.gitignore", gitignore="/cache/\n")
    baseline = _git(repo, "rev-parse", "HEAD")
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(3))
    override_orch = AgentSpec(agent="claude", model="opus", reasoning_effort="high")
    review_ok = {"summary": "lgtm", "non_blocking_findings": ["code nit"]}
    al = fake_al(
        make_coding_handler(
            repo,
            gh=gh,
            difficulty="medium",
            commit_file="clean.py",
            overrides={
                "submit_code_review": lambda c: c.call_tool("submit_code_review", review_ok)
            },
        )
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        raw = base_input(repo, orchestrator=override_orch, config={"allow_unattended_merge": True})
        jid = eng.start("code-and-ship", raw).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        data = cast(dict[str, Any], st.state)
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

    code_repo = _init_worktree(tmp_path, "code", gitignore_path=None)
    heads: list[str] = []

    def _on_review(ctx: FakeTurnContext) -> None:
        clean = len(heads) >= 2
        expected = "missing guard — fixed" if clean else "## Previous blocking findings"
        assert (expected in ctx.prompt) is clean
        payload: dict[str, Any] = {"summary": "ok" if clean else "needs guard"}
        if not clean:
            payload["blocking_findings"] = ["missing guard"]
        ctx.call_tool("submit_code_review", payload)

    al_code = fake_al(
        make_coding_handler(code_repo, heads=heads, overrides={"submit_code_review": _on_review})
    )
    with Engine(state_dir=tmp_path / "st-code", agent_layer=al_code, workflows=WORKFLOWS) as eng:
        jid2 = eng.start("code", base_input(code_repo)).job_id
        st2 = eng.run(jid2)
        state = CodeState.model_validate(st2.state)
        assert st2.phase == "completed" and len(state.revisions) == 1
        assert state.revisions[0].head_sha == heads[-1] and len(state.code_reviews) == 4
        assert state.code_reviews_clean(head_sha=heads[-1])
        assert not (code_repo / ".agent-layer").exists()
        assert not any(c.expects_tool == "submit_gate_decision" for c in al_code.calls)
        rev_calls = [c for c in al_code.calls if c.role == "reviewer"]
        handles = {c.handle for c in rev_calls}
        assert len(handles) == 2
        assert all(
            [c.is_continue for c in rev_calls if c.handle == h] == [False, True] for h in handles
        )
        ws = CodingWorkflowStats.model_validate(eng.stats()[0].workflow_stats)
        assert (ws.pr_number, ws.pr_merged, ws.stage1_review_rounds) == (None, False, 2)
        assert (ws.stage1_findings.blocking, ws.stage1_findings.fixed) == (2, 2)


def test_bounded_code_review_escalations_retry_proceed_and_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r_esc = _init_worktree(tmp_path, "esc")
    gh = install_fake_gh(tmp_path / "gh-esc", monkeypatch, gh_pr_state(88))
    heads: list[str] = []
    gates = addr = 0

    def _on_commit(ctx: FakeTurnContext) -> None:
        if not ctx.active_turn.context["require_new_commit"]:
            assert "## Retry notes\n\nnote-1" in ctx.prompt
            assert (
                "## Final decisions (override conflicting retry notes)\n\nship tweak" in ctx.prompt
            )
            assert ctx.active_turn.context["baseline"] == heads[3]
        else:
            assert "note-1" not in ctx.prompt
            heads.append(_commit(r_esc, "a.py", f"v = {len(heads) + 1}\n", "impl"))
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_addr(ctx: FakeTurnContext) -> None:
        nonlocal addr
        addr += 1
        assert ("note-1" in ctx.prompt) is (addr == 1)
        assert ("ship tweak" in ctx.prompt and "note-1" not in ctx.prompt) is (addr == 3)
        heads.append(_commit(r_esc, "a.py", f"v = {len(heads) + 1}\n", f"addr {addr}"))
        assert not ctx.call_tool("submit_review_response", fix_all(ctx)).is_error

    def _on_resolve(ctx: FakeTurnContext) -> None:
        assert "note-1" not in ctx.prompt and heads[-1] in ctx.prompt
        heads.append(_commit(r_esc, "a.py", f"v = {len(heads) + 1}\n", "pr-fix"))
        assert not ctx.call_tool("submit_pr_resolution", {"responses": []}).is_error

    def _on_review(ctx: FakeTurnContext) -> None:
        if len(heads) == 2:
            assert "## Human instructions\n\nnote-1" in ctx.prompt
        else:
            assert all(s not in ctx.prompt for s in ("note-1", "ship tweak"))
        finding = "x" if len(heads) <= 3 else "y"
        ctx.call_tool("submit_code_review", {"summary": "r", "blocking_findings": [finding]})

    def _on_gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        sha, doc = _git(r_esc, "rev-parse", "HEAD"), ctx_doc(r_esc, ctx.prompt)
        assert "Code Review Escalation History" not in doc
        assert "## Human-Accepted Unresolved Findings" in doc and "x — fixed" in doc
        first_ctx = f"proceed to commit `{sha}`" in doc and "Human instructions: ship tweak" in doc
        assert first_ctx is (gates == 1)
        gate_tool(ctx, "request_changes" if gates == 1 else "request_human_approval", f"g{gates}")

    h_esc = make_coding_handler(
        r_esc,
        gh=gh,
        overrides={
            "commit": _on_commit,
            "submit_pr_resolution": _on_resolve,
            "submit_review_response": _on_addr,
            "submit_code_review": _on_review,
            "submit_gate_decision": _on_gate,
        },
    )
    with coding_engine(tmp_path, "esc", h_esc) as eng:
        cfg = {"allow_unattended_merge": True, "max_code_review_rounds": 1, "simplify_min_lines": 0}
        jid = eng.start("code-and-ship", base_input(r_esc, config=cfg)).job_id
        seen_versions: set[str] = set()
        steps = (("retry", "note-1"), ("retry", None), ("proceed_with_instructions", "ship tweak"))
        for choice, text in steps:
            w = expect_wait(eng.run(jid), "escalate_code_review_stuck", escalation=True)
            assert isinstance(w.wait, waits.QuestionsWait)
            assert not w.wait.questions[0].allow_other and not w.wait.links
            assert w.wait.context and "Local review reached its 1-round limit." in w.wait.context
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

    r_ab = _init_worktree(tmp_path, "abort")
    ab_heads: list[str] = []

    def _ab_commit(ctx: FakeTurnContext) -> None:
        if ctx.active_turn.context["require_new_commit"]:
            ab_heads.append(_commit(r_ab, "a.py", f"v = {len(ab_heads) + 1}\n", "c"))
        assert not ctx.call_tool("check_done", {}).is_error

    def _ab_addr(ctx: FakeTurnContext) -> None:
        assert "final touch" in ctx.prompt
        fids = cast(list[str], ctx.active_turn.context["finding_ids"])
        resps = [{"finding_id": f, "disposition": "deferred", "reason": "ok"} for f in fids]
        assert not ctx.call_tool("submit_review_response", {"responses": resps}).is_error

    al_ab = fake_al(
        make_coding_handler(
            r_ab,
            overrides={
                "commit": _ab_commit,
                "submit_code_review": lambda c: c.call_tool(
                    "submit_code_review", {"summary": "r", "blocking_findings": ["x"]}
                ),
                "submit_review_response": _ab_addr,
            },
        )
    )
    with Engine(state_dir=tmp_path / "st-ab", agent_layer=al_ab, workflows=WORKFLOWS) as eng:
        raw = base_input(r_ab, config={"max_code_review_rounds": 1, "simplify_min_lines": 0})
        cases = (
            ("abort", None, 0),
            ("proceed", None, 1),
            ("proceed_with_instructions", "final touch", 2),
        )
        for choice_id, note, turns_after in cases:
            jp = eng.start("code", raw).job_id
            wp = expect_wait(eng.run(jp), "escalate_code_review_stuck", escalation=True)
            assert isinstance(wp.wait, waits.QuestionsWait)
            q0 = wp.wait.questions[0]
            assert not q0.allow_other and q0.options[1].label == "Proceed with unresolved findings"
            assert q0.options[1].note is waits.NotePolicy.NONE
            assert q0.options[3].note is waits.NotePolicy.NONE
            n_before = len(al_ab.calls)
            reply_choice(eng, jp, wp, choice_id, note)
            done_p = eng.run(jp)
            state = CodeState.model_validate(done_p.state)
            assert done_p.phase == "completed" and len(al_ab.calls) == n_before + turns_after
            assert state.review_escalations[-1].action == choice_id
            assert state.revisions[0].head_sha == ab_heads[-1]
            assert (state.revisions[0].post_simplify_diff is not None) is (choice_id != "abort")
            assert not (r_ab / ".agent-layer/cache/steward-engine" / str(jp)).exists()


def test_code_review_still_blocking_deferrals_and_pr_wait_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, "acct")
    gh = install_fake_gh(tmp_path / "gh-acct", monkeypatch, gh_pr_state(61, flip_dirty_on_view=5))
    gates = addressed = 0
    rev_handles: list[str] = []
    declined_ids: list[str] = []

    def _on_review(ctx: FakeTurnContext) -> None:
        if ctx.handle not in rev_handles:
            rev_handles.append(ctx.handle)
        is_first = ctx.handle == rev_handles[0]
        open_ids = cast(list[str], ctx.active_turn.context["open_finding_ids"])
        if addressed == 0:
            assert "## Previous blocking findings" not in ctx.prompt and not open_ids
            bf = ["recheck-fix", "acc-defer", "no-fix"] if is_first else ["r1-only"]
            extra = {"non_blocking_findings": ["r1-nit"]} if is_first else {}
            ctx.call_tool("submit_code_review", {"summary": "r1", "blocking_findings": bf, **extra})
        elif addressed == 1:
            assert "## Findings the coder declined" in ctx.prompt
            assert "acc-defer — deferred: follow-up" in ctx.prompt
            assert "no-fix — disagreed: out of scope" in ctx.prompt
            for d_id in declined_ids:
                assert d_id not in open_ids
                bad = {"summary": "bad", "still_blocking": [d_id]}
                assert ctx.call_tool("submit_code_review", bad).is_error
            if is_first:
                assert "recheck-fix — fixed" in ctx.prompt and "r1-only" not in ctx.prompt
                assert len(open_ids) == 1
                sub = {"summary": "r2", "still_blocking": [open_ids[0]]}
                assert not ctx.call_tool("submit_code_review", sub).is_error
            else:
                assert "r1-only — fixed" in ctx.prompt and "recheck-fix" not in ctx.prompt
                assert not ctx.call_tool("submit_code_review", {"summary": "ok"}).is_error
        else:
            assert "acc-defer — deferred: follow-up" in ctx.prompt
            assert "no-fix — disagreed: out of scope" in ctx.prompt
            if is_first:
                assert "recheck-fix — fixed" in ctx.prompt
            else:
                assert "## Previous blocking findings" not in ctx.prompt and not open_ids
            assert not ctx.call_tool("submit_code_review", {"summary": "clean"}).is_error

    def _on_addr(ctx: FakeTurnContext) -> None:
        nonlocal addressed
        addressed += 1
        fids = cast(list[str], ctx.active_turn.context["finding_ids"])
        _commit(repo, "f.py", f"v = {addressed + 1}\n", f"addr {addressed}")
        if addressed == 1:
            assert "r1-nit" not in ctx.prompt and len(fids) == 4
            declines = {
                "acc-defer": ("deferred", "follow-up"),
                "no-fix": ("disagreed", "out of scope"),
            }
            resps = []
            for fid in fids:
                hit = next((v for k, v in declines.items() if f"[{fid}] {k}" in ctx.prompt), None)
                if hit:
                    declined_ids.append(fid)
                    resps.append({"finding_id": fid, "disposition": hit[0], "reason": hit[1]})
                else:
                    resps.append({"finding_id": fid, "disposition": "fixed"})
            assert not ctx.call_tool("submit_review_response", {"responses": resps}).is_error
        else:
            assert len(fids) == 1 and "recheck-fix" in ctx.prompt
            assert not ctx.call_tool("submit_review_response", fix_all(ctx)).is_error

    def _on_gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        doc = ctx_doc(repo, ctx.prompt)
        assert (
            "## Deferred Code Review Findings" in doc and "acc-defer — deferred: follow-up" in doc
        )
        assert (
            "## Disagreed Code Review Findings" in doc and "no-fix — disagreed: out of scope" in doc
        )
        assert "recheck-fix" not in doc
        gate_tool(ctx, "request_human_approval" if gates == 1 else "escalate", f"g{gates}")

    handler = make_coding_handler(
        repo,
        gh=gh,
        merge_state="CLEAN",
        overrides={
            "submit_code_review": _on_review,
            "submit_review_response": _on_addr,
            "submit_gate_decision": _on_gate,
        },
    )
    with coding_engine(tmp_path, "acct", handler) as eng:
        jid = eng.start(
            "code-and-ship", base_input(repo, config={"allow_unattended_merge": True})
        ).job_id
        w1 = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
        assert w1.wait.subject and "#61" in (w1.wait.subject.label or "")
        assert "/pr/61" in str(w1.wait.subject.url) and w1.wait.context and "g1" in w1.wait.context
        d1 = {d.label: d.body for d in w1.wait.details}
        assert "acc-defer" in d1["Deferred (1)"] and "no-fix" in d1["Disagreements (1)"]
        assert any(
            isinstance(r, waits.Artifact) and r.name == "merge-context-a1.md" for r in w1.wait.links
        )
        reply_choice(eng, jid, w1, "merge")
        w2 = expect_wait(eng.run(jid), "ask_pr_decision", escalation=True)
        assert w2.wait.context and "g2" in w2.wait.context
        reply_choice(eng, jid, w2, "stop")
        done = eng.run(jid)
        assert done.phase == "completed" and gh.read()["state"] == "OPEN"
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


def test_human_code_review_skip_approve_and_comments_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _submit_no_change(ctx: FakeTurnContext) -> None:
        assert '"approved": true' in ctx.prompt
        res = ctx.call_tool("submit_human_review_response", {"summary": "No code change needed"})
        assert not res.is_error

    def _run_code(
        name: str, *, require_human: bool = True, reply: dict[str, Any] | None = None
    ) -> tuple[Any, FakeAgentLayer]:
        repo = _init_worktree(tmp_path, name, gitignore_path=None)
        base = _git(repo, "rev-parse", "HEAD")
        al = fake_al(
            make_coding_handler(repo, overrides={"submit_human_review_response": _submit_no_change})
        )
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=WORKFLOWS) as eng:
            raw = base_input(repo, config={"require_human_code_review": require_human})
            jid = eng.start("code", raw).job_id
            st = eng.run(jid)
            if reply is not None:
                w = expect_wait(st, "human_code_review", waits.CodeReviewWait, escalation=False)
                assert isinstance(w.wait, waits.CodeReviewWait)
                assert isinstance(w.wait.diff, waits.CommitDiff)
                assert (w.wait.diff.base, w.wait.diff.head) == (
                    base,
                    _git(repo, "rev-parse", "HEAD"),
                )
                eng.reply(jid, w.wait_id, reply, version=w.wait.version)
                st = eng.run(jid)
            return st, al

    st_off, al_off = _run_code("hcr-off", require_human=False)
    assert st_off.phase == "completed" and not st_off.pending_waits
    assert all(c.expects_tool != "submit_human_review_response" for c in al_off.calls)
    st_clean, al_clean = _run_code("hcr-clean", reply={"approved": True})
    assert st_clean.phase == "completed"
    assert all(c.expects_tool != "submit_human_review_response" for c in al_clean.calls)
    st_zero, al_zero = _run_code("hcr-appr-zero", reply={"approved": True, "summary": "nit"})
    assert st_zero.phase == "completed"
    assert any(c.expects_tool == "submit_human_review_response" for c in al_zero.calls)
    assert all(c.expects_tool != "submit_human_follow_up_triage" for c in al_zero.calls)

    for name, needs_cr, needs_hr in (("hcr-small", False, False), ("hcr-big", True, True)):
        repo = _init_worktree(tmp_path, name)
        gh = install_fake_gh(tmp_path / f"gh-{name}", monkeypatch, gh_pr_state(55))
        heads: list[str] = []
        ctx_docs: list[str] = []

        def _on_review(ctx: FakeTurnContext, h: list[str] = heads) -> None:
            if len(h) == 2:
                assert f"{h[0]}..{h[1]}" in ctx.prompt
            ctx.call_tool("submit_code_review", {"summary": "ok"})

        def _on_human_resp(ctx: FakeTurnContext, r: Path = repo, h: list[str] = heads) -> None:
            assert '"path": "app.py"' in ctx.prompt and "rename var" in ctx.prompt
            (r / "dirty.txt").write_text("x\n", encoding="utf-8")
            assert ctx.call_tool("submit_human_review_response", {"summary": "dirty"}).is_error
            (r / "dirty.txt").unlink()
            h.append(_commit(r, "app.py", "v = 2\n", "follow-up"))
            res = ctx.call_tool("submit_human_review_response", {"summary": "Renamed variable"})
            assert not res.is_error

        def _on_triage(
            ctx: FakeTurnContext, h: list[str] = heads, cr: bool = needs_cr, hr: bool = needs_hr
        ) -> None:
            assert all(
                t in ctx.prompt for t in (f"{h[0]}..{h[1]}", "Renamed variable", "rename var")
            )
            reason = "rewrote core logic" if hr else "local rename only"
            payload = {"needs_code_review": cr, "needs_human_review": hr, "reason": reason}
            assert not ctx.call_tool("submit_human_follow_up_triage", payload).is_error

        def _on_gate(
            ctx: FakeTurnContext, r: Path = repo, docs: list[str] = ctx_docs, hr: bool = needs_hr
        ) -> None:
            docs.append(ctx_doc(r, ctx.prompt))
            gate_tool(ctx, "request_changes" if (not hr and len(docs) == 1) else "merge", "gate")

        al = fake_al(
            make_coding_handler(
                repo,
                gh=gh,
                commit_file="app.py",
                heads=heads,
                overrides={
                    "submit_code_review": _on_review,
                    "submit_human_review_response": _on_human_resp,
                    "submit_human_follow_up_triage": _on_triage,
                    "submit_gate_decision": _on_gate,
                },
            )
        )
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=WORKFLOWS) as eng:
            cfg = {"allow_unattended_merge": True, "require_human_code_review": True}
            jid = eng.start("code-and-ship", base_input(repo, config=cfg)).job_id
            w1 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
            comment = {"path": "app.py", "side": "new", "start_line": 1, "body": "rename var"}
            eng.reply(
                jid, w1.wait_id, {"approved": True, "comments": [comment]}, version=w1.wait.version
            )
            p2 = eng.run(jid)
            if needs_hr:
                w2 = expect_wait(p2, "human_code_review", waits.CodeReviewWait)
                assert isinstance(w2.wait, waits.CodeReviewWait)
                assert isinstance(w2.wait.diff, waits.CommitDiff)
                assert (w2.wait.diff.base, w2.wait.diff.head) == (heads[0], heads[1])
                assert w2.wait.context and "Renamed variable" in w2.wait.context
                assert "rewrote core logic" in w2.wait.context
                eng.reply(jid, w2.wait_id, {"approved": True}, version=w2.wait.version)
                p2 = eng.run(jid)
            assert p2.phase == "completed" and gh.read()["state"] == "MERGED"
            assert ("## Human Code Review Follow-Up" in ctx_docs[0]) is (not needs_hr)
            if not needs_hr:
                assert "follow-up triage skipped automated re-review" in ctx_docs[0]
                assert len(ctx_docs) == 2
                for doc in ctx_docs:
                    assert (
                        "## Human Code Review Follow-Up" in doc and f"{heads[0]}..{heads[1]}" in doc
                    )
                    assert "without being re-shown to the human" in doc
            coder = [c for c in al.calls if c.role == "coder"]
            assert len({c.handle for c in coder}) == 1
            assert not coder[0].is_continue and all(c.is_continue for c in coder[1:])
            orch = [c for c in al.calls if c.role == "orchestrator"]
            assert len({c.handle for c in orch}) == len(orch) and all(
                not c.is_continue for c in orch
            )
            d = node_summaries(eng, jid)
            expected_ahr = NodeSummary(
                summary=f"`{heads[1][:7]}` · `1 file, +1 / -1`", body="Renamed variable"
            )
            assert d["address_human_review"] == [expected_ahr]
            yn = {True: "yes", False: "no"}
            expected_triage = (
                f"Needs automated code review: {yn[needs_cr]} · Needs human review: {yn[needs_hr]}"
            )
            assert d["triage_human_follow_up"][0].summary == expected_triage
            assert [s.summary for s in d["simplify_gate"]] == [
                "`1 file, +1 / -0` (1 added vs >50) · skipped",
                "skipped (runs only on the first revision)",
            ][: 1 + needs_cr]


def test_human_code_review_request_changes_cap_and_zero_commit_loop(tmp_path: Path) -> None:
    r_cap = _init_worktree(tmp_path, "hcr-cap", gitignore_path=None)
    heads: list[str] = []

    def _cap_human(ctx: FakeTurnContext) -> None:
        heads.append(_commit(r_cap, "f.py", "v = 2\n", "human-fix"))
        assert not ctx.call_tool(
            "submit_human_review_response", {"summary": "Added guard"}
        ).is_error

    waive = {
        "needs_code_review": True,
        "needs_human_review": False,
        "reason": "agent tried to waive",
    }
    h_cap = make_coding_handler(
        r_cap,
        heads=heads,
        overrides={
            "submit_code_review": lambda c: c.call_tool(
                "submit_code_review",
                {"summary": "r", "blocking_findings": [] if len(heads) == 1 else ["x"]},
            ),
            "submit_human_review_response": _cap_human,
            "submit_human_follow_up_triage": lambda c: c.call_tool(
                "submit_human_follow_up_triage", waive
            ),
        },
    )
    with coding_engine(tmp_path, "cap", h_cap) as eng:
        cfg = {
            "require_human_code_review": True,
            "max_code_review_rounds": 3,
            "max_follow_up_review_rounds": 2,
            "simplify_min_lines": 1,
        }
        jid = eng.start("code", base_input(r_cap, config=cfg)).job_id
        w1 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        eng.reply(jid, w1.wait_id, {"approved": False, "summary": "add guard"})
        ws = expect_wait(eng.run(jid), "escalate_code_review_stuck", escalation=True)
        assert ws.wait.context and "Local review reached its 2-round limit." in ws.wait.context
        assert any(s.label == "2/2 rounds" for s in ws.wait.stats)
        reply_choice(eng, jid, ws, "proceed")
        w2 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        assert isinstance(w2.wait, waits.CodeReviewWait) and isinstance(
            w2.wait.diff, waits.CommitDiff
        )
        assert (w2.wait.diff.base, w2.wait.diff.head) == (heads[0], heads[-1])
        assert w2.wait.context and "Added guard" in w2.wait.context
        assert "agent tried to waive" not in w2.wait.context
        eng.reply(jid, w2.wait_id, {"approved": True})
        assert eng.run(jid).phase == "completed"
        expected = "Needs automated code review: yes · Needs human review: yes"
        assert node_summaries(eng, jid)["triage_human_follow_up"][0].summary == expected

    r_zero = _init_worktree(tmp_path, "hcr-zero", gitignore_path=None)
    base_zero = _git(r_zero, "rev-parse", "HEAD")
    no_commit = {"summary": "Already guarded upstream"}
    al_zero = fake_al(
        make_coding_handler(
            r_zero,
            overrides={
                "submit_human_review_response": lambda c: c.call_tool(
                    "submit_human_review_response", no_commit
                )
            },
        )
    )
    with Engine(state_dir=tmp_path / "st-zero", agent_layer=al_zero, workflows=WORKFLOWS) as eng:
        jid = eng.start(
            "code", base_input(r_zero, config={"require_human_code_review": True})
        ).job_id
        w1 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        eng.reply(jid, w1.wait_id, {"approved": False, "summary": "why no guard?"})
        w2 = expect_wait(eng.run(jid), "human_code_review", waits.CodeReviewWait)
        assert isinstance(w2.wait, waits.CodeReviewWait) and isinstance(
            w2.wait.diff, waits.CommitDiff
        )
        assert (w2.wait.diff.base, w2.wait.diff.head) == (
            base_zero,
            _git(r_zero, "rev-parse", "HEAD"),
        )
        assert w2.wait.version != w1.wait.version and w2.wait.context
        assert "No new commits" in w2.wait.context and "Already guarded upstream" in w2.wait.context
        assert all(c.expects_tool != "submit_human_follow_up_triage" for c in al_zero.calls)
        assert all(c.allowed_skills == (None if c.is_continue else ()) for c in al_zero.calls)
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
        with Engine(state_dir=tmp_path / str(i), agent_layer=al, workflows=WORKFLOWS) as eng:
            run_error(eng, "code", job, ValueError, pattern)
        assert not al.calls


@pytest.mark.parametrize("ship", [False, True])
def test_resolve_setup_requires_a_routable_team(tmp_path: Path, ship: bool) -> None:
    repo = _init_repo(tmp_path)
    resolve = (
        coding_code.step_resolve_code_and_ship_setup
        if ship
        else coding_code.step_resolve_code_setup
    )
    state_type = CodeAndShipState if ship else CodeState
    state = state_type(input=CodeInput(task="Add feature", checkout=repo))
    job = Mock()
    job.agent_layer_inspect.return_value = fake_inspect()
    agents = {n: a for n, a in AGENTS_WITH_SKILLS.items() if n != "muse"}
    job.dispatch_options.return_value = fake_options(
        agents, approvals_mode="yolo", codex_trust=ReadinessOption(ready=True)
    )
    blocked = QuotaReading(blocked=True, status="unavailable", reason="missing_credentials")
    job.agent_quota.return_value = QuotaSnapshot(by_agent={"antigravity": blocked})
    with pytest.raises(
        ValueError, match=r"antigravity: quota-blocked .*unavailable, missing_credentials"
    ):
        resolve(state, job)
    job.agent_quota.assert_called_once_with(repo)

    job.agent_quota.return_value = QuotaSnapshot()
    assert resolve(state, job)["setup"].orchestrator

    manual = manual_setup_payload()
    carbon = {"agent": "antigravity", "model": "gemini-4-carbon-high"}
    manual["reviewers"] = [manual["orchestrator"], carbon]
    job.agent_quota.return_value = QuotaSnapshot(
        by_agent={"antigravity": blocked},
        by_model={"antigravity": {carbon["model"]: QuotaReading()}},
    )
    st_m = state_type.model_validate({"input": base_input(repo, manual_setup=manual)})
    assert resolve(st_m, job)["assignment"].reviewers[1].agent.model == carbon["model"]

    agents["claude"] = AGENTS_WITHOUT_SKILLS["claude"]
    job.dispatch_options.return_value = fake_options(agents)
    job.agent_quota.return_value = quota_snap(claude=(False, 0.1))
    st_s = state_type.model_validate(
        {"input": base_input(repo, config={"allowed_skills": {"coder": None}})}
    )
    assert resolve(st_s, job)["setup"].orchestrator


def test_role_skills_validation_routing_and_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad in ({"coder": [" s1"]}, {"coder": ["a\x00b"]}, {"coder": ["a", "a"]}, {"x": ["a"]}):
        with pytest.raises(ValidationError):
            RoleSkills.model_validate(bad)
    monkeypatch.setenv("STEW_ENGINE_CODING_ALLOWED_SKILLS", '{"coder": ["s1"], "reviewer": []}')
    assert CodingSettings().to_config().allowed_skills == RoleSkills(coder=("s1",), reviewer=())
    monkeypatch.delenv("STEW_ENGINE_CODING_ALLOWED_SKILLS")

    repo = _init_worktree(tmp_path, "skills", gitignore_path=None)
    handler = make_coding_handler(repo)
    no_sec = {
        n: i.model_copy(update={"session_skills": n != "muse"})
        for n, i in AGENTS_WITHOUT_SKILLS.items()
    }
    quota = QuotaSnapshot(
        by_agent={"muse": QuotaReading(status="unavailable", reason="timeout", blocked=False)}
    )
    al_sc = fake_al(
        handler, project_skills=("s0", "s1", "s2"), available_agents=no_sec, quota=quota
    )
    cfg = {"allowed_skills": {"orchestrator": ["s0"], "coder": ["s1", "s2"], "reviewer": []}}
    with Engine(state_dir=tmp_path / "sc", agent_layer=al_sc, workflows=WORKFLOWS) as eng:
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
        al_f = fake_al(handler, project_skills=("s1",), available_agents=agents)
        with Engine(state_dir=tmp_path / f"f-{name}", agent_layer=al_f, workflows=WORKFLOWS) as eng:
            run_error(
                eng,
                "code",
                base_input(repo, config={"allowed_skills": allowed_skills}),
                ValueError,
                pattern,
            )
        assert not al_f.calls

    null_repo = _init_worktree(tmp_path, "skills-null", gitignore_path=None)
    al_null = fake_al(make_coding_handler(null_repo), available_agents=AGENTS_WITHOUT_SKILLS)
    with Engine(state_dir=tmp_path / "null", agent_layer=al_null, workflows=WORKFLOWS) as eng:
        raw = base_input(null_repo, config={"allowed_skills": all_skills})
        assert eng.run(eng.start("code", raw).job_id).phase == "completed"
    assert al_null.calls and all(c.allowed_skills is None for c in al_null.calls)


def test_mid_run_reviewer_quota_block_hands_off_findings(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "fallback")
    heads: list[str] = []
    seen_prior: list[tuple[str, list[str]]] = []
    quota = quota_snap(claude=(False, 0.2), antigravity=(False, 0.3), muse=(False, 0.8))

    def on_review(ctx: FakeTurnContext) -> None:
        pids = list(cast(list[str], ctx.active_turn.context.get("open_finding_ids", [])))
        seen_prior.append((ctx.agent.agent, pids))
        findings = ["fix edge"] if len(heads) == 1 and ctx.agent.agent == "muse" else []
        assert not ctx.call_tool(
            "submit_code_review", {"summary": "ok", "blocking_findings": findings}
        ).is_error

    def on_response(ctx: FakeTurnContext) -> None:
        nonlocal quota
        heads.append(_commit(repo, "a.py", f"v = {len(heads) + 1}\n", "addr"))
        assert not ctx.call_tool("submit_review_response", fix_all(ctx)).is_error
        quota = quota_snap(claude=(False, 0.2), antigravity=(False, 0.3), muse=(True, None))

    al = fake_al(
        make_coding_handler(
            repo,
            difficulty="medium",
            commit_file="a.py",
            heads=heads,
            overrides={"submit_code_review": on_review, "submit_review_response": on_response},
        ),
        quota=lambda _wd: quota,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start("code", base_input(repo)).job_id
        st = eng.run(jid)
        reloaded = CodeState.model_validate(cast(dict[str, Any], st.state))
        assert st.phase == "completed" and reloaded.assignment is not None
        assert [r.profile for r in reloaded.assignment.reviewers] == ["opus_high", "neon_high"]
        assert any(agent == "antigravity" and pids for agent, pids in seen_prior)
        assert any(
            isinstance(e, events.JobWarningEvent) and e.code == "reviewer_reassigned"
            for e in eng.events(jid)
        )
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
            ("astra_medium", "opus_high"),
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
    al = fake_al(
        make_coding_handler(repo, difficulty=difficulty, overrides=failing_reviewer(failed_agent)),
        quota=quota,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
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

    al = fake_al(make_coding_handler(repo, overrides=failing_reviewer(review_failure)), quota=quota)
    job = base_input(repo, config={"simplify_min_lines": 0})
    if manual:
        job["manual_setup"] = manual_setup_payload(
            assessment=ASSESS_LOW, simplifier=AgentProfiles().fable_high.model_dump()
        )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start("code", job).job_id
        with pytest.raises(ValueError, match=expected) if " " in expected else nullcontext():
            eng.run(jid)
        warnings = [e.code for e in eng.events(jid) if isinstance(e, events.JobWarningEvent)]
    coder_after = [c.agent for c in al.calls if c.role == "coder"][1:]
    assert coder_after == ([] if " " in expected else [AgentProfiles().entry(expected)[1]])
    want_warn = bool(before or after or review_failure) and " " not in expected
    assert ("simplifier_reassigned" in warnings) is want_warn


def test_explicit_resume_retries_failed_reviewers(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "resume-failed-reviewers")
    restored = False
    quota = quota_snap(claude=(False, 0.3), antigravity=(False, 0.2), muse=(False, 1.5))

    def on_review(ctx: FakeTurnContext) -> FakeTurnOutcome | None:
        if ctx.agent.agent != "antigravity" and not restored:
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error=f"{ctx.agent.agent} credentials expired",
            )
        assert not ctx.call_tool("submit_code_review", {"summary": "ok"}).is_error
        return None

    al = fake_al(
        make_coding_handler(repo, difficulty="medium", overrides={"submit_code_review": on_review}),
        quota=quota,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start("code", base_input(repo)).job_id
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


def test_simplify_pass_threshold_and_behavior(tmp_path: Path) -> None:
    recorded: dict[str, list[str | None]] = {}

    def _run(
        name: str, *, lines: int, deleted: int = 0, review_lines: int = 0, simplify_edits: bool
    ) -> tuple[CodingWorkflowStats, int, str, str]:
        repo = _init_worktree(tmp_path, name, gitignore_path=None)
        if deleted:
            _commit(repo, "feat.py", "old\n" * deleted, "baseline")
        lock, rev_heads, simp_agents, pre_head, rounds = threading.Lock(), [], [], "", 0

        def _on_commit(ctx: FakeTurnContext) -> None:
            nonlocal pre_head
            if ctx.active_turn.context["require_new_commit"]:
                body = "".join(f"x_{i} = {i}\n" for i in range(lines))
                pre_head = _commit(repo, "feat.py", body, "impl")
            else:
                simp_agents.append(ctx.agent)
                if simplify_edits:
                    _commit(repo, "feat.py", "x = 1\n", "simplify")
            assert not ctx.call_tool("check_done", {}).is_error

        def _on_review(ctx: FakeTurnContext) -> None:
            nonlocal rounds
            with lock:
                rev_heads.append(_git(repo, "rev-parse", "HEAD"))
                if name == "noop" and len(rev_heads) == 1:
                    _git(repo, "switch", "--detach", "HEAD")
            if review_lines and rounds == 0:
                rounds += 1
                ctx.call_tool(
                    "submit_code_review", {"summary": "expand", "blocking_findings": ["add"]}
                )
            else:
                ctx.call_tool("submit_code_review", {"summary": "clean"})

        def _on_addr(ctx: FakeTurnContext) -> None:
            nonlocal pre_head
            body = "".join(f"y_{i} = {i}\n" for i in range(review_lines))
            pre_head = _commit(repo, "extra.py", body, "addr")
            assert not ctx.call_tool("submit_review_response", fix_all(ctx)).is_error

        overrides = {
            "commit": _on_commit,
            "submit_code_review": _on_review,
            "submit_review_response": _on_addr,
        }
        with coding_engine(tmp_path, name, make_coding_handler(repo, overrides=overrides)) as eng:
            jid = eng.start("code", base_input(repo)).job_id
            st = eng.run(jid)
            assert st.phase == "completed"
            if name == "noop":
                assert _git(repo, "branch", "--show-current") == "feat/task"
                codes = {e.code for e in eng.events(jid) if isinstance(e, events.JobWarningEvent)}
                assert "review_worktree_reattached" in codes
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
            recorded[name] = [s.summary for s in (*d["simplify_gate"], *d.get("simplify_pass", []))]
            return stats, len(simp_agents), pre_head, final_head

    small, sc, sp, sf = _run("small", lines=50, deleted=120, simplify_edits=False)
    assert sc == 0 and sf == sp and small.post_simplify_diff is None and small.commit_count == 1
    assert small.pre_simplify_diff == small.final_diff == DiffStats(files=1, added=50, deleted=120)
    noop, nc, np, nf = _run("noop", lines=51, simplify_edits=False)
    assert nc == 1 and nf == np and noop.post_simplify_diff == noop.pre_simplify_diff
    trim, tc, tp, tf = _run("trim", lines=30, review_lines=30, simplify_edits=True)
    assert tc == 1 and tf != tp
    assert trim.pre_simplify_diff == DiffStats(files=2, added=60, deleted=0)
    assert trim.post_simplify_diff == trim.final_diff == DiffStats(files=2, added=31, deleted=0)
    assert (trim.commit_count, trim.stage1_review_rounds) == (3, 2)
    assert (trim.stage1_findings.blocking, trim.stage1_findings.fixed) == (1, 1)
    assert recorded == {
        "small": ["`1 file, +50 / -120` (50 added vs >50) · skipped"],
        "noop": ["`1 file, +51 / -0` (51 added vs >50) · → simplify", "unchanged"],
        "trim": ["`2 files, +60 / -0` (60 added vs >50) · → simplify", "`1 file, +1 / -30`"],
    }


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
    al = fake_al(
        make_coding_handler(repo, gh=gh), project_skills=("s0", "s1"), quota=lambda _wd: quota
    )
    with Engine(state_dir=tmp_path / "st-manual", agent_layer=al, workflows=WORKFLOWS) as eng:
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

    wt = _init_worktree(tmp_path, "manual-code", gitignore_path=None)
    reviewed_by, quota_calls, code_quota = [], 0, QuotaSnapshot()

    def _code_quota(_wd: Path | None) -> QuotaSnapshot:
        nonlocal quota_calls
        quota_calls += 1
        return code_quota

    def _on_review(ctx: FakeTurnContext) -> FakeTurnOutcome | None:
        reviewed_by.append(ctx.agent.agent)
        if reviewed_by.count("muse") == 1 and ctx.agent.agent == "muse":
            return FakeTurnOutcome(state="failed", error="provider 503")
        assert not ctx.call_tool("submit_code_review", {"summary": "ok"}).is_error
        return None

    def _on_code_commit(ctx: FakeTurnContext) -> None:
        nonlocal code_quota
        _commit(ctx.workdir, "f.py", "v = 1\n", "c")
        assert not ctx.call_tool("check_done", {}).is_error
        code_quota = quota_snap(muse=(True, None))

    al_code = fake_al(
        make_coding_handler(
            wt, overrides={"commit": _on_code_commit, "submit_code_review": _on_review}
        ),
        quota=_code_quota,
    )
    with Engine(state_dir=tmp_path / "st-code", agent_layer=al_code, workflows=WORKFLOWS) as eng:
        mismatched = eng.start("code", base_input(wt, manual_setup=manual_setup_payload())).job_id
        with pytest.raises(ValueError, match="conflicts with linked worktree branch 'feat/task'"):
            eng.run(mismatched)
        assert not al_code.calls and quota_calls == 0
        eng.abandon(mismatched)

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


def test_coding_wait_gatekeeper_reviews_questions_and_html_waits(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "gk", gitignore_path=None)
    preview = repo / ".agent-layer/working/preview.html"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text("<h1>Before / After</h1>", encoding="utf-8")
    _commit(repo, ".gitignore", ".agent-layer/\n", "ignore working")
    gate_calls: list[tuple[AgentSpec, str]] = []
    coder_agent: str | None = None
    asks = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal asks, coder_agent
        if ctx.active_turn.expects_tool == "submit_wait_review":
            gate_calls.append((ctx.agent, ctx.prompt))
            assert not ctx.call_tool("submit_wait_review", {"approved": True}).is_error
            return
        if ctx.active_turn.expects_check == "commit" and asks < 2:
            coder_agent, asks = ctx.agent.agent, asks + 1
            if asks == 1:
                req = {"questions": [{"prompt": "Pick a layout?"}]}
                assert not ctx.call_tool("request_human_input", req).is_error
            else:
                req_h = {
                    "question": "Check mobile layout",
                    "page": {"type": "file", "path": str(preview)},
                }
                assert not ctx.call_tool("request_human_html_review", req_h).is_error
            return
        make_coding_handler(repo)(ctx)

    with coding_engine(tmp_path, "gk", handler) as eng:
        jid = eng.start("code", base_input(repo)).job_id
        p1 = eng.run(jid)
        assert p1.phase == "waiting" and len(gate_calls) == 1
        p1_prompt = gate_calls[0][1]
        assert "Pick a layout?" in p1_prompt and "Task:\n" in p1_prompt
        assert "Do not edit, create, or delete any files in the repository." in p1_prompt
        assert "Do not inspect repository files" not in p1_prompt
        assert all(
            f'"{f}"' not in p1_prompt
            for f in ("links", "stats", "meta", "details", "is_escalation")
        )
        assert (
            gate_calls[0][0].agent in ("codex", "antigravity")
            and gate_calls[0][0].agent != coder_agent
        )
        eng.reply(jid, p1.pending_waits[0].wait_id, {"answers": [{"text": "Compact"}]})

        p2 = eng.run(jid)
        assert p2.phase == "waiting" and len(gate_calls) == 2
        assert all(
            s in gate_calls[1][1] for s in (str(preview), "Check mobile layout", '"page"', '"path"')
        )
        assert (
            gate_calls[1][0].agent in ("codex", "antigravity")
            and gate_calls[1][0].agent != coder_agent
        )
        eng.reply(jid, p2.pending_waits[0].wait_id, {"approved": True})
        assert eng.run(jid).phase == "completed"


def test_task_checker_high_only_continuation_and_override(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="summary is required"):
        TaskCheck(proceed=False)
    assert TaskCheck(proceed=True).summary is None

    for diff, expect_check in (("medium", False), ("high", True)):
        repo = _init_worktree(tmp_path, f"tc-{diff}")
        al = fake_al(make_coding_handler(repo, difficulty=diff))
        with Engine(state_dir=tmp_path / f"st-{diff}", agent_layer=al, workflows=WORKFLOWS) as eng:
            assert eng.run(eng.start("code", base_input(repo)).job_id).phase == "completed"
        checks = [c for c in al.calls if c.expects_tool == "submit_task_check"]
        assert bool(checks) is expect_check
        if expect_check:
            coord = next(c for c in al.calls if c.expects_tool == "submit_assessment")
            assert checks[0].is_continue and checks[0].handle == coord.handle
            assert "at least two of the following" in checks[0].prompt

    summary = "Task bundles two unrelated changes; split it."
    tc_resp = {"proceed": False, "summary": summary}
    for choice, expect_impl in (("stop", False), ("proceed", True)):
        repo, _ = _init_repo_with_origin(tmp_path, f"tc-{choice}")
        al = fake_al(
            make_coding_handler(
                repo,
                difficulty="high",
                overrides={
                    "submit_task_check": lambda c: c.call_tool("submit_task_check", tc_resp)
                },
            )
        )
        with Engine(
            state_dir=tmp_path / f"st-{choice}", agent_layer=al, workflows=WORKFLOWS
        ) as eng:
            jid = eng.start("code", base_input(repo)).job_id
            paused = eng.run(jid)
            w = expect_wait(paused, "confirm_task_check", escalation=True)
            assert cast(dict[str, Any], paused.state).get("worktree") is None
            assert isinstance(w.wait, waits.QuestionsWait)
            assert w.wait.badge == waits.WaitBadge(label="Task Check", tone="warning")
            assert w.wait.context and summary in w.wait.context
            assert "stop this job and start over" in w.wait.context.lower()
            assert [o.id for o in w.wait.questions[0].options] == ["stop", "proceed"]
            reply_choice(eng, jid, w, choice)
            done = eng.run(jid)
            assert done.phase == "completed"
            assert (cast(dict[str, Any], done.state).get("worktree") is not None) is expect_impl
            assert any(c.expects_check == "commit" for c in al.calls) is expect_impl
