"""End-to-end tests for PR shipping, merge gates, feedback resolution, base updates, and retros."""

from __future__ import annotations

import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from pydantic import AnyHttpUrl, ValidationError

from castle_steward_coding import (
    AgentProfiles,
    CodingConfig,
    RoleSkills,
    ShipInput,
    ShipState,
    github,
    prompt_templates,
)
from castle_steward_coding import retrospective as coding_retrospective
from castle_steward_coding import ship as coding_ship
from castle_steward_coding.git_ops import DiffStats
from castle_steward_coding.github import GitHubError, pr_readiness
from castle_steward_coding.models import (
    CodingWorkflowStats,
    PrAttempt,
    PrCommentCounts,
    PrDecisionAction,
    PrDecisionRecord,
    PullRequest,
)
from castle_steward_coding.prompts import task_summary
from castle_steward_coding.tools import MergeGateDecision
from castle_steward_engine import (
    AgentLayerError,
    AgentSpec,
    AvailableAgent,
    DetailSection,
    Engine,
    NodeSummary,
    QuotaReading,
    QuotaSnapshot,
    events,
    retry,
    waits,
)
from castle_steward_engine.testing import FakeTurnContext, FakeTurnOutcome
from tests._fake_gh_cli import gh_comment, gh_tcomment
from tests.coding_fakes import (
    AGENTS_WITH_SKILLS,
    ASSESS_LOW,
    RETRO_PAYLOAD,
    WORKFLOWS,
    base_input,
    coding_engine,
    coding_handler,
    ctx_doc,
    expect_wait,
    fake_al,
    fake_polling_clock,
    fix_all,
    gate_tool,
    gh_pr_state,
    gh_review,
    gh_suite,
    gh_thread,
    install_fake_gh,
    make_readiness,
    node_summaries,
    pr_resp,
    reply_choice,
    run_error,
    ship_fixture,
    submit_retro,
)
from tests.conftest import commit as _commit
from tests.conftest import fake_inspect
from tests.conftest import git as _git
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")
_CI_OK = [{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}]
_CI_FAIL = [{"name": "ci", "status": "COMPLETED", "conclusion": "FAILURE"}]


def test_merge_context_artifacts_validations_pending_ci_session_continuity_and_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    gh_st = gh_pr_state(42, pending_views=4, checks=_CI_OK, changed_files=1, additions=1, commits=2)
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_st)
    checks_done = {"dirty": False, "ship_mismatch": False}
    baseline_sha = _git(repo, "rev-parse", "HEAD")
    sibling = repo / ".agent-layer/cache/steward-engine/other-job/merge-context-a1.md"
    sibling.parent.mkdir(parents=True, exist_ok=True)
    sibling.write_text("keep\n", encoding="utf-8")
    code_commits = 0

    def _on_assess(ctx: FakeTurnContext) -> None:
        assert ctx.role == "orchestrator"
        assert ctx.agent == AgentSpec(agent="antigravity", model="gemini-4-neon-high")
        good = {**ASSESS_LOW, "difficulty": "medium"}
        for bad in (
            {**good, "difficulty": "extreme"},
            {**good, "extra": 1},
            {"difficulty": "low", "rationale": "test"},
        ):
            assert ctx.call_tool("submit_assessment", bad).is_error
        assert not ctx.call_tool("submit_assessment", good).is_error

    def _on_commit(ctx: FakeTurnContext) -> None:
        nonlocal code_commits
        assert ctx.agent == AgentSpec(
            agent="codex", model="gpt-6.3-astra", reasoning_effort="medium"
        )
        checks_done["dirty"] = True
        (repo / "feature.py").write_text("x = 1\n", encoding="utf-8")
        assert "uncommitted changes" in ctx.call_tool("check_done", {}).text.lower()
        _commit(repo, "feature.py", "x = 1\n", "impl")
        code_commits = 1
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_addr(ctx: FakeTurnContext) -> None:
        nonlocal code_commits
        _git(repo, "switch", "-c", "feat/older", baseline_sha)
        rejected = ctx.call_tool("submit_review_response", fix_all(ctx))
        assert rejected.is_error and "not a descendant" in rejected.text.lower()
        _git(repo, "switch", "feat/task")
        _commit(repo, "feature.py", "x = 2\n", "address review")
        code_commits = 2
        assert not ctx.call_tool("submit_review_response", fix_all(ctx)).is_error

    def _on_pr(ctx: FakeTurnContext) -> None:
        if not checks_done["ship_mismatch"]:
            checks_done["ship_mismatch"] = True
            assert "does not match expected commit" in ctx.call_tool("check_done", {}).text
        gh.update(headRefOid=_git(repo, "rev-parse", "HEAD"))
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_gate(ctx: FakeTurnContext) -> None:
        rel_ref = ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]
        assert rel_ref == f".agent-layer/cache/steward-engine/{jid}/merge-context-a1.md"
        mirror, canonical = repo / rel_ref, eng.store.artifacts_dir(jid) / "merge-context-a1.md"
        assert stat.S_IMODE(mirror.stat().st_mode) == 0o444
        assert (
            mirror.read_text() == canonical.read_text()
            and _git(repo, "status", "--porcelain") == ""
        )
        gate_tool(ctx, "merge", "ready")

    al = fake_al(
        coding_handler(
            gh=gh,
            submit_assessment=_on_assess,
            submit_code_review=lambda c: c.call_tool(
                "submit_code_review",
                {
                    "summary": "nit",
                    "blocking_findings": ["tighten check"] if code_commits == 1 else [],
                },
            ),
            commit=_on_commit,
            submit_review_response=_on_addr,
            pr=_on_pr,
            submit_gate_decision=_on_gate,
        ),
        quota=QuotaSnapshot(
            by_agent={
                "claude": QuotaReading(pace_ratio=0.3),
                "antigravity": QuotaReading(pace_ratio=0.7),
                "muse": QuotaReading(pace_ratio=0.6),
            }
        ),
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship", base_input(repo, config={"allow_unattended_merge": True})
        ).job_id
        st = eng.run(jid)
        data = cast(dict[str, Any], st.state)
        attempt, rev0, code_revs = (
            data["pr"]["attempts"][-1],
            data["revisions"][0],
            data["code_reviews"],
        )
        assert st.phase == "completed" and all(checks_done.values())
        assert data["coordination"]["difficulty"] == "medium"
        assert data["assignment"]["coder_profile"] == "astra_medium"
        assert [r["profile"] for r in data["assignment"]["reviewers"]] == ["opus_high", "muse"]
        assert (
            attempt["context_ref"] == f".agent-layer/cache/steward-engine/{jid}/merge-context-a1.md"
        )
        assert (eng.store.artifacts_dir(jid) / "merge-context-a1.md").is_file()
        assert sibling.read_text() == "keep\n"
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
        assert not (repo / ".agent-layer/worktrees").exists()
        merge_info = (
            attempt["merge"]["status"],
            attempt["merge"]["cleaned_branch"],
            gh.read()["merge_method"],
        )
        assert merge_info == ("merged", "feat/task", "--squash")
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        assert "feat/task" not in _git(repo, "branch")
        assert str(data["worktree"]) == str(repo) and not data["worktree_created"]
        assert rev0["base_sha"] == baseline_sha and len(code_revs) == 4
        assert all(r["head_sha"] == rev0["head_sha"] for r in code_revs[2:])

        coder = [c for c in al.calls if c.role == "coder"]
        assert len({c.handle for c in coder}) == 1 and [c.is_continue for c in coder] == [
            False,
            True,
            True,
        ]
        revs = [c for c in al.calls if c.role == "reviewer"]
        assert len({c.handle for c in revs}) == 2
        for h in {c.handle for c in revs}:
            hc = [c for c in revs if c.handle == h]
            assert [c.is_continue for c in hc] == [False, True]
            assert "## Previous blocking findings" not in hc[0].prompt
            assert (
                "## Previous blocking findings" in hc[1].prompt
                and "tighten check — fixed" in hc[1].prompt
            )
        orch = [c for c in al.calls if c.role == "orchestrator"]
        assert [c.expects_tool for c in orch] == ["submit_assessment", "submit_gate_decision"]
        assert all(not c.is_continue for c in orch) and len({c.handle for c in orch}) == 2

        d = node_summaries(eng, jid)
        first, head = f"`{code_revs[0]['head_sha'][:7]}`", f"`{attempt['head_sha'][:7]}`"
        got_summaries = {
            n: sorted(s.summary or "" for s in rec)
            if n == "pr_retrospective"
            else [s.summary for s in rec]
            for n, rec in d.items()
        }
        assert got_summaries == {
            "resolve_setup": [
                "Orchestrator: gemini-4-neon-high · Human review: off"
                " · Auto-merge: on · Simplify >50 added lines"
            ],
            "coordinate": ["`medium` · `feat/task`"],
            "prepare_worktree": ["reused"],
            "assign_agents": [
                "Coder: astra_medium (gpt-6.3-astra medium) · Simplifier: fable_high (fable high)"
                " · Reviewers: opus_high (opus high), muse (muse-wonder-1.0 high)"
            ],
            "record_baseline": [f"base `{baseline_sha[:7]}`"],
            "implement": [f"{first} · `1 file, +1 / -0`"],
            "review_code": [*["**Changes requested** · 1 blocking"] * 2, *["**Approved**"] * 2],
            "collect_code_reviews": ["0/2 approved · 2 blocking", "2/2 approved"],
            "address_review": ["2 fixed · 0 deferred · 0 disagreed · `1 file, +1 / -1`"],
            "simplify_gate": ["`1 file, +1 / -0` (1 added vs >50) · skipped"],
            "ship_pr": [head],
            "check_readiness": ["**Ready**"],
            "merge_gate": ["**merge**"],
            "merge_exact_head": [f"**Merged** · {head}"],
            "verify_merge": ["`1 file, +1 / -0` · 2 commits"],
            "pr_retrospective": ["**astra_medium**", "**neon_medium**"],
            "cleanup": ["cleaned `feat/task`"],
        }
        fids = [f["id"] for r in code_revs[:2] for f in r["blocking_findings"]]
        assert d["coordinate"][0].body == "small" and d["review_code"][0].body == "nit"
        assert d["prepare_worktree"][0].body == f"Worktree: `{repo}`"
        assert {s.details for s in d["review_code"][:2]} == {
            DetailSection(label="Findings (1)", body=f"- `{i}` **blocking** — tighten check")
            for i in fids
        }
        assert d["address_review"][0].details == DetailSection(
            label="Finding dispositions (2)", body="\n".join(f"- `{i}` **fixed**" for i in fids)
        )
        stats = CodingWorkflowStats.model_validate(eng.inspect(jid).workflow_stats)
        pr_url = AnyHttpUrl("https://example.test/pr/42")
        assert (stats.pr_number, stats.pr_url) == (42, str(pr_url))
        assert (
            d["ship_pr"][0].links
            == d["check_readiness"][0].links
            == (waits.Link(url=pr_url, label="PR #42"),)
        )
        assert d["verify_merge"][0].links == (waits.Link(url=pr_url, label="PR #42 merged"),)
        assert d["merge_gate"][0] == NodeSummary(
            summary="**merge**",
            body="ready",
            links=(waits.Artifact(name="merge-context-a1.md", label="Merge gate context"),),
        )


@pytest.mark.parametrize("approve", [False, True])
def test_human_merge_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approve: bool
) -> None:
    _, _, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        "approval",
        7,
        config={"allow_unattended_merge": approve},
        flip_dirty_on_views=[4] if approve else [],
    )
    gate = "request_human_approval" if approve else "merge"
    al = fake_al(coding_handler(gh=gh, gates=(gate,)))
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start("ship", inputs).job_id
        wait = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
        reply_choice(eng, jid, wait, "merge" if approve else "stop")
        done = eng.run(jid)
    assert done.phase == "completed" and gh.read()["state"] == ("MERGED" if approve else "OPEN")
    if approve:
        assert sum(c.expects_tool == "submit_gate_decision" for c in al.calls) == 1
        attempts = cast(dict[str, Any], done.state)["pr"]["attempts"]
        assert [a["merge"]["status"] for a in attempts[1:]] == ["readiness_changed", "merged"]


def test_readiness_change_restarts_gate_before_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gates = (("merge", "g"), ("escalate", "architecture mismatch"))
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, "restart", 7, flip_dirty_on_views=[2])
    al = fake_al(coding_handler(gh=gh, gates=gates))
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start("ship", inputs).job_id
        paused = eng.run(jid)
        wait = expect_wait(paused, "ask_pr_decision", escalation=True)
        reply_choice(eng, jid, wait, "stop")
        assert eng.run(jid).phase == "completed"
    ew = wait.wait
    ed = cast(dict[str, Any], paused.state)
    g_esc = [c for c in al.calls if c.expects_tool == "submit_gate_decision"]
    assert (
        len(g_esc) == 2
        and all(not c.is_continue for c in g_esc)
        and len({c.handle for c in g_esc}) == 2
    )
    assert (
        gh.read()["state"] == "OPEN"
        and ed["retries"]["readiness_checks"] == 1
        and len(ed["pr"]["attempts"]) == 2
    )
    assert (
        ew.context
        and "architecture mismatch" in ew.context
        and "PR readiness changed" not in ew.context
    )
    assert ew.version and ew.version.startswith("pr#7@attempt2:")
    assert ew.subject and "/pr/7" in str(ew.subject.url)
    assert any(isinstance(r, waits.Artifact) and r.name == "merge-context-a2.md" for r in ew.links)


def test_pr_feedback_direct_ship_and_bounded_fix_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    initial_baseline = _git(repo, "rev-parse", "HEAD")
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(9, checks=_CI_FAIL))
    heads: list[str] = []
    gates = 0

    def _on_resolve(ctx: FakeTurnContext) -> None:
        n = len(heads) + 1
        if n == 2:
            assert "## Failed checks" in ctx.prompt and "`ci` — failed" in ctx.prompt
            assert "stale-gate-1" not in ctx.prompt
        elif n == 3:
            assert "gate-2" in ctx.prompt and "add boundary guard" in ctx.prompt
            assert "## Failed checks" not in ctx.prompt
        else:
            assert "gate-3" in ctx.prompt
            assert "add boundary guard" not in ctx.prompt and "gate-2" not in ctx.prompt
        heads.append(_commit(repo, "f.txt", f"v{n}\n", f"commit {n}"))
        assert not ctx.call_tool("submit_pr_resolution", {"responses": []}).is_error

    def _on_pr(ctx: FakeTurnContext) -> None:
        extra = {"checks": _CI_OK} if len(heads) >= 2 else {}
        gh.update(headRefOid=_git(repo, "rev-parse", "HEAD"), **extra)
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        ctx_line = ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]
        assert (
            not Path(ctx_line).is_absolute() and Path(ctx_line).name == f"merge-context-a{gates}.md"
        )
        assert "Prior Merge Gate Verdicts" not in ctx.prompt
        if gates == 3:
            doc = ctx_doc(repo, ctx.prompt)
            assert "add boundary guard" in doc and "Prior Merge Gate Verdicts" in doc
        plan = [
            ("merge", "stale-gate-1"),
            ("escalate", "gate-2"),
            ("request_changes", "gate-3"),
            ("merge", "gate-4"),
        ]
        gate_tool(ctx, *plan[gates - 1])

    al = fake_al(
        coding_handler(
            gh=gh,
            commit_file="f.txt",
            heads=heads,
            submit_pr_resolution=_on_resolve,
            pr=_on_pr,
            submit_gate_decision=_on_gate,
        )
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        cfg = {"allow_unattended_merge": True, "max_auto_resolutions": 2}
        jid = eng.start("code-and-ship", base_input(repo, config=cfg)).job_id
        st = eng.run(jid)
        w1 = expect_wait(st, "ask_pr_decision")
        assert len(cast(dict[str, Any], st.state)["revisions"]) == 2
        reply_choice(eng, jid, w1, "fix", "add boundary guard")
        w2 = expect_wait(eng.run(jid), "ask_pr_decision")
        assert gates == 3
        reply_choice(eng, jid, w2, "fix")
        st3 = eng.run(jid)
        data = cast(dict[str, Any], st3.state)
        assert st3.phase == "completed" and len(data["revisions"]) == 4
        assert data["revisions"][0]["base_sha"] == initial_baseline
        assert (
            data["pr"]["attempts"][-1]["merge"]["status"] == "merged"
            and len(data["pr"]["attempts"]) == 4
        )
        assert [d["action"] for d in data["pr_decisions"]] == ["fix", "fix"]
        assert (
            sorted({r["revision"] for r in data["code_reviews"]}) == [0]
            and len(data["code_reviews"]) == 2
        )
        orch = [c for c in al.calls if c.role == "orchestrator"]
        assert [c.expects_tool for c in orch] == [
            "submit_assessment",
            *["submit_gate_decision"] * 4,
        ]
        assert all(not c.is_continue for c in orch) and len({c.handle for c in orch}) == len(orch)


def test_checkpointed_policy_immunity_and_bounded_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, gitignore="/.custom-cache/\n")
    for k, v in {
        "ALLOW_UNATTENDED_MERGE": "true",
        "MAX_AUTO_RESOLUTIONS": "0",
        "MAX_READINESS_RETRIES": "2",
        "READINESS_POLL_SECONDS": "0.01",
        "READINESS_TIMEOUT_SECONDS": "1.0",
        "ARTIFACT_MIRROR_DIR": ".custom-cache/steward",
    }.items():
        monkeypatch.setenv(f"STEW_ENGINE_CODING_{k}", v)
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(15, flip_dirty_on_views=[8, 10]))
    policy = Path(os.environ["XDG_CONFIG_HOME"]) / "castle-steward-engine/coding-policies.toml"
    policy.parent.mkdir(parents=True)
    policy.write_text(
        "[defaults]\nmax_readiness_retries = 1\nmerge_method = 'merge'\n"
        "allowed_skills = {orchestrator = ['lint'], coder = ['test'], reviewer = ['test']}\n"
        "[repos.repo-main]\nmerge_method = 'squash'\nrequire_human_code_review = true\n"
        "allowed_skills.coder = ['build']\n"
    )
    job = {
        "task": "Env test",
        "checkout": repo,
        "config": {"require_human_code_review": False, "allowed_skills": {"reviewer": None}},
    }
    gates = (("request_changes", "g1"), ("merge", "g2"), ("merge", "g3"), ("merge", "g4"))
    handler = coding_handler(gh=gh, commit_file="e.txt", gates=gates)
    with coding_engine(tmp_path, "env", handler, project_skills=("lint", "build")) as eng:
        jid = eng.start("code-and-ship", job).job_id
        st = eng.run(jid)
        w1 = expect_wait(st, "ask_pr_decision")
        assert cast(dict[str, Any], st.state)["retries"]["auto_resolutions"] == 0
        policy.write_text("[")
        for k, v in {
            "ALLOW_UNATTENDED_MERGE": "false",
            "MAX_AUTO_RESOLUTIONS": "99",
            "MAX_READINESS_RETRIES": "99",
            "ARTIFACT_MIRROR_DIR": ".other-cache/steward",
        }.items():
            monkeypatch.setenv(f"STEW_ENGINE_CODING_{k}", v)
        reply_choice(eng, jid, w1, "fix", "fix")
        st = eng.run(jid)
        w2 = expect_wait(st, "ask_pr_decision")
        assert "mergeStateStatus is DIRTY" in (w2.wait.context or "")
        ed = cast(dict[str, Any], st.state)
        p = ed["setup"]["config"]
        assert (
            p["merge_method"],
            p["require_human_code_review"],
            p["allow_unattended_merge"],
            p["max_auto_resolutions"],
            p["max_readiness_retries"],
            p["artifact_mirror_dir"],
        ) == ("squash", False, True, 0, 1, ".custom-cache/steward")
        assert RoleSkills.model_validate(p["allowed_skills"]) == RoleSkills(
            orchestrator=("lint",), coder=("build",), reviewer=None
        )
        assert ed["retries"]["readiness_checks"] == 2
        attempts = ed["pr"]["attempts"]
        assert all(a["context_ref"].startswith(f".custom-cache/steward/{jid}/") for a in attempts)
        assert stat.S_IMODE((repo / attempts[-1]["context_ref"]).stat().st_mode) == 0o444
        assert not (repo / ".other-cache").exists()
        reply_choice(eng, jid, w2, "fix", "ship")
        assert eng.run(jid).phase == "completed" and gh.read()["state"] == "MERGED"
        assert not (repo / ".custom-cache/steward" / str(jid)).exists()
        assert (eng.store.artifacts_dir(jid) / "merge-context-a1.md").is_file()


def test_stop_interrupts_ci_polling_and_resumes_to_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert CodingConfig().readiness_timeout_seconds == 3600.0
    _, _, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        "pause-ci",
        21,
        config={"readiness_poll_seconds": 10.0, "readiness_timeout_seconds": 60.0},
        pending_views=100,
        pending_merge_state="BLOCKED",
        checks=_CI_OK,
    )
    with coding_engine(tmp_path, "pause", coding_handler(gh=gh)) as eng:
        jid = eng.start("ship", inputs).job_id
        holder: dict[str, Any] = {}
        t = threading.Thread(target=lambda: holder.setdefault("st", eng.run(jid)))
        t.start()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and t.is_alive():
            if gh.read().get("views", 0) >= 1:
                break
            time.sleep(0.02)
        else:
            eng.pause(jid)
            t.join(timeout=6.0)
            pytest.fail("check_readiness never entered pending CI polling")
        pause_started = time.monotonic()
        eng.pause(jid)
        t.join(timeout=6.0)
        assert not t.is_alive() and time.monotonic() - pause_started < 5.0
        assert holder["st"].phase == "paused"
        eng.resume(jid)
        gh.update(pending_views=0)
        final = eng.run(jid)
        assert final.phase == "completed"
        assert (
            cast(dict[str, Any], final.state)["pr"]["attempts"][-1]["merge"]["status"] == "merged"
        )


def test_ship_resumes_after_opening_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, head, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        "no-pr",
        33,
        config={"allow_unattended_merge": False},
        no_pr=True,
        checks=_CI_OK,
    )

    def _on_open_pr(ctx: FakeTurnContext) -> None:
        assert "existing PR" not in ctx.prompt
        gh.update(headRefOid=head, no_pr=False)
        assert not ctx.call_tool("check_done", {}).is_error

    p = AgentProfiles()
    no_simp = QuotaSnapshot(
        by_model={
            s.agent: {str(s.model): QuotaReading(blocked=True)}
            for s in (p.fable_high, p.astra_high, p.neon_high)
        }
    )
    al = fake_al(coding_handler(gh=gh, pr=_on_open_pr), quota=no_simp)
    st_dir = tmp_path / "st-resume"
    with Engine(state_dir=st_dir, agent_layer=al, workflows=WORKFLOWS) as eng:
        inputs.update(difficulty="high", orchestrator=p.opus_high.model_dump())
        jid = eng.start("ship", inputs).job_id
        pw = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
    with Engine(state_dir=st_dir, agent_layer=al, workflows=WORKFLOWS) as eng2:
        reply_choice(eng2, jid, pw, "merge")
        done = eng2.run(jid)
        data = cast(dict[str, Any], done.state)
        assert done.phase == "completed" and data["pr"]["number"] == 33
        assert data["pr"]["attempts"][-1]["merge"]["status"] == "merged"


def test_ship_unpushed_branch_keeps_coder_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, "unpushed", 55, checks=_CI_OK)
    gh.update(headRefOid=_git(repo, "rev-parse", "HEAD^"))
    ships = gates = 0

    def _rep_pr(ctx: FakeTurnContext) -> None:
        nonlocal ships
        ships += 1
        assert "existing PR #55" in ctx.prompt
        gh.update(headRefOid=_git(repo, "rev-parse", "HEAD"))
        assert not ctx.call_tool("check_done", {}).is_error

    def _rep_gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        assert prompt_templates.SHIP_DEFAULT_TASK in ctx.prompt
        gate_tool(ctx, "request_changes" if gates == 1 else "merge", f"g{gates}")

    al = fake_al(
        coding_handler(gh=gh, commit_file="auth.py", pr=_rep_pr, submit_gate_decision=_rep_gate)
    )
    with Engine(state_dir=tmp_path / "st-rep", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start("ship", {**inputs, "pr_number": 55}).job_id
        data = cast(dict[str, Any], eng.run(jid).state)
        assert (
            ships == gates == 2 and data["pr"]["number"] == 55 and len(data["pr"]["attempts"]) == 2
        )
        assert data["pr"]["attempts"][-1]["merge"]["status"] == "merged"
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
        coder = [c for c in al.calls if c.role == "coder"]
        assert len({c.handle for c in coder}) == 1 and [c.is_continue for c in coder] == [
            False,
            True,
            True,
        ]
        assert [c.expects_tool or c.expects_check for c in coder] == [
            "pr",
            "submit_pr_resolution",
            "pr",
        ]


def test_ship_open_pr_syncs_before_inspection_and_mirror_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, "open-pr", 77, checks=_CI_OK)
    al = fake_al(coding_handler(gh=gh))
    write_artifact, mirrored = coding_ship.atomic_write_text, []

    def _inspect_synced(path: Path) -> Any:
        assert al.synced_workdirs == [path] == [repo]
        return fake_inspect()

    def _write_after_sync(path: Path, text: str, *, mode: int | None = None) -> None:
        if path.is_relative_to(repo):
            assert al.synced_workdirs == [repo]
            mirrored.append(path)
        write_artifact(path, text, mode=mode)

    monkeypatch.setattr(al, "inspect_config", _inspect_synced)
    monkeypatch.setattr(coding_ship, "atomic_write_text", _write_after_sync)
    with Engine(state_dir=tmp_path / "st-open", agent_layer=al, workflows=WORKFLOWS) as eng:
        done = eng.run(eng.start("ship", inputs).job_id)
        data = cast(dict[str, Any], done.state)
        assert done.phase == "completed" and mirrored and "coordination" not in data
        assert (
            data["pr"]["number"] == 77 and data["pr"]["attempts"][0]["merge"]["status"] == "merged"
        )
        assert [c.role for c in al.calls] == ["orchestrator", "retrospective", "retrospective"]
        state = ShipState.model_validate(data)
        assert state.task_text is None and task_summary(state) == prompt_templates.SHIP_DEFAULT_TASK


@pytest.mark.parametrize(
    ("pr", "extra", "error", "pattern"),
    [
        (None, {"gh_error": "auth"}, GitHubError, "auth"),
        (99, {"state": "CLOSED"}, ValueError, "expected OPEN"),
        (99, {"headRefName": "other"}, ValueError, "branch"),
        (None, None, ValueError, "detached HEAD"),
    ],
    ids=["auth", "closed", "wrong-branch", "detached"],
)
def test_ship_setup_fails_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pr: int | None,
    extra: dict[str, Any] | None,
    error: type[Exception],
    pattern: str,
) -> None:
    repo, _, _, inputs = ship_fixture(tmp_path, monkeypatch, "fail-fast", 99, **(extra or {}))
    if extra is None:
        _git(repo, "checkout", "--detach", "HEAD")
    al = fake_al(lambda _c: pytest.fail("agent must not run"))
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as eng:
        run_error(eng, "ship", {**inputs, "pr_number": pr}, error, pattern)
    assert not al.calls


def test_ship_merge_after_merging_main_and_empty_feedback_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, gh, ship_in = ship_fixture(
        tmp_path, monkeypatch, "merge-main", 18, changed_files=1, additions=1, commits=2
    )
    for i in (1, 2):
        _commit(tmp_path / "merge-main-main", f"m{i}.py", "x = 1\n" * 10, f"m{i}")
    merges = iter((False, True))

    def _on_resolve(ctx: FakeTurnContext) -> None:
        if next(merges):
            _git(repo, "merge", "--no-edit", "main")
        assert not ctx.call_tool("submit_pr_resolution", {"responses": []}).is_error

    gates = ("request_changes", "request_changes", "merge")
    handler = coding_handler(gh=gh, gates=gates, submit_pr_resolution=_on_resolve)
    with coding_engine(tmp_path, "merge-main", handler) as eng:
        jid = eng.start("ship", ship_in).job_id
        assert eng.run(jid).phase == "completed"
        head = _git(repo, "rev-parse", "HEAD")[:7]
        ws = CodingWorkflowStats.model_validate(eng.stats()[0].workflow_stats)
        assert (ws.final_diff, ws.commit_count) == (DiffStats(files=1, added=1, deleted=0), 2)
        d = node_summaries(eng, jid)
        assert [s.summary for s in d["resolve_pr_feedback"]] == [
            "no comment replies",
            f"`{head}` · `2 files, +20 / -0`",
        ]
        assert d["verify_merge"][0].summary == "`1 file, +1 / -0` · 2 commits"


@pytest.mark.parametrize(
    ("decision", "late_comment"), [("request_changes", True), ("merge", True), ("merge", False)]
)
def test_merge_gate_repair_refreshes_late_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str, late_comment: bool
) -> None:
    blocked = decision == "merge"
    _, _, gh, ship_in = ship_fixture(
        tmp_path,
        monkeypatch,
        "late-feedback",
        7,
        config={"max_auto_resolutions": 1},
        mergeStateStatus="DIRTY" if blocked else "CLEAN",
    )
    decisions = iter((decision, "escalate"))

    def gate(ctx: FakeTurnContext) -> None:
        verdict = next(decisions)
        if verdict != "escalate":
            extra = (
                {"review_threads": [gh_thread(gh_tcomment(101, "guard zero"))]}
                if late_comment
                else {}
            )
            gh.update(mergeStateStatus="CLEAN" if blocked else "DIRTY", **extra)
        gate_tool(ctx, verdict, "review")

    def resolve(ctx: FakeTurnContext) -> None:
        assert (
            late_comment and "[thread-101] (required)" in ctx.prompt and "guard zero" in ctx.prompt
        )
        assert not ctx.call_tool(
            "submit_pr_resolution", {"responses": [pr_resp("thread-101")]}
        ).is_error

    handler = coding_handler(gh=gh, submit_gate_decision=gate, submit_pr_resolution=resolve)
    with coding_engine(tmp_path, "late", handler) as eng:
        result = eng.run(eng.start("ship", ship_in).job_id)
        state = ShipState.model_validate(result.state)
        assert result.phase == "waiting" and state.pr is not None
        first = state.pr.attempts[0]
        assert first.readiness and first.readiness.ready != blocked
        assert first.repair_readiness and first.repair_readiness.ready == blocked
        assert state.retries.auto_resolutions == int(late_comment)
        assert bool(state.posted_pr_replies) == late_comment


def test_pr_feedback_replies_and_deferrals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry, "interruptible_sleep", lambda _d, _s=None: None)
    feedback = "guard zero\n\n```python\ndef first():\n    pass\n\n\ndef second():\n    pass\n```"
    indented_code = "      pass\n\n\n  def second():"
    repo, head0, gh, ship_in = ship_fixture(
        tmp_path,
        monkeypatch,
        "pr-fb-e2e",
        51,
        config={"max_auto_resolutions": 3},
        checks=_CI_OK,
        review_threads=[gh_thread(gh_tcomment(101, feedback))],
        changed_files=1,
        additions=1,
        deletions=1,
        commits=1,
    )
    gh.update(
        reviews=[gh_review(201, "CHANGES_REQUESTED", head0, "rename helper")],
        reply_error_after_post=True,
    )
    resolves, gates, heads = 0, 0, [head0]

    def _on_gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        doc = ctx_doc(repo, ctx.prompt)
        if gates == 1:
            assert all(
                t in doc for t in ("## Open Pull Request Feedback", "[thread-101]", indented_code)
            )
        elif gates == 2:
            assert "## Deferred Pull Request Comments" in doc and "[thread-101]" in doc
            assert "## Disagreed Pull Request Comments" in doc and "[review-201]" in doc
        elif gates == 3:
            assert "actually required now" in doc
        else:
            assert "## Deferred Pull Request Comments" not in doc
        gate_tool(ctx, "merge" if gates in (1, 3) else "request_human_approval", f"g{gates}")

    def _on_resolve(ctx: FakeTurnContext) -> None:
        nonlocal resolves
        resolves += 1
        if resolves == 1:
            assert all(
                t in ctx.prompt
                for t in ("[thread-101] (required)", "[review-201] (required)", indented_code)
            )
            assert "## Original task" not in ctx.prompt
            resps = [
                pr_resp("thread-101", "deferred", "later"),
                pr_resp("review-201", "disagreed", "clear"),
            ]
        else:
            assert "actually required now" in ctx.prompt and "[review-201]" not in ctx.prompt
            heads.append(_commit(repo, "app.py", "x = 2\n", "guard zero"))
            resps = [pr_resp("thread-101")]
        assert not ctx.call_tool("submit_pr_resolution", {"responses": resps}).is_error

    al = fake_al(
        coding_handler(gh=gh, submit_gate_decision=_on_gate, submit_pr_resolution=_on_resolve)
    )
    with Engine(state_dir=tmp_path / "st-e2e", agent_layer=al, workflows=WORKFLOWS) as eng:
        jid = eng.start("ship", ship_in).job_id
        w1 = expect_wait(eng.run(jid), "ask_pr_decision")
        d1 = {d.label: d.body for d in w1.wait.details}
        assert "thread-101" in d1["Deferred (1)"] and "review-201" in d1["Disagreements (1)"]
        assert [c.expects_tool or c.expects_check for c in al.calls if c.role == "coder"] == [
            "submit_pr_resolution"
        ]

        live = gh.read()
        live["review_threads"][0]["comments"]["nodes"].append(
            gh_tcomment(102, "actually required now", ts="2026T05Z")
        )
        gh.write(live)
        reply_choice(eng, jid, w1, "merge")
        w2 = expect_wait(eng.run(jid), "ask_pr_decision")
        assert not any(d.label.startswith("Deferred") for d in w2.wait.details)
        reply_choice(eng, jid, w2, "merge")
        done = eng.run(jid)
        fs = ShipState.model_validate(done.state)
        posted = gh.read()["posted_replies"]
        assert done.phase == "completed" and not fs.deferred_pr_comments()
        assert [i.reply_id for i in fs.posted_pr_replies] == [i["id"] for i in posted]
        assert [p["body"].split("\n\n<!-- castle-steward-reply:")[0] for p in posted] == [
            "Deferred. later",
            "In response to https://example.test/r/201:\n\nDisagreed. clear",
            f"Fixed in {heads[-1]}.",
        ]
        assert posted[0]["endpoint"].endswith("/pulls/51/comments/101/replies")
        assert posted[1]["endpoint"].endswith("/issues/51/comments")
        (rw,) = [
            e
            for e in eng.events(jid)
            if isinstance(e, events.JobWarningEvent) and e.code == "external_retry"
        ]
        assert rw.node == "post_pr_replies" and rw.details["delay_seconds"] == 5

        (row,) = eng.stats()
        ws = CodingWorkflowStats.model_validate(row.workflow_stats)
        assert (row.phase, row.planned_wait_count, row.escalation_wait_count) == ("completed", 2, 0)
        assert (
            ws.difficulty,
            ws.pr_number,
            ws.pr_merged,
            ws.stage3_fix_rounds,
            ws.commit_count,
        ) == ("low", 51, True, 2, 1)
        assert ws.pr_comments == PrCommentCounts(total=2, fixed=1, disagreed=1)
        assert ws.final_diff == DiffStats(files=1, added=1, deleted=1)
        d = node_summaries(eng, jid)
        assert d["resolve_ship_setup"][0].summary in (
            "Orchestrator: gemini-4-neon-high · Auto-merge: on · PR #51",
            "Orchestrator: gpt-6.3-astra high · Auto-merge: on · PR #51",
        )
        assert [s.summary for s in d["check_readiness"]] == [
            "**Ready** · 2 open comments",
            "**Ready**",
            "**Ready** · 1 open comment",
            "**Ready**",
            "**Ready**",
        ]
        assert [s.summary for s in d["merge_gate"]] == [
            *["**merge**", "**request human approval**"] * 2
        ]
        th = "[thread-101](https://example.test/c/101) @alice `app.py:1`"
        rv = "[review-201](https://example.test/r/201) @bob"
        assert [s.model_dump(exclude={"body", "links"}) for s in d["resolve_pr_feedback"]] == [
            {
                "summary": "0 fixed · 1 deferred · 1 disagreed",
                "details": {
                    "label": "PR comment dispositions (2)",
                    "body": f"- {th} **deferred** — later\n- {rv} **disagreed** — clear",
                },
            },
            {
                "summary": "1 fixed · 0 deferred · 0 disagreed · `1 file, +1 / -1`",
                "details": {"label": "PR comment dispositions (1)", "body": f"- {th} **fixed**"},
            },
        ]
        assert [s.summary for s in d["post_pr_replies"]] == [
            "`thread-101`",
            "`review-201`",
            "`thread-101`",
        ]
        assert d["ship_pr"][0].summary == f"`{heads[-1][:7]}`"
        assert d["ship_pr"][0].links == (
            waits.Link(url=AnyHttpUrl("https://example.test/pr/51"), label="PR #51"),
        )


def test_reply_only_escalation_expires_fix_note_and_skips_ship(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r_esc, esc_head, gh_esc, ship_esc = ship_fixture(
        tmp_path,
        monkeypatch,
        "reply-only-esc",
        53,
        config={"max_auto_resolutions": 2},
        checks=_CI_FAIL,
        review_threads=[gh_thread(gh_tcomment(30, "required thread"))],
        issue_comments=[gh_comment(99, "optional fyi", user="carol")],
    )
    esc_resolves = 0

    def _on_reply_esc_resolve(ctx: FakeTurnContext) -> None:
        nonlocal esc_resolves
        esc_resolves += 1
        if esc_resolves == 1:
            assert "keep-scope-tight" in ctx.prompt
            st = gh_esc.read()
            st["pending_views"], st["checks"][0]["conclusion"] = st["views"] + 1, "SUCCESS"
            gh_esc.write(st)
            resps = [pr_resp("thread-30", "deferred", "later")]
        else:
            assert "keep-scope-tight" not in ctx.prompt and "[thread-31] (required)" in ctx.prompt
            assert "guard empty input" in ctx.prompt
            assert ctx.active_turn.context["required_comment_ids"] == ["thread-31"]
            resps = [pr_resp("comment-99", "deferred", "skip"), pr_resp("thread-31")]
        assert not ctx.call_tool("submit_pr_resolution", {"responses": resps}).is_error

    h_esc = coding_handler(
        gh=gh_esc,
        gates=("escalate", "request_changes", "merge"),
        submit_pr_resolution=_on_reply_esc_resolve,
    )
    with coding_engine(tmp_path, "reply-esc", h_esc) as eng:
        jid = eng.start("ship", ship_esc).job_id
        reply_choice(
            eng, jid, expect_wait(eng.run(jid), "ask_pr_decision"), "fix", "keep-scope-tight"
        )
        w_esc2 = expect_wait(eng.run(jid), "ask_pr_decision")
        live = gh_esc.read()
        live["review_threads"].append(gh_thread(gh_tcomment(31, "guard empty input")))
        gh_esc.write(live)
        reply_choice(eng, jid, w_esc2, "fix")
        assert eng.run(jid).phase == "completed" and esc_resolves == 2
        assert _git(r_esc, "rev-parse", "HEAD") == esc_head and "ship_pr" not in node_summaries(
            eng, jid
        )
        _, _, rep = gh_esc.read()["posted_replies"]
        assert rep["endpoint"].endswith("/pulls/53/comments/31/replies")
        assert rep["body"].startswith(f"Fixed in {esc_head}.\n\n<!-- castle-steward-reply:")


def test_pr_decision_rechecks_and_certifies_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        "merge-cert",
        55,
        config={"allow_unattended_merge": False, "max_auto_resolutions": 0},
        checks=[{"name": "mar", "status": "COMPLETED", "conclusion": "FAILURE"}],
        title="Fix header",
    )
    gates = (("request_changes", "g1"), ("request_changes", "g2"), ("merge", "g3"))
    with coding_engine(tmp_path, "recheck", coding_handler(gh=gh, gates=gates)) as eng:
        jid = eng.start("ship", {**inputs, "pr_number": 55}).job_id
        w1 = expect_wait(eng.run(jid), "ask_pr_decision", escalation=True)
        assert isinstance(w1.wait, waits.QuestionsWait)
        assert w1.wait.badge == waits.WaitBadge(label="Blocked", tone="blocked")
        assert w1.wait.subject and w1.wait.subject.label == "PR #55: Fix header"
        q1 = w1.wait.questions[0]
        assert q1.prompt == "How should the Engine proceed?" and not q1.allow_other
        assert [o.id for o in q1.options] == ["fix", "wait", "stop"]
        assert q1.options[1].label == "Recheck PR status"
        assert [o.note for o in q1.options] == [
            waits.NotePolicy.OPTIONAL,
            waits.NotePolicy.NONE,
            waits.NotePolicy.NONE,
        ]
        reply_choice(eng, jid, w1, "wait")
        w2 = expect_wait(eng.run(jid), "ask_pr_decision")
        gh.update(checks=[{"name": "mar", "status": "COMPLETED", "conclusion": "SUCCESS"}])
        reply_choice(eng, jid, w2, "wait")
        w3 = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
        assert isinstance(w3.wait, waits.QuestionsWait)
        assert w3.wait.badge == waits.WaitBadge(label="Ready to Merge", tone="ready")
        assert w3.wait.questions[0].options[0].label == "Approve & merge PR"
        assert w3.wait.questions[0].options[1].note is waits.NotePolicy.REQUIRED
        with pytest.raises(ValueError, match="note"):
            reply_choice(eng, jid, w3, "fix")
        reply_choice(eng, jid, w3, "merge")
        assert eng.run(jid).phase == "completed" and gh.read()["state"] == "MERGED"


def test_pending_timeout_and_new_comment_voids_certification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {
        "allow_unattended_merge": False,
        "max_auto_resolutions": 0,
        "readiness_timeout_seconds": 0.0,
    }
    _, _, gh, inputs = ship_fixture(
        tmp_path, monkeypatch, "pending-wait", 56, config=config, pending_views=2
    )
    gate_ctxs: list[str] = []

    def gate(ctx: FakeTurnContext) -> None:
        gate_ctxs.append(ctx_doc(ctx.workdir, ctx.prompt))
        gate_tool(ctx)

    handler = coding_handler(gh=gh, submit_gate_decision=gate)
    with coding_engine(tmp_path, "pending", handler) as eng:
        jid = eng.start("ship", {**inputs, "pr_number": 56}).job_id
        wp = expect_wait(eng.run(jid), "ask_ci_wait")
        assert isinstance(wp.wait, waits.QuestionsWait) and not gate_ctxs
        assert [o.id for o in wp.wait.questions[0].options] == ["wait", "fix", "stop"]
        assert wp.wait.questions[0].options[0].label == "Recheck PR status"
        assert wp.wait.questions[0].options[1].label == "Send back to the coding agent (1 turn)"
        assert wp.wait.context and "merge gate" in wp.wait.context
        gh.update(pending_views=0)
        reply_choice(eng, jid, wp, "wait")
        wp2 = expect_wait(eng.run(jid), "ask_pr_decision")
        assert len(gate_ctxs) == 1 and "Human PR Decision History" not in gate_ctxs[0]
        gh.update(review_threads=[gh_thread(gh_tcomment(701, "new blocker"))])
        reply_choice(eng, jid, wp2, "merge")
        wp3 = expect_wait(eng.run(jid), "ask_pr_decision")
        assert len(gate_ctxs) == 2
        reply_choice(eng, jid, wp3, "merge")
        assert eng.run(jid).phase == "completed" and len(gate_ctxs) == 2
        assert gh.read()["state"] == "MERGED"


def test_merge_certification_requires_verdict_and_survives_wait(tmp_path: Path) -> None:
    head = "a" * 40
    snap = make_readiness(58, head)
    dec_m = PrDecisionRecord(
        revision=0, head_sha=head, target=snap.target, fix_round=0, action=PrDecisionAction.MERGE
    )
    ungated = ShipState(
        input=ShipInput(checkout=tmp_path, difficulty="low", pr_number=58),
        pr=PullRequest(number=58, attempts=(PrAttempt(head_sha=head, readiness=snap),)),
        pr_decisions=[dec_m],
    )
    assert not ungated.merge_certified_for_current_snapshot()
    dec_w = dec_m.model_copy(update={"action": PrDecisionAction.WAIT})
    att_ok = PrAttempt(head_sha=head, verdict=MergeGateDecision(decision="merge", reason="ok"))
    gated = ungated.model_copy(
        update={
            "pr": PullRequest(
                number=58, attempts=(att_ok, PrAttempt(head_sha=head, readiness=snap))
            ),
            "pr_decisions": [dec_m, dec_w],
        }
    )
    assert gated.merge_certified_for_current_snapshot()


def _eval_rows(eng: Engine) -> list[tuple[str, str, str | None, float]]:
    with eng.store._engine.connect() as conn:
        return [
            (r, m, e, s)
            for r, m, e, s in conn.exec_driver_sql(
                "SELECT e.rater, e.model, e.reasoning_effort, s.score "
                "FROM evaluations e JOIN evaluation_scores s ON s.evaluation_id = e.id "
                "WHERE s.category = 'correctness' ORDER BY e.rater"
            ).all()
        ]


def test_pr_retrospective_skill_validation_and_best_effort_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version, body = coding_retrospective.load_skill()
    assert version == 1 and body.startswith("# pr-retrospective") and not body.startswith("---")
    with pytest.raises(ValueError, match="rubric_version"):
        coding_retrospective._parse_skill("---\nname: x\n---\n# body\n")
    schema = coding_retrospective.PrRetrospectiveSubmission.model_json_schema()
    assert "higher is better" in schema["description"].lower()
    axes = (
        "value",
        "correctness",
        "risk_control",
        "reversibility",
        "code_health",
        "verification",
        "strategy",
    )
    assert all("higher is better" in schema["properties"][a]["description"].lower() for a in axes)
    for bad in (0, 11, True, 8.5):
        with pytest.raises(ValidationError):
            coding_retrospective.PrRetrospectiveSubmission.model_validate(
                {**RETRO_PAYLOAD, "value": bad}
            )

    def _run_retro(
        name: str, num: int, on_retro: Any = None, **al_kw: Any
    ) -> tuple[Any, list[Any], list[Any], dict[str, Any]]:
        _, _, gh, ship_in = ship_fixture(tmp_path, monkeypatch, name, num)
        handler = coding_handler(gh=gh, submit_pr_retrospective=on_retro or submit_retro)
        with coding_engine(tmp_path, name, handler, **al_kw) as eng:
            jid = eng.start("ship", ship_in).job_id
            done = eng.run(jid)
            assert done.phase == "completed" and "cleanup" in node_summaries(eng, jid)
            return done, _eval_rows(eng), list(eng.events(jid)), cast(dict[str, Any], done.state)

    by_model = {
        "gpt-6.3-astra": {**RETRO_PAYLOAD, "correctness": 8, "summary": "Astra view."},
        "gemini-4-neon-medium": {**RETRO_PAYLOAD, "correctness": 9, "summary": "Neon view."},
    }

    def _on_ok(ctx: FakeTurnContext) -> None:
        assert "rubric_version:" not in ctx.prompt and "check_done" in ctx.prompt
        submit_retro(ctx, **by_model[ctx.agent.model or ""])

    done_ok, rows_ok, _, st_ok = _run_retro("retro-ok", 81, _on_ok)
    assert done_ok.warning_count == 0
    assert rows_ok == [
        ("astra_medium", "gpt-6.3-astra", "medium", 8.0),
        ("neon_medium", "gemini-4-neon-medium", None, 9.0),
    ]

    job = Mock()
    job.available_agents.return_value = {
        **AGENTS_WITH_SKILLS,
        "codex": AvailableAgent(agent="codex", session_mcp=True),
    }
    job.agent_quota.return_value = QuotaSnapshot()
    update = coding_retrospective.prepare(ShipState.model_validate(st_ok), job)
    assert [i.rater for i in update["pr_retrospective_targets"]] == ["neon_medium"]
    assert job.warn.call_args.args[0] == "pr_retrospective_skipped"
    assert (
        "astra_medium" in job.warn.call_args.args[1] and "al upgrade" in job.warn.call_args.args[1]
    )

    done_p, rows_p, evs_p, _ = _run_retro(
        "retro-partial",
        82,
        lambda c: (
            FakeTurnOutcome(state="failed", error="provider 503")
            if c.agent.agent == "codex"
            else submit_retro(c, correctness=9, summary="Neon only.")
        ),
    )
    assert not done_p.active_turns and rows_p == [
        ("neon_medium", "gemini-4-neon-medium", None, 9.0)
    ]
    assert any(
        isinstance(e, events.JobWarningEvent) and e.code == "best_effort_failed" for e in evs_p
    )

    blocked = QuotaSnapshot(
        by_model={
            "codex": {"gpt-6.3-astra": QuotaReading(blocked=True)},
            "antigravity": {"gemini-4-neon-medium": QuotaReading(blocked=True)},
        }
    )
    _, rows_b, evs_b, _ = _run_retro("retro-empty", 83, quota=blocked)
    assert not rows_b and any(
        isinstance(e, events.JobWarningEvent) and e.code == "pr_retrospective_skipped"
        for e in evs_b
    )

    unmerged = ShipState(input=ShipInput(checkout=tmp_path, difficulty="low")).model_copy(
        update={"pr": PullRequest.ship(None, number=83, head_sha="a" * 40)}
    )
    with pytest.raises(ValueError, match="verified merged"):
        coding_retrospective.prepare(unmerged, cast(Any, None))

    q_calls = 0

    def _flaky_quota(_wd: Path | None = None) -> QuotaSnapshot:
        nonlocal q_calls
        q_calls += 1
        if q_calls > 1:
            raise AgentLayerError("quota timeout")
        return QuotaSnapshot()

    _, _, evs_q, _ = _run_retro("retro-qerr", 84, quota=_flaky_quota)
    assert any(
        isinstance(e, events.JobWarningEvent)
        and e.code == "pr_retrospective_skipped"
        and "quota timeout" in e.message
        for e in evs_q
    )


@pytest.mark.parametrize(
    "move",
    [
        "before_approval",
        "in_turn",
        "at_merge",
        "adopt",
        "tampered",
        "unexpected_push",
        "fix_unexpected_push",
        "gate_update",
        "retarget",
        "fix",
        "replay",
        "merged",
        "merged_in_turn",
        "parked",
        "registering",
        "no_poll",
        "refused",
    ],
)
def test_proven_base_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move: str) -> None:
    repo, head, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        "update",
        42,
        config={
            "allow_unattended_merge": False,
            "max_auto_resolutions": int(move in ("unexpected_push", "gate_update")),
            "readiness_timeout_seconds": 0 if move == "no_poll" else 300 if move == "parked" else 5,
            "readiness_poll_seconds": 90 if move == "parked" else 0.01,
        },
    )
    main = tmp_path / "update-main"
    _git(repo, "remote", "add", "origin", str(main))
    base = _commit(main, "other", "base", "advance main")
    tree = (
        _git(main, "rev-parse", "main^{tree}")
        if move == "tampered"
        else _git(main, "merge-tree", "--write-tree", head, base)
    )
    new = _git(main, "commit-tree", tree, "-p", head, "-p", base, "-m", "merge")

    def _change(**f: Any) -> None:
        gh.update(baseRefOid=base, **f)

    if move == "adopt":
        _change(headRefOid=new)
    elif move in ("in_turn", "no_poll", "refused"):
        err = {"update_error": "HTTP 403: missing permission"} if move == "refused" else {}
        _change(mergeStateStatus="BEHIND", updated_head=new, **err)
        ready = pr_readiness(repo, head, 42)
        assert ready.needs_update and not ready.ready and not ready.reasons

    gates: list[str] = []

    def gate(ctx: FakeTurnContext) -> None:
        if ctx.active_turn.expects_tool == "submit_pr_resolution":
            assert new in ctx.prompt and _git(repo, "rev-parse", "HEAD") == new
            if move == "fix":
                assert "confirm the test coverage" in ctx.prompt
            ctx.call_tool("submit_pr_resolution", {"responses": []})
            return
        if ctx.active_turn.expects_tool == "submit_pr_retrospective":
            submit_retro(ctx)
            return
        gates.append(ctx.prompt)
        if len(gates) == 1 and move in ("unexpected_push", "gate_update"):
            _change(headRefOid=base if move == "unexpected_push" else new)
            gate_tool(ctx, "request_changes", "fix")
            return
        gate_tool(ctx, "merge", "approved")

    al, delays = fake_al(gate), []
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as engine:
        job = engine.start("ship", inputs).job_id
        if move == "unexpected_push":
            with pytest.raises(github.BranchChangedError, match="Unexpected PR history"):
                engine.run(job)
            assert _git(repo, "rev-parse", "HEAD") == head
            return
        result = engine.run(job)
        if move == "gate_update":
            first = ShipState.model_validate(result.state).pr.attempts[0]  # type: ignore[union-attr]
            assert len(gates) == 2 and first.head_sha == head
            assert first.verdict and first.verdict.decision == "request_changes"
            assert first.readiness and first.readiness.head_sha == head
            assert first.repair_readiness and first.repair_readiness.head_sha == new
            return
        wait = result.pending_waits[0]
        assert "merges" not in gh.read()
        if move == "at_merge":
            _change(merge_failure=[422, {"mergeStateStatus": "BEHIND"}], updated_head=new)
        elif move == "fix_unexpected_push":
            pushed = _git(
                main, "commit-tree", _git(main, "rev-parse", "HEAD^{tree}"), "-p", head, "-m", "ext"
            )
            _change(headRefOid=pushed, review_threads=[gh_thread(gh_tcomment(40, "regression"))])
        elif move == "registering":
            _change(
                headRefOid=new,
                pending_views=gh.read()["views"] + 2,
                pending_checks=[],
                pending_merge_state="BLOCKED",
            )
        elif move == "parked":
            delays = fake_polling_clock(monkeypatch)
            parked_fail = [
                422,
                {
                    "headRefOid": new,
                    "mergeStateStatus": "BLOCKED",
                    "checks": [{"context": "policy", "state": "PENDING"}],
                },
            ]
            _change(merge_failure=parked_fail)
        elif move in ("merged", "merged_in_turn"):
            _change(merge_failure=[422, {"state": "MERGED", "headRefOid": new, "merges": 1}])
            if move == "merged":
                monkeypatch.setattr(
                    coding_ship,
                    "time",
                    SimpleNamespace(time=lambda: time.time() + 3600, monotonic=time.monotonic),
                )
        elif move == "retarget":
            _change(baseRefName="release")
        elif move not in ("in_turn", "no_poll", "refused"):
            _change(headRefOid=new)
        if move == "replay":
            _git(repo, "merge", "--ff-only", new)
        is_fix = move in ("fix", "fix_unexpected_push")
        reply_choice(
            engine,
            job,
            wait,
            "fix" if is_fix else "merge",
            "confirm the test coverage" if is_fix else None,
        )

    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS) as engine:
        if move in ("tampered", "retarget", "fix_unexpected_push"):
            pat = (
                r"Unexpected PR history.*fresh ship"
                if move == "fix_unexpected_push"
                else r"conflict-free|branches changed"
            )
            with pytest.raises(GitHubError, match=pat):
                engine.run(job)
            assert _git(repo, "rev-parse", "HEAD") == head and gh.read()["state"] == "OPEN"
            if move == "fix_unexpected_push":
                assert [c.role for c in al.calls] == [
                    "orchestrator"
                ] and "posted_replies" not in gh.read()
            return
        done = engine.run(job)
        if move == "parked":
            w_p = expect_wait(done, "ask_pr_decision")
            assert len(gates) == 2 and "CI check `policy` is still pending." in str(w_p.wait)
            assert cast(dict[str, Any], done.state)["retries"]["readiness_checks"] == 1
            assert sum(delays) == 120 and gh.read()["merge_attempts"] == 1
            return
        if move in ("refused", "no_poll"):
            assert done.phase == "waiting" and len(gates) == 1 and "merge_attempts" not in gh.read()
            if move == "refused":
                w_r = expect_wait(done, "ask_pr_decision")
                assert "HTTP 403: missing permission" in str(w_r.wait)
            else:
                w_ci = expect_wait(done, "ask_ci_wait")
                assert "merge approval is preserved" in str(w_ci.wait)
                assert _git(repo, "rev-parse", "HEAD") == new
                _change(mergeStateStatus="CLEAN", headRefOid=new)
                reply_choice(engine, job, w_ci, "wait")
                assert (
                    engine.run(job).phase == "completed"
                    and len(gates) == 1
                    and gh.read()["merges"] == 1
                )
            return
        if move == "fix":
            assert done.phase == "waiting" and len(gates) == 2
            assert new in str(done.pending_waits[0].wait.version)
            return
        data = cast(dict[str, Any], done.state)
        assert (
            done.phase == "completed" and len(gates) == 1 and _git(repo, "rev-parse", "HEAD") == new
        )
        assert data["retries"]["auto_resolutions"] == 0 and gh.read()["merges"] == 1
        assert data["pr_decisions"][0]["head_sha"] == (new if move == "adopt" else head)


def test_ship_registration_and_idle_pending_status_settle_to_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = {
        "allow_unattended_merge": False,
        "readiness_poll_seconds": 10.0,
        "readiness_timeout_seconds": 1800.0,
    }
    _, _, gh, inputs = ship_fixture(
        tmp_path, monkeypatch, "reg-flow", 44, config=cfg, check_suites=[gh_suite("Silent App")]
    )
    delays = fake_polling_clock(monkeypatch)
    with coding_engine(
        tmp_path, "reg-flow", coding_handler(gh=gh, gates=("request_changes", "merge"))
    ) as eng:
        jid = eng.start("ship", inputs).job_id
        w = expect_wait(eng.run(jid), "ask_pr_decision")
        assert sum(delays) == 60
        reply_choice(eng, jid, w, "merge")
        assert eng.run(jid).phase == "completed" and sum(delays) == 60

    delays.clear()
    parked = [*_CI_OK, {"context": "ready-for-merge", "state": "PENDING"}]
    cfg2 = {
        "allow_unattended_merge": True,
        "readiness_poll_seconds": 90.0,
        "readiness_timeout_seconds": 1800.0,
    }
    _, head2, gh2, in2 = ship_fixture(
        tmp_path,
        monkeypatch,
        "idle-status",
        61,
        config=cfg2,
        mergeStateStatus="BLOCKED",
        checks=parked,
    )
    seen: list[str] = []

    def _idle_gate(ctx: FakeTurnContext) -> None:
        seen.append("submit_gate_decision")
        gate_tool(ctx, "request_changes" if len(seen) == 1 else "merge", "Apply label")

    def _idle_resolve(ctx: FakeTurnContext) -> None:
        seen.append("submit_pr_resolution")
        ok = [parked[0], {"context": "ready-for-merge", "state": "SUCCESS"}]
        gh2.write(gh_pr_state(61, head2, mergeStateStatus="CLEAN", checks=ok))
        ctx.call_tool("submit_pr_resolution", {"responses": []})

    h2 = coding_handler(gh=gh2, submit_gate_decision=_idle_gate, submit_pr_resolution=_idle_resolve)
    with coding_engine(tmp_path, "idle", h2) as eng2:
        assert eng2.run(eng2.start("ship", {**in2, "pr_number": 61}).job_id).phase == "completed"
    assert sum(delays) == 60 and gh2.read()["state"] == "MERGED"
    assert seen == ["submit_gate_decision", "submit_pr_resolution", "submit_gate_decision"]


@pytest.mark.parametrize(
    "case", ["pending_check", "approval_pending", "new_comment", "issue_comment", "retry_limit"]
)
def test_fresh_snapshot_before_ask_pr_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    cfg = {"allow_unattended_merge": False, "max_auto_resolutions": 1, "max_readiness_retries": 1}
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, case, 45, config=cfg)
    gates = 0

    def gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        cur = gh.read()
        if case == "new_comment":
            cur["review_threads"] = [gh_thread(gh_tcomment(901, "late"))]
        elif case == "issue_comment":
            cur["issue_comments"] = [gh_comment(902, "hold on")]
        elif case == "retry_limit" or gates == 1:
            cur["checks_by_view"] = {
                str(cur["views"] + 1): [{"name": "late", "status": "IN_PROGRESS", "conclusion": ""}]
            }
            if case == "retry_limit" and gates == 2:
                cur["issue_comments"] = [gh_comment(903, "also note")]
        gh.write(cur)
        gate_tool(ctx, "request_human_approval" if case == "approval_pending" else "merge")

    reply = {"responses": [pr_resp("thread-901", "disagreed", "ok")]}
    handler = coding_handler(
        gh=gh,
        submit_gate_decision=gate,
        submit_pr_resolution=lambda c: c.call_tool("submit_pr_resolution", reply),
    )
    with coding_engine(tmp_path, case, handler) as eng:
        paused = eng.run(eng.start("ship", inputs).job_id)
    expect_wait(paused, "ask_pr_decision", escalation=case == "retry_limit")
    assert gates == 2
    if case == "retry_limit":
        pr = ShipState.model_validate(paused.state).pr
        assert pr and pr.current.readiness and pr.current.readiness.ready
        assert pr.current.merge and len(pr.current.merge.reasons) == 2


@pytest.mark.parametrize("case", ["failing_check", "open_comment", "check_clears", "new_comment"])
def test_human_approval_verdict_on_blocked_pr_reaches_human(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    failed = [{"name": "external", "status": "COMPLETED", "conclusion": "FAILURE"}]
    threads = [gh_thread(gh_tcomment(901, "why?"))]
    _, _, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        case,
        77,
        checks=[] if case == "open_comment" else failed,
        review_threads=threads if case == "open_comment" else [],
    )
    gates = 0

    def gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        if case == "check_clears":
            gh.update(checks=[])
        elif case == "new_comment":
            gh.update(review_threads=threads)
        gate_tool(ctx, "request_human_approval", "Host is down.")

    def resolve(ctx: FakeTurnContext) -> None:
        assert "Host is down." in ctx.prompt
        req = cast(list[str], ctx.active_turn.context["required_comment_ids"])
        ctx.call_tool("submit_pr_resolution", {"responses": [pr_resp(i) for i in req]})

    handler = coding_handler(gh=gh, submit_gate_decision=gate, submit_pr_resolution=resolve)
    with coding_engine(tmp_path, case, handler) as eng:
        jid = eng.start("ship", inputs).job_id
        paused = eng.run(jid)
        pending = expect_wait(paused, "ask_pr_decision")
        assert ShipState.model_validate(paused.state).pr_fix_rounds == 0
        assert gates == (2 if case == "new_comment" else 1)
        w = pending.wait
        cleared, mergeable = case == "check_clears", case in ("check_clears", "open_comment")
        assert isinstance(w, waits.QuestionsWait) and w.badge and w.context
        assert w.badge.label == ("Needs Judgment" if cleared else "Blocked")
        assert [o.id for o in w.questions[0].options] == (
            ["merge", "fix", "stop"] if mergeable else ["fix", "wait", "stop"]
        )
        assert "Host is down." in w.context
        assert ("CI check `external` failed." in w.context) is not mergeable
        assert ("1 open review comment" in w.context) is case.endswith("_comment")
        if case == "failing_check":
            reply_choice(eng, jid, pending, "fix")
            assert ShipState.model_validate(eng.run(jid).state).pr_fix_rounds == 1
