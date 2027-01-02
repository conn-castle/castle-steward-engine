"""End-to-end tests for PR shipping, merge gates, feedback resolution, base updates, and retros."""

from __future__ import annotations

import os
import stat
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock
from uuid import UUID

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
from castle_steward_coding.github import DiffStats, GitHubError, pr_readiness
from castle_steward_coding.models import (
    PrAttempt,
    PrDecisionAction,
    PrDecisionRecord,
    PullRequest,
)
from castle_steward_coding.prompts import task_summary
from castle_steward_coding.stats import CodingWorkflowStats, PrCommentCounts
from castle_steward_coding.tools import MergeGateDecision
from castle_steward_engine import AgentLayerError, Engine, StartRejectedError
from castle_steward_engine.sdk import retry, waits
from castle_steward_engine.sdk.events import NodeSummary
from castle_steward_engine.sdk.providers import (
    AgentSpec,
    AvailableAgent,
    QuotaReading,
    QuotaSnapshot,
)
from castle_steward_engine.sdk.waits import DetailSection
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeTurnContext,
    FakeTurnOutcome,
    fake_options,
)
from tests._fake_gh_cli import gh_comment, gh_tcomment
from tests.coding_fakes import (
    AGENTS_WITH_SKILLS,
    AGENTS_WITHOUT_SKILLS,
    ASSESS_LOW,
    RETRO_PAYLOAD,
    FakeGh,
    base_input,
    coder_session,
    coding_engine,
    coding_job,
    expect_wait,
    fake_al,
    fake_polling_clock,
    fresh_orchestrators,
    gh_pr_state,
    gh_review,
    gh_suite,
    gh_thread,
    install_fake_gh,
    job_warnings,
    make_readiness,
    node_summaries,
    pr_resp,
    quota_snap,
    reply_choice,
    reviewer_sessions,
    run_error,
    ship_fixture,
    start_error,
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
    baseline_sha = _git(repo, "rev-parse", "HEAD")
    sibling = repo / ".agent-layer/cache/steward-engine/other-job/merge-context-a1.md"
    sibling.parent.mkdir(parents=True, exist_ok=True)
    sibling.write_text("keep\n", encoding="utf-8")
    heads: list[str] = []

    def _on_commit(ctx: FakeTurnContext) -> None:
        assert ctx.agent == AgentSpec(
            agent="codex", model="gpt-6.3-astra", reasoning_effort="medium"
        )
        (repo / "feature.py").write_text("x = 1\n", encoding="utf-8")
        assert "uncommitted changes" in ctx.call_tool("check_done", {}).text.lower()
        heads.append(_commit(repo, "feature.py", "x = 1\n", "impl"))
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_pr(ctx: FakeTurnContext) -> None:
        assert "does not match expected commit" in ctx.call_tool("check_done", {}).text
        gh.update(headRefOid=_git(repo, "rev-parse", "HEAD"))
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_gate(ctx: FakeTurnContext) -> dict[str, Any]:
        rel_ref = ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]
        assert rel_ref == f".agent-layer/cache/steward-engine/{jid}/merge-context-a1.md"
        mirror, canonical = repo / rel_ref, eng.store.artifacts_dir(jid) / "merge-context-a1.md"
        assert stat.S_IMODE(mirror.stat().st_mode) == 0o444
        assert (
            mirror.read_text() == canonical.read_text()
            and _git(repo, "status", "--porcelain") == ""
        )
        return {"decision": "merge", "reason": "ready"}

    al = fake_al(
        gh=gh,
        heads=heads,
        commit_file="feature.py",
        submit_assessment={**ASSESS_LOW, "difficulty": "medium"},
        submit_code_review=lambda _: {
            "summary": "nit",
            "blocking_findings": ["tighten check"] if len(heads) == 1 else [],
        },
        commit=_on_commit,
        pr=_on_pr,
        submit_gate_decision=_on_gate,
        quota=quota_snap(claude=(False, 0.3), antigravity=(False, 0.7), muse=(False, 0.6)),
    )
    raw = base_input(repo, config={"allow_unattended_merge": True})
    with coding_job(tmp_path, "code-and-ship", raw, al) as (eng, jid):
        st = eng.run(jid)
        data = cast(dict[str, Any], st.state)
        attempt = data["pr"]["attempts"][-1]
        rev0, code_revs = data["revisions"][0], data["code_reviews"]
        assert st.phase == "completed"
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
        merge = attempt["merge"]
        assert (merge["status"], merge["cleaned_branch"]) == ("merged", "feat/task")
        assert gh.read()["merge_method"] == "--squash"
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        assert "feat/task" not in _git(repo, "branch")
        assert str(data["worktree"]) == str(repo) and not data["worktree_created"]
        assert rev0["base_sha"] == baseline_sha and len(code_revs) == 4
        assert all(r["head_sha"] == rev0["head_sha"] for r in code_revs[2:])

        assert [c.expects_check for c in coder_session(al)] == ["commit", None, "pr"]
        for first_review, second in reviewer_sessions(al):
            assert "## Previous blocking findings" not in first_review.prompt
            assert (
                "## Previous blocking findings" in second.prompt
                and "tighten check — fixed" in second.prompt
            )
        orch = fresh_orchestrators(al)
        assert [c.expects_tool for c in orch] == ["submit_assessment", "submit_gate_decision"]
        assert orch[0].agent == AgentSpec(agent="antigravity", model="gemini-4-neon-high")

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
        7,
        config={"allow_unattended_merge": approve},
        flip_dirty_on_views=[4] if approve else [],
    )
    gate = "request_human_approval" if approve else "merge"
    al = fake_al(gh=gh, gates=(gate,))
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        wait = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
        reply_choice(eng, jid, wait, "merge" if approve else "stop")
        done = eng.run(jid)
    assert done.phase == "completed" and gh.read()["state"] == ("MERGED" if approve else "OPEN")
    if approve:
        assert sum(c.expects_tool == "submit_gate_decision" for c in al.calls) == 1
        attempts = cast(dict[str, Any], done.state)["pr"]["attempts"]
        assert [a["merge"]["status"] for a in attempts[1:]] == ["readiness_changed", "merged"]


_MERGE_LOCK = "GraphQL: Merge already in progress (mergePullRequest)"


@pytest.mark.parametrize(
    "case", ["merged", "open", "blocked", "other_head", "stuck", "late", "outage"]
)
def test_merge_in_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    _, head, gh, inputs = ship_fixture(tmp_path, monkeypatch, 7, merge_failure=[502, {}])
    delays = fake_polling_clock(monkeypatch)

    def sleep(delay: float, _stop: object = None) -> None:
        delays.append(delay)
        if len(delays) == 1 or case in ("stuck", "late"):
            gh.update(merge_failure=[_MERGE_LOCK, {}])
        elif case in ("merged", "other_head"):
            gh.update(state="MERGED", headRefOid=head if case == "merged" else "f" * 40)
        elif case == "blocked":
            gh.update(reviewDecision="CHANGES_REQUESTED")
        elif case == "outage":
            gh.update(gh_error="HTTP 503")

    monkeypatch.setattr(retry, "interruptible_sleep", sleep)
    with coding_job(tmp_path, "ship", inputs, fake_al(gates=("merge", "escalate"))) as (eng, jid):
        if case == "other_head":
            with pytest.raises(github.BranchChangedError, match="f" * 40):
                eng.run(jid)
            return
        done = eng.run(jid)
        if case in ("stuck", "late", "outage"):
            wait = expect_wait(done, "ask_pr_decision")
            assert "GitHub finished an earlier merge" in str(wait.wait) and sum(delays) <= 125
            state = "MERGED" if case == "late" else "OPEN"
            gh.update(merge_failure=None, gh_error=None, state=state)
            reply_choice(eng, jid, wait, "merge")
            done = eng.run(jid)
        assert done.phase == ("waiting" if case == "blocked" else "completed")
        assert gh.read()["merge_attempts"] == {"open": 3, "stuck": 14, "late": 13, "outage": 3}.get(
            case, 2
        )


def test_readiness_change_restarts_gate_before_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gates = (("merge", "g"), ("escalate", "architecture mismatch"))
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, 7, flip_dirty_on_views=[2])
    al = fake_al(gh=gh, gates=gates)
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        paused = eng.run(jid)
        wait = expect_wait(paused, "ask_pr_decision", escalation=True)
        reply_choice(eng, jid, wait, "stop")
        assert eng.run(jid).phase == "completed"
    ew = wait.wait
    ed = cast(dict[str, Any], paused.state)
    g_esc = [c for c in fresh_orchestrators(al) if c.expects_tool == "submit_gate_decision"]
    assert len(g_esc) == 2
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
    docs: list[str] = []

    def push(ctx: FakeTurnContext) -> None:
        gh.update(
            headRefOid=_git(repo, "rev-parse", "HEAD"),
            checks=_CI_OK if len(heads) >= 2 else _CI_FAIL,
        )
        assert not ctx.call_tool("check_done", {}).is_error

    gates = (
        ("request_changes", "gate-1"),
        ("escalate", "gate-2"),
        ("request_changes", "gate-3"),
        ("merge", "gate-4"),
    )
    al = fake_al(gh=gh, commit_file="f.txt", heads=heads, pr=push, gate_docs=docs, gates=gates)
    cfg = {"allow_unattended_merge": True, "max_auto_resolutions": 2}
    with coding_job(tmp_path, "code-and-ship", base_input(repo, config=cfg), al) as (eng, jid):
        st = eng.run(jid)
        w1 = expect_wait(st, "ask_pr_decision")
        assert len(cast(dict[str, Any], st.state)["revisions"]) == 2
        reply_choice(eng, jid, w1, "fix", "add boundary guard")
        st3 = eng.run(jid)
        data = cast(dict[str, Any], st3.state)
        assert len(docs) == 4
        assert st3.phase == "completed" and len(data["revisions"]) == 4
        assert data["revisions"][0]["base_sha"] == initial_baseline
        assert (
            data["pr"]["attempts"][-1]["merge"]["status"] == "merged"
            and len(data["pr"]["attempts"]) == 4
        )
        assert [d["action"] for d in data["pr_decisions"]] == ["fix"]
        assert data["retries"]["auto_resolutions"] == 1
        assert (
            sorted({r["revision"] for r in data["code_reviews"]}) == [0]
            and len(data["code_reviews"]) == 2
        )
    orch = fresh_orchestrators(al)
    assert [c.expects_tool for c in orch] == ["submit_assessment", *["submit_gate_decision"] * 4]
    for i, call in enumerate(orch[1:], 1):
        ref = Path(call.prompt.split("Context file:\n", 1)[1].splitlines()[0])
        assert not ref.is_absolute() and ref.name == f"merge-context-a{i}.md"
        assert "Prior Merge Gate Verdicts" not in call.prompt
    assert "add boundary guard" in docs[2] and "Prior Merge Gate Verdicts" in docs[2]
    ci, fix, retry_prompt = [c.prompt for c in al.calls if c.expects_tool == "submit_pr_resolution"]
    assert "## Failed checks" in ci and "`ci` — failed" in ci and "gate-1" in ci
    assert "gate-2" in fix and "add boundary guard" in fix and "## Failed checks" not in fix
    assert (
        "gate-3" in retry_prompt
        and "add boundary guard" not in retry_prompt
        and "gate-2" not in retry_prompt
    )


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
    al = fake_al(gh=gh, commit_file="e.txt", gates=gates, project_skills=("lint", "build"))
    with coding_job(tmp_path, "code-and-ship", job, al) as (eng, jid):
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
        21,
        config={"readiness_poll_seconds": 10.0, "readiness_timeout_seconds": 60.0},
        pending_views=100,
        pending_merge_state="BLOCKED",
        checks=_CI_OK,
    )
    with coding_job(tmp_path, "ship", inputs, fake_al(gh=gh)) as (eng, jid):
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
        33,
        config={"allow_unattended_merge": False, "allowed_skills": {"reviewer": None}},
        no_pr=True,
        checks=_CI_OK,
    )

    p = AgentProfiles()
    # Only Claude can run scoped coder skills, and its simplifier is blocked.
    available = AGENTS_WITHOUT_SKILLS | {"claude": AGENTS_WITH_SKILLS["claude"]}
    quota = QuotaSnapshot(by_model={"claude": {"fable": QuotaReading(blocked=True)}})
    al = fake_al(gh=gh, quota=quota, available_agents=available)
    inputs.update(difficulty="high", orchestrator=p.opus_high.model_dump())
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        pw = expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)
        (opened,) = [c for c in al.calls if c.expects_check == "pr"]
        assert "existing PR" not in opened.prompt and gh.read()["headRefOid"] == head
    with coding_engine(tmp_path, al) as eng2:
        reply_choice(eng2, jid, pw, "merge")
        done = eng2.run(jid)
        data = cast(dict[str, Any], done.state)
        assert done.phase == "completed" and data["pr"]["number"] == 33
        assert data["pr"]["attempts"][-1]["merge"]["status"] == "merged"


def test_ship_unpushed_branch_keeps_coder_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, 55, checks=_CI_OK)
    gh.update(headRefOid=_git(repo, "rev-parse", "HEAD^"))
    al = fake_al(gh=gh, commit_file="auth.py", gates=("request_changes", "merge"))
    with coding_job(tmp_path, "ship", {**inputs, "pr_number": 55}, al) as (eng, jid):
        data = cast(dict[str, Any], eng.run(jid).state)
        gates = [c for c in al.calls if c.expects_tool == "submit_gate_decision"]
        assert len(gates) == 2 and all(
            prompt_templates.SHIP_DEFAULT_TASK in c.prompt for c in gates
        )
        assert data["pr"]["number"] == 55 and len(data["pr"]["attempts"]) == 2
        assert data["pr"]["attempts"][-1]["merge"]["status"] == "merged"
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
        coder = coder_session(al)
        assert all("existing PR #55" in c.prompt for c in coder if c.expects_check == "pr")
        assert [c.expects_tool or c.expects_check for c in coder] == [
            "pr",
            "submit_pr_resolution",
            "pr",
        ]


def test_ship_open_pr_syncs_before_inspection_and_mirror_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, gh, inputs = ship_fixture(
        tmp_path, monkeypatch, 77, checks=_CI_OK, config={"artifact_mirror_dir": "mirror"}
    )
    al = fake_al(gh=gh)
    sync = al.sync_if_unsynced

    def _sync_adds_ignore_rule(path: Path) -> None:
        (tmp_path / "repo-main/.git/info/exclude").write_text("/mirror/\n")
        sync(path)

    monkeypatch.setattr(al, "sync_if_unsynced", _sync_adds_ignore_rule)
    write_artifact, mirrored = coding_ship.atomic_write_text, []

    def _inspect_synced(path: Path) -> Any:
        assert al.synced_workdirs == [path] == [repo]
        return fake_inspect()

    def _write_after_sync(path: Path, text: str, *, mode: int | None = None) -> None:
        if path.is_relative_to(repo):
            assert al.synced_workdirs == [repo]
            mirrored.append(path)
        write_artifact(path, text, mode=mode)

    with coding_engine(tmp_path, al) as eng:
        discovery, al.discovery = al.discovery, fake_options({"codex": AGENTS_WITH_SKILLS["codex"]})
        start_error(eng, "ship", inputs, "requires at least 2 agents")
        al.discovery = discovery
        jid = eng.start("ship", inputs).job_id
        assert not al.synced_workdirs  # Starting a job leaves the worktree untouched.
        monkeypatch.setattr(al, "inspect_config", _inspect_synced)
        monkeypatch.setattr(coding_ship, "atomic_write_text", _write_after_sync)
        done = eng.run(jid)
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
        (99, {"state": "MERGED"}, ValueError, "already merged"),
        (None, {"on_view": {"state": "MERGED", "url": "fork"}}, github.BranchChangedError, "fork"),
        (99, {"headRefName": "other"}, ValueError, "branch"),
        (None, None, StartRejectedError, "detached HEAD"),
    ],
    ids=["auth", "closed", "merged", "wrong-repo", "wrong-branch", "detached"],
)
def test_ship_setup_fails_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pr: int | None,
    extra: dict[str, Any] | None,
    error: type[Exception],
    pattern: str,
) -> None:
    repo, head, _, inputs = ship_fixture(tmp_path, monkeypatch, 99, **(extra or {}))
    if extra is None:
        _git(repo, "checkout", "--detach", "HEAD")
    al = fake_al(lambda _c: pytest.fail("agent must not run"))
    with coding_engine(tmp_path, al) as eng:
        run_error(eng, "ship", {**inputs, "pr_number": pr}, error, pattern)
    assert not al.calls and _git(repo, "rev-parse", "feat/task") == head


def test_ship_merge_after_merging_main_and_empty_feedback_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, gh, ship_in = ship_fixture(
        tmp_path, monkeypatch, 18, changed_files=1, additions=1, commits=2
    )
    for i in (1, 2):
        _commit(tmp_path / "repo-main", f"m{i}.py", "x = 1\n" * 10, f"m{i}")
    merges = iter((False, True))

    def _on_resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        if next(merges):
            _git(repo, "merge", "--no-edit", "main")
        return {"responses": []}

    gates = ("request_changes", "request_changes", "merge")
    al = fake_al(gh=gh, gates=gates, submit_pr_resolution=_on_resolve)
    with coding_job(tmp_path, "ship", ship_in, al) as (eng, jid):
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


@pytest.mark.parametrize("decision", ["request_changes", "merge"])
def test_merge_gate_repair_refreshes_late_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str
) -> None:
    blocked = decision == "merge"
    _, _, gh, ship_in = ship_fixture(
        tmp_path,
        monkeypatch,
        7,
        config={"max_auto_resolutions": 1},
        mergeStateStatus="DIRTY" if blocked else "CLEAN",
    )
    decisions = iter((decision, "escalate"))

    def gate(ctx: FakeTurnContext) -> dict[str, Any]:
        verdict = next(decisions)
        if verdict != "escalate":
            gh.update(
                mergeStateStatus="CLEAN" if blocked else "DIRTY",
                review_threads=[gh_thread(gh_tcomment(101, "guard zero"))],
            )
        return {"decision": verdict, "reason": "review"}

    def resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        assert "[thread-101] (required)" in ctx.prompt and "guard zero" in ctx.prompt
        return {"responses": [pr_resp("thread-101")]}

    al = fake_al(gh=gh, submit_gate_decision=gate, submit_pr_resolution=resolve)
    with coding_engine(tmp_path, al) as eng:
        result = eng.run(eng.start("ship", ship_in).job_id)
        state = ShipState.model_validate(result.state)
        assert result.phase == "waiting" and state.pr is not None
        first = state.pr.attempts[0]
        assert first.readiness and first.readiness.ready
        assert first.repair_readiness and first.repair_readiness.ready == blocked
        assert state.retries.auto_resolutions == 1
        assert state.posted_pr_replies


def test_pr_feedback_replies_and_deferrals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry, "interruptible_sleep", lambda _d, _s=None: None)
    feedback = "guard zero\n\n```python\ndef first():\n    pass\n\n\ndef second():\n    pass\n```"
    indented_code = "      pass\n\n\n  def second():"
    repo, head0, gh, ship_in = ship_fixture(
        tmp_path,
        monkeypatch,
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
    docs: list[str] = []
    heads = [head0]

    def _on_resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        if len(docs) == 1:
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
        return {"responses": resps}

    al = fake_al(
        gh=gh,
        gates=("merge", "request_human_approval") * 2,
        gate_docs=docs,
        submit_pr_resolution=_on_resolve,
    )
    with coding_job(tmp_path, "ship", ship_in, al) as (eng, jid):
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
        assert any(d.label == "Fixed (1)" and "thread-101" in d.body for d in w2.wait.details)
        reply_choice(eng, jid, w2, "merge")
        done = eng.run(jid)
        first, second, third, last = docs
        assert all(
            t in first for t in ("## Open Pull Request Feedback", "[thread-101]", indented_code)
        )
        assert "## Deferred Pull Request Comments" in second and "[thread-101]" in second
        assert "## Disagreed Pull Request Comments" in second and "[review-201]" in second
        assert "actually required now" in third and "## Deferred Pull Request Comments" not in last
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
        (rw,) = job_warnings(eng, jid, "external_retry")
        assert rw.node == "post_pr_replies" and rw.details["delay_seconds"] == 5

        (row,) = eng.stats()
        ws = CodingWorkflowStats.model_validate(row.workflow_stats)
        assert (row.phase, row.planned_wait_count, row.escalation_wait_count) == ("completed", 2, 0)
        assert (ws.difficulty, ws.pr_number, ws.pr_merged) == ("low", 51, True)
        assert (ws.stage3_fix_rounds, ws.commit_count) == (2, 1)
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
        assert [s.model_dump(include={"summary", "details"}) for s in d["resolve_pr_feedback"]] == [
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
        53,
        config={"max_auto_resolutions": 2},
        checks=_CI_FAIL,
        review_threads=[gh_thread(gh_tcomment(30, "required thread"))],
        issue_comments=[gh_comment(99, "optional fyi", user="carol")],
    )
    esc_resolves = 0

    def _on_reply_esc_resolve(ctx: FakeTurnContext) -> dict[str, Any]:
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
        return {"responses": resps}

    al = fake_al(
        gh=gh_esc,
        gates=("escalate", "escalate", "merge"),
        submit_pr_resolution=_on_reply_esc_resolve,
    )
    with coding_job(tmp_path, "ship", ship_esc, al) as (eng, jid):
        reply_choice(
            eng, jid, expect_wait(eng.run(jid), "ask_pr_decision"), "fix", "keep-scope-tight"
        )
        assert esc_resolves == 0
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
        55,
        config={"allow_unattended_merge": False, "max_auto_resolutions": 0},
        checks=_CI_FAIL,
        title="Fix header",
    )
    gates = (("request_changes", "g1"), ("request_changes", "g2"), ("merge", "g3"))
    with coding_job(tmp_path, "ship", {**inputs, "pr_number": 55}, fake_al(gh=gh, gates=gates)) as (
        eng,
        jid,
    ):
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
        gh.update(state="CLOSED")
        reply_choice(eng, jid, w1, "wait")
        w2 = expect_wait(eng.run(jid), "ask_pr_decision", escalation=True)
        assert "state is CLOSED, expected OPEN" in (w2.wait.context or "")
        gh.update(state="OPEN", checks=_CI_OK)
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


@pytest.mark.parametrize("case", ["confirm", "auto_repair", "wait", "fix", "wrong_head"])
def test_external_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, 57, checks=_CI_FAIL)
    merged_at_gate = case in ("confirm", "auto_repair")
    # Fetching comments fails on a thread this long, so a merged PR must never need them.
    long_thread = gh_thread(gh_tcomment(101, "long"), has_next=True)

    def gate(_ctx: FakeTurnContext) -> dict[str, Any]:
        if merged_at_gate:
            gh.update(state="MERGED", review_threads=[long_thread])
        decision = "request_changes" if case == "auto_repair" else "request_human_approval"
        return {"decision": decision, "reason": "Host is down."}

    al = fake_al(submit_gate_decision=gate)
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        if not merged_at_gate:
            wait = expect_wait(eng.run(jid), "ask_pr_decision")
            gh.update(state="MERGED", review_threads=[long_thread])
            reply_choice(eng, jid, wait, "fix" if case == "fix" else "wait")
        if case == "wrong_head":
            gh.update(headRefOid="0" * 40)
            with pytest.raises(github.BranchChangedError, match="Cannot verify PR #57"):
                eng.run(jid)
            return
        assert eng.run(jid).phase == "completed" and "merge_attempts" not in gh.read()
        nodes = node_summaries(eng, jid)
        assert nodes["check_readiness"][-1].summary == "**Already merged**"
        assert {"verify_merge", "pr_retrospective", "cleanup"} <= nodes.keys()
        assert ("refresh_pr_comments" in nodes) == (case in ("auto_repair", "fix"))
        assert not any(c.role == "coder" for c in al.calls)
        assert bool(job_warnings(eng, jid, "pr_fix_skipped")) == (case == "fix")


def test_pending_timeout_and_new_comment_voids_certification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {
        "allow_unattended_merge": False,
        "max_auto_resolutions": 0,
        "readiness_timeout_seconds": 0.0,
    }
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, 56, config=config, pending_views=2)
    gate_ctxs: list[str] = []

    al = fake_al(gh=gh, gate_docs=gate_ctxs)
    with coding_job(tmp_path, "ship", {**inputs, "pr_number": 56}, al) as (eng, jid):
        wp = expect_wait(eng.run(jid), "ask_ci_wait")
        assert isinstance(wp.wait, waits.QuestionsWait) and not gate_ctxs
        assert [o.id for o in wp.wait.questions[0].options] == ["wait", "fix", "stop"]
        assert wp.wait.questions[0].options[0].label == "Recheck PR status"
        assert wp.wait.questions[0].options[1].label == "Send back to the coding agent"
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


def test_approved_head_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, head, gh, inputs = ship_fixture(
        tmp_path, monkeypatch, 872, config={"max_auto_resolutions": 0}
    )
    objection = "Rename the helper"

    def resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        assert "DIRTY" in ctx.prompt and "Keep both edits" in ctx.prompt
        assert objection not in ctx.prompt and "gate_response" not in ctx.prompt
        gh.update(mergeStateStatus="CLEAN")
        _commit(ctx.workdir, "app.py", "x = 2\n", "Resolve conflict")
        return {"responses": []}

    al = fake_al(
        gh=gh, gates=(("request_changes", objection), "merge"), submit_pr_resolution=resolve
    )
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        first = expect_wait(eng.run(jid), "ask_pr_decision")
        assert objection in (first.wait.context or "")
        gh.update(mergeStateStatus="DIRTY")
        reply_choice(eng, jid, first, "merge")
        blocked = expect_wait(eng.run(jid), "ask_pr_decision")
        assert len(node_summaries(eng, jid)["merge_gate"]) == 1
        context = blocked.wait.context or ""
        assert "DIRTY" in context and objection not in context
        reply_choice(eng, jid, blocked, "fix", "Keep both edits")
        result = eng.run(jid)
        assert result.phase == "completed"
        current = ShipState.model_validate(result.state).require_pr().current
        assert current.head_sha != head and current.verdict is not None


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


def test_pr_retrospective_skill_validation(tmp_path: Path) -> None:
    version, body = coding_retrospective.load_skill()
    assert version == 1 and body.startswith("# pr-retrospective") and not body.startswith("---")
    with pytest.raises(ValueError, match="rubric_version"):
        coding_retrospective._rubric_version(["name: x"])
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

    unmerged = ShipState(input=ShipInput(checkout=tmp_path, difficulty="low")).model_copy(
        update={"pr": PullRequest.ship(None, number=83, head_sha="a" * 40)}
    )
    with pytest.raises(ValueError, match="verified merged"):
        coding_retrospective.prepare(unmerged, cast(Any, None))


@pytest.mark.parametrize(
    ("case", "warning"),
    [
        ("ok", None),
        ("partial", "best_effort_failed"),
        ("blocked", "pr_retrospective_skipped"),
        ("timeout", "pr_retrospective_skipped"),
    ],
)
def test_best_effort_retrospective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, warning: str | None
) -> None:
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, 81)
    q_calls = 0

    def quota(_wd: Path | None) -> QuotaSnapshot:
        nonlocal q_calls
        q_calls += 1
        if case == "timeout" and q_calls > 1:
            raise AgentLayerError("quota timeout")
        if case == "blocked":
            return QuotaSnapshot(
                by_model={
                    "codex": {"gpt-6.3-astra": QuotaReading(blocked=True)},
                    "antigravity": {"gemini-4-neon-medium": QuotaReading(blocked=True)},
                }
            )
        return QuotaSnapshot()

    def rate(ctx: FakeTurnContext) -> FakeTurnOutcome | dict[str, Any]:
        if case == "partial":
            if ctx.agent.agent == "codex":
                return FakeTurnOutcome(state="failed", error="provider 503")
            return {**RETRO_PAYLOAD, "correctness": 9, "summary": "Neon only."}
        assert "rubric_version:" not in ctx.prompt and "check_done" in ctx.prompt
        scores = {"gpt-6.3-astra": (8, "Astra view."), "gemini-4-neon-medium": (9, "Neon view.")}
        score, summary = scores[ctx.agent.model or ""]
        return {**RETRO_PAYLOAD, "correctness": score, "summary": summary}

    al = fake_al(gh=gh, submit_pr_retrospective=rate, quota=quota)
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        done = eng.run(jid)
        assert done.phase == "completed" and "cleanup" in node_summaries(eng, jid)
        rows = _eval_rows(eng)
        if warning:
            warnings = job_warnings(eng, jid, warning)
            assert warnings and (
                case != "timeout" or any("quota timeout" in e.message for e in warnings)
            )
    neon = ("neon_medium", "gemini-4-neon-medium", None, 9.0)
    if case == "partial":
        assert not done.active_turns and rows == [neon]
        return
    if case in ("blocked", "timeout"):
        assert not rows
        return
    assert done.warning_count == 0 and rows == [
        ("astra_medium", "gpt-6.3-astra", "medium", 8.0),
        neon,
    ]
    job = Mock()
    job.agent_layer.available_agents.return_value = {
        **AGENTS_WITH_SKILLS,
        "codex": AvailableAgent(agent="codex", session_mcp=True),
    }
    job.agent_layer.quota.return_value = QuotaSnapshot()
    update = coding_retrospective.prepare(ShipState.model_validate(done.state), job)
    assert [i.rater for i in update["pr_retrospective_targets"]] == ["neon_medium"]
    assert job.warn.call_args.args[0] == "pr_retrospective_skipped"
    assert (
        "astra_medium" in job.warn.call_args.args[1]
        and "pricing coverage" in job.warn.call_args.args[1]
    )


@dataclass
class UpdateJob:
    engine: Engine
    jid: UUID
    repo: Path
    head: str
    new: str
    gh: FakeGh
    al: FakeAgentLayer
    delays: list[float]

    @property
    def gates(self) -> int:
        return sum(c.expects_tool == "submit_gate_decision" for c in self.al.calls)


@pytest.fixture
def update_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move: str) -> Iterator[UpdateJob]:
    """Advance main and resume shipping after the live PR changes during approval."""
    during_gate = move in ("unexpected_push", "gate_update")
    repo, head, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        42,
        config={
            "allow_unattended_merge": False,
            "max_auto_resolutions": int(during_gate),
            "readiness_timeout_seconds": 0 if move == "no_poll" else 300 if move == "parked" else 5,
            "readiness_poll_seconds": 90 if move == "parked" else 0.01,
        },
    )
    main = tmp_path / "repo-main"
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

    def resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        assert new in ctx.prompt and _git(repo, "rev-parse", "HEAD") == new
        if move == "fix":
            assert "confirm the test coverage" in ctx.prompt
        return {"responses": []}

    def gate(ctx: FakeTurnContext) -> dict[str, Any]:
        if during_gate and len(gate_docs) == 1:
            _change(headRefOid=base if move == "unexpected_push" else new)
            return {"decision": "request_changes", "reason": "fix"}
        return {"decision": "merge", "reason": "approved"}

    gate_docs: list[str] = []
    al = fake_al(gate_docs=gate_docs, submit_gate_decision=gate, submit_pr_resolution=resolve)
    delays: list[float] = []
    with coding_job(tmp_path, "ship", inputs, al) as (engine, job):
        if during_gate:
            yield UpdateJob(engine, job, repo, head, new, gh, al, delays)
            return
        wait = engine.run(job).pending_waits[0]
        assert "merges" not in gh.read()
        if move == "at_merge":
            # After the base update, the lock wait outlasts the CI budget.
            delays = fake_polling_clock(monkeypatch)
            behind = {"mergeStateStatus": "BEHIND", "merge_failure": [_MERGE_LOCK, {}]}
            _change(merge_failure=[422, behind], updated_head=new)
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
        elif move == "merged_while_paused":
            _change(state="MERGED", headRefOid=new, merges=1)
        elif move == "retarget":
            _change(baseRefName="release")
        elif move not in ("in_turn", "no_poll", "refused"):
            _change(headRefOid=new)
        if move == "replay":
            _git(repo, "merge", "--ff-only", new)
        is_fix = move in ("fix", "fix_unexpected_push")
        note = "confirm the test coverage" if is_fix else None
        reply_choice(engine, job, wait, "fix" if is_fix else "merge", note)

    with coding_engine(tmp_path, al) as engine:
        yield UpdateJob(engine, job, repo, head, new, gh, al, delays)


@pytest.mark.parametrize("move", ["unexpected_push", "gate_update"])
def test_base_change_during_gate(update_job: UpdateJob, move: str) -> None:
    u = update_job
    if move == "unexpected_push":
        with pytest.raises(github.BranchChangedError, match="Unexpected PR history"):
            u.engine.run(u.jid)
        assert _git(u.repo, "rev-parse", "HEAD") == u.head
        return
    pr = ShipState.model_validate(u.engine.run(u.jid).state).pr
    assert pr and u.gates == 2
    first = pr.attempts[0]
    assert (
        first.head_sha == u.head and first.verdict and first.verdict.decision == "request_changes"
    )
    assert first.readiness and first.readiness.head_sha == u.head
    assert first.repair_readiness and first.repair_readiness.head_sha == u.new


@pytest.mark.parametrize(
    ("move", "pattern"),
    [
        ("tampered", "conflict-free|branches changed"),
        ("retarget", "conflict-free|branches changed"),
        ("fix_unexpected_push", "Unexpected PR history.*fresh ship"),
    ],
)
def test_reject_unproven_update(update_job: UpdateJob, move: str, pattern: str) -> None:
    u = update_job
    with pytest.raises(GitHubError, match=pattern):
        u.engine.run(u.jid)
    assert _git(u.repo, "rev-parse", "HEAD") == u.head and u.gh.read()["state"] == "OPEN"
    if move == "fix_unexpected_push":
        assert [c.role for c in u.al.calls] == ["orchestrator"]
        assert "posted_replies" not in u.gh.read()


@pytest.mark.parametrize("move", ["parked", "fix"])
def test_updated_head_requires_new_decision(update_job: UpdateJob, move: str) -> None:
    u = update_job
    done = u.engine.run(u.jid)
    assert done.phase == "waiting" and u.gates == (2 if move == "fix" else 1)
    if move == "fix":
        assert u.new in str(done.pending_waits[0].wait.version)
    else:
        wait = expect_wait(done, "ask_pr_decision")
        assert "CI check `policy` is still pending." in str(wait.wait)
        assert cast(dict[str, Any], done.state)["retries"]["readiness_checks"] == 1
        assert sum(u.delays) == 120 and u.gh.read()["merge_attempts"] == 1


@pytest.mark.parametrize("move", ["refused", "no_poll"])
def test_base_update_waits_before_merge(update_job: UpdateJob, move: str) -> None:
    u = update_job
    done = u.engine.run(u.jid)
    assert done.phase == "waiting" and u.gates == 1 and "merge_attempts" not in u.gh.read()
    if move == "refused":
        assert "HTTP 403: missing permission" in str(expect_wait(done, "ask_pr_decision").wait)
        return
    wait = expect_wait(done, "ask_ci_wait")
    assert "merge approval is preserved" in str(wait.wait)
    assert _git(u.repo, "rev-parse", "HEAD") == u.new
    u.gh.update(mergeStateStatus="CLEAN", headRefOid=u.new)
    reply_choice(u.engine, u.jid, wait, "wait")
    assert u.engine.run(u.jid).phase == "completed" and u.gates == 1 and u.gh.read()["merges"] == 1


@pytest.mark.parametrize(
    "move",
    [
        "before_approval",
        "in_turn",
        "at_merge",
        "adopt",
        "replay",
        "merged",
        "merged_in_turn",
        "merged_while_paused",
        "registering",
    ],
)
def test_proven_base_update_preserves_approval(update_job: UpdateJob, move: str) -> None:
    u = update_job
    done = u.engine.run(u.jid)
    data = cast(dict[str, Any], done.state)
    assert done.phase == "completed" and u.gates == 1 and _git(u.repo, "rev-parse", "HEAD") == u.new
    assert data["retries"]["auto_resolutions"] == 0 and u.gh.read()["merges"] == 1
    assert data["pr_decisions"][0]["head_sha"] == (u.new if move == "adopt" else u.head)


@pytest.mark.parametrize("idle", [False, True], ids=["registration", "idle-status"])
def test_pending_status_settles_to_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, idle: bool
) -> None:
    cfg = {
        "allow_unattended_merge": idle,
        "readiness_poll_seconds": 90.0 if idle else 10.0,
        "readiness_timeout_seconds": 1800.0,
    }
    label = {"context": "ready-for-merge", "state": "PENDING"}
    extra = (
        {"mergeStateStatus": "BLOCKED", "checks": [*_CI_OK, label]}
        if idle
        else {"check_suites": [gh_suite("Silent App")]}
    )
    _, head, gh, inputs = ship_fixture(
        tmp_path, monkeypatch, 61 if idle else 44, config=cfg, **extra
    )
    delays = fake_polling_clock(monkeypatch)

    def resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        gh.write(
            gh_pr_state(
                61, head, mergeStateStatus="CLEAN", checks=[*_CI_OK, {**label, "state": "SUCCESS"}]
            )
        )
        return {"responses": []}

    if idle:
        inputs["pr_number"] = 61
        al = fake_al(
            gh=gh,
            gates=(("request_changes", "Apply label"), ("merge", "Apply label")),
            submit_pr_resolution=resolve,
        )
    else:
        al = fake_al(gh=gh, gates=("request_changes", "merge"))
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        done = eng.run(jid)
        if not idle:
            assert sum(delays) == 60
            reply_choice(eng, jid, expect_wait(done, "ask_pr_decision"), "merge")
            done = eng.run(jid)
        assert done.phase == "completed" and sum(delays) == 60 and gh.read()["state"] == "MERGED"
    if idle:
        assert [c.expects_tool for c in al.calls if c.role != "retrospective"] == [
            "submit_gate_decision",
            "submit_pr_resolution",
            "submit_gate_decision",
        ]


@pytest.mark.parametrize(
    "case", ["pending_check", "approval_pending", "new_comment", "issue_comment", "retry_limit"]
)
def test_fresh_snapshot_before_ask_pr_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    cfg = {"allow_unattended_merge": False, "max_auto_resolutions": 1, "max_readiness_retries": 1}
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, 45, config=cfg)
    gates = 0

    def gate(ctx: FakeTurnContext) -> dict[str, Any]:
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
        decision = "request_human_approval" if case == "approval_pending" else "merge"
        return {"decision": decision, "reason": "ok"}

    reply = {"responses": [pr_resp("thread-901", "disagreed", "ok")]}
    al = fake_al(
        gh=gh,
        submit_gate_decision=gate,
        submit_pr_resolution=reply,
    )
    with coding_engine(tmp_path, al) as eng:
        paused = eng.run(eng.start("ship", inputs).job_id)
    card = expect_wait(paused, "ask_pr_decision", escalation=case == "retry_limit").wait
    assert gates == 2
    if case == "retry_limit":
        pr = ShipState.model_validate(paused.state).pr
        assert pr and pr.current.readiness and pr.current.readiness.pending
        assert pr.current.merge and len(pr.current.merge.reasons) == 2
        assert isinstance(card, waits.QuestionsWait) and card.context
        assert [o.id for o in card.questions[0].options] == ["fix", "wait", "stop"]
        assert "Still pending" in card.context and card.context.count("late") == 1


@pytest.mark.parametrize(
    "case", ["failing_check", "open_comment", "exhausted", "check_clears", "new_comment", "gone"]
)
def test_human_approval_verdict_on_blocked_pr_reaches_human(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    failed = [{"name": "external", "status": "COMPLETED", "conclusion": "FAILURE"}]
    threads = [gh_thread(gh_tcomment(901, "why?"))]
    initial_comment = case in ("open_comment", "exhausted")
    _, _, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        77,
        config={"max_auto_resolutions": 0 if case == "exhausted" else 2},
        checks=[] if initial_comment else failed,
        review_threads=threads if initial_comment or case == "gone" else [],
        issue_comments=[gh_comment(902, "optional note")],
    )
    gates = 0

    def gate(ctx: FakeTurnContext) -> dict[str, Any]:
        nonlocal gates
        gates += 1
        if gates > 1:
            return {"decision": "merge", "reason": "Looks good."}
        if case == "gone":
            gh.update(review_threads=[])
        elif case == "check_clears":
            gh.update(checks=[])
        elif case == "new_comment":
            gh.update(review_threads=threads)
        return {"decision": "request_human_approval", "reason": "Host is down."}

    def resolve(ctx: FakeTurnContext) -> dict[str, Any]:
        manual = case in ("failing_check", "gone")
        assert "optional note" in ctx.prompt
        for text in ("Host is down.", "## Failed checks"):
            assert (text in ctx.prompt) is manual
        if not manual:
            assert ctx.prompt.startswith("Address the open PR comments on PR #77.")
            context = ctx.active_turn.context
            assert set(cast(list[str], context["known_comment_ids"])) == {
                "thread-901",
                "comment-902",
            }
            assert context["required_comment_ids"] == ["thread-901"]
        req = cast(list[str], ctx.active_turn.context["required_comment_ids"])
        return {"responses": [pr_resp(i) for i in req]}

    al = fake_al(gh=gh, submit_gate_decision=gate, submit_pr_resolution=resolve)
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        paused = eng.run(jid)
        pending = expect_wait(paused, "ask_pr_decision")
        resolved = case in ("open_comment", "new_comment")
        assert ShipState.model_validate(paused.state).pr_fix_rounds == int(resolved)
        assert len(gh.read().get("posted_replies", [])) == int(resolved)
        assert gates == 1 + int(case in ("new_comment", "gone")) + int(resolved)
        w = pending.wait
        cleared = case in ("check_clears", "open_comment")
        mergeable = cleared or initial_comment
        assert isinstance(w, waits.QuestionsWait) and w.badge and w.context
        assert w.badge.label == ("Needs Judgment" if cleared else "Blocked")
        assert [o.id for o in w.questions[0].options] == (
            ["merge", "fix", "stop"] if mergeable else ["fix", "wait", "stop"]
        )
        assert "Host is down." in w.context
        assert ("CI check `external` failed" in w.context) is not mergeable
        assert ("1 open review comment" in w.context) is (case == "exhausted")
        if case == "open_comment":
            reply_choice(eng, jid, pending, "merge")
            assert eng.run(jid).phase == "completed" and gh.read()["state"] == "MERGED"
        if case in ("failing_check", "gone"):
            reply_choice(eng, jid, pending, "fix")
            assert ShipState.model_validate(eng.run(jid).state).pr_fix_rounds == 1


def _admin_warning(wait: Any) -> str:
    return next((o.confirm for o in wait.questions[0].options if o.id == "admin_merge"), "")


@pytest.mark.parametrize(
    "case",
    [
        *("merged", "ready_later", "retargeted", "moved", "comment", "rejected"),
        *("review", "failed", "rerun", "lock"),
    ],
)
def test_admin_merge_covers_only_what_the_human_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    repo, head, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        88,
        config={
            "max_readiness_retries": 0,
            "max_auto_resolutions": 0,
            "allow_unattended_merge": case != "failed",
        },
        checks=_CI_OK,
        mergeable="MERGEABLE",
        mergeStateStatus="BLOCKED",
        reviewDecision="REVIEW_REQUIRED",
        viewerPermission="ADMIN",
    )
    approved = {"mergeStateStatus": "CLEAN", "reviewDecision": "APPROVED"}
    gate = "request_human_approval" if case in ("comment", "rejected") else "merge"
    claim = "The prior admin approval authorizes bypassing the block."
    final = "escalate" if gate == "merge" and case != "failed" else "merge"
    al = fake_al(gh=gh, gates=[gate, ("merge", claim), (final, claim)])
    evidence = {
        "comment": "New or updated feedback: thread-903",
        "rejected": "Could not merge PR #88: Repository rule violations found",
        "review": "No longer reported: Review approval required",
        "failed": "Newly reported: check 'ci' concluded FAILURE",
        "rerun": "Checks changed or reran: ci",
        "lock": "could not confirm whether it finished",
    }.get(case, "")
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        card = expect_wait(eng.run(jid), "ask_pr_decision")
        shown = ("PR #88", head[:12], "Review approval required")
        assert all(text in _admin_warning(card.wait) for text in shown)
        if case == "ready_later":  # A conflict stops the admin merge before the PR becomes ready.
            gh.update(**approved, flip_dirty_on_views=[gh.read()["views"] + 1])
        elif case == "retargeted":
            gh.update(baseRefName="release")
        elif case == "comment":
            gh.update(review_threads=[gh_thread(gh_tcomment(903, "hold on"))])
        elif case == "review":
            gh.update(reviewDecision="APPROVED")
        elif case == "moved":
            gh.update(headRefOid="b" * 40)
        elif case == "failed":
            gh.update(checks=_CI_FAIL)
        elif case == "rerun":
            gh.update(checks=[{**_CI_OK[0], "startedAt": "2"}])
        elif case == "lock":
            monkeypatch.setattr(coding_ship, "_MERGE_IN_PROGRESS_SECONDS", 0)
            gh.update(merge_failure=[_MERGE_LOCK, {}])
        elif case == "rejected":
            gh.update(merge_failure=["Repository rule violations found", {}])
        reply_choice(eng, jid, card, "admin_merge")
        if case in ("retargeted", "moved"):
            with pytest.raises(github.BranchChangedError):
                eng.run(jid)
            history = str(node_summaries(eng, jid).get("admin_merge"))
            assert ("head commit is now `bbbbbbb" in history) is (case == "moved")
            return
        done = eng.run(jid)
        if case in ("merged", "ready_later"):
            assert done.phase == "completed" and gh.read()["admin_merge"] is (case == "merged")
            if case == "ready_later":
                with pytest.raises(RuntimeError, match="No human confirmed"):
                    coding_ship._step_admin_merge(ShipState.model_validate(done.state), Mock())
            return
        card = expect_wait(done, "ask_pr_decision", escalation=True)
        assert claim not in str(card.wait)

        steps = node_summaries(eng, jid)
        texts = [steps["admin_merge"][0].body, card.wait.context]
        if gate == "merge":
            assert claim not in str(steps["merge_gate"])
            gh.update(checks=[{"name": "ci", "status": "IN_PROGRESS"}])
            reply_choice(eng, jid, card, "wait")
            card = expect_wait(eng.run(jid), "ask_ci_wait")
            texts.append(card.wait.context)
            ready = case == "failed"  # The gate's approval matters again on a mergeable PR.
            gh.update(checks=_CI_OK, **(approved if ready else {}))
            reply_choice(eng, jid, card, "wait")
            card = expect_wait(eng.run(jid), "ask_pr_decision", escalation=not ready)
            texts.append(card.wait.context)
            assert f"**Merge gate assessment:** {claim}" in str(card.wait)
        for text in texts:
            assert text and text.count(evidence) == text.count("won't be reused") == 1
            assert str(repo) not in text
        assert ["To retry" in (text or "") for text in texts[:2]] == [False, True]
        if gate == "merge":
            assert claim in str(node_summaries(eng, jid)["merge_gate"][-1])
            reply_choice(eng, jid, card, "merge" if ready else "admin_merge")
            assert eng.run(jid).phase == "completed" and gh.read()["admin_merge"] is not ready
            return
        assert ("1 open review comment" in _admin_warning(card.wait)) is (case == "comment")
        # The failed admin merge must not count as the approval the gate asked for.
        gh.update(**approved, review_threads=[])
        reply_choice(eng, jid, card, "wait")
        expect_wait(eng.run(jid), "ask_pr_decision", escalation=False)


@pytest.mark.parametrize("case", ["restated", "new", "replaced"])
def test_admin_merge_covers_a_restated_review_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    _, _, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        88,
        config={"max_readiness_retries": 0, "max_auto_resolutions": 0},
        checks=_CI_OK,
        mergeable="MERGEABLE",
        mergeStateStatus="BLOCKED",
        reviewDecision="CHANGES_REQUESTED" if case == "new" else "REVIEW_REQUIRED",
        viewerPermission="ADMIN",
    )
    gates = ["request_human_approval", "merge", "merge"]
    al = fake_al(gh=gh, gates=gates, submit_pr_resolution={"responses": []})
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        card = expect_wait(eng.run(jid), "ask_pr_decision")
        if case == "replaced":  # Sending the PR back saves an approval before the next snapshot.
            gh.update(on_view={"reviewDecision": "APPROVED", "on_view": {"reviewDecision": None}})
        else:
            gh.update(reviewDecision=None, review_threads=[gh_thread(gh_tcomment(903, "nit"))])
        reply_choice(eng, jid, card, "fix" if case == "replaced" else "wait")
        card = expect_wait(eng.run(jid), "ask_pr_decision")
        assert ("Review approval required" in _admin_warning(card.wait)) is (case == "restated")
        gh.update(reviewDecision="REVIEW_REQUIRED", review_threads=[])
        reply_choice(eng, jid, card, "admin_merge")
        done = eng.run(jid)
        if case == "restated":
            assert done.phase == "completed" and gh.read()["admin_merge"]
        else:
            context = expect_wait(done, "ask_pr_decision").wait.context or ""
            assert "Newly reported: Review approval required" in context
            assert "merge_attempts" not in gh.read()


@pytest.mark.parametrize(
    "case", ["persistent", "changed", "dirty", "moved", "pending", "clears", "manual"]
)
def test_confirm_blocked_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    _, _, gh, inputs = ship_fixture(
        tmp_path,
        monkeypatch,
        77,
        checks=_CI_FAIL,
        mergeable="MERGEABLE",
        viewerPermission="ADMIN",
        config={
            "allow_unattended_merge": case != "manual",
            "max_readiness_retries": 0 if case == "moved" else 3,
        },
    )

    def gate(ctx: FakeTurnContext) -> dict[str, Any]:
        if case == "changed":
            gh.update(checks=[{**_CI_FAIL[0], "name": "other"}])
        elif case == "dirty":
            gh.update(mergeStateStatus="DIRTY")
        elif case == "moved":
            gh.update(headRefOid="b" * 40)
        elif case == "pending":
            view = gh.read()["views"] + 1
            gh.update(
                checks=_CI_OK, checks_by_view={str(view): [{"name": "ci", "status": "IN_PROGRESS"}]}
            )
        elif case != "persistent":
            gh.update(checks=_CI_OK)
        return {"decision": "merge", "reason": "Code complete."}

    al = fake_al(gh=gh, submit_gate_decision=gate)
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        result = eng.run(jid)
        steps = node_summaries(eng, jid)
        assert "resolve_pr_feedback" not in steps
        new_blocker = case in ("changed", "dirty")
        assert len(steps["merge_gate"]) == (2 if new_blocker or case == "pending" else 1)
        assert len(steps["confirm_pr_ready"]) == (2 if new_blocker else 1)
        if case in ("clears", "pending"):
            assert result.phase == "completed" and gh.read()["state"] == "MERGED"
        else:
            card = expect_wait(result, "ask_pr_decision", escalation=case != "manual").wait
            context = card.context or ""
            assert bool(_admin_warning(card)) == (case in ("persistent", "changed"))
            assert ("Merge blocked" in context) == (case == "dirty")
            assert ("Failed checks" in context) == (case != "manual")
            assert ("**Recheck PR status**" in context) == (case != "manual")
            assert ShipState.model_validate(result.state).require_readiness().eligible is (
                case == "manual"
            )


def test_merge_context_questions_and_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, gh, inputs = ship_fixture(tmp_path, monkeypatch, 81)
    docs: list[str] = []

    def resolve(ctx: FakeTurnContext) -> dict[str, Any] | None:
        if not ctx.is_continue:
            q = {"questions": [{"prompt": "Q?"}]}
            assert not ctx.call_tool("request_human_input", q).is_error
            return None
        return {"responses": [], "gate_response": "checked"}

    al = fake_al(
        gh=gh,
        gates=(("request_changes", "Guard"), "merge"),
        gate_docs=docs,
        submit_pr_resolution=resolve,
        submit_wait_review={"approved": True},
    )
    with coding_job(tmp_path, "ship", inputs, al) as (eng, jid):
        wid = expect_wait(eng.run(jid), "resolve_pr_feedback").wait_id
        eng.reply(jid, wid, {"answers": [{"text": "fail fast"}]})
        assert eng.run(jid).phase == "completed" and gh.read()["state"] == "MERGED"
    assert "## Human Instructions (from Agent Questions)\n- [resolve_pr_feedback] Q?" in docs[1]
    assert "Answer: fail fast" in docs[1] and "  Author reply: checked" in docs[1]


def test_post_merge_triage_auto_spawn_and_human_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Config-driven score trigger -> clean-head check + auto-spawn on merged PR's base branch.
    auto_dir = tmp_path / "auto"
    auto_dir.mkdir()
    repo, _, gh, inputs = ship_fixture(
        auto_dir,
        monkeypatch,
        91,
        config={"allow_unattended_merge": True, "triage_score_threshold": 6},
    )
    gh.update(baseRefName="release/v2")
    triage_agents: list[AgentSpec] = []

    def rate_low(ctx: FakeTurnContext) -> dict[str, Any]:
        return {**RETRO_PAYLOAD, "correctness": 6 if ctx.agent.agent == "codex" else 8}

    def auto_triage(ctx: FakeTurnContext) -> dict[str, Any]:
        triage_agents.append(ctx.agent)
        assert "astra_medium: correctness=6" in ctx.prompt
        stray = repo / "stray.txt"
        stray.write_text("dirty", encoding="utf-8")
        payload = {
            "summary": "Missing null guard on merged path.",
            "follow_up_jobs": [
                {"title": "Guard nil input", "task": "Add null check in app.py."},
                {"title": "Cover empty input", "task": "Add regression tests."},
            ],
        }
        assert ctx.call_tool("submit_post_merge_triage", payload).is_error
        stray.unlink()
        _git(repo, "switch", "-c", "feat/other")
        assert ctx.call_tool("submit_post_merge_triage", payload).is_error
        _git(repo, "checkout", "--detach", "HEAD")
        return payload

    al = fake_al(gh=gh, submit_pr_retrospective=rate_low, submit_post_merge_triage=auto_triage)
    with coding_job(auto_dir, "ship", inputs, al) as (eng, jid):
        done = eng.run(jid)
        assert done.phase == "completed" and "cleanup" in node_summaries(eng, jid)
        ship_state = ShipState.model_validate(done.state)
        assert ship_state.assignment is not None
        assert triage_agents[0].agent != ship_state.assignment.coder.agent
        (parent,) = eng.stats(workflow="ship")
        children = {row.job_id: row for row in eng.stats(workflow="code-and-ship")}
        assert not parent.is_triage_follow_up and len(children) == 2
        assert all(
            c.is_triage_follow_up and c.parent_job_id == jid and c.phase == "queued"
            for c in children.values()
        )
        first, second = parent.triage_follow_up_ids
        assert (children[first].title, children[second].title) == (
            "Guard nil input",
            "Cover empty input",
        )
        child_input = cast(dict[str, Any], eng.inspect(first).input)
        assert Path(child_input["checkout"]).resolve() == (auto_dir / "repo-main").resolve()
        assert child_input["title"] == "Guard nil input"
        assert child_input["base_branch"] == "release/v2"
        assert {k: v for k, v in child_input["config"].items() if v is not None} == inputs["config"]
        assert child_input["manual_setup"] is None and "PR #91" in child_input["task"]

    # 2. Mega-diff triggers with raters skipped -> pinned orchestrator, retry, gatekeeper, wait.
    human_dir = tmp_path / "human"
    human_dir.mkdir()
    _, _, gh2, inputs2 = ship_fixture(human_dir, monkeypatch, 92)
    pinned = AgentSpec(agent="claude", model="opus", reasoning_effort="high")
    inputs2["orchestrator"] = pinned.model_dump()
    gh2.update(changed_files=55, additions=2000, deletions=600)
    triage_calls, gatekeeper_calls = 0, 0

    def human_triage(ctx: FakeTurnContext) -> FakeTurnOutcome | dict[str, Any] | None:
        nonlocal triage_calls
        triage_calls += 1
        assert ctx.agent == pinned
        if triage_calls == 1:
            return FakeTurnOutcome(state="failed", error="transient 503")
        if triage_calls == 2:
            assert "mega-diff (2,600 lines across 55 files)" in ctx.prompt
            q = {"context": "Tradeoff in PR #92.", "questions": [{"prompt": "How to proceed?"}]}
            assert not ctx.call_tool("request_human_input", q).is_error
            return None
        assert "File an issue and skip coding." in ctx.prompt
        return {"summary": "Filed GitHub issue per human instructions.", "follow_up_jobs": []}

    def gatekeep(_ctx: FakeTurnContext) -> dict[str, Any]:
        nonlocal gatekeeper_calls
        gatekeeper_calls += 1
        return {"approved": True}

    blocked = QuotaSnapshot(
        by_model={
            "codex": {"gpt-6.3-astra": QuotaReading(blocked=True)},
            "antigravity": {"gemini-4-neon-medium": QuotaReading(blocked=True)},
        }
    )
    al2 = fake_al(
        gh=gh2,
        quota=blocked,
        submit_post_merge_triage=human_triage,
        submit_wait_review=gatekeep,
    )
    with coding_job(human_dir, "ship", inputs2, al2) as (eng, jid):
        with pytest.raises(Exception, match="transient 503"):
            eng.run(jid)
        eng.resume(jid)
        wid = expect_wait(eng.run(jid), "post_merge_triage").wait_id
        assert gatekeeper_calls == 1
        eng.reply(jid, wid, {"answers": [{"text": "File an issue and skip coding."}]})
        assert eng.run(jid).phase == "completed" and "cleanup" in node_summaries(eng, jid)
        assert not [j for j in eng.list_jobs() if j.parent_job_id == jid]
