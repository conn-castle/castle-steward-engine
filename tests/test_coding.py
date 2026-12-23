"""End-to-end tests for `castle_steward_coding` against real isolated Git repos + fake `gh`."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock
from uuid import UUID

import pytest
from jinja2 import UndefinedError
from pydantic import AnyHttpUrl, ValidationError

from castle_steward_coding import (
    CODE_AND_SHIP_WORKFLOW,
    CODE_WORKFLOW,
    SHIP_WORKFLOW,
    AgentProfiles,
    CodeAndShipState,
    CodeInput,
    CodeState,
    CodingConfig,
    CodingConfigOverrides,
    CodingSettings,
    RoleSkills,
    ShipInput,
    ShipState,
    TaskAssessment,
    prompt_templates,
    review,
    summaries,
)
from castle_steward_coding import code as coding_code
from castle_steward_coding import github as coding_github
from castle_steward_coding import retrospective as coding_retrospective
from castle_steward_coding import ship as coding_ship
from castle_steward_coding import worktree as coding_worktree
from castle_steward_coding.github import (
    DiffStats,
    GitHubError,
    MergeMethodPreference,
    MergeResult,
    PrComment,
    PrReadiness,
    fetch_pr_comments,
    is_ignored,
    merge_pr_exact_head,
    post_pr_comment_reply,
    pr_readiness,
    run_git,
    verify_commit_lineage,
    verify_shipped_pr,
    wait_for_readiness,
)
from castle_steward_coding.models import (
    CodeReview,
    CodeReviewItem,
    CodeRevision,
    CodingWorkflowStats,
    Finding,
    HumanCodeReview,
    PrAttempt,
    PrCommentCounts,
    PrCommentStatus,
    PrDecisionAction,
    PrDecisionRecord,
    PullRequest,
    RepairCause,
    ReviewEscalationRecord,
    RunSetup,
)
from castle_steward_coding.prompts import (
    address_human_review_prompt,
    address_review_prompt,
    coordinate_prompt,
    implement_prompt,
    merge_gate_prompt,
    render_merge_gate_context,
    resolve_pr_feedback_prompt,
    review_code_prompt,
    ship_pr_prompt,
    simplify_prompt,
    task_summary,
)
from castle_steward_coding.tools import (
    CodeReviewFindings,
    FindingResponse,
    MergeGateDecision,
    PrCommentResponse,
    PrResolutionSubmission,
    ReviewResponseSubmission,
    TaskCheck,
)
from castle_steward_engine import (
    AgentLayerError,
    AgentPricing,
    AgentSpec,
    AvailableAgent,
    DetailSection,
    DispatchAgentOption,
    DispatchOptions,
    Engine,
    JobStateError,
    NodeSummary,
    QuotaReading,
    QuotaSnapshot,
    ReadinessOption,
    TurnFailedError,
    _retry,
    events,
    waits,
)
from castle_steward_engine.mcp_server import SessionToolHost
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeTurnContext,
    FakeTurnOutcome,
    fake_options,
)
from tests.conftest import commit as _commit
from tests.conftest import fake_inspect, priced_agent
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo
from tests.conftest import init_repo_with_origin as _init_repo_with_origin
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")
_ASSESS_LOW: dict[str, Any] = {
    "difficulty": "low",
    "rationale": "small",
    "branch_name": "feat/task",
}

_AGENTS_WITHOUT_SKILLS: dict[str, AvailableAgent] = {
    "antigravity": priced_agent(agent="antigravity"),
    "claude": priced_agent(agent="claude", default_model="opus"),
    "codex": priced_agent(agent="codex", default_model="gpt-6.3-astra"),
    "muse": AvailableAgent(
        agent="muse",
        default_model="muse-wonder-1.0",
        session_mcp=True,
        pricing=AgentPricing(kind="estimated_api_equivalent", models=("muse-wonder-1.0",)),
    ),
}
# Same agents reporting `session_skills=True`, which default-deny skill scoping requires.
_AGENTS_WITH_SKILLS = {
    name: agent.model_copy(update={"session_skills": True})
    for name, agent in _AGENTS_WITHOUT_SKILLS.items()
}


_WORKFLOWS = {
    "code-and-ship": CODE_AND_SHIP_WORKFLOW,
    "code": CODE_WORKFLOW,
    "ship": SHIP_WORKFLOW,
}


def _fake_al(
    handler: Any,
    *,
    project_skills: tuple[str, ...] = (),
    available_agents: dict[str, AvailableAgent] | None = None,
    quota: QuotaSnapshot | Callable[[Path | None], QuotaSnapshot] | None = None,
) -> FakeAgentLayer:
    return FakeAgentLayer(
        _WORKFLOWS,
        handler,
        inspect=fake_inspect(*project_skills),
        available_agents=_AGENTS_WITH_SKILLS if available_agents is None else available_agents,
        quota=quota,
    )


_RETRO_PAYLOAD: dict[str, Any] = {
    "value": 8,
    "correctness": 8,
    "risk_control": 8,
    "reversibility": 9,
    "code_health": 8,
    "verification": 8,
    "strategy": 9,
    "summary": "Clean merged PR.",
}


def _submit_retro(ctx: FakeTurnContext, **overrides: Any) -> None:
    assert not ctx.call_tool("submit_pr_retrospective", {**_RETRO_PAYLOAD, **overrides}).is_error


def _make_coding_handler(
    repo: Path,
    *,
    gh_file: Path | None = None,
    difficulty: str = "low",
    branch_name: str = "feat/task",
    commit_file: str = "f.py",
    merge_state: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Default happy-path turn handler for coding workflow tests with per-tool/check overrides."""
    commits = 0
    custom = overrides or {}

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome | str | None:
        nonlocal commits
        key = ctx.active_turn.expects_tool or ctx.active_turn.expects_check
        if key in custom:
            res = custom[key](ctx)
            return res if isinstance(res, (FakeTurnOutcome, str)) else None
        if key == "submit_assessment":
            ctx.call_tool(
                key,
                {
                    "difficulty": difficulty,
                    "rationale": f"{difficulty} change",
                    "branch_name": branch_name,
                },
            )
        elif key == "submit_task_check":
            ctx.call_tool(key, {"proceed": True})
        elif key == "commit":
            commits += 1
            _commit(ctx.workdir, commit_file, f"v = {commits}\n", f"c{commits}")
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_code_review":
            ctx.call_tool(key, {"summary": "ok"})
        elif key == "pr":
            assert gh_file is not None
            _sync_gh_head(gh_file, _git(ctx.workdir, "rev-parse", "HEAD"), merge_state=merge_state)
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_gate_decision":
            ctx.call_tool(key, {"decision": "merge", "reason": "clean"})
        elif key == "submit_pr_retrospective":
            _submit_retro(ctx)
        return None

    return handler


def _install_fake_gh(gh_dir: Path, monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]) -> Path:
    gh_dir.mkdir(parents=True, exist_ok=True)
    state_file = gh_dir / "gh_state.json"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    bin_dir = gh_dir / "bin"
    bin_dir.mkdir(exist_ok=True)
    gh = bin_dir / "gh"
    gh.write_text(
        f"""#!{sys.executable}
import json, sys
from collections.abc import Callable
from pathlib import Path

sf = Path({str(state_file)!r})
st = json.loads(sf.read_text())
args = sys.argv[1:]
def save(data):
    tmp = sf.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(sf)
if args[:2] == ["pr", "view"]:
    if error := st.pop("gh_error_once", None):
        save(st)
        sys.stderr.write(error + "\\n")
        sys.exit(1)
    if st.get("gh_error"):
        sys.stderr.write(f"{{st['gh_error']}}\\n")
        sys.exit(1)
    if len(args) > 2 and not args[2].startswith("--") and int(args[2]) != st.get("number"):
        sys.stderr.write("pull request not found\\n")
        sys.exit(1)
    if st.get("no_pr"):
        branch = st.get("headRefName", "feat/task")
        sys.stderr.write(f'no pull requests found for branch "{{branch}}"\\n')
        sys.exit(1)
    st["views"] = st.get("views", 0) + 1
    v = st["views"]
    if str(v) in st.get("checks_by_view", {{}}):
        checks = st["checks_by_view"][str(v)]
        mstatus = st.get("mergeStateStatus", "CLEAN")
    elif st.get("pending_views", 0) >= v:
        checks = st.get(
            "pending_checks",
            [{{"name": "ci", "status": "IN_PROGRESS", "conclusion": ""}}],
        )
        mstatus = st.get("pending_merge_state", "UNKNOWN")
    else:
        checks = st.get("checks", [])
        mstatus = st.get("mergeStateStatus", "CLEAN")
    flips = st.get("flip_dirty_on_views", [])
    if st.get("flip_dirty_on_view") == v or v in flips:
        mstatus = "DIRTY"
    save(st)
    print(json.dumps({{
        "number": st["number"],
        "title": st.get("title", ""),
        "url": st["url"],
        "state": st["state"],
        "isDraft": st.get("isDraft", False),
        "mergeStateStatus": mstatus,
        "headRefOid": st["headRefOid"],
        "headRefName": st["headRefName"],
        "baseRefName": st["baseRefName"],
        "baseRefOid": st.get("baseRefOid"),
        "reviewDecision": st.get("reviewDecision"),
        "statusCheckRollup": checks,
        "mergeCommit": {{"oid": st.get("mergeCommit", "deadbeef")}},
    }}))
elif args[:2] == ["pr", "list"]:
    if st.get("gh_error"):
        sys.stderr.write(f"{{st['gh_error']}}\\n")
        sys.exit(1)
    head_arg = args[args.index("--head") + 1] if "--head" in args else None
    mismatch = head_arg is not None and head_arg != st.get("headRefName")
    if st.get("no_pr") or st.get("state") != "OPEN" or mismatch:
        print("[]")
    else:
        print(json.dumps([{{
            "number": st["number"],
            "title": st.get("title", ""),
            "url": st["url"],
            "state": st["state"],
            "isDraft": st.get("isDraft", False),
            "mergeStateStatus": st.get("mergeStateStatus", "CLEAN"),
            "headRefOid": st["headRefOid"],
            "headRefName": st["headRefName"],
            "baseRefName": st["baseRefName"],
            "baseRefOid": st.get("baseRefOid"),
            "reviewDecision": st.get("reviewDecision"),
            "statusCheckRollup": st.get("checks", []),
            "mergeCommit": {{"oid": st.get("mergeCommit", "deadbeef")}},
        }}]))
elif args[:2] == ["repo", "view"]:
    st["repo_views"] = st.get("repo_views", 0) + 1
    save(st)
    print(json.dumps({{
        "squashMergeAllowed": st.get("squashMergeAllowed", True),
        "mergeCommitAllowed": st.get("mergeCommitAllowed", True),
        "rebaseMergeAllowed": st.get("rebaseMergeAllowed", True),
    }}))
elif args[:2] == ["pr", "merge"]:
    st["merge_attempts"] = st.get("merge_attempts", 0) + 1
    if failure := st.pop("merge_failure", None):
        code, changes = failure
        st.update(changes)
        save(st)
        sys.stderr.write(f"gh: Merge failed (HTTP {{code}})\\n")
        sys.exit(1)
    methods = [m for m in ("--squash", "--merge", "--rebase") if m in args]
    if len(methods) != 1:
        sys.stderr.write("merge method flag required\\n")
        sys.exit(2)
    idx = args.index("--match-head-commit") + 1
    if args[idx] != st["headRefOid"]:
        sys.stderr.write("head sha mismatch\\n")
        sys.exit(1)
    st["state"] = "MERGED"
    st["merge_method"] = methods[0]
    st["merges"] = st.get("merges", 0) + 1
    save(st)
    print("merged")
elif args[:2] == ["pr", "checks"]:
    if error := st.get("checks_error"):
        sys.stderr.write(error + "\\n")
        sys.exit(1)
    req = st.get("required_checks")
    if req is None:
        sys.stderr.write("no required checks reported\\n")
        sys.exit(1)
    print(json.dumps(req))
    sys.exit(st.get("checks_exit", 0))
elif args[:1] == ["api"]:
    rest = args[1:]
    slurp = "--paginate" in rest and "--slurp" in rest
    rest = [a for a in rest if a not in ("--paginate", "--slurp")]
    endpoint = rest[0]
    if endpoint.endswith("/update-branch"):
        assert args[args.index("--method") + 1] == "PUT"
        assert "expected_head_sha=" + st["headRefOid"] in args
        if rejection := st.get("update_error"):
            sys.exit(rejection)
        st.update(
            headRefOid=st.pop("updated_head"), mergeStateStatus="CLEAN",
            pending_views=st["views"] + 2, pending_checks=[], pending_merge_state="BLOCKED",
        )
        save(st)
    elif endpoint == "user":
        print(json.dumps({{"login": "pr-owner"}}))
    elif slurp:
        if endpoint == "graphql":
            pages = st.get("graphql_pages")
            if pages is None:
                pages = [{{"data": {{"repository": {{"pullRequest": {{
                    "reviewThreads": {{"nodes": st.get("review_threads", [])}},
                }}}}}}}}]
            print(json.dumps(pages))
        elif endpoint.endswith("/pulls/" + str(st["number"]) + "/reviews"):
            print(json.dumps(st.get("review_pages", [st.get("reviews", [])])))
        elif endpoint.endswith("/pulls/" + str(st["number"]) + "/comments"):
            replies = [{{
                "id": p["id"], "body": p["body"],
                "in_reply_to_id": int(p["endpoint"].split("/")[-2]),
                "user": {{"login": "pr-owner"}},
            }} for p in st.get("posted_replies", []) if p["endpoint"].endswith("/replies")]
            unrelated = [{{"id": 7, "body": None}}]
            if replies and st.get("reply_error_after_post"):
                unrelated.append({{**replies[0], "id": 8, "user": {{"login": "someone-else"}}}})
            print(json.dumps([[*unrelated, *replies]]))
        elif endpoint.endswith("/issues/" + str(st["number"]) + "/comments"):
            print(json.dumps(st.get("issue_comment_pages", [st.get("issue_comments", [])])))
        elif "/commits/" in endpoint and endpoint.endswith("/check-suites"):
            sha = endpoint.split("/commits/", 1)[1].removesuffix("/check-suites")
            st["check_suite_calls"] = st.get("check_suite_calls", 0) + 1
            by_view = st.get("check_suites_by_view", {{}})
            by_head = st.get("check_suites_by_head", {{}})
            v = str(st.get("views", 0))
            if v in by_view:
                suites = by_view[v]
            elif sha in by_head:
                suites = by_head[sha]
            else:
                suites = st.get("check_suites", [])
            save(st)
            print(json.dumps([{{"total_count": len(suites), "check_suites": suites}}]))
        elif endpoint == "repos/{{owner}}/{{repo}}/actions/workflows":
            st["workflow_calls"] = st.get("workflow_calls", 0) + 1
            wfs = st.get("workflows", [])
            save(st)
            print(json.dumps([{{"total_count": len(wfs), "workflows": wfs}}]))
        else:
            sys.stderr.write(f"unsupported gh api endpoint: {{endpoint}}\\n")
            sys.exit(2)
    elif endpoint == "repos/{{owner}}/{{repo}}/pulls/" + str(st["number"]):
        print(json.dumps({{
            "merged": st["state"] == "MERGED", "head": {{"sha": st["headRefOid"]}},
            "merge_commit_sha": st.get("mergeCommit", "deadbeef"),
            "changed_files": st.get("changed_files", 0), "commits": st.get("commits", 0),
            "additions": st.get("additions", 0), "deletions": st.get("deletions", 0),
        }}))
    else:
        if "-F" in rest:
            sys.stderr.write("must use -f, not -F, for reply body\\n")
            sys.exit(2)
        body = rest[rest.index("-f") + 1].removeprefix("body=")
        rid = st.get("next_reply_id", 1000)
        st["next_reply_id"] = rid + 1
        ts = f"2026-01-01T00:00:{{rid % 60:02d}}Z"
        posted = st.setdefault("posted_replies", [])
        posted.append({{"endpoint": endpoint, "id": rid, "body": body}})
        if endpoint.endswith("/replies"):
            root_id = int(endpoint.split("/")[-2])
            reply_node = {{
                "fullDatabaseId": str(rid), "author": {{"login": "pr-owner"}}, "body": body,
                "url": f"https://example.test/c/{{rid}}", "createdAt": ts, "updatedAt": ts,
            }}
            for t in st.get("review_threads", []):
                nodes = t.setdefault("comments", {{}}).setdefault("nodes", [])
                if nodes and nodes[0].get("fullDatabaseId") == str(root_id):
                    nodes.append(reply_node)
                    break
        else:
            st.setdefault("issue_comments", []).append({{
                "id": rid, "body": body, "user": {{"login": "pr-owner", "type": "User"}},
                "created_at": ts, "updated_at": ts, "html_url": f"https://example.test/i/{{rid}}",
            }})
        save(st)
        if st.get("reply_error_after_post") and len(posted) == 1:
            sys.stderr.write("gh: Server Error (HTTP 502)\\n")
            sys.exit(1)
        print(json.dumps({{"id": rid}}))
else:
    sys.stderr.write(f"unsupported gh args: {{args}}\\n")
    sys.exit(2)
""",
        encoding="utf-8",
    )
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return state_file


def _gh_pr_state(num: int, head: str = "", **extra: Any) -> dict[str, Any]:
    return {
        "number": num,
        "url": f"https://example.test/pr/{num}",
        "state": "OPEN",
        "headRefOid": head,
        "headRefName": "feat/task",
        "baseRefName": "main",
        **extra,
    }


def _base_input(
    repo: Path, *, config: dict[str, Any] | None = None, **extra: Any
) -> dict[str, Any]:
    cfg: dict[str, Any] = {"readiness_poll_seconds": 0.01, "readiness_timeout_seconds": 1.0}
    if config:
        cfg.update(config)
    return {"task": "Add feature", "checkout": repo, "config": cfg, **extra}


def _fix_all(ctx: FakeTurnContext) -> dict[str, Any]:
    fids = cast(list[str], ctx.active_turn.context["finding_ids"])
    return {"responses": [{"finding_id": fid, "disposition": "fixed"} for fid in fids]}


def _sync_gh_head(gh_file: Path, sha: str, *, merge_state: str | None = None) -> None:
    st = json.loads(gh_file.read_text(encoding="utf-8"))
    st["headRefOid"] = sha
    st.pop("no_pr", None)
    if merge_state is not None:
        st["mergeStateStatus"] = merge_state
    tmp = gh_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(st), encoding="utf-8")
    tmp.replace(gh_file)


def _node_summaries(eng: Engine, jid: UUID) -> dict[str, list[NodeSummary]]:
    """Return each node's recorded summaries, requiring that no summary callback failed."""
    evs = eng.events(jid)
    assert not [
        e for e in evs if isinstance(e, events.JobWarningEvent) and e.code == "node_summary_failed"
    ]
    recorded: dict[str, list[NodeSummary]] = {}
    for e in evs:
        if isinstance(e, (events.StepEvent, events.TurnCompletedEvent)) and e.summary is not None:
            recorded.setdefault(e.node, []).append(e.summary)
    return recorded


def test_setup_filters_session_mcp_and_idempotent_already_merged_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    al = _fake_al(
        lambda _c: None,
        available_agents={**_AGENTS_WITH_SKILLS, "legacy": AvailableAgent(agent="legacy")},
        quota=QuotaSnapshot(by_agent={"muse": QuotaReading(blocked=True)}),
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship", _base_input(repo, orchestrator=AgentSpec(agent="legacy"))
        ).job_id
        with pytest.raises(ValueError, match="session_mcp"):
            eng.run(jid)

        unpriced = AgentSpec(agent="muse", model="muse-wonder-full-1.0")
        for profile in ("hydrogen_xhigh", "muse"):
            config = {"routing": {"profiles": {profile: unpriced}}}
            with pytest.raises(
                ValueError, match=r"muse/muse-wonder-full-1\.0.*estimated_api_equivalent"
            ):
                eng.run(eng.start("code", _base_input(repo, config=config)).job_id)
        with monkeypatch.context() as patch:
            rater = AgentSpec(agent="muse", model="openai/muse-wonder-1.0")
            patch.setattr(coding_retrospective, "RATERS", (("extra", rater),))
            with pytest.raises(ValueError, match="muse/openai/muse-wonder"):
                eng.run(eng.start("code-and-ship", _base_input(repo)).job_id)
        approval_error = r'approvals.mode = "all".*mode = "yolo".*approvals.*config.toml.*al sync'
        for mode, available, error in (
            ("all", True, approval_error),
            ("yolo", True, "trust missing.*trust checkout"),
            ("yolo", False, "trust missing.*trust checkout"),
        ):
            trust = ReadinessOption(ready=False, reason="trust missing", fix="trust checkout")
            al.discovery = DispatchOptions(
                approvals_mode=mode,
                agents=(
                    DispatchAgentOption(
                        agent="codex", available=available, linked_worktree_trust=trust
                    ),
                ),
            )
            with pytest.raises(ValueError, match=error) as exc:
                eng.run(eng.start("code", _base_input(repo)).job_id)
            assert str(repo) in str(exc.value)
    assert al.calls == [] and not (repo / ".agent-layer/worktrees").exists()

    unignored = _init_worktree(tmp_path, "unignored", gitignore_path=None)
    # Missing Codex and disabled Muse need no pricing, even for shipping.
    al_unignored = _fake_al(
        available_agents={
            "antigravity": _AGENTS_WITH_SKILLS["antigravity"],
            "claude": _AGENTS_WITH_SKILLS["claude"],
            "other": priced_agent(agent="other", session_skills=True),
            "muse": AvailableAgent(agent="muse", session_mcp=False),
        },
        handler=lambda _c: pytest.fail("agent must not run on unignored checkout"),
    )
    with Engine(
        state_dir=tmp_path / "st-unignored",
        agent_layer=al_unignored,
        workflows=_WORKFLOWS,
    ) as eng:
        jid_unignored = eng.start("code-and-ship", _base_input(unignored)).job_id
        with pytest.raises(ValueError, match=r"not gitignored.*\.agent-layer/cache/"):
            eng.run(jid_unignored)
    assert not (unignored / ".agent-layer").exists()
    assert _git(unignored, "status", "--porcelain") == ""
    assert al_unignored.calls == []

    sha = _git(repo, "rev-parse", "HEAD")
    gh_file = _install_fake_gh(
        tmp_path / "gh", monkeypatch, _gh_pr_state(5, sha, state="MERGED", mergeCommit="abc123")
    )
    res = merge_pr_exact_head(
        repo,
        expected=pr_readiness(repo, sha, 5),
        expected_comment_keys=frozenset(),
        excluded_reply_ids={},
    )
    assert (
        isinstance(res, MergeResult) and res.status == "merged" and res.merge_commit_sha == "abc123"
    )
    assert json.loads(gh_file.read_text()).get("merges", 0) == 0


def test_merge_context_artifacts_validations_pending_ci_session_continuity_and_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    gh_file = _install_fake_gh(
        tmp_path / "gh",
        monkeypatch,
        _gh_pr_state(
            42,
            pending_views=4,
            checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
            changed_files=1,
            additions=1,
            commits=2,
        ),
    )
    checks_done = {
        "dirty": False,
        "rewind": False,
        "ship_mismatch": False,
    }
    baseline_sha = _git(repo, "rev-parse", "HEAD")
    sibling_file = repo / ".agent-layer/cache/steward-engine/other-job/merge-context-a1.md"
    sibling_file.parent.mkdir(parents=True, exist_ok=True)
    sibling_file.write_text("keep\n", encoding="utf-8")
    code_commits = 0
    job_ctx: dict[str, Any] = {}

    def _assert_mirror(rel_ref: str, name: str) -> Path:
        assert rel_ref == f".agent-layer/cache/steward-engine/{job_ctx['jid']}/{name}"
        mirror = repo / rel_ref
        canonical = job_ctx["artifacts_dir"] / name
        assert mirror.is_file() and canonical.is_file()
        assert stat.S_IMODE(mirror.stat().st_mode) == 0o444
        assert mirror.read_text(encoding="utf-8") == canonical.read_text(encoding="utf-8")
        assert _git(repo, "status", "--porcelain") == ""
        return mirror

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal code_commits
        tool = ctx.active_turn.expects_tool
        check = ctx.active_turn.expects_check
        if tool == "submit_assessment":
            assert ctx.role == "orchestrator"
            assert ctx.agent == AgentSpec(agent="antigravity", model="gemini-4-neon-high")
            good = {**_ASSESS_LOW, "difficulty": "medium"}
            no_branch = {k: v for k, v in good.items() if k != "branch_name"}
            for invalid in ({**good, "difficulty": "extreme"}, {**good, "extra": 1}, no_branch):
                assert ctx.call_tool("submit_assessment", invalid).is_error
            assert not ctx.call_tool("submit_assessment", good).is_error
        elif tool == "submit_code_review":
            findings = ["tighten check"] if code_commits == 1 else []
            assert not ctx.call_tool(
                tool,
                {"summary": "nit", "blocking_findings": findings},
            ).is_error
        elif check == "commit":
            assert ctx.agent == AgentSpec(
                agent="codex", model="gpt-6.3-astra", reasoning_effort="medium"
            )
            checks_done["dirty"] = True
            (repo / "feature.py").write_text("x = 1\n", encoding="utf-8")
            bad = ctx.call_tool("check_done", {})
            assert bad.is_error and "uncommitted changes" in bad.text.lower()
            _commit(repo, "feature.py", "x = 1\n", "impl")
            code_commits = 1
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_review_response":
            sha = _git(repo, "rev-parse", "HEAD")
            checks_done["rewind"] = True
            _git(repo, "reset", "--hard", baseline_sha)
            rewound = ctx.call_tool(tool, _fix_all(ctx))
            assert rewound.is_error and "not a descendant" in rewound.text.lower()
            _git(repo, "reset", "--hard", sha)
            _commit(repo, "feature.py", "x = 2\n", "address review")
            code_commits = 2
            assert not ctx.call_tool(tool, _fix_all(ctx)).is_error
        elif check == "pr":
            sha = _git(repo, "rev-parse", "HEAD")
            if not checks_done["ship_mismatch"]:
                checks_done["ship_mismatch"] = True
                bad_ship = ctx.call_tool("check_done", {})
                assert bad_ship.is_error and "does not match expected commit" in bad_ship.text
            _sync_gh_head(gh_file, sha)
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_gate_decision":
            ctx_ref = ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]
            _assert_mirror(ctx_ref, "merge-context-a1.md")
            assert not ctx.call_tool(
                "submit_gate_decision", {"decision": "merge", "reason": "ready"}
            ).is_error
        elif tool == "submit_pr_retrospective":
            _submit_retro(ctx)

    al = _fake_al(
        handler,
        quota=QuotaSnapshot(
            by_agent={
                "claude": QuotaReading(pace_ratio=0.3),
                "antigravity": QuotaReading(pace_ratio=0.7),
                "muse": QuotaReading(pace_ratio=0.6),
            }
        ),
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship", _base_input(repo, config={"allow_unattended_merge": True})
        ).job_id
        job_ctx["jid"] = jid
        job_ctx["artifacts_dir"] = eng.store.artifacts_dir(jid)
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        assert all(checks_done.values())
        data = cast(dict[str, Any], st.state)
        assert data["coordination"]["difficulty"] == "medium"
        assert data["assignment"]["coder_profile"] == "astra_medium"
        assert [r["profile"] for r in data["assignment"]["reviewers"]] == ["opus_high", "muse"]
        attempt = data["pr"]["attempts"][-1]
        assert attempt["context_ref"] == (
            f".agent-layer/cache/steward-engine/{jid}/merge-context-a1.md"
        )
        assert (eng.store.artifacts_dir(jid) / "merge-context-a1.md").is_file()
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
        assert sibling_file.read_text(encoding="utf-8") == "keep\n"
        assert attempt["merge"]["status"] == "merged"
        assert attempt["merge"]["cleaned_branch"] == "feat/task"
        assert json.loads(gh_file.read_text())["merge_method"] == "--squash"
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
        assert "feat/task" not in _git(repo, "branch")
        assert str(data["worktree"]) == str(repo) and data["worktree_created"] is False
        assert not (repo / ".agent-layer/worktrees").exists()
        rev0 = data["revisions"][0]
        assert len(data["revisions"]) == 1 and rev0["base_sha"] == baseline_sha
        code_revs = data["code_reviews"]
        assert len(code_revs) == 4 and all(r["head_sha"] == rev0["head_sha"] for r in code_revs[2:])

        coder_calls = [c for c in al.calls if c.role == "coder"]
        assert len({c.handle for c in coder_calls}) == 1
        assert [c.is_continue for c in coder_calls] == [False, True, True]
        rev_calls = [c for c in al.calls if c.role == "reviewer"]
        assert len({c.handle for c in rev_calls}) == 2
        for h in {c.handle for c in rev_calls}:
            handle_calls = [c for c in rev_calls if c.handle == h]
            assert [c.is_continue for c in handle_calls] == [False, True]
            assert "## Previous blocking findings" not in handle_calls[0].prompt
            assert "## Previous blocking findings" in handle_calls[1].prompt
            assert "tighten check — fixed" in handle_calls[1].prompt
        orch_calls = [c for c in al.calls if c.role == "orchestrator"]
        assert [c.expects_tool for c in orch_calls] == [
            "submit_assessment",
            "submit_gate_decision",
        ]
        assert all(not c.is_continue for c in orch_calls)
        assert len({c.handle for c in orch_calls}) == 2
        # Each node that ran recorded its summary on its own completion event.
        d = _node_summaries(eng, jid)
        first, head = f"`{code_revs[0]['head_sha'][:7]}`", f"`{attempt['head_sha'][:7]}`"
        assert {
            node: sorted(s.summary or "" for s in recorded)
            if node == "pr_retrospective"
            else [s.summary for s in recorded]
            for node, recorded in d.items()
        } == {
            "resolve_setup": [
                "Orchestrator: gemini-4-neon-high · Human review: off · Auto-merge: on"
                " · Simplify >50 added lines"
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
        finding_ids = [f["id"] for r in code_revs[:2] for f in r["blocking_findings"]]
        assert d["coordinate"][0].body == "small" and d["review_code"][0].body == "nit"
        assert d["prepare_worktree"][0].body == f"Worktree: `{repo}`"
        # Parallel review events can arrive in a different order from the stored reviews.
        assert {s.details for s in d["review_code"][:2]} == {
            DetailSection(label="Findings (1)", body=f"- `{i}` **blocking** — tighten check")
            for i in finding_ids
        }
        assert d["address_review"][0].details == DetailSection(
            label="Finding dispositions (2)",
            body="\n".join(f"- `{i}` **fixed**" for i in finding_ids),
        )
        stats = CodingWorkflowStats.model_validate(eng.inspect(jid).workflow_stats)
        assert (stats.pr_number, stats.pr_url) == (42, "https://example.test/pr/42")
        pr_url = AnyHttpUrl("https://example.test/pr/42")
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


def test_clean_code_reviews_skip_address_and_preserve_non_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, gitignore_path=".agent-layer/.gitignore", gitignore="/cache/\n")
    baseline = _git(repo, "rev-parse", "HEAD")
    gh_file = _install_fake_gh(tmp_path / "gh", monkeypatch, _gh_pr_state(3))

    handler = _make_coding_handler(
        repo,
        gh_file=gh_file,
        difficulty="medium",
        commit_file="clean.py",
        overrides={
            "submit_code_review": lambda ctx: ctx.call_tool(
                "submit_code_review",
                {"summary": "lgtm", "non_blocking_findings": ["code nit"]},
            )
        },
    )

    override_orch = AgentSpec(agent="claude", model="opus", reasoning_effort="high")
    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship",
            _base_input(repo, orchestrator=override_orch, config={"allow_unattended_merge": True}),
        ).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        data = cast(dict[str, Any], st.state)
        reloaded = CodeAndShipState.model_validate(data)
        assert all(
            r.approved and r.non_blocking_findings == ("code nit",) for r in reloaded.code_reviews
        )
        ctx_path = eng.store.artifacts_dir(jid) / "merge-context-a1.md"
        assert "code nit" in ctx_path.read_text(encoding="utf-8")
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
        assert (repo / ".agent-layer/.gitignore").is_file()
        assert len(data["revisions"]) == 1 and data["revisions"][0]["base_sha"] == baseline
        assert [(c.expects_tool, c.expects_check) for c in al.calls if c.role == "coder"] == [
            (None, "commit"),
            (None, "pr"),
        ]
        # Explicit orchestrator override wins over default antigravity even when available
        orch_calls = [c for c in al.calls if c.role == "orchestrator"]
        assert [c.expects_tool for c in orch_calls] == [
            "submit_assessment",
            "submit_gate_decision",
        ]
        assert all(c.agent == override_orch for c in orch_calls)


def test_approval_request_human_approval_and_readiness_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _run(
        name: str,
        *,
        unattended: bool,
        decision: str,
        approve: bool,
        flip_dirty: bool,
        second_decision: str | None = None,
    ) -> Any:
        repo = _init_worktree(tmp_path, name)
        gh_file = _install_fake_gh(
            tmp_path / f"gh-{name}",
            monkeypatch,
            # ship_pr uses 2 views (check_done + read_outcome), check_readiness 3rd;
            # unattended merge is 4th, while post-Merge fast-path check_readiness is 4th & merge 5th
            _gh_pr_state(7, flip_dirty_on_view=(4 if second_decision else 5) if flip_dirty else 0),
        )
        ships = gates = 0

        def _on_pr(ctx: FakeTurnContext) -> None:
            nonlocal ships
            ships += 1
            _sync_gh_head(gh_file, _git(repo, "rev-parse", "HEAD"), merge_state="CLEAN")
            assert not ctx.call_tool("check_done", {}).is_error

        def _on_gate(ctx: FakeTurnContext) -> None:
            nonlocal gates
            gates += 1
            use_dec = second_decision if (second_decision and gates >= 2) else decision
            reason = "architecture mismatch" if use_dec == "escalate" else "gate"
            ctx.call_tool("submit_gate_decision", {"decision": use_dec, "reason": reason})

        handler = _make_coding_handler(
            repo,
            gh_file=gh_file,
            commit_file="a.txt",
            overrides={"pr": _on_pr, "submit_gate_decision": _on_gate},
        )

        al = _fake_al(handler)
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=_WORKFLOWS) as eng:
            jid = eng.start(
                "code-and-ship", _base_input(repo, config={"allow_unattended_merge": unattended})
            ).job_id
            st = eng.run(jid)
            if second_decision == "escalate":
                gate_calls = [c for c in al.calls if c.expects_tool == "submit_gate_decision"]
                assert len(gate_calls) == 2 and all(not c.is_continue for c in gate_calls)
                assert len({c.handle for c in gate_calls}) == 2
                w = st.pending_waits[0]
                assert st.phase == "waiting" and w.node == "ask_pr_decision"
                assert isinstance(w.wait, waits.QuestionsWait) and w.wait.is_escalation is True
                eng.reply(jid, w.wait_id, {"answers": [{"choice": "stop"}]})
                aborted = eng.run(jid)
                assert aborted.phase == "completed"
                return st, json.loads(gh_file.read_text())
            w = st.pending_waits[0]
            assert st.phase == "waiting" and w.node == "ask_pr_decision"
            assert isinstance(w.wait, waits.QuestionsWait) and w.wait.is_escalation is False
            eng.reply(jid, w.wait_id, {"answers": [{"choice": "merge" if approve else "stop"}]})
            st = eng.run(jid)
            if flip_dirty:
                # Human Merge fast path skips a 2nd merge_gate and retries cleanly after bounce
                assert st.phase == "completed" and ships == 1 and gates == 1
            return st, json.loads(gh_file.read_text())

    st_no, gh_no = _run("no", unattended=False, decision="merge", approve=False, flip_dirty=False)
    assert st_no.phase == "completed" and gh_no["state"] == "OPEN"

    st_yes, gh_yes = _run(
        "yes", unattended=True, decision="request_human_approval", approve=True, flip_dirty=True
    )
    assert st_yes.phase == "completed" and gh_yes["state"] == "MERGED"
    yes_attempts = cast(dict[str, Any], st_yes.state)["pr"]["attempts"]
    assert len(yes_attempts) == 3
    assert yes_attempts[1]["merge"]["status"] == "readiness_changed"
    assert yes_attempts[2]["merge"]["status"] == "merged"

    st_esc, gh_esc = _run(
        "restart",
        unattended=True,
        decision="merge",
        approve=True,
        flip_dirty=True,
        second_decision="escalate",
    )
    assert gh_esc["state"] == "OPEN"
    esc_wait = st_esc.pending_waits[0]
    assert st_esc.phase == "waiting" and esc_wait.node == "ask_pr_decision"
    assert isinstance(esc_wait.wait, waits.QuestionsWait) and esc_wait.wait.is_escalation is True
    assert st_esc.state is not None
    esc_data = cast(dict[str, Any], st_esc.state)
    assert esc_data["retries"]["readiness_checks"] == 1
    assert len(esc_data["pr"]["attempts"]) == 2
    assert esc_wait.wait.context is not None
    assert "architecture mismatch" in esc_wait.wait.context
    assert "PR readiness changed" not in esc_wait.wait.context
    assert esc_wait.wait.version is not None and esc_wait.wait.version.startswith("pr#7@attempt2:")
    assert esc_wait.wait.subject is not None and "/pr/7" in str(esc_wait.wait.subject.url)
    assert any(
        isinstance(r, waits.Artifact) and r.name == "merge-context-a2.md"
        for r in esc_wait.wait.links
    )


def test_pr_feedback_direct_ship_and_bounded_fix_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    initial_baseline = _git(repo, "rev-parse", "HEAD")
    gh_file = _install_fake_gh(
        tmp_path / "gh",
        monkeypatch,
        _gh_pr_state(9, checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "FAILURE"}]),
    )
    commits: list[str] = []
    gates = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal gates
        tool = ctx.active_turn.expects_tool
        check = ctx.active_turn.expects_check
        if tool == "submit_assessment":
            ctx.call_tool("submit_assessment", _ASSESS_LOW)
        elif check == "commit":
            sha = _commit(repo, "f.txt", "v1\n", "commit 1")
            commits.append(sha)
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_pr_resolution":
            n = len(commits) + 1
            if n == 2:
                assert "## Failed checks" in ctx.prompt and "`ci` — failed" in ctx.prompt
                assert "stale-gate-1" not in ctx.prompt
            elif n == 3:
                assert "gate-2" in ctx.prompt and "add boundary guard" in ctx.prompt
                assert "## Failed checks" not in ctx.prompt
            elif n == 4:
                assert "gate-3" in ctx.prompt
                assert "add boundary guard" not in ctx.prompt and "gate-2" not in ctx.prompt
            sha = _commit(repo, "f.txt", f"v{n}\n", f"commit {n}")
            commits.append(sha)
            assert not ctx.call_tool(tool, {"responses": []}).is_error
        elif tool == "submit_code_review":
            ctx.call_tool(tool, {"summary": "ok"})
        elif check == "pr":
            sha = _git(repo, "rev-parse", "HEAD")
            st = json.loads(gh_file.read_text(encoding="utf-8"))
            st["headRefOid"] = sha
            if len(commits) >= 2:
                st["checks"] = [{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}]
            gh_file.write_text(json.dumps(st), encoding="utf-8")
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_gate_decision":
            gates += 1
            ctx_line = ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]
            assert not Path(ctx_line).is_absolute()
            assert Path(ctx_line).name == f"merge-context-a{gates}.md"
            ctx_doc = (repo / ctx_line).read_text(encoding="utf-8")
            assert "Prior Merge Gate Verdicts" not in ctx.prompt
            if gates == 1:
                dec, reason = "merge", "stale-gate-1"
            elif gates == 2:
                dec, reason = "escalate", "gate-2"
            elif gates == 3:
                assert "add boundary guard" in ctx_doc
                assert "Prior Merge Gate Verdicts" in ctx_doc
                dec, reason = "request_changes", "gate-3"
            else:
                dec, reason = "merge", "gate-4"
            ctx.call_tool("submit_gate_decision", {"decision": dec, "reason": reason})

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship",
            _base_input(repo, config={"allow_unattended_merge": True, "max_auto_resolutions": 2}),
        ).job_id
        st = eng.run(jid)
        assert st.phase == "waiting" and st.pending_waits[0].node == "ask_pr_decision"
        assert st.state is not None and len(cast(dict[str, Any], st.state)["revisions"]) == 2

        # Human Fix gives 1 bounded turn: gate-3 request_changes returns straight to ask_pr_decision
        eng.reply(
            jid,
            st.pending_waits[0].wait_id,
            {"answers": [{"choice": "fix", "text": "add boundary guard"}]},
        )
        st2 = eng.run(jid)
        assert st2.phase == "waiting" and st2.pending_waits[0].node == "ask_pr_decision"
        assert gates == 3

        # A second Fix completes and merges without ever re-running local code review
        eng.reply(jid, st2.pending_waits[0].wait_id, {"answers": [{"choice": "fix"}]})
        st3 = eng.run(jid)
        assert st3.phase == "completed" and st3.state is not None
        data = cast(dict[str, Any], st3.state)
        revs = data["revisions"]
        assert len(revs) == 4 and revs[0]["base_sha"] == initial_baseline
        assert data["pr"]["attempts"][-1]["merge"]["status"] == "merged"
        assert len(data["pr"]["attempts"]) == 4
        assert [d["action"] for d in data["pr_decisions"]] == ["fix", "fix"]
        # Local review ran ONLY on rev 0 (initial build); PR repairs went straight to ship_pr
        assert sorted({r["revision"] for r in data["code_reviews"]}) == [0]
        assert len(data["code_reviews"]) == 2
        orch_calls = [c for c in al.calls if c.role == "orchestrator"]
        assert [c.expects_tool for c in orch_calls] == [
            "submit_assessment",
            "submit_gate_decision",
            "submit_gate_decision",
            "submit_gate_decision",
            "submit_gate_decision",
        ]
        assert all(not c.is_continue for c in orch_calls)
        assert len({c.handle for c in orch_calls}) == len(orch_calls)


def test_repository_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_worktree(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative")
    monkeypatch.setenv("STEW_ENGINE_CODING_POLICY_FILE", "")
    default = tmp_path / ".config/castle-steward-engine/coding-policies.toml"
    default.mkdir(parents=True)
    with pytest.raises(ValueError, match=r"Invalid coding policy .*coding-policies"):
        CodingSettings().to_config(repo)
    path = tmp_path / "custom.toml"
    monkeypatch.setenv("STEW_ENGINE_CODING_POLICY_FILE", str(path))
    with pytest.raises(FileNotFoundError, match=r"custom\.toml"):
        CodingSettings().to_config(repo)
    remote = '[repos."org/project"]\nrequire_human_code_review = true\n'
    path.write_text(remote)
    for url in ("git@github.com:Org/Project.git", "https://github.com/Org/Project"):
        _git(repo, "config", "remote.origin.url", url)
        assert CodingSettings().to_config(repo).require_human_code_review
    _git(repo, "config", "url.ssh://git@ssh.github.com:443/.insteadOf", "alias:")
    _git(repo, "config", "remote.origin.url", "alias:org/project.git")
    _git(repo, "config", "--add", "remote.origin.url", "https://github.com/org/other")
    assert CodingSettings().to_config(repo).require_human_code_review
    for invalid, error in [
        ('[repos."A/B"]\n[repos."a/b"]', "Duplicate GitHub"),
        ('[repos."org/project.git"]', "without the .git suffix"),
        ("[", "Invalid"),
        ("[repos.other]\ntypo = true", "typo"),
        ('[defaults]\nmerge_method = "bad"', "merge_method"),
        (remote + "[repos.repo-main]", "Ambiguous"),
    ]:
        path.write_text(invalid)
        with pytest.raises(ValueError, match=error):
            CodingSettings().to_config(repo)


def test_separate_git_dir_policy(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "init", "--separate-git-dir", str(tmp_path / "metadata"))
    linked = tmp_path / "linked"
    _git(repo, "worktree", "add", str(linked))
    policy = tmp_path / "policy.toml"
    policy.write_text("[repos.repo]\nmerge_method='merge'\n[repos.metadata]\nmerge_method='squash'")
    settings = CodingSettings(policy_file=policy)
    assert settings.to_config(repo).merge_method == "merge"
    assert settings.to_config(linked).merge_method == "auto"


def test_settings_env_checkpoint_immunity_max_repairs_zero_and_bounded_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, gitignore="/.custom-cache/\n")
    monkeypatch.setenv("STEW_ENGINE_CODING_ALLOW_UNATTENDED_MERGE", "true")
    monkeypatch.setenv("STEW_ENGINE_CODING_MAX_AUTO_RESOLUTIONS", "0")
    monkeypatch.setenv("STEW_ENGINE_CODING_MAX_READINESS_RETRIES", "2")
    monkeypatch.setenv("STEW_ENGINE_CODING_READINESS_POLL_SECONDS", "0.01")
    monkeypatch.setenv("STEW_ENGINE_CODING_READINESS_TIMEOUT_SECONDS", "1.0")
    monkeypatch.setenv("STEW_ENGINE_CODING_ARTIFACT_MIRROR_DIR", ".custom-cache/steward")
    cfg = CodingSettings().to_config(repo)  # Missing default policy is optional.
    assert type(cfg) is CodingConfig and cfg.max_auto_resolutions == 0
    assert cfg.artifact_mirror_dir == Path(".custom-cache/steward")
    assert set(CodingConfigOverrides.model_fields) == set(CodingConfig.model_fields)
    # Partial per-job override survives JSON round-trip, preserves unset env defaults,
    # and merges allowed_skills per role (explicit null loads all repository skills for that role).
    monkeypatch.setenv(
        "STEW_ENGINE_CODING_ALLOWED_SKILLS", '{"orchestrator": [], "reviewer": ["r"]}'
    )
    partial_in = CodeInput.model_validate_json(
        CodeInput.model_validate(
            {
                "task": "Env test",
                "checkout": repo,
                "config": {
                    "require_human_code_review": True,
                    "allowed_skills": {"coder": ["x"]},
                },
            }
        ).model_dump_json()
    )
    assert partial_in.config is not None
    assert cfg.allowed_skills == RoleSkills(orchestrator=(), coder=(), reviewer=())
    assert partial_in.config.apply_to(cfg).allowed_skills == RoleSkills(coder=("x",))
    merged = partial_in.config.apply_to(CodingSettings().to_config())
    assert merged.require_human_code_review is True
    assert merged.allow_unattended_merge is True
    assert merged.max_auto_resolutions == 0
    assert merged.artifact_mirror_dir == Path(".custom-cache/steward")
    assert merged.allowed_skills == RoleSkills(orchestrator=(), coder=("x",), reviewer=("r",))
    cleared = CodingConfigOverrides.model_validate(
        {"allowed_skills": {"orchestrator": None}}
    ).apply_to(merged)
    assert cleared.allowed_skills == RoleSkills(orchestrator=None, coder=("x",), reviewer=("r",))
    monkeypatch.delenv("STEW_ENGINE_CODING_ALLOWED_SKILLS")
    with pytest.raises(ValidationError):
        CodeInput.model_validate(
            {"task": "t", "checkout": repo, "config": {"max_code_review_rounds": 0}}
        )

    gh_file = _install_fake_gh(
        tmp_path / "gh",
        monkeypatch,
        # Flip DIRTY on both merge_exact_head views (8 & 10; bounces go to check_readiness)
        _gh_pr_state(15, flip_dirty_on_views=[8, 10]),
    )
    gates = commits = 0

    def _on_resolve(ctx: FakeTurnContext) -> None:
        nonlocal commits
        commits += 1
        _commit(repo, "e.txt", f"fix-{commits}\n", f"fix-{commits}")
        assert not ctx.call_tool("submit_pr_resolution", {"responses": []}).is_error

    def _on_gate(ctx: FakeTurnContext) -> None:
        nonlocal gates
        gates += 1
        dec = "request_changes" if gates == 1 else "merge"
        ctx.call_tool("submit_gate_decision", {"decision": dec, "reason": f"g{gates}"})

    handler = _make_coding_handler(
        repo,
        gh_file=gh_file,
        commit_file="e.txt",
        merge_state="CLEAN",
        overrides={"submit_pr_resolution": _on_resolve, "submit_gate_decision": _on_gate},
    )

    policy = Path(os.environ["XDG_CONFIG_HOME"]) / "castle-steward-engine/coding-policies.toml"
    policy.parent.mkdir(parents=True)
    policy.write_text("""
[defaults]
max_readiness_retries = 1
merge_method = "merge"
allowed_skills = {orchestrator = ["lint"], coder = ["test"], reviewer = ["test"]}
[repos.repo-main]
merge_method = "squash"
require_human_code_review = true
allowed_skills.coder = ["build"]
""")
    config = {"require_human_code_review": False, "allowed_skills": {"reviewer": None}}
    job = {"task": "Env test", "checkout": repo, "config": config}
    al = _fake_al(handler, project_skills=("lint", "build"))
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code-and-ship", job).job_id
        st = eng.run(jid)
        # max_auto_resolutions=0 pauses immediately on first request_changes
        assert st.phase == "waiting" and st.pending_waits[0].node == "ask_pr_decision"
        assert st.state is not None
        assert cast(dict[str, Any], st.state)["retries"]["auto_resolutions"] == 0

        # Resuming must not reload the policy or environment.
        policy.write_text("[")
        monkeypatch.setenv("STEW_ENGINE_CODING_ALLOW_UNATTENDED_MERGE", "false")
        monkeypatch.setenv("STEW_ENGINE_CODING_MAX_AUTO_RESOLUTIONS", "99")
        monkeypatch.setenv("STEW_ENGINE_CODING_MAX_READINESS_RETRIES", "99")
        monkeypatch.setenv("STEW_ENGINE_CODING_ARTIFACT_MIRROR_DIR", ".other-cache/steward")
        eng.reply(jid, st.pending_waits[0].wait_id, {"answers": [{"choice": "fix", "text": "fix"}]})
        st = eng.run(jid)
        # After 1 readiness_changed retry (max_readiness_retries=1), the 2nd pauses at decision
        assert st.phase == "waiting" and st.pending_waits[0].node == "ask_pr_decision"
        assert "mergeStateStatus is DIRTY" in (st.pending_waits[0].wait.context or "")
        assert st.state is not None
        env_data = cast(dict[str, Any], st.state)
        persisted_cfg = env_data["setup"]["config"]
        assert persisted_cfg["merge_method"] == "squash"
        assert persisted_cfg["require_human_code_review"] is False
        assert RoleSkills.model_validate(persisted_cfg["allowed_skills"]) == RoleSkills(
            orchestrator=("lint",), coder=("build",), reviewer=None
        )
        assert persisted_cfg["allow_unattended_merge"] is True
        assert persisted_cfg["max_auto_resolutions"] == 0
        assert persisted_cfg["max_readiness_retries"] == 1
        assert persisted_cfg["artifact_mirror_dir"] == ".custom-cache/steward"
        assert env_data["retries"]["readiness_checks"] == 2
        attempts = env_data["pr"]["attempts"]
        assert all(a["context_ref"].startswith(f".custom-cache/steward/{jid}/") for a in attempts)
        latest_mirror = repo / attempts[-1]["context_ref"]
        assert latest_mirror.is_file() and stat.S_IMODE(latest_mirror.stat().st_mode) == 0o444
        assert not (repo / ".other-cache").exists()

        eng.reply(
            jid, st.pending_waits[0].wait_id, {"answers": [{"choice": "fix", "text": "ship"}]}
        )
        done = eng.run(jid)
        assert done.phase == "completed" and json.loads(gh_file.read_text())["state"] == "MERGED"
        assert not (repo / ".custom-cache/steward" / str(jid)).exists()
        assert not (repo / ".other-cache").exists()
        assert (eng.store.artifacts_dir(jid) / "merge-context-a1.md").is_file()


@pytest.mark.parametrize(
    ("ignore_rule", "expected"),
    [("/.agent-layer/cache\n", True), ("/.agent-layer/cache/\n", False)],
    ids=["ignored-symlink", "directory-only-rule"],
)
def test_is_ignored_checks_symlink_entry(tmp_path: Path, ignore_rule: str, expected: bool) -> None:
    repo = _init_repo(tmp_path, gitignore=ignore_rule)
    target = tmp_path / "shared-cache"
    target.mkdir()
    cache = Path(".agent-layer/cache")
    (repo / cache).parent.mkdir()
    (repo / cache).symlink_to(target, target_is_directory=True)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    checkout = alias / repo.name

    assert is_ignored(checkout, cache / "steward-engine/probe.md") is expected
    assert is_ignored(checkout, f"./{cache}/") is expected
    assert is_ignored(checkout, cache) is expected


def test_readiness_blocked_pending_transition_and_git_failure_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")

    gh_file = _install_fake_gh(
        tmp_path / "gh-r1",
        monkeypatch,
        _gh_pr_state(
            11,
            sha,
            pending_views=2,
            pending_merge_state="BLOCKED",
            mergeStateStatus="CLEAN",
            checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
        ),
    )
    with pytest.raises(ValueError, match="expected base_branch"):
        wait_for_readiness(
            repo, head=sha, pr_number=11, expected_base="dev", poll_seconds=0, timeout_seconds=1
        )
    assert json.loads(gh_file.read_text())["views"] == 1
    ready = wait_for_readiness(repo, head=sha, pr_number=11, poll_seconds=0.01, timeout_seconds=1.0)
    assert ready.ready is True and ready.pending is False and ready.reasons == ()
    assert json.loads(gh_file.read_text())["views"] == 3

    _install_fake_gh(
        tmp_path / "gh-r1-fail",
        monkeypatch,
        _gh_pr_state(
            12,
            sha,
            pending_views=1,
            pending_merge_state="UNSTABLE",
            pending_checks=[{"name": "ci", "status": "QUEUED", "conclusion": ""}],
            mergeStateStatus="BLOCKED",
            checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
        ),
    )
    unstable_pending = pr_readiness(repo, sha, pr_number=12)
    assert unstable_pending.ready is False and unstable_pending.pending is True
    blocked = pr_readiness(repo, sha, pr_number=12)
    assert blocked.ready is False and blocked.pending is False
    assert any("BLOCKED" in reason for reason in blocked.reasons)

    non_git = tmp_path / "not-a-repo"
    non_git.mkdir()
    with pytest.raises(ValueError, match="git status"):
        verify_commit_lineage(non_git, baseline_sha=sha)
    (non_git / "cache").symlink_to(repo, target_is_directory=True)
    with pytest.raises(GitHubError, match=r"git check-ignore.*not a git repository"):
        is_ignored(non_git, "cache/probe.md")

    # verify_shipped_pr validates live GitHub PR state, draft flag, PR number, head SHA, and errors
    from castle_steward_coding import github as coding_github

    base_pr = _gh_pr_state(11, sha, isDraft=False)
    monkeypatch.setattr(
        coding_github,
        "_view_pr",
        lambda _c, _n=None, **_kw: coding_github._PrView.model_validate(base_pr),
    )
    verified = verify_shipped_pr(repo, expected_head=sha, expected_pr=11)
    assert (verified.number, verified.head, verified.url) == (11, sha, base_pr["url"])
    for override, pattern in (
        ({"baseRefName": "dev"}, "targets 'dev'.*expected base_branch 'main'"),
        ({"isDraft": True}, "draft"),
        ({"state": "CLOSED"}, "expected OPEN"),
        ({"headRefOid": "0" * 40}, "does not match expected commit"),
        ({"headRefName": "other-branch"}, "does not match checked-out branch"),
        ({"number": 99}, "does not match expected PR"),
    ):
        monkeypatch.setattr(
            coding_github,
            "_view_pr",
            lambda _c, _n=None, o=override, **_kw: coding_github._PrView.model_validate(
                {**base_pr, **o}
            ),
        )
        with pytest.raises(ValueError, match=pattern):
            verify_shipped_pr(repo, expected_head=sha, expected_pr=11, expected_base="main")
    monkeypatch.setattr(
        coding_github,
        "_view_pr",
        lambda _c, _n=None, **_kw: (_ for _ in ()).throw(GitHubError("no pull requests found")),
    )
    with pytest.raises(ValueError, match="Could not read pull request via gh"):
        verify_shipped_pr(repo, expected_head=sha)


def test_repair_after_address_review_and_stop_interrupts_ci_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    assert CodingConfig().readiness_timeout_seconds == 3600.0

    gh_file = _install_fake_gh(
        tmp_path / "gh",
        monkeypatch,
        _gh_pr_state(
            21,
            pending_views=0,
            pending_merge_state="BLOCKED",
            mergeStateStatus="CLEAN",
            checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
        ),
    )
    commit_step = 0
    addressed_sha = ""
    gates = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal commit_step, addressed_sha, gates
        tool = ctx.active_turn.expects_tool
        check = ctx.active_turn.expects_check
        if tool == "submit_assessment":
            ctx.call_tool("submit_assessment", _ASSESS_LOW)
        elif check == "commit":
            commit_step += 1
            _commit(repo, "f.txt", "impl\n", "implement")
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_pr_resolution":
            commit_step += 1
            assert addressed_sha in ctx.prompt
            _commit(repo, "f.txt", "repaired\n", "repair")
            assert not ctx.call_tool(tool, {"responses": []}).is_error
        elif tool == "submit_review_response":
            commit_step += 1
            addressed_sha = _commit(repo, "f.txt", "addressed\n", "address review")
            assert not ctx.call_tool(tool, _fix_all(ctx)).is_error
        elif tool == "submit_code_review":
            # Emit a finding on round 1 so address_review executes and advances head
            bf = ["polish"] if commit_step == 1 else []
            ctx.call_tool(tool, {"summary": "nit", "blocking_findings": bf})
        elif check == "pr":
            sha = _git(repo, "rev-parse", "HEAD")
            st = json.loads(gh_file.read_text())
            st["headRefOid"] = sha
            if gates == 1:
                st["pending_views"] = 100
                st["views"] = 0
            tmp = gh_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(st), encoding="utf-8")
            tmp.replace(gh_file)
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_gate_decision":
            gates += 1
            dec = "request_changes" if gates == 1 else "merge"
            ctx.call_tool("submit_gate_decision", {"decision": dec, "reason": f"gate-{gates}"})

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship",
            {
                "task": "Add feature",
                "checkout": repo,
                "config": {
                    "allow_unattended_merge": True,
                    "readiness_poll_seconds": 10.0,
                    "readiness_timeout_seconds": 60.0,
                },
            },
        ).job_id
        holder: dict[str, Any] = {}
        t = threading.Thread(target=lambda: holder.setdefault("st", eng.run(jid)))
        t.start()

        deadline = time.monotonic() + 15.0
        entered_polling = False
        while time.monotonic() < deadline and t.is_alive():
            data = json.loads(gh_file.read_text())
            # ship_pr uses 2 views (check_done + read_outcome); view 3 is check_readiness polling
            if data.get("pending_views") == 100 and data.get("views", 0) >= 3:
                entered_polling = True
                break
            time.sleep(0.02)
        if not entered_polling:
            eng.pause(jid)
            t.join(timeout=6.0)
            pytest.fail("check_readiness never entered pending CI polling")

        pause_started = time.monotonic()
        eng.pause(jid)
        t.join(timeout=6.0)
        assert not t.is_alive()
        assert time.monotonic() - pause_started < 5.0
        assert holder["st"].phase == "paused"

        eng.resume(jid)
        st_data = json.loads(gh_file.read_text())
        st_data["pending_views"] = 0
        gh_file.write_text(json.dumps(st_data))
        final = eng.run(jid)
        assert final.phase == "completed" and final.state is not None
        final_data = cast(dict[str, Any], final.state)
        assert final_data["pr"]["attempts"][-1]["merge"]["status"] == "merged"


def test_prompts_omit_checkout_and_isolate_retry_instructions(
    tmp_path: Path,
) -> None:
    spec = AgentSpec(agent="codex")
    ctx_ref_1 = ".agent-layer/cache/steward-engine/job-1/merge-context-a1.md"
    ctx_ref_2 = ".agent-layer/cache/steward-engine/job-1/merge-context-a2.md"
    code_item = CodeReviewItem(
        reviewer="opus_high",
        agent=spec,
        checkout=tmp_path,
        task="Do <task> & keep {{ literal }}\n\n\nNext line",
        revision=0,
        baseline="aaa",
        reviewed_head="bbb",
    )

    full_sha = "0123456789abcdef0123456789abcdef01234567"
    state = CodeAndShipState(
        input=CodeInput(task="Do task", checkout=tmp_path),
        setup=RunSetup(config=CodingConfig(), orchestrator=spec),
        revisions=(CodeRevision(base_sha="aaa", head_sha="aaa"),),
        code_reviews=[
            CodeReview(
                revision=0,
                head_sha=full_sha,
                reviewer="muse",
                approved=False,
                summary="fix edge",
                blocking_findings=(Finding(id="muse-0123456-1", text="check bounds"),),
                non_blocking_findings=("code polish",),
            ),
        ],
    )

    ar = address_review_prompt(state)
    assert all(tok in ar for tok in ("muse-0123456-1", "check bounds", "fix edge"))
    assert "code polish" not in ar
    assert "`request_human_input`" in ar and "`ask`" not in ar
    impl_p = implement_prompt(state)
    assert "`request_human_input`" in impl_p and "`ask`" not in impl_p
    rc = review_code_prompt(code_item)
    assert rc.endswith(
        "Call `submit_code_review`, then confirm with `check_done`.\n\n"
        f"# Context\n\n## Original task\n\n{code_item.task}\n"
    )
    assert "approved" not in rc
    assert str(tmp_path) not in rc
    ship_init = ship_pr_prompt(state)
    assert "aaa" in ship_init and "--base" not in ship_init
    st_hcr = state.model_copy(
        update={
            "human_code_reviews": (
                HumanCodeReview(
                    head_sha="aaa",
                    reply=waits.CodeReviewReply(approved=False, summary="Why this approach?"),
                ),
            )
        }
    )
    ahr = address_human_review_prompt(st_hcr)
    assert "`request_human_input`" in ahr and "`ask`" not in ahr
    all_p = (coordinate_prompt(state), impl_p, ar, ahr, ship_init)
    assert all(str(tmp_path) not in p and "\n\n\n" not in p for p in all_p)

    # Escalation retry instructions flow to repair + triage and expire on subsequent revisions;
    # merge_gate_prompt points at context_ref while render_merge_gate_context holds full details.
    readiness_fail = PrReadiness(
        pr_number=5,
        url="https://github.com/org/repo/pull/5",
        head_sha=full_sha,
        head_branch="feat/task",
        base_branch="main",
        ready=False,
        reasons=("check 'ci' concluded FAILURE",),
    )
    pr_bounced = PullRequest(
        number=5,
        attempts=(
            PrAttempt(
                head_sha=full_sha,
                readiness=readiness_fail,
                context_ref=ctx_ref_1,
                verdict=MergeGateDecision(decision="request_changes", reason="fix bug"),
                merge=MergeResult(
                    status="readiness_changed", pr_number=5, head_sha=full_sha, reasons=("DIRTY",)
                ),
            ),
        ),
    )
    dec = PrDecisionRecord(
        revision=0,
        fix_round=0,
        target=readiness_fail.target,
        head_sha=full_sha,
        cause=RepairCause(kind="gate_verdict", details=("fix bug",)),
        action=PrDecisionAction.FIX,
        instructions="retry-note",
    )
    st_rev0 = CodeAndShipState(
        input=CodeInput(task="Do task", checkout=tmp_path),
        revisions=(CodeRevision(base_sha="b0", head_sha=full_sha),),
        pr=pr_bounced,
        pr_decisions=[dec],
    )
    simplified = simplify_prompt(st_rev0)
    assert f"b0..{full_sha}" in simplified
    assert simplified.endswith("# Original task\n\nDo task")
    gate_p = merge_gate_prompt(st_rev0)
    assert ctx_ref_1 in gate_p and str(tmp_path) not in gate_p

    ctx0 = render_merge_gate_context(st_rev0, pr_bounced)
    assert "check 'ci' concluded FAILURE" in ctx0 and "retry-note" in ctx0 and "fix bug" in ctx0
    assert "retry-note" not in render_merge_gate_context(
        st_rev0.model_copy(update={"pr_decisions": []}), pr_bounced
    )
    no_instr_ctx = render_merge_gate_context(
        st_rev0.model_copy(
            update={"pr_decisions": [dec.model_copy(update={"instructions": None})]}
        ),
        pr_bounced,
    )
    assert "fix bug" in no_instr_ctx and "context:" not in no_instr_ctx

    rev0_repair = resolve_pr_feedback_prompt(st_rev0)
    assert "retry-note" in rev0_repair and str(tmp_path) not in rev0_repair
    assert "`request_human_html_review`" in rev0_repair and "\n\n\n" not in rev0_repair

    revs1 = (
        CodeRevision(base_sha="b0", head_sha=full_sha),
        CodeRevision(base_sha=full_sha, head_sha="h2"),
    )
    st_rev1 = st_rev0.model_copy(update={"revisions": revs1})
    rev1_repair = resolve_pr_feedback_prompt(st_rev1)
    assert "retry-note" not in rev1_repair and str(tmp_path) not in rev1_repair
    assert "request_human_html_review" not in rev1_repair
    assert "## Original task\n\nDo task" in rev1_repair
    assert "## Merge blockers" in rev1_repair and "- DIRTY" in rev1_repair
    assert "## Why the PR was sent back" in rev1_repair and "fix bug" in rev1_repair
    assert "## Open PR comments" not in rev1_repair

    pr_attempt2 = PullRequest(
        number=5,
        attempts=(
            pr_bounced.attempts[0],
            PrAttempt(
                head_sha="h3",
                readiness=readiness_fail.model_copy(
                    update={"head_sha": "h3", "ready": True, "reasons": ()}
                ),
                context_ref=ctx_ref_2,
            ),
        ),
    )
    st_rev2 = st_rev1.model_copy(
        update={
            "revisions": (*revs1, CodeRevision(base_sha="h2", head_sha="h3")),
            "code_reviews": [
                CodeReview(
                    revision=0,
                    head_sha=full_sha,
                    reviewer="opus_high",
                    approved=True,
                    summary="solid",
                    non_blocking_findings=("code polish",),
                )
            ],
            "pr": pr_attempt2,
        }
    )
    assert ctx_ref_2 in merge_gate_prompt(st_rev2)
    ctx2 = render_merge_gate_context(st_rev2, pr_attempt2)
    assert all(tok in ctx2 for tok in ("opus_high", "code polish", "request_changes", "fix bug"))


def test_prompt_rejects_undefined_optional_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = CodeState(input=CodeInput(task="Do task", checkout=tmp_path))
    monkeypatch.setattr(
        prompt_templates, "COORDINATE", "{% if missing_task %}{{ task }}{% endif %}"
    )
    with pytest.raises(UndefinedError, match="'missing_task' is undefined"):
        coordinate_prompt(state)


def test_input_checkout_and_submission_constraints(tmp_path: Path) -> None:
    for rel in (Path("."), "relative/repo"):
        with pytest.raises(ValidationError, match="absolute path"):
            CodeInput.model_validate({"task": "t", "checkout": rel})
    assert CodeInput(task="t", checkout=tmp_path / "a" / "..").checkout == tmp_path.resolve()
    for bad_mirror in (Path("/tmp/cache"), Path("."), Path("../escape"), Path("a/../b")):
        with pytest.raises(ValidationError, match="artifact_mirror_dir"):
            CodingConfig.model_validate({"artifact_mirror_dir": bad_mirror})
    assert (
        PrDecisionRecord(
            revision=0,
            fix_round=0,
            target="repo#main",
            head_sha="a",
            cause=RepairCause(kind="gate_verdict", details=("r",)),
            action=PrDecisionAction.FIX,
        ).instructions
        is None
    )
    for bad_dec in (
        {"action": "fix", "instructions": "   "},
        {"action": "merge", "instructions": "nope"},
        {"action": "stop", "instructions": "nope"},
    ):
        with pytest.raises(ValidationError):
            PrDecisionRecord.model_validate(
                {
                    "revision": 0,
                    "fix_round": 0,
                    "target": "repo#main",
                    "head_sha": "a",
                    "cause": {"kind": "gate_verdict", "details": ["r"]},
                    **bad_dec,
                }
            )
    for bad in (
        {"action": "proceed_with_instructions"},
        {"action": "proceed_with_instructions", "instructions": "   "},
        {"action": "proceed", "instructions": "nope"},
        {"action": "abort", "instructions": "nope"},
    ):
        with pytest.raises(ValidationError):
            ReviewEscalationRecord.model_validate({"revision": 0, "head_sha": "a", **bad})
    with pytest.raises(ValueError, match="Cannot change PR number"):
        PullRequest.ship(PullRequest.ship(None, number=7, head_sha="a"), number=8, head_sha="b")
    with pytest.raises(ValidationError):
        ShipInput.model_validate({"checkout": tmp_path, "difficulty": "low", "pr_number": True})

    # Custom submission tools expose non-empty descriptions; reviewer has no human-input tools.
    reviewer_tools = {
        t.name
        for t in SessionToolHost(
            tmp_path / "mcp-reviewer-scope", CODE_AND_SHIP_WORKFLOW.roles["reviewer"]
        ).list_tools()
    }
    assert reviewer_tools == {"submit_code_review", "check_done"}
    builtin = {
        "request_human_input",
        "request_human_code_review",
        "request_human_html_review",
        "check_done",
    }
    for role in CODE_AND_SHIP_WORKFLOW.roles.values():
        host = SessionToolHost(tmp_path / f"mcp-{role.name}", role)
        for tool in host.list_tools():
            if tool.name in builtin:
                continue
            assert tool.description and tool.description.strip()
            props = tool.input_schema["properties"]
            if tool.name == "submit_code_review":
                assert "approved" not in props
                assert tool.input_schema["required"] == ["summary"]
            assert props and all(
                isinstance(prop.get("description"), str) and prop["description"].strip()
                for prop in props.values()
            )


def test_code_workflow_completes_locally_without_mirror(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "code", gitignore_path=None)
    commits = 0

    def _on_review(ctx: FakeTurnContext) -> None:
        clean = commits >= 2
        assert (
            ("missing guard — fixed" in ctx.prompt)
            if clean
            else ("## Previous blocking findings" not in ctx.prompt)
        )
        ctx.call_tool(
            "submit_code_review",
            {
                "summary": "r",
                "blocking_findings": [] if clean else ["missing guard"],
            },
        )

    def _on_commit(ctx: FakeTurnContext) -> None:
        nonlocal commits
        commits += 1
        _commit(repo, "feat.py", f"v = {commits}\n", f"c{commits}")
        assert not ctx.call_tool("check_done", {}).is_error

    def _on_address(ctx: FakeTurnContext) -> None:
        nonlocal commits
        commits += 1
        assert "missing guard" in ctx.prompt
        _commit(repo, "feat.py", f"v = {commits}\n", f"c{commits}")
        assert not ctx.call_tool("submit_review_response", _fix_all(ctx)).is_error

    handler = _make_coding_handler(
        repo,
        difficulty="medium",
        overrides={
            "commit": _on_commit,
            "submit_code_review": _on_review,
            "submit_review_response": _on_address,
        },
    )

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo)).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        d = cast(dict[str, Any], st.state)
        assert "pr" not in d and "escalations" not in d and "retries" not in d
        assert len(d["revisions"]) == 1
        assert d["revisions"][0]["review_rounds"] == 2 and d["review_escalations"] == []
        assert not (repo / ".agent-layer").exists()
        assert _git(repo, "rev-parse", "HEAD") == d["revisions"][0]["head_sha"]
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "feat/task"
        assert [c.expects_tool or c.expects_check for c in al.calls if c.role == "coder"] == [
            "commit",
            "submit_review_response",
        ]
        rev_calls = [c for c in al.calls if c.role == "reviewer"]
        assert len({c.handle for c in rev_calls}) == 2
        for h in {c.handle for c in rev_calls}:
            assert [c.is_continue for c in rev_calls if c.handle == h] == [False, True]
        reloaded = CodeState.model_validate(d)
        assert reloaded.input.task == "Add feature"


def test_ship_workflow_flows_resume_and_fail_fast_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _base_input(tmp_path, config={"allow_unattended_merge": True})["config"]
    gh_base: dict[str, Any] = {
        "state": "OPEN",
        "headRefName": "feat/task",
        "baseRefName": "main",
        "checks": [{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
    }

    # 1. No-PR branch -> ship_pr opens PR -> pause at ask_pr_approval -> fresh Engine resume + merge
    r_new = _init_worktree(tmp_path, "no-pr")
    h_new = _commit(r_new, "a.py", "a = 1\n", "init")
    gh_new = _install_fake_gh(
        tmp_path / "gh-new",
        monkeypatch,
        {
            **gh_base,
            "number": 33,
            "url": "https://example.test/pr/33",
            "headRefOid": "",
            "no_pr": True,
        },
    )

    def _on_open_pr(ctx: FakeTurnContext) -> None:
        assert "existing PR" not in ctx.prompt
        _sync_gh_head(gh_new, h_new)
        assert not ctx.call_tool("check_done", {}).is_error

    h_open = _make_coding_handler(r_new, gh_file=gh_new, overrides={"pr": _on_open_pr})

    st_dir = tmp_path / "st-resume"
    # `ship` never simplifies, so it must run even when every simplifier profile is blocked.
    p = AgentProfiles()
    no_simplifier = QuotaSnapshot(
        by_model={
            spec.agent: {str(spec.model): QuotaReading(blocked=True)}
            for spec in (p.fable_high, p.astra_high, p.neon_high)
        }
    )
    al_new = _fake_al(h_open, quota=no_simplifier)
    with Engine(state_dir=st_dir, agent_layer=al_new, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "ship",
            {
                "checkout": r_new,
                "difficulty": "high",
                "orchestrator": p.opus_high.model_dump(),
                "config": {**cfg, "allow_unattended_merge": False},
            },
        ).job_id
        paused = eng.run(jid)
        pw = paused.pending_waits[0]
        assert paused.phase == "waiting" and pw.node == "ask_pr_decision"
        assert isinstance(pw.wait, waits.QuestionsWait) and pw.wait.is_escalation is False
        wait_id = pw.wait_id
    with Engine(state_dir=st_dir, agent_layer=al_new, workflows=_WORKFLOWS) as eng2:
        eng2.reply(jid, wait_id, {"answers": [{"choice": "merge"}]})
        done = eng2.run(jid)
        assert done.phase == "completed" and done.state is not None
        d1 = cast(dict[str, Any], done.state)
        assert d1["pr"]["number"] == 33 and d1["pr"]["attempts"][-1]["merge"]["status"] == "merged"

    # 2. Explicit pr_number=55 on unpushed branch -> direct PR repair -> ship_pr (coder continuity)
    r_rep = _init_worktree(tmp_path, "unpushed")
    _commit(r_rep, "auth.py", "ok = 1\n", "Add auth fix")
    gh_rep = _install_fake_gh(
        tmp_path / "gh-rep",
        monkeypatch,
        {
            **gh_base,
            "number": 55,
            "url": "https://example.test/pr/55",
            "headRefOid": _git(r_rep, "rev-parse", "HEAD^"),
        },
    )
    ships = gates = rep_commits = 0

    def h_rep(ctx: FakeTurnContext) -> None:
        nonlocal ships, gates, rep_commits
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        sha = _git(r_rep, "rev-parse", "HEAD")
        assert t != "submit_assessment"
        if chk == "pr":
            ships += 1
            assert "existing PR #55" in ctx.prompt
            _sync_gh_head(gh_rep, sha)
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_gate_decision":
            gates += 1
            assert prompt_templates.SHIP_DEFAULT_TASK in ctx.prompt
            dec = "request_changes" if gates == 1 else "merge"
            ctx.call_tool(t, {"decision": dec, "reason": f"g{gates}"})
        elif t == "submit_pr_resolution":
            rep_commits += 1
            _commit(r_rep, "auth.py", f"ok = {rep_commits + 1}\n", f"fix {rep_commits}")
            assert not ctx.call_tool(t, {"responses": []}).is_error
        elif t == "submit_pr_retrospective":
            _submit_retro(ctx)

    al_rep = _fake_al(h_rep)
    ship_in = {"checkout": r_rep, "difficulty": "low", "pr_number": 55, "config": cfg}
    with Engine(state_dir=tmp_path / "st-rep", agent_layer=al_rep, workflows=_WORKFLOWS) as eng:
        jid2 = eng.start("ship", ship_in).job_id
        st2 = eng.run(jid2)
        assert st2.phase == "completed" and st2.state is not None
        d2 = cast(dict[str, Any], st2.state)
        a2 = d2["pr"]["attempts"]
        assert ships == gates == 2 and rep_commits == 1 and d2["pr"]["number"] == 55
        assert len(a2) == 2 and a2[-1]["merge"]["status"] == "merged"
        assert not (r_rep / ".agent-layer/cache/steward-engine" / str(jid2)).exists()
        coder = [c for c in al_rep.calls if c.role == "coder"]
        assert len({c.handle for c in coder}) == 1
        assert [c.is_continue for c in coder] == [False, True, True]
        assert [c.expects_tool or c.expects_check for c in coder] == [
            "pr",
            "submit_pr_resolution",
            "pr",
        ]

    # 3. Existing open PR at HEAD -> skips ship_pr, uses SHIP_DEFAULT_TASK
    r_open = _init_worktree(tmp_path, "open-pr")
    h_open_sha = _commit(r_open, "w.py", "w = 1\n", "Fix widget")
    _install_fake_gh(
        tmp_path / "gh-open",
        monkeypatch,
        {**gh_base, "number": 77, "url": "https://example.test/pr/77", "headRefOid": h_open_sha},
    )

    def h_skip(ctx: FakeTurnContext) -> None:
        t = ctx.active_turn.expects_tool
        if t == "submit_pr_retrospective":
            _submit_retro(ctx)
            return
        assert t == "submit_gate_decision" and prompt_templates.SHIP_DEFAULT_TASK in ctx.prompt
        ctx.call_tool(t, {"decision": "merge", "reason": "ok"})

    al_skip = _fake_al(h_skip)

    def inspect_synced(path: Path) -> Any:
        assert al_skip.synced_workdirs == [path] == [r_open]
        return fake_inspect()

    monkeypatch.setattr(al_skip, "inspect_config", inspect_synced)
    write_artifact = coding_ship.atomic_write_text
    mirrored_writes: list[Path] = []

    def write_after_sync(path: Path, text: str, *, mode: int | None = None) -> None:
        if path.is_relative_to(r_open):
            assert al_skip.synced_workdirs == [r_open]
            mirrored_writes.append(path)
        write_artifact(path, text, mode=mode)

    monkeypatch.setattr(coding_ship, "atomic_write_text", write_after_sync)
    with Engine(state_dir=tmp_path / "st-open", agent_layer=al_skip, workflows=_WORKFLOWS) as eng:
        st3 = eng.run(
            eng.start("ship", {"checkout": r_open, "difficulty": "medium", "config": cfg}).job_id
        )
        assert st3.phase == "completed" and st3.state is not None
        assert mirrored_writes
        d3 = cast(dict[str, Any], st3.state)
        assert "coordination" not in d3
        assert [c.role for c in al_skip.calls] == [
            "orchestrator",
            "retrospective",
            "retrospective",
        ] and d3["pr"]["number"] == 77
        assert d3["pr"]["attempts"][0]["merge"]["status"] == "merged"
        r3 = ShipState.model_validate(d3)
        assert r3.task_text is None and task_summary(r3) == prompt_templates.SHIP_DEFAULT_TASK

    # 4. Fail-fast setup rejections (0 agent calls)
    r_fail = _init_worktree(tmp_path, "fail-fast")
    h_fail = _commit(r_fail, "x.py", "x = 1\n", "c")
    al_none = _fake_al(lambda _c: (_ for _ in ()).throw(AssertionError("agent must not run")))
    cases: list[tuple[str, dict[str, Any], int | None, type[Exception], str]] = [
        (
            "err",
            {**gh_base, "number": 99, "url": "u/99", "headRefOid": h_fail, "gh_error": "auth"},
            None,
            GitHubError,
            "auth",
        ),
        (
            "closed",
            {**gh_base, "number": 99, "url": "u/99", "headRefOid": h_fail, "state": "CLOSED"},
            99,
            ValueError,
            "expected OPEN",
        ),
        (
            "branch",
            {**gh_base, "number": 99, "url": "u/99", "headRefOid": h_fail, "headRefName": "other"},
            99,
            ValueError,
            "branch",
        ),
    ]
    for name, gh_st, pr_num, exc_cls, pat in cases:
        _install_fake_gh(tmp_path / f"gh-{name}", monkeypatch, gh_st)
        raw: dict[str, Any] = {"checkout": r_fail, "difficulty": "low", "config": cfg}
        if pr_num is not None:
            raw["pr_number"] = pr_num
        with (
            Engine(
                state_dir=tmp_path / f"st-{name}", agent_layer=al_none, workflows=_WORKFLOWS
            ) as eng,
            pytest.raises(exc_cls, match=pat),
        ):
            eng.run(eng.start("ship", raw).job_id)
    _git(r_fail, "checkout", "--detach", "HEAD")
    with (
        Engine(state_dir=tmp_path / "st-detach", agent_layer=al_none, workflows=_WORKFLOWS) as eng,
        pytest.raises(ValueError, match="detached HEAD"),
    ):
        eng.run(eng.start("ship", {"checkout": r_fail, "difficulty": "low", "config": cfg}).job_id)
    assert al_none.calls == []


def test_bounded_code_review_escalations_retry_proceed_and_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Cap + retry instruction isolation + proceed_with_instructions -> merge_gate context
    r_esc = _init_worktree(tmp_path, "esc")
    gh_file = _install_fake_gh(
        tmp_path / "gh-esc",
        monkeypatch,
        _gh_pr_state(88, checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}]),
    )
    turns = gates = 0
    heads: list[str] = []

    def h_esc(ctx: FakeTurnContext) -> None:
        nonlocal turns, gates
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, _ASSESS_LOW)
        elif chk == "commit" and not ctx.active_turn.context["require_new_commit"]:
            assert "## Retry notes\n\nnote-1" in ctx.prompt
            assert (
                "## Final decisions (override conflicting retry notes)\n\nship tweak" in ctx.prompt
            )
            assert ctx.active_turn.context["baseline"] == heads[3]
            assert not ctx.call_tool("check_done", {}).is_error
        elif chk == "commit":
            turns += 1
            assert "note-1" not in ctx.prompt
            heads.append(_commit(r_esc, "f.py", f"v = {turns}\n", f"c{turns}"))
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_pr_resolution":
            turns += 1
            assert "note-1" not in ctx.prompt
            heads.append(_commit(r_esc, "f.py", f"v = {turns}\n", f"c{turns}"))
            assert not ctx.call_tool(t, {"responses": []}).is_error
        elif t == "submit_review_response":
            turns += 1
            if turns == 2:  # retry #1 with note-1 -> commits H2
                assert "note-1" in ctx.prompt
                heads.append(_commit(r_esc, "f.py", "v = 2\n", "fix-2"))
            else:  # retry without note (H3) or proceed_with_instructions (H4)
                assert ("ship tweak" in ctx.prompt) is (turns == 4)
                assert "note-1" not in ctx.prompt
                heads.append(_commit(r_esc, "f.py", f"v = {turns}\n", f"c{turns}"))
            assert not ctx.call_tool(t, _fix_all(ctx)).is_error
        elif t == "submit_code_review":
            if len(heads) == 2:
                assert "## Human instructions\n\nnote-1" in ctx.prompt
            else:
                assert all(s not in ctx.prompt for s in ("note-1", "ship tweak"))
            bf = ["x"] if len(heads) <= 3 else ["y"]
            ctx.call_tool(t, {"summary": "r", "blocking_findings": bf})
        elif chk == "pr":
            _sync_gh_head(gh_file, _git(r_esc, "rev-parse", "HEAD"))
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_gate_decision":
            gates += 1
            sha = _git(r_esc, "rev-parse", "HEAD")
            ctx_doc = (
                r_esc / ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]
            ).read_text()
            assert "Code Review Escalation History" not in ctx_doc
            assert "## Human-Accepted Unresolved Findings" in ctx_doc and "x — fixed" in ctx_doc
            assert (
                f"proceed to commit `{sha}`" in ctx_doc
                and "Human instructions: ship tweak" in ctx_doc
            ) is (gates == 1)
            dec = "request_changes" if gates == 1 else "request_human_approval"
            ctx.call_tool(t, {"decision": dec, "reason": f"g{gates}"})

    al_esc = _fake_al(h_esc)
    with Engine(state_dir=tmp_path / "st-esc", agent_layer=al_esc, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship",
            _base_input(
                r_esc,
                config={
                    "allow_unattended_merge": True,
                    "max_code_review_rounds": 1,
                    "simplify_min_lines": 0,
                },
            ),
        ).job_id
        limit_msg = "Local review reached its 1-round limit."
        pwi = {"answers": [{"choice": "proceed_with_instructions", "text": "ship tweak"}]}
        steps: list[tuple[str, dict[str, Any]]] = [
            (limit_msg, {"answers": [{"choice": "retry", "text": "note-1"}]}),
            (limit_msg, {"answers": [{"choice": "retry"}]}),
            (limit_msg, pwi),
        ]
        seen_versions: set[str] = set()
        for expected_reason, reply_val in steps:
            p = eng.run(jid)
            w = p.pending_waits[0]
            assert p.phase == "waiting" and w.node == "escalate_code_review_stuck"
            assert isinstance(w.wait, waits.QuestionsWait) and w.wait.is_escalation is True
            assert w.wait.questions[0].allow_other is False
            assert w.wait.context is not None and expected_reason in w.wait.context
            assert w.wait.version is not None and w.wait.version not in seen_versions
            seen_versions.add(w.wait.version)
            assert not w.wait.links
            assert w.wait.meta[0].endswith(f"..{heads[-1][:12]}")
            eng.reply(jid, w.wait_id, reply_val, version=w.wait.version)
        # After direct PR repair (no Stage 1 re-review), ask_pr_decision carries rev-0 findings
        appr = eng.run(jid)
        aw = appr.pending_waits[0]
        assert appr.phase == "waiting" and aw.node == "ask_pr_decision"
        assert isinstance(aw.wait, waits.QuestionsWait) and aw.wait.is_escalation is False
        assert aw.wait.subject is not None and "#88" in (aw.wait.subject.label or "")
        assert aw.wait.context is not None
        detail_map = {d.label: d.body for d in aw.wait.details}
        assert "Unresolved findings (2)" in detail_map
        assert "x — fixed" in detail_map["Unresolved findings (2)"]
        assert not any(k.startswith("Deferred") for k in detail_map)
        eng.reply(jid, aw.wait_id, {"answers": [{"choice": "merge"}]}, version=aw.wait.version)
        done = eng.run(jid)
        assert done.phase == "completed" and json.loads(gh_file.read_text())["state"] == "MERGED"
        rev = cast(dict[str, Any], done.state)["revisions"][0]
        assert rev["review_rounds"] == 1 and rev["post_simplify_diff"] is not None

    # 2. `code`: abort and both proceed choices (with no coder commit on final instructions)
    r_ab = _init_worktree(tmp_path, "abort")
    h1 = ""

    def h_ab(ctx: FakeTurnContext) -> None:
        nonlocal h1
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, _ASSESS_LOW)
        elif chk == "commit":
            if ctx.active_turn.context["require_new_commit"]:
                h1 = _commit(r_ab, "a.py", f"v = {len(al_ab.calls)}\n", "c")
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            ctx.call_tool(t, {"summary": "r", "blocking_findings": ["x"]})
        elif t == "submit_review_response":
            assert "final touch" in ctx.prompt
            fids = cast(list[str], ctx.active_turn.context["finding_ids"])
            resps = [{"finding_id": f, "disposition": "deferred", "reason": "ok"} for f in fids]
            assert not ctx.call_tool(t, {"responses": resps}).is_error

    al_ab = _fake_al(h_ab)
    with Engine(state_dir=tmp_path / "st-ab", agent_layer=al_ab, workflows=_WORKFLOWS) as eng:
        raw = _base_input(r_ab, config={"max_code_review_rounds": 1, "simplify_min_lines": 0})
        for choice_id, text_note, turns_after_reply in (
            ("abort", None, 0),
            ("proceed", None, 1),
            ("proceed_with_instructions", "final touch", 2),
        ):
            reply = {
                "answers": [{"choice": choice_id, **({"text": text_note} if text_note else {})}]
            }
            jp = eng.start("code", raw).job_id
            wp = eng.run(jp).pending_waits[0]
            assert wp.node == "escalate_code_review_stuck" and isinstance(
                wp.wait, waits.QuestionsWait
            )
            q0 = wp.wait.questions[0]
            assert (
                q0.allow_other is False
                and q0.options[1].label == "Proceed with unresolved findings"
            )
            assert q0.options[1].note is waits.NotePolicy.NONE
            assert q0.options[3].note is waits.NotePolicy.NONE
            n_before = len(al_ab.calls)
            eng.reply(jp, wp.wait_id, reply)
            done_p = eng.run(jp)
            assert done_p.phase == "completed" and len(al_ab.calls) == n_before + turns_after_reply
            state = CodeState.model_validate(done_p.state)
            assert state.review_escalations[-1].action == choice_id
            rev = state.revisions[0]
            assert rev.head_sha == h1
            assert (rev.post_simplify_diff is not None) is (choice_id != "abort")
            assert not (r_ab / ".agent-layer/cache/steward-engine" / str(jp)).exists()


def test_review_and_response_tool_validation(tmp_path: Path) -> None:
    fields = {"revision": 0, "head_sha": "a", "reviewer": "g", "summary": "x"}
    for bad in (
        {"approved": False, "non_blocking_findings": ("n",)},
        {"approved": True, "blocking_findings": (Finding(id="g-a-1", text="b"),)},
    ):
        with pytest.raises(ValidationError, match="approved"):
            CodeReview.model_validate({**fields, **bad})
    with pytest.raises(ValidationError, match="requires a non-empty reason"):
        FindingResponse(finding_id="r-1", disposition="deferred")
    with pytest.raises(ValidationError, match="requires a non-empty reason"):
        FindingResponse(finding_id="r-1", disposition="disagreed")
    assert FindingResponse(finding_id="r-1", disposition="fixed").reason is None
    for bad_cr, ctx_cr, pat in (
        ({"summary": "ok", "approved": True}, None, "extra_forbidden"),
        (
            {"summary": "x", "still_blocking": ["r-1", "r-1"]},
            {"open_finding_ids": ["r-1"]},
            "Duplicate",
        ),
        (
            {"summary": "x", "still_blocking": ["r-9"]},
            {"open_finding_ids": ["r-1"]},
            "Unknown",
        ),
        ({"summary": "x", "still_blocking": ["r-1"]}, None, "open_finding_ids"),
    ):
        with pytest.raises(ValidationError, match=pat):
            CodeReviewFindings.model_validate(bad_cr, context=ctx_cr)

    repo = _init_repo(tmp_path, "val")
    base = _git(repo, "rev-parse", "HEAD")
    ctx_val = {
        "checkout": str(repo),
        "baseline": base,
        "finding_ids": ["r-1", "r-2"],
        "safe_worktree": False,
    }

    def _d(fid: str, disp: str = "deferred") -> dict[str, str]:
        return {"finding_id": fid, "disposition": disp, "reason": "r"}

    for bad_payload, pat in (
        ({"responses": [_d("r-1")]}, "Missing"),
        (
            {"responses": [_d("r-1"), _d("r-1", "disagreed"), _d("r-2")]},
            "Duplicate",
        ),
        ({"responses": [_d("r-1"), _d("r-2"), _d("r-9")]}, "Unknown"),
        (
            {"responses": [{"finding_id": "r-1", "disposition": "fixed"}, _d("r-2")]},
            "equals baseline",
        ),
    ):
        with pytest.raises(ValidationError, match=pat):
            ReviewResponseSubmission.model_validate(bad_payload, context=ctx_val)
    ReviewResponseSubmission.model_validate(
        {"responses": [_d("r-1"), _d("r-2", "disagreed")]}, context=ctx_val
    )

    # PrCommentStatus requires a reason for deferred/disagreed.
    sample_comment = PrComment(
        kind="thread",
        github_id=1,
        updated_at="2026-01-01T00:00:00Z",
        author="a",
        url="",
        body="b",
        required=True,
    )
    for disp in ("deferred", "disagreed"):
        with pytest.raises(ValidationError, match="requires a non-empty reason"):
            PrCommentStatus.model_validate({"comment": sample_comment, "disposition": disp})


def test_code_review_still_blocking_deferrals_and_pr_wait_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, "acct")
    gh_file = _install_fake_gh(
        tmp_path / "gh-acct", monkeypatch, _gh_pr_state(61, flip_dirty_on_view=4)
    )
    gates = addressed = 0
    rev_handles: list[str] = []
    declined_ids: list[str] = []

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal gates, addressed
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, _ASSESS_LOW)
        elif chk == "commit":
            _commit(repo, "f.py", "v = 1\n", "impl")
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            if ctx.handle not in rev_handles:
                rev_handles.append(ctx.handle)
            is_first = ctx.handle == rev_handles[0]
            open_ids = cast(list[str], ctx.active_turn.context["open_finding_ids"])
            if addressed == 0:
                assert "## Previous blocking findings" not in ctx.prompt and open_ids == []
                bf = ["recheck-fix", "acc-defer", "no-fix"] if is_first else ["r1-only"]
                extra = {"non_blocking_findings": ["r1-nit"]} if is_first else {}
                ctx.call_tool(t, {"summary": "r1", "blocking_findings": bf, **extra})
            elif addressed == 1:
                # Declined findings are read-only context and rejected if placed in still_blocking.
                assert "## Findings the coder declined" in ctx.prompt
                assert "acc-defer — deferred: follow-up" in ctx.prompt
                assert "no-fix — disagreed: out of scope" in ctx.prompt
                for d_id in declined_ids:
                    assert d_id not in open_ids
                    assert ctx.call_tool(t, {"summary": "bad", "still_blocking": [d_id]}).is_error
                if is_first:
                    assert "recheck-fix — fixed" in ctx.prompt and "r1-only" not in ctx.prompt
                    assert len(open_ids) == 1
                    res = ctx.call_tool(t, {"summary": "r2", "still_blocking": [open_ids[0]]})
                    assert not res.is_error
                else:
                    assert "r1-only — fixed" in ctx.prompt and "recheck-fix" not in ctx.prompt
                    assert not ctx.call_tool(t, {"summary": "ok"}).is_error
            else:
                # Round 3 still carries Round 1 declined findings read-only.
                assert "acc-defer — deferred: follow-up" in ctx.prompt
                assert "no-fix — disagreed: out of scope" in ctx.prompt
                if is_first:
                    assert "recheck-fix — fixed" in ctx.prompt
                else:
                    assert "## Previous blocking findings" not in ctx.prompt and open_ids == []
                assert not ctx.call_tool(t, {"summary": "clean"}).is_error
        elif t == "submit_review_response":
            addressed += 1
            fids = cast(list[str], ctx.active_turn.context["finding_ids"])
            _commit(repo, "f.py", f"v = {addressed + 1}\n", f"addr {addressed}")
            if addressed == 1:
                assert "r1-nit" not in ctx.prompt and len(fids) == 4
                responses: list[dict[str, str]] = []
                for fid in fids:
                    if f"[{fid}] acc-defer" in ctx.prompt:
                        declined_ids.append(fid)
                        responses.append(
                            {"finding_id": fid, "disposition": "deferred", "reason": "follow-up"}
                        )
                    elif f"[{fid}] no-fix" in ctx.prompt:
                        declined_ids.append(fid)
                        responses.append(
                            {
                                "finding_id": fid,
                                "disposition": "disagreed",
                                "reason": "out of scope",
                            }
                        )
                    else:
                        responses.append({"finding_id": fid, "disposition": "fixed"})
                assert not ctx.call_tool(t, {"responses": responses}).is_error
            else:
                assert len(fids) == 1 and "recheck-fix" in ctx.prompt
                assert not ctx.call_tool(t, _fix_all(ctx)).is_error
        elif chk == "pr":
            _sync_gh_head(gh_file, _git(repo, "rev-parse", "HEAD"), merge_state="CLEAN")
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_gate_decision":
            gates += 1
            ctx_doc = (repo / ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]).read_text()
            assert "## Deferred Code Review Findings" in ctx_doc
            assert "acc-defer — deferred: follow-up" in ctx_doc
            assert "## Disagreed Code Review Findings" in ctx_doc
            assert "no-fix — disagreed: out of scope" in ctx_doc
            assert "recheck-fix" not in ctx_doc
            dec = "request_human_approval" if gates == 1 else "escalate"
            ctx.call_tool(t, {"decision": dec, "reason": f"g{gates}"})

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st-acct", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship", _base_input(repo, config={"allow_unattended_merge": True})
        ).job_id
        assert eng.run(jid).phase == "waiting"
        w1 = eng.inspect(jid).pending_waits[0]
        assert w1.node == "ask_pr_decision" and isinstance(w1.wait, waits.QuestionsWait)
        assert w1.wait.is_escalation is False
        assert w1.wait.subject is not None and "#61" in (w1.wait.subject.label or "")
        assert "/pr/61" in str(w1.wait.subject.url)
        assert w1.wait.context is not None and "g1" in w1.wait.context
        d1 = {d.label: d.body for d in w1.wait.details}
        assert "Deferred (1)" in d1 and "acc-defer" in d1["Deferred (1)"]
        assert "Disagreements (1)" in d1 and "no-fix" in d1["Disagreements (1)"]
        assert any(
            isinstance(r, waits.Artifact) and r.name == "merge-context-a1.md" for r in w1.wait.links
        )
        # Flip dirty on the Merge re-check (view 4) -> voids snapshot -> merge_gate escalates
        eng.reply(jid, w1.wait_id, {"answers": [{"choice": "merge"}]})
        assert eng.run(jid).phase == "waiting"
        w2 = eng.inspect(jid).pending_waits[0]
        assert w2.node == "ask_pr_decision" and isinstance(w2.wait, waits.QuestionsWait)
        assert w2.wait.is_escalation is True
        assert w2.wait.subject is not None and "#61" in (w2.wait.subject.label or "")
        assert w2.wait.context is not None and "g2" in w2.wait.context
        eng.reply(jid, w2.wait_id, {"answers": [{"choice": "stop"}]})
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        reloaded = CodeAndShipState.model_validate(cast(dict[str, Any], done.state))
        assert {r.summary: r.approved for r in reloaded.code_reviews} == {
            "r1": False,
            "r2": False,
            "ok": True,
            "clean": True,
        }
        assert {d.text for d in reloaded.deferred_findings()} == {"acc-defer"}
        assert {d.text for d in reloaded.disagreed_findings()} == {"no-fix"}

    # Declining every finding without committing exits Stage 1 cleanly (no escalation) and surfaces
    # deferred/disagreed findings on ask_human_code_review.
    repo_dec = _init_worktree(tmp_path, "decline-exit", gitignore_path=None)

    def h_decline(ctx: FakeTurnContext) -> None:
        t = ctx.active_turn.expects_tool
        if t == "submit_code_review":
            ctx.call_tool(t, {"summary": "r1", "blocking_findings": ["nit"]})
        elif t == "submit_review_response":
            fids = cast(list[str], ctx.active_turn.context["finding_ids"])
            ctx.call_tool(
                t,
                {
                    "responses": [
                        {"finding_id": fid, "disposition": "disagreed", "reason": "not a bug"}
                        for fid in fids
                    ]
                },
            )
        else:
            _make_coding_handler(repo_dec)(ctx)

    with Engine(
        state_dir=tmp_path / "st-decline", agent_layer=_fake_al(h_decline), workflows=_WORKFLOWS
    ) as eng:
        jid_d = eng.start(
            "code", _base_input(repo_dec, config={"require_human_code_review": True})
        ).job_id
        w_h = eng.run(jid_d).pending_waits[0]
        assert w_h.node == "human_code_review" and isinstance(w_h.wait, waits.CodeReviewWait)
        disagreed_sec = next(
            d for d in w_h.wait.details if d.label.startswith("Disagreed findings (")
        )
        assert "not a bug" in disagreed_sec.body
        eng.reply(jid_d, w_h.wait_id, {"approved": True})
        assert eng.run(jid_d).phase == "completed"


def _gh_comment(
    cid: int, body: str, user: str = "alice", ts: str = "2026T01Z", **kw: Any
) -> dict[str, Any]:
    utype = "Bot" if kw.pop("bot", False) else "User"
    return {
        "id": cid,
        "body": body,
        "user": {"login": user, "type": utype},
        "created_at": ts,
        "updated_at": kw.pop("updated_at", ts),
        "html_url": f"https://example.test/c/{cid}",
        **kw,
    }


def _gh_review(
    rid: int, state: str, commit_id: str, body: str = "", user: str = "bob", ts: str = "2026T01Z"
) -> dict[str, Any]:
    return {
        "id": rid,
        "state": state,
        "commit_id": commit_id,
        "body": body,
        "submitted_at": ts,
        "user": {"login": user},
        "html_url": f"https://example.test/r/{rid}",
    }


def _gh_tcomment(
    cid: int, body: str, author: str = "alice", ts: str = "2026T01Z", updated_at: str | None = None
) -> dict[str, Any]:
    return {
        "fullDatabaseId": str(cid),
        "author": {"login": author},
        "body": body,
        "url": f"https://example.test/c/{cid}",
        "createdAt": ts,
        "updatedAt": updated_at or ts,
    }


def _gh_thread(
    *comments: dict[str, Any],
    path: str = "app.py",
    line: int | None = 1,
    original_line: int | None = None,
    resolved: bool = False,
    outdated: bool = False,
    has_next: bool = False,
) -> dict[str, Any]:
    return {
        "isResolved": resolved,
        "isOutdated": outdated,
        "path": path,
        "line": line,
        "originalLine": original_line,
        "comments": {"pageInfo": {"hasNextPage": has_next}, "nodes": list(comments)},
    }


def _pr_resp(cid: str, disp: str = "fixed", reason: str | None = None) -> dict[str, Any]:
    return {"comment_id": cid, "disposition": disp, **({"reason": reason} if reason else {})}


def _append_gh_thread_reply(gh_file: Path, root_id: int, reply: dict[str, Any]) -> None:
    st = json.loads(gh_file.read_text(encoding="utf-8"))
    for thread in st.get("review_threads", []):
        nodes = thread["comments"]["nodes"]
        if nodes and nodes[0]["fullDatabaseId"] == str(root_id):
            nodes.append(reply)
            break
    gh_file.write_text(json.dumps(st), encoding="utf-8")


def _ship_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    num: int,
    *,
    config: dict[str, Any] | None = None,
    **gh_extra: Any,
) -> tuple[Path, str, Path, dict[str, Any]]:
    repo = _init_worktree(tmp_path, name)
    head0 = _commit(repo, "app.py", "x = 1\n", "init")
    gh_file = _install_fake_gh(
        tmp_path / f"gh-{name}", monkeypatch, _gh_pr_state(num, head0, **gh_extra)
    )
    cfg = _base_input(repo, config={"allow_unattended_merge": True, **(config or {})})["config"]
    return repo, head0, gh_file, {"checkout": repo, "difficulty": "low", "config": cfg}


def _ship_engine(tmp_path: Path, name: str, handler: Any) -> Engine:
    return Engine(
        state_dir=tmp_path / f"st-{name}", agent_layer=_fake_al(handler), workflows=_WORKFLOWS
    )


def test_ship_merge_after_merging_main_and_empty_feedback_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _, gh_file, ship_in = _ship_fixture(
        tmp_path, monkeypatch, "merge-main", 18, changed_files=1, additions=1, commits=2
    )
    for i in (1, 2):
        _commit(tmp_path / "merge-main-main", f"m{i}.py", "x = 1\n" * 10, f"m{i}")
    gates, merges = iter(("request_changes", "request_changes", "merge")), iter((False, True))

    def _on_resolve(ctx: FakeTurnContext) -> None:
        if next(merges):
            _git(repo, "merge", "--no-edit", "main")
        assert not ctx.call_tool("submit_pr_resolution", {"responses": []}).is_error

    handler = _make_coding_handler(
        repo,
        gh_file=gh_file,
        overrides={
            "submit_gate_decision": lambda c: c.call_tool(
                "submit_gate_decision", {"decision": next(gates), "reason": "r"}
            ),
            "submit_pr_resolution": _on_resolve,
        },
    )
    with _ship_engine(tmp_path, "merge-main", handler) as eng:
        jid = eng.start("ship", ship_in).job_id
        assert eng.run(jid).phase == "completed"
        head = _git(repo, "rev-parse", "HEAD")[:7]
        ws = CodingWorkflowStats.model_validate(eng.stats()[0].workflow_stats)
        assert (ws.final_diff, ws.commit_count) == (DiffStats(files=1, added=1, deleted=0), 2)
        d = _node_summaries(eng, jid)
        assert [s.summary for s in d["resolve_pr_feedback"]] == [
            "no comment replies",
            f"`{head}` · `2 files, +20 / -0`",
        ]
        assert d["verify_merge"][0].summary == "`1 file, +1 / -0` · 2 commits"


@pytest.mark.parametrize(
    ("decision", "late_comment"),
    [("request_changes", True), ("merge", True), ("merge", False)],
)
def test_merge_gate_repair_refreshes_late_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str, late_comment: bool
) -> None:
    # A merge verdict only enters repair if the original snapshot was blocked.
    blocked = decision == "merge"
    repo, _, gh_file, ship_in = _ship_fixture(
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
            live = json.loads(gh_file.read_text())
            if late_comment:
                live["review_threads"] = [_gh_thread(_gh_tcomment(101, "guard zero"))]
            live["mergeStateStatus"] = "CLEAN" if blocked else "DIRTY"
            gh_file.write_text(json.dumps(live))
        ctx.call_tool("submit_gate_decision", {"decision": verdict, "reason": "review"})

    def resolve(ctx: FakeTurnContext) -> None:
        assert late_comment
        assert "[thread-101] (required)" in ctx.prompt and "guard zero" in ctx.prompt
        payload = {"responses": [_pr_resp("thread-101")]}
        assert not ctx.call_tool("submit_pr_resolution", payload).is_error

    handler = _make_coding_handler(
        repo,
        gh_file=gh_file,
        overrides={"submit_gate_decision": gate, "submit_pr_resolution": resolve},
    )
    with _ship_engine(tmp_path, "late-feedback", handler) as eng:
        result = eng.run(eng.start("ship", ship_in).job_id)
        assert result.phase == "waiting"
        state = ShipState.model_validate(result.state)
        assert state.pr is not None
        first = state.pr.attempts[0]
        assert first.readiness and first.readiness.ready != blocked
        assert first.repair_readiness and first.repair_readiness.ready == blocked
        assert state.retries.auto_resolutions == int(late_comment)
        assert bool(state.posted_pr_replies) == late_comment


def test_pr_resolution_submission_validation(tmp_path: Path) -> None:
    for disp in ("deferred", "disagreed"):
        with pytest.raises(ValidationError, match="requires a non-empty reason"):
            PrCommentResponse(comment_id="thread-1", disposition=disp)
    assert PrCommentResponse(comment_id="thread-1", disposition="fixed").reason is None

    c_t = PrComment(
        kind="thread",
        github_id=1,
        updated_at="2026-01-01T00Z",
        author="alice",
        url="https://u/c1",
        body="fix",
        required=True,
    )
    c_r = c_t.model_copy(update={"kind": "review", "github_id": 2, "url": "https://u/r2"})
    for comment, disp, reason, expected in (
        (c_t, "fixed", None, "Fixed in abc."),
        (c_t, "fixed", "guard", "Fixed in abc. guard"),
        (c_r, "deferred", "later", "In response to https://u/r2:\n\nDeferred. later"),
        (c_r, "disagreed", "ok", "In response to https://u/r2:\n\nDisagreed. ok"),
    ):
        assert (
            PrCommentStatus.model_validate(
                {"comment": comment, "disposition": disp, "reason": reason}
            ).reply_body("abc")
            == expected
        )

    repo = _init_worktree(tmp_path, "pr-res-val")
    base = _commit(repo, "app.py", "x = 1\n", "fix")
    ctx: dict[str, Any] = {
        "checkout": str(repo),
        "baseline": base,
        "required_comment_ids": ["thread-1"],
        "known_comment_ids": ["thread-1", "comment-2"],
    }
    r1 = _pr_resp("thread-1", "deferred", "a")
    for resps, pat in (
        ([], "Missing disposition"),
        ([r1, _pr_resp("thread-1", "disagreed", "a")], "Duplicate"),
        ([r1, _pr_resp("comment-99", "deferred", "a")], "Unknown"),
    ):
        with pytest.raises(ValidationError, match=pat):
            PrResolutionSubmission.model_validate({"responses": resps}, context=ctx)
    fixed = {"responses": [_pr_resp("thread-1")]}
    submission = PrResolutionSubmission.model_validate(fixed, context=ctx)
    state = ShipState(
        input=ShipInput(checkout=repo, difficulty="low"),
        pr=PullRequest.ship(None, number=42, head_sha="f" * 40),
        pr_comments=(c_t,),
    )
    summary = summaries.resolve_pr_feedback(state, submission)
    assert summary and summary.summary == "1 fixed · 0 deferred · 0 disagreed · diff unavailable"
    assert summary.details and "@alice **fixed**" in summary.details.body
    (repo / "app.py").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="uncommitted changes"):
        PrResolutionSubmission.model_validate(fixed, context=ctx)
    _git(repo, "reset", "--hard", "HEAD^")
    with pytest.raises(ValidationError, match="not a descendant"):
        PrResolutionSubmission.model_validate(fixed, context=ctx)


def test_fetch_pr_comments_pagination_grouping_and_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, "fb")
    sha = _git(repo, "rev-parse", "HEAD")

    def _gql_page(*threads: dict[str, Any]) -> dict[str, Any]:
        return {
            "data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": list(threads)}}}}
        }

    big_id = 4_745_174_531  # >32-bit GitHub fullDatabaseId
    t_open = _gh_thread(
        _gh_tcomment(big_id, "root note", "rev1"),
        _gh_tcomment(11, "wf reply", "pr-owner", "2026T02Z", updated_at="2026T09Z"),
        _gh_tcomment(12, "still need fix", "rev1", "2026T03Z", updated_at="2026T03:30Z"),
        path="a.py",
        line=None,
        original_line=7,
        outdated=True,
    )
    t_resolved = _gh_thread(
        _gh_tcomment(20, "resolved", "rev1"), path="b.py", line=3, resolved=True
    )
    gh_st = _gh_pr_state(
        19,
        sha,
        graphql_pages=[_gql_page(t_open), _gql_page(t_resolved)],
        review_pages=[
            [
                _gh_review(30, "PENDING", sha, "draft", "rev1"),
                _gh_review(31, "DISMISSED", sha, "old", "rev1"),
                _gh_review(32, "CHANGES_REQUESTED", "oldsha", "split", "rev1", "2026T02Z"),
                _gh_review(34, "CHANGES_REQUESTED", "oldsha", "old req", "rev3", "2026T02Z"),
            ],
            [
                _gh_review(33, "APPROVED", sha, "", "rev2", "2026T04Z"),
                _gh_review(35, "APPROVED", sha, "", "rev3", "2026T05Z"),
            ],
        ],
        issue_comment_pages=[
            [
                _gh_comment(40, "bot noise", "ci-bot", bot=True),
                _gh_comment(41, "wf issue reply", "pr-owner", "2026T02Z"),
            ],
            [_gh_comment(42, "human author note", "pr-owner", "2026T03Z")],
        ],
    )
    gh_file = _install_fake_gh(tmp_path / "gh-fb", monkeypatch, gh_st)
    comments = fetch_pr_comments(repo, 19, excluded_reply_ids={"thread": {11}, "comment": {41}})
    assert [(c.id, c.required) for c in comments] == [
        ("comment-40", False),
        ("comment-42", False),
        ("review-32", True),
        ("review-34", False),  # superseded by rev3's later empty-body APPROVED review
        (f"thread-{big_id}", True),
    ]
    thread = comments[4]
    assert (
        thread.location == "a.py:7"
        and thread.outdated is True
        and thread.updated_at == "2026T03:30Z"
        and thread.body == "root note\n\nFollow-up (rev1):\nstill need fix"
    )
    # Editing a review body without changing submitted_at alters key and bounces merge
    gh_st["review_pages"][0][2]["body"] = "split AND rename"
    gh_file.write_text(json.dumps(gh_st), encoding="utf-8")
    updated = merge_pr_exact_head(
        repo,
        expected=pr_readiness(repo, sha, 19),
        expected_comment_keys=frozenset(coding_github.feedback_keys(comments)),
        excluded_reply_ids={"thread": {11}, "comment": {41}},
    )
    assert isinstance(updated, tuple)
    assert updated[2].key != comments[2].key
    # An approval with no new text clears a request. Its dismissal restores the blocker.
    gh_st["review_pages"][0][2]["body"] = "split"
    approval = gh_st["review_pages"][1].pop()
    gh_file.write_text(json.dumps(gh_st))
    merge = partial(
        merge_pr_exact_head,
        repo,
        expected=pr_readiness(repo, sha, 19),
        excluded_reply_ids={"thread": {11}, "comment": {41}},
    )
    reopened = merge(expected_comment_keys=frozenset(coding_github.feedback_keys(comments)))
    assert isinstance(reopened, tuple) and reopened[3].required
    gh_st["review_pages"][1].append(approval)
    gh_file.write_text(json.dumps(gh_st))
    assert isinstance(
        merge(expected_comment_keys=frozenset(coding_github.feedback_keys(reopened))), MergeResult
    )
    # Fail loudly if a review thread exceeds 100 replies rather than truncating silently
    gh_st["graphql_pages"] = [_gql_page(_gh_thread(_gh_tcomment(10, "huge"), has_next=True))]
    gh_file.write_text(json.dumps(gh_st), encoding="utf-8")
    with pytest.raises(GitHubError, match="exceeds 100 comments"):
        fetch_pr_comments(repo, 19, excluded_reply_ids={})
    # Fail loudly on GraphQL errors or malformed/null thread connections
    for bad_page, pattern in (
        ({**_gql_page(), "errors": [{"message": "API rate limit exceeded"}]}, "GraphQL errors"),
        (
            {"data": {"repository": {"pullRequest": {"reviewThreads": None}}}},
            "reviewThreads payload missing",
        ),
        (_gql_page({"isResolved": False, "isOutdated": False, "comments": None}), "Invalid JSON"),
    ):
        gh_st["graphql_pages"] = [bad_page]
        gh_file.write_text(json.dumps(gh_st), encoding="utf-8")
        with pytest.raises(GitHubError, match=pattern):
            fetch_pr_comments(repo, 19, excluded_reply_ids={})


def test_pr_feedback_end_to_end_replies_deferrals_override_and_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda _delay, _stop: None)
    feedback = "guard zero\n\n```python\ndef first():\n    pass\n\n\ndef second():\n    pass\n```"
    indented_code = "      pass\n\n\n  def second():"
    repo, head0, gh_file, ship_in = _ship_fixture(
        tmp_path,
        monkeypatch,
        "pr-fb-e2e",
        51,
        config={"max_auto_resolutions": 3},
        checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
        review_threads=[_gh_thread(_gh_tcomment(101, feedback))],
        changed_files=1,
        additions=1,
        deletions=1,
        commits=1,
    )
    st0 = json.loads(gh_file.read_text())
    st0["reviews"] = [_gh_review(201, "CHANGES_REQUESTED", head0, "rename helper")]
    st0["reply_error_after_post"] = True
    gh_file.write_text(json.dumps(st0))
    resolves = gates = 0
    heads: list[str] = [head0]

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal resolves, gates
        t, chk, sha = (
            ctx.active_turn.expects_tool,
            ctx.active_turn.expects_check,
            _git(repo, "rev-parse", "HEAD"),
        )
        if t == "submit_gate_decision":
            gates += 1
            ctx_doc = (repo / ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]).read_text()
            if gates == 1:
                assert "## Open Pull Request Feedback" in ctx_doc and "[thread-101]" in ctx_doc
                assert indented_code in ctx_doc
                dec = "merge"  # overridden deterministically by open required PR comments
            elif gates == 2:
                assert "## Deferred Pull Request Comments" in ctx_doc and "[thread-101]" in ctx_doc
                assert "## Disagreed Pull Request Comments" in ctx_doc and "[review-201]" in ctx_doc
                _append_gh_thread_reply(
                    gh_file,
                    101,
                    _gh_tcomment(102, "actually required now", ts="2026T05Z"),
                )
                dec = "request_human_approval"
            elif gates == 3:
                assert "actually required now" in ctx_doc
                dec = "merge"
            else:
                assert "## Deferred Pull Request Comments" not in ctx_doc
                dec = "request_human_approval"
            ctx.call_tool(t, {"decision": dec, "reason": f"g{gates}"})
        elif t == "submit_pr_resolution":
            resolves += 1
            if resolves == 1:
                assert (
                    "[thread-101] (required)" in ctx.prompt
                    and "[review-201] (required)" in ctx.prompt
                )
                assert "## Original task" not in ctx.prompt
                assert indented_code in ctx.prompt
                resps = [
                    _pr_resp("thread-101", "deferred", "later"),
                    _pr_resp("review-201", "disagreed", "clear"),
                ]
                payload: dict[str, Any] = {"responses": resps}
            else:
                assert "actually required now" in ctx.prompt and "[review-201]" not in ctx.prompt
                heads.append(_commit(repo, "app.py", "x = 2\n", "guard zero"))
                payload = {"responses": [_pr_resp("thread-101")]}
            assert not ctx.call_tool(t, payload).is_error
        elif chk == "pr":
            _sync_gh_head(gh_file, sha)
            assert not ctx.call_tool("check_done", {}).is_error

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st-e2e", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("ship", ship_in).job_id
        p1 = eng.run(jid)
        w1 = p1.pending_waits[0]
        assert p1.phase == "waiting" and w1.node == "ask_pr_decision"
        assert w1.wait.context is not None
        d1 = {d.label: d.body for d in w1.wait.details}
        assert "Deferred (1)" in d1 and "thread-101" in d1["Deferred (1)"]
        assert "Disagreements (1)" in d1 and "review-201" in d1["Disagreements (1)"]
        assert [c.expects_tool or c.expects_check for c in al.calls if c.role == "coder"] == [
            "submit_pr_resolution"
        ]

        eng.reply(jid, w1.wait_id, {"answers": [{"choice": "merge"}]})
        p2 = eng.run(jid)
        w2 = p2.pending_waits[0]
        assert p2.phase == "waiting" and w2.node == "ask_pr_decision"
        assert not any(d.label.startswith("Deferred") for d in w2.wait.details)
        eng.reply(jid, w2.wait_id, {"answers": [{"choice": "merge"}]})
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        final_state = ShipState.model_validate(done.state)
        assert final_state.deferred_pr_comments() == ()
        posted = json.loads(gh_file.read_text())["posted_replies"]
        assert [item.reply_id for item in final_state.posted_pr_replies] == [
            item["id"] for item in posted
        ]
        assert [p["body"].split("\n\n<!-- castle-steward-reply:")[0] for p in posted] == [
            "Deferred. later",
            "In response to https://example.test/r/201:\n\nDisagreed. clear",
            f"Fixed in {heads[-1]}.",
        ]
        assert posted[0]["endpoint"].endswith("/pulls/51/comments/101/replies")
        assert posted[1]["endpoint"].endswith("/issues/51/comments")
        (retry_warning,) = [
            e
            for e in eng.events(jid)
            if isinstance(e, events.JobWarningEvent) and e.code == "external_retry"
        ]
        assert retry_warning.node == "post_pr_replies"
        assert retry_warning.details["delay_seconds"] == 5

        (row,) = eng.stats()
        ws = CodingWorkflowStats.model_validate(row.workflow_stats)
        assert (row.phase, row.planned_wait_count, row.escalation_wait_count) == ("completed", 2, 0)
        assert (ws.difficulty, ws.pr_number, ws.pr_merged, ws.stage3_fix_rounds) == (
            "low",
            51,
            True,
            2,
        )
        assert ws.pr_comments == PrCommentCounts(total=2, fixed=1, disagreed=1)
        assert ws.commit_count == 1 and ws.final_diff == DiffStats(files=1, added=1, deleted=1)
        d = _node_summaries(eng, jid)
        assert d["resolve_ship_setup"][0].summary in (
            "Orchestrator: gemini-4-neon-high · Auto-merge: on · PR #51",
            "Orchestrator: gpt-6.3-astra high · Auto-merge: on · PR #51",
        )
        assert [s.summary for s in d["check_readiness"]] == [
            "**Ready** · 2 open comments",
            "**Ready**",
            "**Ready** · 1 open comment",
            *["**Ready**"] * 2,
        ]
        assert [s.summary for s in d["merge_gate"]] == [
            *["**merge**", "**request human approval**"] * 2
        ]
        thread = "[thread-101](https://example.test/c/101) @alice `app.py:1`"
        assert [s.model_dump(exclude={"body", "links"}) for s in d["resolve_pr_feedback"]] == [
            {
                "summary": "0 fixed · 1 deferred · 1 disagreed",
                "details": {
                    "label": "PR comment dispositions (2)",
                    "body": f"- {thread} **deferred** — later\n"
                    "- [review-201](https://example.test/r/201) @bob **disagreed** — clear",
                },
            },
            {
                "summary": "1 fixed · 0 deferred · 0 disagreed · `1 file, +1 / -1`",
                "details": {
                    "label": "PR comment dispositions (1)",
                    "body": f"- {thread} **fixed**",
                },
            },
        ]
        # A no-op reply round records nothing.
        assert [s.summary for s in d["post_pr_replies"]] == [
            *["`thread-101`", "`review-201`", "`thread-101`"]
        ]
        assert d["ship_pr"][0].summary == f"`{heads[-1][:7]}`" and d["ship_pr"][0].links == (
            waits.Link(url=AnyHttpUrl("https://example.test/pr/51"), label="PR #51"),
        )

    # Fix instructions expire after a reply-only round, and optional feedback can be deferred.
    r_esc, esc_head, gh_esc, ship_esc = _ship_fixture(
        tmp_path,
        monkeypatch,
        "reply-only-esc",
        53,
        config={"max_auto_resolutions": 2},
        checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "FAILURE"}],
        review_threads=[_gh_thread(_gh_tcomment(30, "required thread"))],
        issue_comments=[_gh_comment(99, "optional fyi", user="carol")],
    )
    esc_gates = esc_resolves = 0

    def _on_reply_esc_gate(ctx: FakeTurnContext) -> None:
        nonlocal esc_gates
        esc_gates += 1
        dec = ("escalate", "request_changes", "merge")[esc_gates - 1]
        ctx.call_tool("submit_gate_decision", {"decision": dec, "reason": f"g{esc_gates}"})

    def _on_reply_esc_resolve(ctx: FakeTurnContext) -> None:
        nonlocal esc_resolves
        esc_resolves += 1
        if esc_resolves == 1:
            assert "keep-scope-tight" in ctx.prompt
            gh_state = json.loads(gh_esc.read_text())
            gh_state["pending_views"] = gh_state["views"] + 1
            gh_state["checks"][0]["conclusion"] = "SUCCESS"
            gh_esc.write_text(json.dumps(gh_state))
            payload: dict[str, Any] = {"responses": [_pr_resp("thread-30", "deferred", "later")]}
        else:
            assert "keep-scope-tight" not in ctx.prompt
            assert "[thread-31] (required)" in ctx.prompt and "guard empty input" in ctx.prompt
            assert ctx.active_turn.context["required_comment_ids"] == ["thread-31"]
            payload = {
                "responses": [_pr_resp("comment-99", "deferred", "skip"), _pr_resp("thread-31")]
            }
        assert not ctx.call_tool("submit_pr_resolution", payload).is_error

    h_reply_esc = _make_coding_handler(
        r_esc,
        gh_file=gh_esc,
        overrides={
            "submit_gate_decision": _on_reply_esc_gate,
            "submit_pr_resolution": _on_reply_esc_resolve,
        },
    )

    with _ship_engine(tmp_path, "reply-esc", h_reply_esc) as eng:
        jid = eng.start("ship", ship_esc).job_id
        paused = eng.run(jid)
        assert paused.phase == "waiting" and paused.pending_waits[0].node == "ask_pr_decision"
        eng.reply(
            jid,
            paused.pending_waits[0].wait_id,
            {"answers": [{"choice": "fix", "text": "keep-scope-tight"}]},
        )
        # Fix grants 1 bounded turn, so gate-2 request_changes returns cleanly to ask_pr_decision
        paused2 = eng.run(jid)
        assert paused2.phase == "waiting" and paused2.pending_waits[0].node == "ask_pr_decision"
        # A new thread arrives during the wait. Its fix is already on the branch.
        live = json.loads(gh_esc.read_text())
        live["review_threads"].append(_gh_thread(_gh_tcomment(31, "guard empty input")))
        gh_esc.write_text(json.dumps(live))
        eng.reply(jid, paused2.pending_waits[0].wait_id, {"answers": [{"choice": "fix"}]})
        assert eng.run(jid).phase == "completed" and esc_resolves == 2 and esc_gates == 3
        assert _git(r_esc, "rev-parse", "HEAD") == esc_head
        assert "ship_pr" not in _node_summaries(eng, jid)
        _, _, reply = json.loads(gh_esc.read_text())["posted_replies"]
        assert reply["endpoint"].endswith("/pulls/53/comments/31/replies")
        assert reply["body"].startswith(f"Fixed in {esc_head}.\n\n<!-- castle-steward-reply:")

    # An unverified push during a wait stops automation before any coder turn.
    r_push, push_head, gh_push, ship_push = _ship_fixture(
        tmp_path,
        monkeypatch,
        "fix-head-moved",
        54,
        checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
    )
    push_gates: list[str] = []

    def _on_push_gate(ctx: FakeTurnContext) -> None:
        dec = "request_human_approval" if not push_gates else "escalate"
        push_gates.append(ctx.prompt)
        ctx.call_tool("submit_gate_decision", {"decision": dec, "reason": "g"})

    al_push = _fake_al(
        _make_coding_handler(
            r_push, gh_file=gh_push, overrides={"submit_gate_decision": _on_push_gate}
        )
    )
    with Engine(
        state_dir=tmp_path / "st-head-moved", agent_layer=al_push, workflows=_WORKFLOWS
    ) as eng:
        jid = eng.start("ship", ship_push).job_id
        w_push = eng.run(jid).pending_waits[0]
        assert w_push.node == "ask_pr_decision"
        main = tmp_path / "fix-head-moved-main"
        _git(r_push, "remote", "add", "origin", str(main))
        tree = _git(main, "rev-parse", "HEAD^{tree}")
        pushed = _git(main, "commit-tree", tree, "-p", push_head, "-m", "external push")
        _sync_gh_head(gh_push, pushed)
        live = json.loads(gh_push.read_text())
        live["baseRefOid"] = _git(main, "rev-parse", "HEAD")
        live["review_threads"] = [_gh_thread(_gh_tcomment(40, "regression in new push"))]
        gh_push.write_text(json.dumps(live))
        eng.reply(jid, w_push.wait_id, {"answers": [{"choice": "fix", "text": "address it"}]})
        with pytest.raises(GitHubError, match=r"Unexpected PR history.*fresh ship"):
            eng.run(jid)
        assert [c.role for c in al_push.calls] == ["orchestrator"]
        assert "posted_replies" not in json.loads(gh_push.read_text())
        assert _git(r_push, "rev-parse", "HEAD") == push_head


def test_human_code_review_skip_approve_and_comments_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _run_code(
        name: str, *, require_human: bool = True, reply: dict[str, Any] | None = None
    ) -> tuple[Any, FakeAgentLayer]:
        repo = _init_worktree(tmp_path, name, gitignore_path=None)
        base = _git(repo, "rev-parse", "HEAD")

        def _on_human_resp(ctx: FakeTurnContext) -> None:
            assert '"approved": true' in ctx.prompt
            assert not ctx.call_tool(
                "submit_human_review_response", {"summary": "No code change needed"}
            ).is_error

        handler = _make_coding_handler(
            repo, overrides={"submit_human_review_response": _on_human_resp}
        )

        al = _fake_al(handler)
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=_WORKFLOWS) as eng:
            jid = eng.start(
                "code", _base_input(repo, config={"require_human_code_review": require_human})
            ).job_id
            st = eng.run(jid)
            if reply is not None:
                w = st.pending_waits[0]
                assert st.phase == "waiting" and w.node == "human_code_review"
                assert isinstance(w.wait, waits.CodeReviewWait) and not w.wait.is_escalation
                assert isinstance(w.wait.diff, waits.CommitDiff)
                assert (w.wait.diff.base, w.wait.diff.head) == (
                    base,
                    _git(repo, "rev-parse", "HEAD"),
                )
                eng.reply(jid, w.wait_id, reply, version=w.wait.version)
                st = eng.run(jid)
            return st, al

    # 1. Disabled skip, 2. Approve clean, 3. Approve + comments with 0 commits
    st_off, al_off = _run_code("hcr-off", require_human=False)
    assert st_off.phase == "completed" and st_off.pending_waits == []
    assert all(c.expects_tool != "submit_human_review_response" for c in al_off.calls)

    st_clean, al_clean = _run_code("hcr-clean", reply={"approved": True})
    assert st_clean.phase == "completed"
    assert all(c.expects_tool != "submit_human_review_response" for c in al_clean.calls)

    st_zero, al_zero = _run_code("hcr-appr-zero", reply={"approved": True, "summary": "nit"})
    assert st_zero.phase == "completed" and st_zero.pending_waits == []
    assert any(c.expects_tool == "submit_human_review_response" for c in al_zero.calls)
    assert all(c.expects_tool != "submit_human_follow_up_triage" for c in al_zero.calls)

    # 4 & 5. Approve + comments with commit: small edit (merge context note) vs big rewrite
    def _run_ship_comments(name: str, *, needs_cr: bool, needs_hr: bool) -> None:
        repo = _init_worktree(tmp_path, name)
        gh_file = _install_fake_gh(tmp_path / f"gh-{name}", monkeypatch, _gh_pr_state(55))
        heads, ctx_docs = [], []

        def handler(ctx: FakeTurnContext) -> None:
            t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
            if t == "submit_assessment":
                ctx.call_tool(t, _ASSESS_LOW)
            elif chk == "commit":
                heads.append(_commit(repo, "app.py", "v = 1\n", "impl"))
                assert not ctx.call_tool("check_done", {}).is_error
            elif t == "submit_code_review":
                if len(heads) == 2:
                    assert f"{heads[0]}..{heads[1]}" in ctx.prompt
                ctx.call_tool(t, {"summary": "ok"})
            elif t == "submit_human_review_response":
                assert '"path": "app.py"' in ctx.prompt and "rename var" in ctx.prompt
                (repo / "dirty.txt").write_text("x\n", encoding="utf-8")
                assert ctx.call_tool(t, {"summary": "dirty"}).is_error
                (repo / "dirty.txt").unlink()
                heads.append(_commit(repo, "app.py", "v = 2\n", "follow-up"))
                assert not ctx.call_tool(t, {"summary": "Renamed variable"}).is_error
            elif t == "submit_human_follow_up_triage":
                assert f"{heads[0]}..{heads[1]}" in ctx.prompt
                assert "Renamed variable" in ctx.prompt and "rename var" in ctx.prompt
                reason = "rewrote core logic" if needs_hr else "local rename only"
                assert not ctx.call_tool(
                    t,
                    {
                        "needs_code_review": needs_cr,
                        "needs_human_review": needs_hr,
                        "reason": reason,
                    },
                ).is_error
            elif chk == "pr":
                _sync_gh_head(gh_file, _git(repo, "rev-parse", "HEAD"))
                assert not ctx.call_tool("check_done", {}).is_error
            elif t == "submit_pr_resolution":
                heads.append(_commit(repo, "app.py", "v = 3\n", "pr-repair"))
                assert not ctx.call_tool(t, {"responses": []}).is_error
            elif t == "submit_gate_decision":
                ref = ctx.prompt.split("Context file:\n", 1)[1].splitlines()[0]
                ctx_docs.append((repo / ref).read_text(encoding="utf-8"))
                dec = "request_changes" if (not needs_hr and len(ctx_docs) == 1) else "merge"
                ctx.call_tool(t, {"decision": dec, "reason": "gate"})

        al = _fake_al(handler)
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=_WORKFLOWS) as eng:
            jid = eng.start(
                "code-and-ship",
                _base_input(
                    repo,
                    config={"allow_unattended_merge": True, "require_human_code_review": True},
                ),
            ).job_id
            w1 = eng.run(jid).pending_waits[0]
            assert w1.node == "human_code_review"
            comment = {"path": "app.py", "side": "new", "start_line": 1, "body": "rename var"}
            eng.reply(
                jid, w1.wait_id, {"approved": True, "comments": [comment]}, version=w1.wait.version
            )
            p2 = eng.run(jid)
            if needs_hr:
                w2 = p2.pending_waits[0]
                assert p2.phase == "waiting" and w2.node == "human_code_review"
                assert isinstance(w2.wait, waits.CodeReviewWait)
                assert isinstance(w2.wait.diff, waits.CommitDiff)
                assert (w2.wait.diff.base, w2.wait.diff.head) == (heads[0], heads[1])
                assert w2.wait.context is not None
                assert "Renamed variable" in w2.wait.context
                assert "rewrote core logic" in w2.wait.context
                eng.reply(jid, w2.wait_id, {"approved": True}, version=w2.wait.version)
                p2 = eng.run(jid)
            assert p2.phase == "completed" and json.loads(gh_file.read_text())["state"] == "MERGED"
            assert ("## Human Code Review Follow-Up" in ctx_docs[0]) is (not needs_hr)
            if not needs_hr:
                assert "follow-up triage skipped automated re-review" in ctx_docs[0]
                assert len(ctx_docs) == 2
                for doc in ctx_docs:
                    assert "## Human Code Review Follow-Up" in doc
                    assert f"{heads[0]}..{heads[1]}" in doc
                    assert "without being re-shown to the human" in doc
            coder_calls = [c for c in al.calls if c.role == "coder"]
            assert len({c.handle for c in coder_calls}) == 1
            assert coder_calls[0].is_continue is False and all(
                c.is_continue for c in coder_calls[1:]
            )
            orch_calls = [c for c in al.calls if c.role == "orchestrator"]
            assert len({c.handle for c in orch_calls}) == len(orch_calls)
            assert all(not c.is_continue for c in orch_calls)
            d = _node_summaries(eng, jid)
            assert d["address_human_review"] == [
                NodeSummary(
                    summary=f"`{heads[1][:7]}` · `1 file, +1 / -1`", body="Renamed variable"
                )
            ]
            yes_no = {True: "yes", False: "no"}
            assert d["triage_human_follow_up"][0].summary == (
                f"Needs automated code review: {yes_no[needs_cr]}"
                f" · Needs human review: {yes_no[needs_hr]}"
            )
            # The simplify gate measures only the initial revision, not the follow-up re-review.
            assert [s.summary for s in d["simplify_gate"]] == [
                "`1 file, +1 / -0` (1 added vs >50) · skipped",
                "skipped (runs only on the first revision)",
            ][: 1 + needs_cr]

    _run_ship_comments("hcr-small", needs_cr=False, needs_hr=False)
    _run_ship_comments("hcr-big", needs_cr=True, needs_hr=True)


def test_human_code_review_request_changes_cap_and_zero_commit_loop(tmp_path: Path) -> None:
    # 1. Request changes + commit: triage cannot waive, delta review capped at 2 passes
    r_cap = _init_worktree(tmp_path, "hcr-cap", gitignore_path=None)
    heads: list[str] = []

    def h_cap(ctx: FakeTurnContext) -> None:
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, _ASSESS_LOW)
        elif chk == "commit":
            assert ctx.active_turn.context["require_new_commit"]
            heads.append(_commit(r_cap, "f.py", "v = 1\n", "impl"))
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            clean = len(heads) == 1
            ctx.call_tool(t, {"summary": "r", "blocking_findings": [] if clean else ["x"]})
        elif t == "submit_review_response":
            heads.append(_commit(r_cap, "f.py", "v = 3\n", "rev1-fix"))
            assert not ctx.call_tool(t, _fix_all(ctx)).is_error
        elif t == "submit_human_review_response":
            heads.append(_commit(r_cap, "f.py", "v = 2\n", "human-fix"))
            assert not ctx.call_tool(t, {"summary": "Added guard"}).is_error
        elif t == "submit_human_follow_up_triage":
            # Agent says needs_human_review=False, which must NOT waive human Request changes
            assert not ctx.call_tool(
                t,
                {
                    "needs_code_review": True,
                    "needs_human_review": False,
                    "reason": "agent tried to waive",
                },
            ).is_error

    with Engine(
        state_dir=tmp_path / "st-cap", agent_layer=_fake_al(h_cap), workflows=_WORKFLOWS
    ) as eng:
        jid = eng.start(
            "code",
            _base_input(
                r_cap,
                config={
                    "require_human_code_review": True,
                    "max_code_review_rounds": 3,
                    "max_follow_up_review_rounds": 2,
                    "simplify_min_lines": 1,
                },
            ),
        ).job_id
        w1 = eng.run(jid).pending_waits[0]
        assert w1.node == "human_code_review"
        eng.reply(jid, w1.wait_id, {"approved": False, "summary": "add guard"})
        ws = eng.run(jid).pending_waits[0]
        assert ws.node == "escalate_code_review_stuck" and ws.wait.context is not None
        assert "Local review reached its 2-round limit." in ws.wait.context
        assert any(s.label == "2/2 rounds" for s in ws.wait.stats)
        eng.reply(jid, ws.wait_id, {"answers": [{"choice": "proceed"}]})
        w2 = eng.run(jid).pending_waits[0]
        assert w2.node == "human_code_review" and isinstance(w2.wait, waits.CodeReviewWait)
        assert isinstance(w2.wait.diff, waits.CommitDiff)
        assert (w2.wait.diff.base, w2.wait.diff.head) == (heads[0], heads[-1])
        assert w2.wait.context is not None and "Added guard" in w2.wait.context
        assert "agent tried to waive" not in w2.wait.context
        eng.reply(jid, w2.wait_id, {"approved": True})
        assert eng.run(jid).phase == "completed"
        d_cap = _node_summaries(eng, jid)
        assert d_cap["triage_human_follow_up"][0].summary == (
            "Needs automated code review: yes · Needs human review: yes"
        )

    # 2. Request changes + 0 commits: returns to human_code_review with base..head + summary
    r_zero = _init_worktree(tmp_path, "hcr-zero", gitignore_path=None)
    base_zero = _git(r_zero, "rev-parse", "HEAD")

    h_zero = _make_coding_handler(
        r_zero,
        overrides={
            "submit_human_review_response": lambda ctx: ctx.call_tool(
                "submit_human_review_response", {"summary": "Already guarded upstream"}
            )
        },
    )

    al_zero = _fake_al(h_zero)
    with Engine(state_dir=tmp_path / "st-zero", agent_layer=al_zero, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code", _base_input(r_zero, config={"require_human_code_review": True})
        ).job_id
        w1 = eng.run(jid).pending_waits[0]
        eng.reply(jid, w1.wait_id, {"approved": False, "summary": "why no guard?"})
        w2 = eng.run(jid).pending_waits[0]
        assert w2.node == "human_code_review" and isinstance(w2.wait, waits.CodeReviewWait)
        assert isinstance(w2.wait.diff, waits.CommitDiff)
        assert (w2.wait.diff.base, w2.wait.diff.head) == (
            base_zero,
            _git(r_zero, "rev-parse", "HEAD"),
        )
        assert w2.wait.version != w1.wait.version and w2.wait.context is not None
        assert "No new commits" in w2.wait.context and "Already guarded upstream" in w2.wait.context
        assert all(c.expects_tool != "submit_human_follow_up_triage" for c in al_zero.calls)
        assert all(c.allowed_skills == (None if c.is_continue else ()) for c in al_zero.calls)
        eng.reply(jid, w2.wait_id, {"approved": True}, version=w2.wait.version)
        assert eng.run(jid).phase == "completed"
        d_zero = _node_summaries(eng, jid)
        assert d_zero["address_human_review"] == [
            NodeSummary(summary="no new commits", body="Already guarded upstream")
        ]


def test_agent_layer_preflight(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "preflight", gitignore_path=None)
    base = fake_inspect("lint")
    rules, personal = base.instructions
    project = rules.model_copy(update={"scope": "project"})
    shadowed = rules.model_copy(update={"status": "shadowed"})
    excluded = rules.model_copy(update={"status": "excluded"})
    without_skills = tuple(e.model_copy(update={"status": "excluded"}) for e in base.skills)
    cases: list[tuple[dict[str, Any], str]] = [
        ({"instructions": (rules,)}, "rules-personal.md: missing"),
        (
            {"instructions": (project, shadowed, personal)},
            "rules.md: project active, user shadowed",
        ),
        ({"instructions": (excluded, personal)}, "rules.md: user excluded"),
        ({"instructions": (project, personal)}, "rules.md: project active"),
        ({"skills": ()}, "lint: missing.*playwright: missing"),
        ({"skills": without_skills}, "lint: project excluded.*playwright: user excluded"),
    ]
    for status in ("missing", "disabled_by_env", "disabled_by_project"):
        config = base.user_config.model_copy(update={"status": status, "path": None})
        cases.append(
            (
                {"user_config": config},
                rf"user_config.status={status}\): enable Agent Layer User Config",
            )
        )
    job = _base_input(repo, config={"allowed_skills": {"reviewer": ["lint"]}})
    for i, (changes, pattern) in enumerate(cases):
        al = FakeAgentLayer(_WORKFLOWS, Mock(), inspect=base.model_copy(update=changes))
        with (
            Engine(state_dir=tmp_path / str(i), agent_layer=al, workflows=_WORKFLOWS) as eng,
            pytest.raises(ValueError, match=pattern),
        ):
            eng.run(eng.start("code", job).job_id)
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
    agents = {n: a for n, a in _AGENTS_WITH_SKILLS.items() if n != "muse"}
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

    # Manual choices can use a model outside the blocked automatic routing pools.
    manual = _manual_setup_payload()
    carbon = {"agent": "antigravity", "model": "gemini-4-carbon-high"}
    manual["reviewers"] = [manual["orchestrator"], carbon]
    job.agent_quota.return_value = QuotaSnapshot(
        by_agent={"antigravity": blocked},
        by_model={"antigravity": {carbon["model"]: QuotaReading()}},
    )
    state = state_type.model_validate({"input": _base_input(repo, manual_setup=manual)})
    assert resolve(state, job)["assignment"].reviewers[1].agent.model == carbon["model"]

    # Only high difficulty picks Claude, leaving two skill-capable reviewers.
    agents["claude"] = _AGENTS_WITHOUT_SKILLS["claude"]
    job.dispatch_options.return_value = fake_options(agents)
    job.agent_quota.return_value = _quota_snap(claude=(False, 0.1))
    state = state_type.model_validate(
        {"input": _base_input(repo, config={"allowed_skills": {"coder": None}})}
    )
    assert resolve(state, job)["setup"].orchestrator


def test_role_skills_validation_routing_and_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_cases = ({"coder": [" s1"]}, {"coder": ["a\x00b"]}, {"coder": ["a", "a"]}, {"x": ["a"]})
    for bad in bad_cases:
        with pytest.raises(ValidationError):
            RoleSkills.model_validate(bad)
    monkeypatch.setenv("STEW_ENGINE_CODING_ALLOWED_SKILLS", '{"coder": ["s1"], "reviewer": []}')
    assert CodingSettings().to_config().allowed_skills == RoleSkills(coder=("s1",), reviewer=())
    monkeypatch.delenv("STEW_ENGINE_CODING_ALLOWED_SKILLS")

    repo = _init_worktree(tmp_path, "skills", gitignore_path=None)
    handler = _make_coding_handler(repo)

    no_sec = {
        n: i.model_copy(update={"session_skills": n != "muse"})
        for n, i in _AGENTS_WITHOUT_SKILLS.items()
    }
    quota = QuotaSnapshot(
        by_agent={"muse": QuotaReading(status="unavailable", reason="timeout", blocked=False)}
    )
    al_sc = _fake_al(
        handler, project_skills=("s0", "s1", "s2"), available_agents=no_sec, quota=quota
    )
    cfg = {"allowed_skills": {"orchestrator": ["s0"], "coder": ["s1", "s2"], "reviewer": []}}
    with Engine(state_dir=tmp_path / "sc", agent_layer=al_sc, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo, config=cfg)).job_id
        done = eng.run(jid)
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
        for n, i in _AGENTS_WITHOUT_SKILLS.items()
    }
    fail_cases = [
        (role, _AGENTS_WITHOUT_SKILLS, all_skills | {role: skills}, r"session_skills.*agent-layer")
        for role, skills in (("orchestrator", []), ("coder", ["s1"]), ("reviewer", []))
    ]
    # Default-scoped coder and reviewers share one pool: 1 coder + 2 distinct reviewers.
    fail_cases.append(
        (
            "pool",
            two_capable,
            {"orchestrator": None},
            r"antigravity: missing session_skills.*muse: missing session_skills",
        )
    )
    for name, agents, allowed_skills, pattern in fail_cases:
        al_f = _fake_al(handler, project_skills=("s1",), available_agents=agents)
        with (
            Engine(state_dir=tmp_path / f"f-{name}", agent_layer=al_f, workflows=_WORKFLOWS) as eng,
            pytest.raises(ValueError, match=pattern),
        ):
            config = {"allowed_skills": allowed_skills}
            eng.run(eng.start("code", _base_input(repo, config=config)).job_id)
        assert al_f.calls == []

    # Explicit null for every role opts out of scoping and runs on agents without skill support.
    null_repo = _init_worktree(tmp_path, "skills-null", gitignore_path=None)
    al_null = _fake_al(_make_coding_handler(null_repo), available_agents=_AGENTS_WITHOUT_SKILLS)
    with Engine(state_dir=tmp_path / "null", agent_layer=al_null, workflows=_WORKFLOWS) as eng:
        config = {"allowed_skills": all_skills}
        assert eng.run(eng.start("code", _base_input(null_repo, config=config)).job_id).phase == (
            "completed"
        )
    assert al_null.calls and all(c.allowed_skills is None for c in al_null.calls)


@pytest.mark.usefixtures("isolate_git_env")
def test_coding_label_handles_repos_worktrees_and_untruncated_titles(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, "alpha-repo")
    worktree = tmp_path / "external-wt" / "feature-branch"
    worktree.parent.mkdir(parents=True)
    _git(repo, "worktree", "add", "-b", "feat/wt-label", str(worktree))

    long_title = "Implement " + ("x" * 160)
    code_label = CODE_WORKFLOW.resolve_label(
        CodeInput(task=f"\n  {long_title}  \nSecond line details", checkout=worktree)
    )
    assert code_label.group == "alpha-repo"
    assert code_label.title == long_title
    assert code_label.lock_path == str(worktree)
    targeted = CodeInput(task="t", checkout=worktree, base_branch="dev")
    assert CODE_WORKFLOW.resolve_label(targeted).lock_path is None

    ship_pr = SHIP_WORKFLOW.resolve_label(
        ShipInput.model_validate({"checkout": repo, "difficulty": "low", "pr_number": 42})
    )
    assert ship_pr.group == "alpha-repo" and ship_pr.title == "PR #42 (feat/task)"

    ship_wt = SHIP_WORKFLOW.resolve_label(
        ShipInput.model_validate({"checkout": worktree, "difficulty": "low"})
    )
    assert ship_wt.group == "alpha-repo" and ship_wt.title == "feat/wt-label"

    non_git = tmp_path / "plain-dir"
    non_git.mkdir()
    fallback = SHIP_WORKFLOW.resolve_label(
        ShipInput.model_validate({"checkout": non_git, "difficulty": "low"})
    )
    assert fallback.group == "plain-dir" and fallback.title is None
    pr_only = SHIP_WORKFLOW.resolve_label(
        ShipInput.model_validate({"checkout": non_git, "difficulty": "low", "pr_number": 7})
    )
    assert pr_only.group == "plain-dir" and pr_only.title == "PR #7"


def _quota_snap(**entries: tuple[bool, float | None]) -> QuotaSnapshot:
    return QuotaSnapshot(
        by_agent={
            agent: QuotaReading(status="ok", blocked=blocked, pace_ratio=ratio)
            for agent, (blocked, ratio) in entries.items()
        }
    )


def test_mid_run_reviewer_quota_block_hands_off_findings(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "fallback")
    commits = 0
    seen_prior: list[tuple[str, list[str]]] = []
    quota = _quota_snap(claude=(False, 0.2), antigravity=(False, 0.3), muse=(False, 0.8))

    def on_commit(ctx: FakeTurnContext) -> None:
        nonlocal commits
        commits += 1
        _commit(repo, "a.py", f"v = {commits}\n", f"a{commits}")
        assert not ctx.call_tool("check_done", {}).is_error

    def on_review(ctx: FakeTurnContext) -> None:
        pids = list(cast(list[str], ctx.active_turn.context.get("open_finding_ids", [])))
        seen_prior.append((ctx.agent.agent, pids))
        findings = ["fix edge"] if commits == 1 and ctx.agent.agent == "muse" else []
        assert not ctx.call_tool(
            "submit_code_review",
            {"summary": "ok", "blocking_findings": findings},
        ).is_error

    def on_response(ctx: FakeTurnContext) -> None:
        nonlocal commits, quota
        commits += 1
        _commit(repo, "a.py", f"v = {commits}\n", f"a{commits}")
        fids = cast(list[str], ctx.active_turn.context["finding_ids"])
        assert not ctx.call_tool(
            "submit_review_response",
            {"responses": [{"finding_id": f, "disposition": "fixed"} for f in fids]},
        ).is_error
        quota = _quota_snap(claude=(False, 0.2), antigravity=(False, 0.3), muse=(True, None))

    al = _fake_al(
        _make_coding_handler(
            repo,
            difficulty="medium",
            overrides={
                "commit": on_commit,
                "submit_code_review": on_review,
                "submit_review_response": on_response,
            },
        ),
        quota=lambda _wd: quota,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo)).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        reloaded = CodeState.model_validate(cast(dict[str, Any], st.state))
        assert reloaded.assignment is not None
        assert [r.profile for r in reloaded.assignment.reviewers] == ["opus_high", "neon_high"]
        assert any(agent == "antigravity" and pids for agent, pids in seen_prior)
        assert any(
            isinstance(e, events.JobWarningEvent) and e.code == "reviewer_reassigned"
            for e in eng.events(jid)
        )
    assert [c.agent.agent for c in al.calls if c.role == "reviewer"].count("muse") == 1


def _failing_reviewer(agent: str | None) -> dict[str, Any]:
    return {
        "submit_code_review": lambda ctx: (
            FakeTurnOutcome(state="failed", error="API error 429")
            if ctx.agent.agent == agent
            else ctx.call_tool("submit_code_review", {"summary": "ok"})
        )
    }


@pytest.mark.parametrize(
    ("difficulty", "failed_agent", "quota", "expected_reviewers"),
    [
        pytest.param(
            "medium",
            "claude",
            _quota_snap(claude=(False, 0.2), antigravity=(False, 0.3), muse=(False, 0.8)),
            ("muse", "neon_high"),
            id="replace-and-retry",
        ),
        pytest.param(
            "high",
            "muse",
            _quota_snap(claude=(False, 0.6), muse=(False, 0.2)),
            ("astra_medium", "opus_high"),
            id="drop-to-two",
        ),
        pytest.param(
            "medium",
            "claude",
            _quota_snap(claude=(False, 0.2), antigravity=(True, None), muse=(False, 0.3)),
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
    al = _fake_al(
        _make_coding_handler(
            repo, difficulty=difficulty, overrides=_failing_reviewer(failed_agent)
        ),
        quota=quota,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo)).job_id
        if expected_reviewers is None:
            with pytest.raises(TurnFailedError, match="API error 429"):
                eng.run(jid)
            return
        done = eng.run(jid)

    assert done.phase == "completed"
    state = CodeState.model_validate(done.state)
    assert state.assignment is not None
    assert tuple(r.profile for r in state.assignment.reviewers) == expected_reviewers
    assert sorted(r.reviewer for r in state.code_reviews) == sorted(expected_reviewers)
    assert [f.agent.agent for f in state.review_failures] == [failed_agent]
    assert state.revisions[0].review_rounds == 1
    assert sorted(c.agent.agent for c in al.calls if c.role == "reviewer") == sorted(
        [failed_agent, *(r.agent.agent for r in state.assignment.reviewers)]
    )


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
    """`before` and `after` list the quota-blocked profiles before and after implement commits."""
    repo = _init_worktree(tmp_path, "simplifier-recheck")

    def quota(_wd: Path | None) -> QuotaSnapshot:
        blocked = after if (repo / "f.py").exists() else before
        specs = [AgentProfiles().entry(name)[1] for name in blocked]
        by_model = {s.agent: {str(s.model): QuotaReading(blocked=True)} for s in specs}
        return _quota_snap(claude=(False, 0.2)).model_copy(update={"by_model": by_model})

    al = _fake_al(
        _make_coding_handler(repo, overrides=_failing_reviewer(review_failure)), quota=quota
    )
    job = _base_input(repo, config={"simplify_min_lines": 0})
    if manual:
        fable = AgentProfiles().fable_high.model_dump()
        job["manual_setup"] = _manual_setup_payload(assessment=_ASSESS_LOW, simplifier=fable)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", job).job_id
        with pytest.raises(ValueError, match=expected) if " " in expected else nullcontext():
            eng.run(jid)
        warnings = [e.code for e in eng.events(jid) if isinstance(e, events.JobWarningEvent)]
    simplifiers = [] if " " in expected else [AgentProfiles().entry(expected)[1]]
    assert [c.agent for c in al.calls if c.role == "coder"][1:] == simplifiers
    changed = bool(before or after or review_failure) and " " not in expected
    assert ("simplifier_reassigned" in warnings) is changed


def test_explicit_resume_retries_failed_reviewers(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "resume-failed-reviewers")
    restored = False
    # Muse starts deferred so Codex gets (neon_high, opus_high); Claude then Muse fail.
    quota = _quota_snap(claude=(False, 0.3), antigravity=(False, 0.2), muse=(False, 1.5))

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

    al = _fake_al(
        _make_coding_handler(
            repo, difficulty="medium", overrides={"submit_code_review": on_review}
        ),
        quota=quota,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo)).job_id
        for _ in range(2):  # Re-running without an explicit Resume does not retry.
            with pytest.raises(TurnFailedError, match="muse credentials expired"):
                eng.run(jid)
        eng.resume(jid)  # Still broken: retries each failed family once, no loop.
        with pytest.raises(TurnFailedError, match="claude credentials expired"):
            eng.run(jid)
        restored = True
        eng.resume(jid)  # Restored: recovers missing review while keeping Neon's review.
        done = eng.run(jid)

    assert done.phase == "completed" and done.state is not None
    state = CodeState.model_validate(done.state)
    assert state.assignment is not None
    assert [r.profile for r in state.assignment.reviewers] == ["neon_high", "opus_high"]
    assert [f.agent.agent for f in state.review_failures] == ["claude", "muse", "muse", "claude"]
    assert state.reviewer_session("opus_high") == "reviewer:opus_high:retry-2"
    rev_agents = [c.agent.agent for c in al.calls if c.role == "reviewer"]
    assert sorted(rev_agents[:2]) == ["antigravity", "claude"]
    assert rev_agents[2:] == ["muse", "muse", "claude", "claude"]


def test_cleanup_merged_branch_detaches_in_linked_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from castle_steward_coding import github

    repo = _init_repo(tmp_path, "wt-clean")
    _git(repo, "checkout", "main")
    wt = tmp_path / "linked-wt"
    _git(repo, "worktree", "add", "-b", "feat/clean-me", str(wt))
    head = _commit(wt, "x.py", "x = 1\n", "feat")
    pr_state = {**_gh_pr_state(9, head, state="MERGED"), "headRefName": "feat/clean-me"}
    _install_fake_gh(tmp_path / "gh-wt", monkeypatch, pr_state)

    assert coding_worktree.cleanup_merged_branch(wt, 9) == "feat/clean-me"
    assert github.current_branch(wt) == "HEAD"
    assert github.current_branch(repo) == "main"
    assert _git(repo, "branch", "--list", "feat/clean-me") == ""


def test_github_wire_validation_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    repo = _init_worktree(tmp_path, "fail-closed")
    sha = _git(repo, "rev-parse", "HEAD")

    # Empty/missing mergeStateStatus must never pass as ready.
    _install_fake_gh(tmp_path / "gh-ms", monkeypatch, _gh_pr_state(15, sha, mergeStateStatus=""))
    missing = pr_readiness(repo, sha, pr_number=15)
    assert missing.ready is False and missing.pending is False
    assert any("MISSING" in reason for reason in missing.reasons)

    # Malformed statusCheckRollup must raise GitHubError instead of being silently skipped.
    for bad_checks in ("not-a-list", ["not-an-object"]):
        _install_fake_gh(
            tmp_path / f"gh-rollup-{type(bad_checks).__name__}",
            monkeypatch,
            _gh_pr_state(15, sha, checks=bad_checks),
        )
        with pytest.raises(GitHubError, match="Invalid JSON"):
            pr_readiness(repo, sha, pr_number=15)

    # Empty rollup entries or COMPLETED checks missing a conclusion must fail readiness.
    for idx, bad_item in enumerate(({}, {"name": "ci", "status": "COMPLETED", "conclusion": None})):
        _install_fake_gh(
            tmp_path / f"gh-item-{idx}",
            monkeypatch,
            _gh_pr_state(15, sha, checks=[bad_item]),
        )
        res = pr_readiness(repo, sha, pr_number=15)
        assert res.ready is False and res.pending is False and res.reasons

    # Missing headRefOid on a merged PR must refuse to delete the local branch.
    _install_fake_gh(
        tmp_path / "gh-no-sha",
        monkeypatch,
        _gh_pr_state(16, "", state="MERGED", headRefName="feat/task"),
    )
    with pytest.raises(GitHubError, match="missing headRefOid"):
        coding_worktree.cleanup_merged_branch(repo, 16)
    assert _git(repo, "branch", "--list", "feat/task") != ""


def test_ask_pr_decision_plain_english_summary_and_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from castle_steward_coding import github
    from castle_steward_coding import waits as coding_waits

    repo = _init_repo(tmp_path, "appr-copy")
    head = _git(repo, "rev-parse", "HEAD")
    _install_fake_gh(
        tmp_path / "gh-title", monkeypatch, {**_gh_pr_state(42, head), "title": "Fix timeout"}
    )
    readiness = github.pr_readiness(repo, head, pr_number=42)
    pr = PullRequest.ship(None, number=42, head_sha=head).update_current(
        readiness=readiness,
        verdict=MergeGateDecision(decision="request_human_approval", reason="Touches auth."),
    )
    w = coding_waits.ask_pr_decision(
        ShipState(input=ShipInput(checkout=repo, difficulty="low", pr_number=42), pr=pr)
    )
    assert w.badge == waits.WaitBadge(label="Needs Judgment", tone="input")
    assert w.subject is not None and w.subject.label == "PR #42: Fix timeout"
    assert w.questions[0].prompt == "Approve merging this PR?"
    assert w.context is not None
    assert "Touches auth." in w.context and head not in w.context
    assert head[:12] in w.meta
    assert w.is_escalation is False and w.questions[0].allow_other is False
    assert [o.id for o in w.questions[0].options] == ["merge", "fix", "stop"]
    assert w.questions[0].options[0].label == "Approve & merge PR"

    # Behind-main PR keeps merge framing and names concrete newer commits from compare API.
    behind_r = readiness.model_copy(update={"ready": False, "needs_update": True})
    behind_pr = PullRequest.ship(None, number=42, head_sha=head).update_current(
        readiness=behind_r,
        verdict=MergeGateDecision(decision="merge", reason="All checks passed."),
    )
    cmp_payload = json.dumps(
        {
            "ahead_by": 3,
            "commits": [
                {"sha": "1111111111111111", "commit": {"message": "First base commit\n\nBody"}},
                {"sha": "2222222222222222", "commit": {"message": ""}},
                {"sha": "3333333333333333", "commit": {"message": "Second base commit"}},
            ],
        }
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            github,
            "_run_gh",
            lambda *_a, **_kw: subprocess.CompletedProcess(["gh"], 0, cmp_payload, ""),
        )
        wb = coding_waits.ask_pr_decision(
            ShipState(input=ShipInput(checkout=repo, difficulty="low", pr_number=42), pr=behind_pr)
        )
    assert wb.badge == waits.WaitBadge(label="Ready to Merge", tone="ready")
    assert wb.questions[0].options[0].label == "Approve & merge PR"
    assert wb.context is not None
    assert "`main` moved ahead by 3 commits" in wb.context
    assert "rerun CI, and merge once checks pass" in wb.context
    base_sec = next(d for d in wb.details if d.label == "Base commits (3)")
    assert "Second base commit" in base_sec.body
    assert "(no commit message)" in base_sec.body

    # Real BLOCKED mergeStateStatus stays in structured blockers alongside a failed check,
    # whereas UNSTABLE with pending checks does not add redundant mergeStateStatus noise.
    _install_fake_gh(
        tmp_path / "gh-blocked",
        monkeypatch,
        _gh_pr_state(
            42,
            head,
            mergeStateStatus="BLOCKED",
            checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "FAILURE"}],
        ),
    )
    blocked_r = github.pr_readiness(repo, head, pr_number=42)
    assert any("mergeStateStatus is BLOCKED" in b for b in blocked_r.blockers)
    _install_fake_gh(
        tmp_path / "gh-pending",
        monkeypatch,
        _gh_pr_state(
            42,
            head,
            mergeStateStatus="UNSTABLE",
            checks=[{"name": "ci", "status": "IN_PROGRESS", "conclusion": None}],
        ),
    )
    pending_r = github.pr_readiness(repo, head, pr_number=42)
    assert pending_r.pending is True and pending_r.blockers == ()
    assert not any("mergeStateStatus" in r for r in pending_r.reasons)

    parked = pending_r.model_copy(
        update={
            "pending": False,
            "checks": (github.PrCheck(name="policy", status="pending"),),
            "reasons": ("check 'policy' is PENDING",),
        }
    )
    blocked_pr = pr.update_current(
        readiness=parked,
        merge=MergeResult(
            status="readiness_changed",
            pr_number=42,
            head_sha=head,
            reasons=(*parked.reasons, "Other blocker"),
        ),
    )
    blocked = coding_waits.ask_pr_decision(
        ShipState(input=ShipInput(checkout=repo, difficulty="low", pr_number=42), pr=blocked_pr)
    )
    assert blocked.context and "CI check `policy` is still pending." in blocked.context
    assert blocked.context.count("policy") == 1 and "Other blocker" in blocked.context

    # Latest MERGE approval covering current head must not fall back to an older approval's delta.
    older_head = "0" * 40
    re_ask = ShipState(
        input=ShipInput(checkout=repo, difficulty="low", pr_number=42),
        pr=pr,
        pr_decisions=[
            PrDecisionRecord(
                revision=0,
                fix_round=0,
                target=readiness.target,
                head_sha=older_head,
                action=PrDecisionAction.MERGE,
            ),
            PrDecisionRecord(
                revision=0,
                fix_round=0,
                target=readiness.target,
                head_sha=head,
                action=PrDecisionAction.MERGE,
            ),
        ],
    )
    wr = coding_waits.ask_pr_decision(re_ask)
    assert wr.questions[0].prompt == "Approve merging this PR?"

    # Base-branch merge followed by main moving ahead excludes main's commits and keeps exact diffs.
    base_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "checkout", "-b", "feat/delta-test")
    (repo / "pr1.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "pr1.txt")
    _git(repo, "commit", "-m", "PR initial change")
    approved_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", base_branch)
    for name in ("m1", "m2"):
        (repo / f"{name}.txt").write_text(f"{name}\n", encoding="utf-8")
        _git(repo, "add", f"{name}.txt")
        _git(repo, "commit", "-m", f"Main commit {name}")
    m1 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "feat/delta-test")
    _git(repo, "merge", "--no-ff", "-m", "Merge base", m1)
    auto_merge_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "pr2.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "add", "pr2.txt")
    _git(repo, "commit", "-m", "Coder follow-up fix")
    new_head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", base_branch)
    (repo / "m3.txt").write_text("m3\n", encoding="utf-8")
    _git(repo, "add", "m3.txt")
    _git(repo, "commit", "-m", "Main moved ahead")
    m2 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "feat/delta-test")

    moved_r = readiness.model_copy(
        update={
            "head_sha": new_head,
            "head_branch": "feat/delta-test",
            "base_branch": base_branch,
            "base_sha": m2,
        }
    )
    moved_pr = PullRequest(
        number=42,
        updates=(github.BaseUpdate(previous=approved_sha, base=m1, head=auto_merge_sha),),
        attempts=(
            PrAttempt(
                head_sha=new_head,
                readiness=moved_r,
                verdict=MergeGateDecision(decision="merge", reason="Ready."),
            ),
        ),
    )
    with_prior = coding_waits.ask_pr_decision(
        ShipState(
            input=ShipInput(checkout=repo, difficulty="low", pr_number=42),
            pr=moved_pr,
            pr_decisions=[
                PrDecisionRecord(
                    revision=0,
                    fix_round=0,
                    target=moved_r.target,
                    head_sha=approved_sha,
                    action=PrDecisionAction.MERGE,
                )
            ],
        )
    )
    assert with_prior.context is not None
    assert "1 new commit landed since approval." in with_prior.context
    assert "changed" not in with_prior.context
    commits_sec = next(d for d in with_prior.details if d.label == "Commit (1)")
    assert "Coder follow-up fix" in commits_sec.body
    assert "Main commit" not in commits_sec.body and "Merge base" not in commits_sec.body

    # Manual conflict-resolution merge (not in pr.updates) stays visible in the delta.
    manual_merge_pr = moved_pr.model_copy(update={"updates": ()})
    with_manual = coding_waits.ask_pr_decision(
        ShipState(
            input=ShipInput(checkout=repo, difficulty="low", pr_number=42),
            pr=manual_merge_pr,
            pr_decisions=[
                PrDecisionRecord(
                    revision=0,
                    fix_round=0,
                    target=moved_r.target,
                    head_sha=approved_sha,
                    action=PrDecisionAction.MERGE,
                )
            ],
        )
    )
    assert with_manual.context is not None
    assert "2 new commits landed since approval." in with_manual.context

    # Standalone ship (revisions[0].base_sha == head) still shows PR commits and merge-base diff.
    without_prior = coding_waits.ask_pr_decision(
        ShipState(
            input=ShipInput(checkout=repo, difficulty="low", pr_number=42),
            pr=moved_pr,
            revisions=(CodeRevision(base_sha=new_head, head_sha=new_head),),
        )
    )
    assert any(s.label == "2 commits" for s in without_prior.stats)
    no_prior_sec = next(d for d in without_prior.details if d.label == "Commits (2)")
    assert "2 files (`+2/-0`)" in no_prior_sec.body
    assert "Coder follow-up fix" in no_prior_sec.body
    assert "PR initial change" in no_prior_sec.body
    assert "Main commit" not in no_prior_sec.body and "Merge base" not in no_prior_sec.body

    # Pending CI wait summarizes 3+ pending checks concisely and surfaces blockers directly.
    cfg = CodingConfig(readiness_timeout_seconds=3600)
    ci_r = moved_r.model_copy(
        update={
            "ready": False,
            "pending": True,
            "checks": tuple(
                github.PrCheck(name=f"job-{i}", status="pending", detail="in progress")
                for i in range(4)
            ),
            "blockers": ("Merge conflicts must be resolved",),
        }
    )
    ci_w = coding_waits.ask_ci_wait(
        ShipState(
            input=ShipInput(checkout=repo, difficulty="low", pr_number=42),
            setup=RunSetup(config=cfg, orchestrator=AgentSpec(agent="codex", model="gpt-test")),
            pr=PullRequest.ship(None, number=42, head_sha=new_head).update_current(readiness=ci_r),
        )
    )
    assert ci_w.context is not None
    assert "4 checks were still running at the 1 hour wait limit" in ci_w.context
    assert "Merge conflicts must be resolved" in ci_w.context
    assert any(d.label == "Checks (4)" for d in ci_w.details)
    assert not any(d.label.startswith("Blockers") for d in ci_w.details)


def test_pr_decision_merge_certifies_snapshot_and_handles_pending_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, "merge-cert")
    head = _git(repo, "rev-parse", "HEAD")
    bad = [{"name": "mar", "status": "COMPLETED", "conclusion": "FAILURE"}]
    gh_file = _install_fake_gh(
        tmp_path / "gh-recheck",
        monkeypatch,
        {**_gh_pr_state(55, head, checks=bad), "title": "Fix header"},
    )
    gates = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal gates
        if ctx.active_turn.expects_tool == "submit_pr_retrospective":
            _submit_retro(ctx)
            return
        assert ctx.active_turn.expects_tool == "submit_gate_decision"
        gates += 1
        decision = "request_changes" if gates < 3 else "merge"
        ctx.call_tool("submit_gate_decision", {"decision": decision, "reason": f"gate-{gates}"})
        assert not ctx.call_tool("check_done", {}).is_error

    with Engine(
        state_dir=tmp_path / "st-recheck", agent_layer=_fake_al(handler), workflows=_WORKFLOWS
    ) as eng:
        cfg = {
            "allow_unattended_merge": False,
            "max_auto_resolutions": 0,
            "readiness_poll_seconds": 0.01,
        }
        jid = eng.start(
            "ship", {"checkout": repo, "difficulty": "low", "pr_number": 55, "config": cfg}
        ).job_id
        w1 = eng.run(jid).pending_waits[0]
        assert w1.node == "ask_pr_decision" and isinstance(w1.wait, waits.QuestionsWait)
        assert w1.wait.is_escalation is True
        assert w1.wait.badge == waits.WaitBadge(label="Blocked", tone="blocked")
        assert w1.wait.subject is not None and w1.wait.subject.label == "PR #55: Fix header"
        assert w1.wait.questions[0].prompt == "How should the Engine proceed?"
        q1 = w1.wait.questions[0]
        assert q1.allow_other is False and [o.id for o in q1.options] == ["fix", "wait", "stop"]
        assert q1.options[1].label == "Recheck PR status"
        assert q1.options[0].note is waits.NotePolicy.OPTIONAL
        assert q1.options[1].note is waits.NotePolicy.NONE
        assert q1.options[2].note is waits.NotePolicy.NONE

        # While still failing, Recheck re-checks via merge_gate without launching coder.
        eng.reply(jid, w1.wait_id, {"answers": [{"choice": "wait"}]})
        w2 = eng.run(jid).pending_waits[0]
        assert w2.node == "ask_pr_decision" and gates == 2

        # Once green, Recheck enters merge_gate and surfaces planned Ready to Merge approval.
        gh_data = json.loads(gh_file.read_text(encoding="utf-8"))
        gh_data["checks"] = [{"name": "mar", "status": "COMPLETED", "conclusion": "SUCCESS"}]
        gh_file.write_text(json.dumps(gh_data), encoding="utf-8")
        eng.reply(jid, w2.wait_id, {"answers": [{"choice": "wait"}]})
        w3 = eng.run(jid).pending_waits[0]
        assert w3.node == "ask_pr_decision" and gates == 3
        assert w3.wait.badge == waits.WaitBadge(label="Ready to Merge", tone="ready")
        eng.reply(jid, w3.wait_id, {"answers": [{"choice": "merge"}]})
        assert eng.run(jid).phase == "completed" and gates == 3
        assert json.loads(gh_file.read_text(encoding="utf-8"))["state"] == "MERGED"

    # Pending readiness timeout routes to ask_ci_wait (0 coder turns, 0 gate turns, no Merge);
    # Keep waiting runs merge_gate once checks settle, without leaking WAIT into gate history.
    repo2 = _init_worktree(tmp_path, "pending-and-wait")
    head2 = _git(repo2, "rev-parse", "HEAD")
    gh_p = _install_fake_gh(
        tmp_path / "gh-pending",
        monkeypatch,
        {**_gh_pr_state(56, head2), "pending_views": 2},
    )
    gates2 = 0
    gate_contexts: list[str] = []

    def handler2(ctx: FakeTurnContext) -> None:
        nonlocal gates2
        if ctx.active_turn.expects_tool == "submit_pr_retrospective":
            _submit_retro(ctx)
            return
        assert ctx.active_turn.expects_tool == "submit_gate_decision"
        gates2 += 1
        ctx_line = next(
            line for line in ctx.prompt.splitlines() if "merge-context-a" in line
        ).strip()
        gate_contexts.append((ctx.workdir / ctx_line).read_text(encoding="utf-8"))
        ctx.call_tool("submit_gate_decision", {"decision": "merge", "reason": "ok"})

    with Engine(
        state_dir=tmp_path / "st-pending", agent_layer=_fake_al(handler2), workflows=_WORKFLOWS
    ) as eng2:
        cfg2 = {
            "allow_unattended_merge": False,
            "max_auto_resolutions": 0,
            "readiness_poll_seconds": 0.01,
            "readiness_timeout_seconds": 0.0,
        }
        jid2 = eng2.start(
            "ship", {"checkout": repo2, "difficulty": "low", "pr_number": 56, "config": cfg2}
        ).job_id
        wp = eng2.run(jid2).pending_waits[0]
        assert wp.node == "ask_ci_wait" and isinstance(wp.wait, waits.QuestionsWait) and gates2 == 0
        assert [o.id for o in wp.wait.questions[0].options] == ["wait", "fix", "stop"]
        assert wp.wait.questions[0].options[0].label == "Recheck PR status"
        assert wp.wait.questions[0].options[1].label == "Send back to the coding agent (1 turn)"
        assert wp.wait.context is not None and "merge gate" in wp.wait.context
        # Checks settle with no new comments: Keep waiting still enters merge_gate first.
        d = json.loads(gh_p.read_text(encoding="utf-8"))
        d["pending_views"] = 0
        gh_p.write_text(json.dumps(d), encoding="utf-8")
        eng2.reply(jid2, wp.wait_id, {"answers": [{"choice": "wait"}]})
        wp2 = eng2.run(jid2).pending_waits[0]
        assert wp2.node == "ask_pr_decision" and isinstance(wp2.wait, waits.QuestionsWait)
        assert gates2 == 1 and wp2.wait.questions[0].options[0].label == "Approve & merge PR"
        assert "Human PR Decision History" not in gate_contexts[0]
        # A brand-new comment before Merge voids snapshot certification and re-enters merge_gate.
        d["review_threads"] = [_gh_thread(_gh_tcomment(701, "new blocker"))]
        gh_p.write_text(json.dumps(d), encoding="utf-8")
        eng2.reply(jid2, wp2.wait_id, {"answers": [{"choice": "merge"}]})
        wp3 = eng2.run(jid2).pending_waits[0]
        assert wp3.node == "ask_pr_decision" and gates2 == 2
        # Confirming Merge on the updated snapshot (now containing thread-701) merges cleanly.
        eng2.reply(jid2, wp3.wait_id, {"answers": [{"choice": "merge"}]})
        assert eng2.run(jid2).phase == "completed" and gates2 == 2
        assert json.loads(gh_p.read_text(encoding="utf-8"))["state"] == "MERGED"

    # An un-gated MERGE decision cannot certify merge until a covered attempt has a verdict.
    ready_snap = PrReadiness(
        pr_number=58,
        title="t",
        url="https://github.com/o/r/pull/58",
        head_sha=head2,
        head_branch="feat",
        base_branch="main",
        ready=True,
    )
    ungated_state = ShipState(
        input=ShipInput(checkout=repo2, difficulty="low", pr_number=58),
        pr=PullRequest(number=58, attempts=(PrAttempt(head_sha=head2, readiness=ready_snap),)),
        pr_decisions=[
            PrDecisionRecord(
                revision=0,
                head_sha=head2,
                target=ready_snap.target,
                fix_round=0,
                action=PrDecisionAction.MERGE,
            )
        ],
    )
    assert not ungated_state.merge_certified_for_current_snapshot()
    gated_state = ungated_state.model_copy(
        update={
            "pr": PullRequest(
                number=58,
                attempts=(
                    PrAttempt(
                        head_sha=head2,
                        verdict=MergeGateDecision(decision="merge", reason="ok"),
                    ),
                    PrAttempt(head_sha=head2, readiness=ready_snap),
                ),
            ),
            "pr_decisions": [
                *ungated_state.pr_decisions,
                PrDecisionRecord(
                    revision=0,
                    head_sha=head2,
                    target=ready_snap.target,
                    fix_round=0,
                    action=PrDecisionAction.WAIT,
                ),
            ],
        }
    )
    assert gated_state.merge_certified_for_current_snapshot()

    # Planned approval (ready PR, no repair cause) requires a note when choosing Fix.
    repo3 = _init_worktree(tmp_path, "planned-fix-note")
    head3 = _git(repo3, "rev-parse", "HEAD")
    _install_fake_gh(tmp_path / "gh-planned", monkeypatch, _gh_pr_state(57, head3))
    with Engine(
        state_dir=tmp_path / "st-planned", agent_layer=_fake_al(handler2), workflows=_WORKFLOWS
    ) as eng3:
        jid3 = eng3.start(
            "ship",
            {
                "checkout": repo3,
                "difficulty": "low",
                "pr_number": 57,
                "config": {"allow_unattended_merge": False, "readiness_poll_seconds": 0.01},
            },
        ).job_id
        w_plan = eng3.run(jid3).pending_waits[0]
        assert w_plan.node == "ask_pr_decision" and isinstance(w_plan.wait, waits.QuestionsWait)
        assert w_plan.wait.is_escalation is False
        assert w_plan.wait.questions[0].options[0].label == "Approve & merge PR"
        assert w_plan.wait.questions[0].options[1].note is waits.NotePolicy.REQUIRED
        with pytest.raises(ValueError, match="note"):
            eng3.reply(jid3, w_plan.wait_id, {"answers": [{"choice": "fix"}]})


@pytest.mark.parametrize(
    ("collect", "mutation", "error"),
    [
        (False, "commit", "expected"),
        (False, "detach", "detached HEAD"),
        (False, "modified", "uncommitted"),
        (False, "merge", "Unfinished Git operation"),
        (True, "merge", "Unfinished Git operation"),
        (True, "default", "default branch"),
        (True, "busy", "Cannot restore review branch 'feat/task'"),
        (True, "different", "expected"),
        (True, "modified", "uncommitted"),
        (True, "staged", "uncommitted"),
        (True, "untracked", "uncommitted"),
        (True, "untracked+cache", "uncommitted"),
        (True, "modified+cache", "uncommitted"),
        (True, "different+cache", "expected"),
        (True, "busy+cache", "Cannot restore review branch 'feat/task'"),
        (True, "moved+cache", "no longer points"),
        (True, "other+cache", "expected 'feat/task'"),
        (True, "moved", "no longer points"),
        (True, "other", "expected 'feat/task'"),
    ],
)
def test_review_rejects_changed_checkout(
    tmp_path: Path, collect: bool, mutation: str, error: str
) -> None:
    mutation, _, cache = mutation.partition("+")
    repo = _init_worktree(tmp_path)
    head = _commit(repo, "file", "original", "review")
    state = CodeState(
        input=CodeInput(task="Review", checkout=repo),
        revisions=(
            CodeRevision(
                base_sha=_git(repo, "rev-parse", "HEAD^"), head_sha=head, review_branch="feat/task"
            ),
        ),
    )
    if (collect and mutation != "merge") or mutation == "detach":
        _git(repo, "switch", "--detach", "HEAD^" if mutation == "different" else "HEAD")
    if mutation == "commit":
        _commit(repo, "file", "new", "new")
    elif mutation == "busy":
        _git(repo, "worktree", "add", str(tmp_path / "busy"), "feat/task")
    elif mutation == "default":
        _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/feat/task")
    elif mutation == "merge":
        _git(repo, "switch", "-c", "empty")
        _git(repo, "commit", "--allow-empty", "-m", "empty")
        _git(repo, "switch", "-")
        _git(repo, "merge", "--no-commit", "--no-ff", "empty")
        assert not _git(repo, "status", "--porcelain")
    elif mutation == "moved":
        _git(repo, "branch", "-f", "feat/task", "HEAD^")
    elif mutation == "other":
        _git(repo, "switch", "-c", "other")
    elif mutation in ("modified", "staged", "untracked"):
        (repo / ("new" if mutation == "untracked" else "file")).write_text("changed")
        if mutation == "untracked":
            _git(repo, "config", "status.showUntrackedFiles", "no")
            assert not coding_github.dirty_status(repo)
        if mutation == "staged":
            _git(repo, "add", "file")
    if cache:
        (repo / "__pycache__").mkdir()
        (repo / "__pycache__/m.pyc").touch()
    step = review._step_collect_code_reviews if collect else review._step_dispatch_code_review
    before = _git(repo, "status", "--porcelain", "--branch")
    with pytest.raises(ValueError, match=error):
        step(state, Mock(), safe_worktree=True, allow_reviewer_fallback=False)
    assert _git(repo, "status", "--porcelain", "--branch") == before


def test_review_checkout_failure_requires_fresh_verdicts_on_resume(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path)
    restored = False
    caches = ("pkg/__pycache__/m.cpython-315.pyc", ".pytest_cache/v/cache/lastfailed", "old.pyo")

    def on_review(ctx: FakeTurnContext) -> None:
        for name in caches if restored else ("scratch",):
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).touch()
        ctx.call_tool("submit_code_review", {"summary": "fresh" if restored else "suspect"})

    al = _fake_al(_make_coding_handler(repo, overrides={"submit_code_review": on_review}))
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo)).job_id
        with pytest.raises(ValueError, match="uncommitted"):
            eng.run(jid)
        (repo / "scratch").unlink()
        restored = True
        eng.resume(jid)
        done = eng.run(jid)
        warnings = [e for e in eng.events(jid) if isinstance(e, events.JobWarningEvent)]
    assert done.phase == "completed"
    state = CodeState.model_validate(done.state)
    assert {r.summary for r in state.code_reviews} == {"suspect", "fresh"}
    assert {
        r.summary for r in state.code_reviews_for(state.revision, state.revisions[-1].head_sha)
    } == {"fresh"}
    # Python caches alone are removed with a warning; only "scratch" invalidated reviews.
    assert state.code_reviews_clean(head_sha=state.head) and len(state.review_invalidations) == 1
    [warning] = [w for w in warnings if w.code == "review_python_caches_removed"]
    assert all(name in warning.message for name in caches)
    assert not any((repo / n).exists() for n in ("pkg/__pycache__", ".pytest_cache", "old.pyo"))


def test_review_checkout_without_recorded_branch(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path)
    head = coding_github.head_sha(repo)
    assert coding_worktree.verify_review_checkout(repo, head, None) == (False, [])
    _git(repo, "switch", "--detach", head)
    (repo / "m.pyc").touch()
    with pytest.raises(ValueError, match="detached HEAD"):
        coding_worktree.verify_review_checkout(repo, head, None)
    assert coding_worktree.verify_review_checkout(repo, head, "feat/task") == (True, ["m.pyc"])
    assert _git(repo, "branch", "--show-current") == "feat/task" and not (repo / "m.pyc").exists()


def test_simplify_pass_threshold_and_behavior(tmp_path: Path) -> None:
    recorded: dict[str, list[str | None]] = {}

    def _run(
        name: str, *, lines: int, deleted: int = 0, review_lines: int = 0, simplify_edits: bool
    ) -> tuple[CodingWorkflowStats, int, str, str]:
        repo = _init_worktree(tmp_path, name, gitignore_path=None)
        if deleted:
            _commit(repo, "feat.py", "old\n" * deleted, "baseline")
        review_lock = threading.Lock()
        reviewed_heads: list[str] = []
        simplify_agents: list[AgentSpec] = []
        pre_simplify_head = ""
        rounds = 0

        def _on_commit(ctx: FakeTurnContext) -> None:
            nonlocal pre_simplify_head
            if ctx.active_turn.context["require_new_commit"]:
                body = "".join(f"x_{i} = {i}\n" for i in range(lines))
                pre_simplify_head = _commit(repo, "feat.py", body, "impl")
            else:
                simplify_agents.append(ctx.agent)
                if simplify_edits:
                    _commit(repo, "feat.py", "x = 1\n", "simplify")
            assert not ctx.call_tool("check_done", {}).is_error

        def _on_review(ctx: FakeTurnContext) -> None:
            nonlocal rounds
            with review_lock:
                reviewed_heads.append(_git(repo, "rev-parse", "HEAD"))
                if name == "noop" and len(reviewed_heads) == 1:
                    _git(repo, "switch", "--detach", "HEAD")
            if review_lines and rounds == 0:
                rounds += 1
                ctx.call_tool(
                    "submit_code_review",
                    {"summary": "expand", "blocking_findings": ["add more"]},
                )
            else:
                ctx.call_tool("submit_code_review", {"summary": "clean"})

        def _on_addr(ctx: FakeTurnContext) -> None:
            nonlocal pre_simplify_head
            extra = "".join(f"y_{i} = {i}\n" for i in range(review_lines))
            pre_simplify_head = _commit(repo, "extra.py", extra, "addr")
            assert not ctx.call_tool("submit_review_response", _fix_all(ctx)).is_error

        al = _fake_al(
            _make_coding_handler(
                repo,
                overrides={
                    "commit": _on_commit,
                    "submit_code_review": _on_review,
                    "submit_review_response": _on_addr,
                },
            )
        )
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=_WORKFLOWS) as eng:
            jid = eng.start("code", _base_input(repo)).job_id
            st = eng.run(jid)
            assert st.phase == "completed" and st.state is not None
            if name == "noop":
                assert _git(repo, "branch", "--show-current") == "feat/task"
                assert any(
                    isinstance(e, events.JobWarningEvent) and e.code == "review_worktree_reattached"
                    for e in eng.events(jid)
                )
            state_dict = cast(dict[str, Any], st.state)
            final_head = state_dict["revisions"][0]["head_sha"]
            assert state_dict["revisions"][0]["pre_simplify_sha"] == pre_simplify_head
            assert reviewed_heads and reviewed_heads[-1] == pre_simplify_head
            assigned = AgentSpec.model_validate(state_dict["assignment"]["simplifier"])
            assert assigned in (AgentProfiles().fable_high, AgentProfiles().astra_high)
            assert all(a == assigned for a in simplify_agents)
            stats = CodingWorkflowStats.model_validate(eng.stats()[0].workflow_stats)
            assert stats.simplifier_model == assigned.model
            d = _node_summaries(eng, jid)
            recorded[name] = [s.summary for s in (*d["simplify_gate"], *d.get("simplify_pass", []))]
            return stats, len(simplify_agents), pre_simplify_head, final_head

    # Deletions do not count toward the threshold.
    small, small_calls, small_pre, small_final = _run(
        "small", lines=50, deleted=120, simplify_edits=False
    )
    assert small_calls == 0 and small_final == small_pre and small.post_simplify_diff is None
    assert small.pre_simplify_diff == small.final_diff == DiffStats(files=1, added=50, deleted=120)
    assert small.commit_count == 1

    # > 50 added lines runs simplify_pass after Stage 1 review.
    noop, noop_calls, noop_pre, noop_final = _run("noop", lines=51, simplify_edits=False)
    assert noop_calls == 1 and noop_final == noop_pre
    assert noop.post_simplify_diff == noop.pre_simplify_diff

    # Combined implement (30) + address_review (30) > 50 triggers simplify_pass after review
    trim, trim_calls, trim_pre, trim_final = _run(
        "trim", lines=30, review_lines=30, simplify_edits=True
    )
    assert trim_calls == 1 and trim_final != trim_pre
    assert trim.pre_simplify_diff == DiffStats(files=2, added=60, deleted=0)
    assert trim.post_simplify_diff == trim.final_diff == DiffStats(files=2, added=31, deleted=0)
    assert (trim.commit_count, trim.stage1_review_rounds) == (3, 2)
    assert (trim.stage1_findings.blocking, trim.stage1_findings.fixed) == (1, 1)
    assert recorded == {
        "small": ["`1 file, +50 / -120` (50 added vs >50) · skipped"],
        "noop": ["`1 file, +51 / -0` (51 added vs >50) · → simplify", "unchanged"],
        "trim": [
            "`2 files, +60 / -0` (60 added vs >50) · → simplify",
            "`1 file, +1 / -30`",
        ],
    }


def test_unstable_readiness_ignores_failing_non_required_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, "unstable-checks")
    sha = _git(repo, "rev-parse", "HEAD")
    rest_checks = [
        {"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"},
        {"name": "cli-upgrades-push", "status": "COMPLETED", "conclusion": "FAILURE"},
    ]

    # 1. UNSTABLE with passing required check and failing non-required check -> ready + mergeable.
    _install_fake_gh(
        tmp_path / "gh-ok",
        monkeypatch,
        _gh_pr_state(
            21,
            sha,
            mergeStateStatus="UNSTABLE",
            checks=rest_checks,
            required_checks=[{"name": "ci", "state": "SUCCESS", "bucket": "pass"}],
        ),
    )
    ok = pr_readiness(repo, sha, pr_number=21)
    assert ok.ready is True and ok.pending is False and ok.reasons == ()
    merged = merge_pr_exact_head(
        repo,
        expected=ok,
        merge_method="squash",
        expected_comment_keys=frozenset(),
        excluded_reply_ids={},
    )
    assert isinstance(merged, MergeResult) and merged.status == "merged"

    # 2. Failing non-required check + still-running check -> stays pending instead of failing early.
    _install_fake_gh(
        tmp_path / "gh-pend",
        monkeypatch,
        _gh_pr_state(
            22,
            sha,
            mergeStateStatus="UNSTABLE",
            pending_merge_state="UNSTABLE",
            pending_views=2,
            pending_checks=[*rest_checks, {"name": "mar", "status": "IN_PROGRESS"}],
            checks=rest_checks,
            required_checks=[{"name": "ci", "state": "SUCCESS", "bucket": "pass"}],
        ),
    )
    pend = pr_readiness(repo, sha, pr_number=22)
    assert pend.ready is False and pend.pending is True
    assert "check 'cli-upgrades-push' concluded FAILURE" in pend.reasons
    assert "check 'mar' is IN_PROGRESS" in pend.reasons
    settled = wait_for_readiness(repo, head=sha, pr_number=22, poll_seconds=0.01, timeout_seconds=1)
    assert settled.ready is True and settled.pending is False

    # 3. Fails closed when no required checks exist or a required check failed.
    for tag, expected_substr, extra in (
        ("no-req", "mergeStateStatus is UNSTABLE", {}),
        (
            "nonzero-json",
            "mergeStateStatus is UNSTABLE",
            {"checks_exit": 8, "required_checks": [{"name": "HTTP 502 regression"}]},
        ),
        ("empty-req", "mergeStateStatus is UNSTABLE", {"required_checks": []}),
        (
            "req-fail",
            "check 'ci' concluded FAILURE",
            {"required_checks": [{"name": "ci", "state": "FAILURE", "bucket": "fail"}]},
        ),
        ("closed-unknown", "state is CLOSED", {"state": "CLOSED", "mergeStateStatus": "UNKNOWN"}),
    ):
        _install_fake_gh(
            tmp_path / f"gh-{tag}",
            monkeypatch,
            _gh_pr_state(
                23, sha, **{"mergeStateStatus": "UNSTABLE", "checks": rest_checks, **extra}
            ),
        )
        res = pr_readiness(repo, sha, pr_number=23)
        assert res.ready is False and res.pending is False
        assert any(expected_substr in r for r in res.reasons)


@pytest.mark.parametrize(
    ("command", "failure", "retries"),
    [
        ("gh", "HTTP 502", True),
        ("gh", "HTTP 429", True),
        ("gh", "API rate limit exceeded (HTTP 403)", True),
        *[("gh", f"HTTP {code}", False) for code in (400, 401, 403, 404, 422)],
        ("gh", FileNotFoundError(), False),
        (
            "ls-remote",
            "ssh: Could not resolve hostname github.com: Name or service not known",
            True,
        ),
        ("fetch", subprocess.TimeoutExpired("git", 60), True),
        ("rev-parse", subprocess.TimeoutExpired("git", 60), False),
    ],
)
def test_external_command_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    failure: str | Exception,
    retries: bool,
) -> None:
    sleeps: list[float] = []
    ready = _gh_pr_state(1, "abc", isDraft=False, mergeStateStatus="CLEAN")

    def run(args: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if sleeps:
            return subprocess.CompletedProcess(args, 0, json.dumps(ready), "")
        if isinstance(failure, Exception):
            raise failure
        return subprocess.CompletedProcess(args, 1, "", failure)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda delay, _stop: sleeps.append(delay))
    operation = (
        partial(pr_readiness, tmp_path, "abc", 1)
        if command == "gh"
        else partial(run_git, tmp_path, command, "origin")
    )
    if retries:
        operation()
    else:
        with pytest.raises(GitHubError):
            operation()
    assert sleeps == ([5] if retries else [])


def test_readiness_retries_use_remaining_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    timeouts: list[float] = []
    clock = SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleeps.append)

    def fail(
        args: list[str], *, timeout: float, **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        timeouts.append(timeout)
        return subprocess.CompletedProcess(args, 1, "", "HTTP 503")

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(_retry, "time", clock)
    monkeypatch.setattr(coding_github, "time", clock)
    with pytest.raises(GitHubError, match="HTTP 503"):
        wait_for_readiness(tmp_path, head="abc", poll_seconds=1, timeout_seconds=6)
    assert timeouts == [6, 1] and sleeps == [5, 1]


def test_jobless_replies_are_separate_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_gh(tmp_path / "gh", monkeypatch, _gh_pr_state(7, "abc"))
    comment = PrComment(
        kind="comment",
        github_id=12,
        body="Feedback",
        author="alice",
        updated_at="2026-01-01T00:00:00Z",
        url="",
        required=False,
    )
    first = post_pr_comment_reply(tmp_path, 7, comment, "Thanks")
    assert post_pr_comment_reply(tmp_path, 7, comment, "Thanks") != first


@pytest.mark.parametrize("cancel", [False, True])
def test_external_backoff(monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    sleeps: list[float] = []

    def fail() -> None:
        raise _retry.TransientExternalError("service offline")

    def check_stop() -> None:
        if cancel and sleeps:
            raise InterruptedError("paused")

    monkeypatch.setattr(
        _retry, "time", SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleeps.append)
    )
    with pytest.raises(InterruptedError if cancel else _retry.TransientExternalError):
        _retry.retry_external(
            "test request",
            fail,
            attempts=5,
            initial_delay=5,
            max_delay=12,
            check_stop=check_stop if cancel else None,
        )
    assert sleeps == ([0.2] if cancel else [5, 10, 12, 12])


@pytest.mark.parametrize(
    ("code", "changes", "status", "attempts"),
    [
        (502, {}, "merged", 2),
        (502, {"state": "MERGED"}, "merged", 1),
        (502, {"state": "MERGED", "gh_error_once": "HTTP 503"}, "merged", 1),
        (422, {"state": "MERGED"}, "merged", 1),
        (422, {"headRefOid": "def"}, "readiness_changed", 1),
        (422, {}, None, 1),
        (422, {"gh_error": "HTTP 502"}, None, 1),
        (422, {"mergeStateStatus": "UNSTABLE", "checks_error": "HTTP 502"}, None, 1),
    ],
)
def test_merge_reconciles_failed_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    changes: dict[str, str],
    status: str | None,
    attempts: int,
) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    gh_file = _install_fake_gh(
        tmp_path / "gh", monkeypatch, _gh_pr_state(7, sha, merge_failure=(code, changes))
    )
    sleeps: list[float] = []
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda delay, _stop: sleeps.append(delay))
    merge = partial(
        merge_pr_exact_head,
        repo,
        expected=pr_readiness(repo, sha, 7),
        expected_comment_keys=frozenset(),
        excluded_reply_ids={},
    )
    if status is None:
        with pytest.raises(GitHubError, match="HTTP 422"):
            merge()
    else:
        result = merge()
        if status == "readiness_changed":
            assert isinstance(result, PrReadiness) and result.head_sha == "def"
        else:
            assert (
                isinstance(result, MergeResult)
                and result.status == status
                and result.head_sha == sha
            )
    assert json.loads(gh_file.read_text())["merge_attempts"] == attempts
    expected_sleeps = [5] if code == 502 else []
    if "gh_error_once" in changes:
        expected_sleeps.append(10)
    assert sleeps == expected_sleeps


def test_merge_pr_exact_head_auto_detects_allowed_merge_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    cases: tuple[tuple[MergeMethodPreference, int], ...] = (("auto", 1), ("merge", 0))
    for method, views in cases:
        state = {**_gh_pr_state(7, sha), "squashMergeAllowed": False, "rebaseMergeAllowed": False}
        gh = _install_fake_gh(tmp_path / f"gh-{method}", monkeypatch, state)
        res = merge_pr_exact_head(
            repo,
            expected=pr_readiness(repo, sha, 7),
            merge_method=method,
            expected_comment_keys=frozenset(),
            excluded_reply_ids={},
        )
        saved = json.loads(gh.read_text(encoding="utf-8"))
        assert (
            isinstance(res, MergeResult)
            and res.status == "merged"
            and saved["merge_method"] == "--merge"
        )
        assert saved.get("repo_views", 0) == views


def test_pr_decision_open_comments_render_structured_links(tmp_path: Path) -> None:
    from castle_steward_coding.waits import ask_pr_decision

    c = PrComment(
        kind="thread",
        github_id=1,
        updated_at="2026T00Z",
        author="bot",
        url="https://example.test/t/1",
        body="**Codex (primary)**\n\n### Title",
        required=True,
        location="a.py:9",
    )
    r = PrReadiness(
        pr_number=9,
        title="Fix",
        url="https://x/9",
        head_sha="a" * 40,
        head_branch="f",
        base_branch="main",
        ready=True,
    )
    pr = PullRequest(number=9, attempts=(PrAttempt(head_sha="a" * 40, readiness=r),))
    state = ShipState(input=ShipInput(checkout=tmp_path, difficulty="low"), pr=pr, pr_comments=(c,))
    w = ask_pr_decision(state)
    detail_map = {d.label: d.body for d in w.details}
    assert w.is_escalation is True
    assert "Open comment (1)" in detail_map
    body = detail_map["Open comment (1)"]
    assert "https://example.test/t/1" in body and "a.py:9" in body and "Codex" not in body


def test_coding_diff_prefers_full_pr_range_on_ship_and_falls_back_to_working_tree(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from castle_steward_coding.waits import ask_pr_decision
    from castle_steward_coding.workflows import coding_diff

    upstream = _init_repo(tmp_path, checkout_branch=None)
    repo, worktree = tmp_path / "clone", tmp_path / "feature"
    _git(tmp_path, "clone", str(upstream), str(repo))
    tracked = _commit(upstream, "merged", "merged", "Already merged")
    _git(repo, "fetch", "origin")  # Local main stays behind origin/main.
    _git(repo, "worktree", "add", "-b", "feat/task", str(worktree), "origin/main")
    pushed = _commit(worktree, "feature", "one", "PR change")
    local = _commit(worktree, "feature", "two", "Local follow-up")
    live = _commit(upstream, "later", "later", "Main advanced")
    gh = _install_fake_gh(
        tmp_path / "gh", monkeypatch, _gh_pr_state(9, pushed, baseRefOid=live.upper())
    )
    refs = _git(repo, "show-ref")
    readiness = pr_readiness(worktree, pushed, 9)
    assert _git(repo, "cat-file", "-t", live) == "commit"
    assert _git(repo, "show-ref") == refs

    # The server cannot supply this object. Readiness and local diffs still work.
    gh.write_text(json.dumps(_gh_pr_state(9, pushed, baseRefOid="f" * 40)))
    unavailable = pr_readiness(worktree, pushed, 9)
    assert unavailable.ready and unavailable.base_sha == "f" * 40
    assert "Could not prefetch diff base" in caplog.text
    caplog.clear()
    gh.write_text(json.dumps(_gh_pr_state(9, pushed, baseRefOid="f" * 40, state="MERGED")))
    assert isinstance(coding_github.merge_readiness(worktree, unavailable), MergeResult)
    assert "Could not prefetch diff base" not in caplog.text

    for snapshot, expected in [(readiness, live), (unavailable, tracked)]:
        attempt = PrAttempt(
            head_sha=pushed,
            readiness=snapshot,
            verdict=MergeGateDecision(decision="merge", reason="Ready."),
        )
        state = ShipState(
            input=ShipInput(checkout=worktree, difficulty="low"),
            revisions=(CodeRevision(base_sha=tracked, head_sha=local),),
            pr=PullRequest(number=9, attempts=(attempt,)),
        )
        assert coding_diff(state) == waits.CommitDiff(
            repo=worktree,
            base=expected,
            head=local,
            merge_base=True,
            label=f"Diff {expected[:12]}..{local[:12]}",
        )
        assert any(s.label == "1 commit" for s in ask_pr_decision(state).stats)

    def code_state(**fields: Any) -> CodeState:
        return CodeState(input=CodeInput(checkout=tmp_path, task="t"), **fields)

    revs = (CodeRevision(base_sha=tracked, head_sha=pushed),)
    commit_diff = waits.CommitDiff(
        repo=tmp_path, base=tracked, head=pushed, label=f"Diff {tracked[:12]}..{pushed[:12]}"
    )
    assert coding_diff(code_state(worktree=tmp_path, revisions=revs)) == commit_diff
    assert coding_diff(code_state(worktree=tmp_path)) == waits.WorkingTreeDiff(
        repo=tmp_path, label="Working tree diff"
    )
    assert coding_diff(code_state()) is None  # No worktree prepared yet.
    # After cleanup removed the worktree, commits stay viewable from the input checkout.
    gone = {"worktree": tmp_path / "deleted-wt", "worktree_created": True}
    assert coding_diff(code_state(**gone, revisions=revs)) == commit_diff
    assert coding_diff(code_state(**gone)) is None


def test_ask_human_code_review_diff_scope_labels_and_alternate(tmp_path: Path) -> None:
    from castle_steward_coding.models import HumanCodeReview
    from castle_steward_coding.waits import ask_human_code_review

    base, h1, h2 = "a" * 40, "b" * 40, "c" * 40
    # Round 1: single Full Diff, no alternate.
    s1 = CodeState(
        input=CodeInput(checkout=tmp_path, task="t"),
        worktree=tmp_path,
        revisions=(CodeRevision(base_sha=base, head_sha=h1),),
    )
    w1 = ask_human_code_review(s1)
    assert w1.diff == waits.CommitDiff(repo=tmp_path, base=base, head=h1, label="Full Diff")
    assert w1.alternate_diff is None

    # Round 2 with new commits: Since Last Round primary + Full Diff alternate.
    prior = HumanCodeReview(head_sha=h1, reply=waits.CodeReviewReply(approved=False, summary="fix"))
    s2 = s1.model_copy(
        update={
            "revision": 2,
            "revisions": (*s1.revisions, CodeRevision(base_sha=h1, head_sha=h2)),
            "human_code_reviews": (prior,),
        }
    )
    w2 = ask_human_code_review(s2)
    assert w2.diff == waits.CommitDiff(repo=tmp_path, base=h1, head=h2, label="Since Last Round")
    assert w2.alternate_diff == waits.CommitDiff(
        repo=tmp_path, base=base, head=h2, label="Full Diff"
    )

    # Round 2 with no new commits (or prior head == full_base): falls back to single Full Diff.
    for state in (
        s1.model_copy(update={"human_code_reviews": (prior,)}),
        s2.model_copy(
            update={"human_code_reviews": (prior.model_copy(update={"head_sha": base}),)}
        ),
    ):
        w = ask_human_code_review(state)
        assert w.diff.label == "Full Diff" and w.alternate_diff is None


@pytest.mark.parametrize(
    ("crash_after_add", "options"), [(False, {}), (True, {"base_branch": "release/staging"})]
)
def test_worktree_creation_from_dirty_main_and_merge_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_after_add: bool, options: dict[str, str]
) -> None:
    repo, origin = _init_repo_with_origin(tmp_path, "main-dirty")
    pusher = tmp_path / "pusher"
    _git(tmp_path, "clone", str(origin), str(pusher))
    origin_head = _commit(pusher, "upstream.txt", "from-origin\n", "upstream")
    target = options.get("base_branch", "main")
    _git(pusher, "push", "origin", f"HEAD:refs/heads/{target}")

    local_main_sha = _git(repo, "rev-parse", "HEAD")
    wip = {"README.md": "dirty wip\n", ".gitignore": "# no ignore\n", "wip.txt": "untracked\n"}
    for name, content in wip.items():
        (repo / name).write_text(content, encoding="utf-8")

    expected_wt = (repo / ".agent-layer/worktrees/feat-engine-owned-worktrees").resolve()
    pr = _gh_pr_state(41, headRefName="feat/engine-owned-worktrees", baseRefName=target)
    gh_file = _install_fake_gh(tmp_path / "gh-wt", monkeypatch, pr)
    base = _make_coding_handler(repo, gh_file=gh_file, branch_name="feat/engine-owned-worktrees")
    seen_workdirs: list[tuple[str, Path]] = []
    run_git = coding_worktree.run_git

    def interrupted_add(
        checkout: Path, *args: str, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        if args[:2] == ("worktree", "add"):
            if crash_after_add:
                run_git(checkout, *args, check=check)
            raise RuntimeError("interrupted worktree creation")
        return run_git(checkout, *args, check=check)

    def handler(ctx: FakeTurnContext) -> Any:
        key = ctx.active_turn.expects_tool or ctx.active_turn.expects_check or ""
        seen_workdirs.append((key, ctx.workdir))
        if key == "submit_assessment" and "base_branch" in options:
            assert target in ctx.prompt
            assert ctx.call_tool(key, {**_ASSESS_LOW, "branch_name": target}).is_error
        if key == "pr" and "base_branch" in options:
            assert f"--base {target}" in ctx.prompt
        if key == "commit":
            assert al.synced_workdirs == [expected_wt]
            assert ctx.active_turn.context["safe_worktree"] is True
            assert (ctx.workdir / "upstream.txt").read_text(encoding="utf-8") == "from-origin\n"
            assert not (ctx.workdir / "wip.txt").exists()
        return base(ctx)

    al = _fake_al(handler)
    inspections = Mock(wraps=al.inspect_config)
    monkeypatch.setattr(al, "inspect_config", inspections)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        cfg = {"allow_unattended_merge": True, "require_human_code_review": True}
        jid = eng.start("code-and-ship", _base_input(repo, config=cfg, **options)).job_id
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="interrupted"):
            patch.setattr(coding_worktree, "run_git", interrupted_add)
            eng.run(jid)
        assert eng.store.get_job(jid).lock_path == str(expected_wt)
        assert expected_wt.exists() is crash_after_add

        trust = ReadinessOption(ready=False, reason="worktree home")
        with (
            monkeypatch.context() as patch,
            pytest.raises(ValueError, match="worktree home") as exc,
        ):
            patch.setattr(al, "discovery", fake_options(_AGENTS_WITH_SKILLS, codex_trust=trust))
            eng.run(jid)
        assert str(expected_wt) in str(exc.value) and len(seen_workdirs) == 1
        paused = eng.run(jid)
        inspections.assert_called_with(expected_wt)
        assert paused.phase == "waiting" and paused.target_path == str(expected_wt)
        assert list(expected_wt.parent.iterdir()) == [expected_wt]
        assert isinstance(paused.diff, waits.CommitDiff) and paused.diff.repo == expected_wt
        assert _git(expected_wt, "rev-parse", "HEAD~1") == origin_head
        assert _git(expected_wt, "symbolic-ref", "--short", "HEAD") == "feat/engine-owned-worktrees"

        eng.reply(jid, paused.pending_waits[0].wait_id, {"approved": True})
        done = eng.run(jid)
        assert done.phase == "completed" and not expected_wt.exists()
        assert _git(repo, "branch", "--list", "feat/engine-owned-worktrees") == ""
        post_diff = eng.resolve_job_diff(jid)
        assert isinstance(post_diff, waits.CommitDiff) and post_diff.repo == repo.resolve()

    assert seen_workdirs[0] == ("submit_assessment", repo.resolve())
    assert all(wd == expected_wt for _, wd in seen_workdirs[1:])
    assert _git(repo, "rev-parse", "HEAD") == local_main_sha
    assert {name: (repo / name).read_text(encoding="utf-8") for name in wip} == wip


@pytest.mark.parametrize("failure", ["locked", "prunable", "inspection-error"])
def test_worktree_retry_checks_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from uuid import uuid4

    repo, _ = _init_repo_with_origin(tmp_path, "retry")
    claims: list[Path] = []
    jid = uuid4()
    create_worktree = partial(
        coding_worktree.create_linked_worktree,
        repo,
        branch_name="feat/retry",
        job_id=jid,
        claim_path=claims.append,
        claimed_path=lambda: claims[-1] if claims else None,
        check_stop=lambda: None,
    )
    claimed = create_worktree()
    if failure == "inspection-error":
        run_git = coding_worktree.run_git

        def fail_inspection(
            checkout: Path, *args: str, check: bool = True
        ) -> subprocess.CompletedProcess[str]:
            if checkout == claimed and args[:2] == ("worktree", "list"):
                raise GitHubError("git worktree list timed out")
            return run_git(checkout, *args, check=check)

        monkeypatch.setattr(coding_worktree, "run_git", fail_inspection)
        with pytest.raises(GitHubError, match="timed out"):
            create_worktree()
        assert claims == [claimed] and list(claimed.parent.iterdir()) == [claimed]
        return

    if failure == "locked":
        _git(repo, "worktree", "lock", "--reason", "initializing", str(claimed))
    else:
        git_dir = Path(_git(claimed, "rev-parse", "--absolute-git-dir"))
        (git_dir / "gitdir").write_text(f"{claimed}/missing/../.git\n", encoding="utf-8")
    fallback = claimed.with_name(f"{claimed.name}-{jid.hex[:8]}")
    assert create_worktree() == fallback
    assert claims == [claimed, fallback]


def test_worktree_collisions_and_branch_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uuid import uuid4

    for ok in ("fix/worktree-gitignore-coverage", "chore/cli"):
        assert TaskAssessment(difficulty="low", rationale="ok", branch_name=ok).branch_name == ok
    for bad in ("main", "Feat/Upper", "feat/a..b", "feat/a/b", "feat/" + "a" * 60):
        with pytest.raises(ValidationError):
            TaskAssessment(difficulty="low", rationale="ok", branch_name=bad)

    repo, origin = _init_repo_with_origin(tmp_path, "col")
    noop = lambda *_a: None  # noqa: E731
    create_worktree = partial(
        coding_worktree.create_linked_worktree, claim_path=noop, claimed_path=noop, check_stop=noop
    )
    for bad in ("-dev", " dev", "dev\n", "a..b", "a.lock", "a//b", "HEAD", "a\0b"):
        with pytest.raises(ValidationError, match="base_branch"):
            CodeInput(task="t", checkout=repo, base_branch=bad)
    _git(
        repo,
        "push",
        str(origin),
        "HEAD:refs/tags/refs/heads/missing",
        "HEAD:refs/heads/nested/refs/heads/missing",
    )
    with pytest.raises(GitHubError, match=r"missing.*origin"):
        create_worktree(repo, branch_name="feat/a", base_branch="missing", job_id=uuid4())
    with pytest.raises(ValueError, match="base_branch"):
        create_worktree(repo, branch_name="feat/a", base_branch="feat/a", job_id=uuid4())
    with monkeypatch.context() as patch:
        patch.setenv("PATH", str(tmp_path))
        with pytest.raises(ValidationError, match="Cannot validate base_branch"):
            CodeInput(task="t", checkout=repo, base_branch="git-unavailable")
    # 1) local branch collision, 2) directory collision, 3) origin branch collision
    _git(repo, "branch", "fix/local")
    (repo / ".agent-layer/worktrees/fix-dir").mkdir(parents=True)
    _git(repo, "push", str(origin), "HEAD:refs/heads/fix/remote")
    for branch in ("fix/local", "fix/dir", "fix/remote"):
        jid = uuid4()
        wt = create_worktree(repo, branch_name=branch, job_id=jid)
        assert wt.name == f"{branch.replace('/', '-')}-{jid.hex[:8]}"
        assert _git(wt, "symbolic-ref", "--short", "HEAD") == f"{branch}-{jid.hex[:8]}"

    # Default-branch linked worktree creates a sibling under primary root, not nested.
    dev_repo, _ = _init_repo_with_origin(tmp_path, "dev", default_branch="develop")
    _git(dev_repo, "checkout", "--detach", "HEAD")
    wt_dev = tmp_path / "wt-dev"
    _git(dev_repo, "worktree", "add", str(wt_dev), "develop")
    assert coding_worktree.should_create_worktree(wt_dev) is True
    sib = create_worktree(wt_dev, branch_name="feat/from-dev", job_id=uuid4())
    assert sib == (dev_repo / ".agent-layer/worktrees/feat-from-dev").resolve()
    assert not (wt_dev / ".agent-layer/worktrees").exists()

    no_origin = _init_repo(tmp_path, "no-origin", checkout_branch=None)
    with pytest.raises(GitHubError, match="no 'origin' remote"):
        create_worktree(no_origin, branch_name="feat/x", job_id=uuid4())


def test_worktree_releases_repo_lock_during_remote_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uuid import uuid4

    repo, _ = _init_repo_with_origin(tmp_path, "retry-fetch")
    real_run = subprocess.run
    fetches = 0

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal fetches
        if args[0] == "git" and args[3:4] == ["fetch"]:
            fetches += 1
            if fetches == 1:
                return subprocess.CompletedProcess(args, 1, "", "connection reset by peer")
        return real_run(args, **kwargs)

    def take_lock(_delay: float, _stop: Callable[[], None] | None) -> None:
        fd = os.open(repo, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _git(repo, "branch", "feat/retrying")
        finally:
            os.close(fd)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(_retry, "interruptible_sleep", take_lock)
    job_id = uuid4()
    result = coding_worktree.create_linked_worktree(
        repo,
        branch_name="feat/retrying",
        job_id=job_id,
        claim_path=lambda _: None,
        claimed_path=lambda: None,
        check_stop=lambda: None,
    )
    assert result.name == f"feat-retrying-{job_id.hex[:8]}" and fetches == 2


def test_concurrent_jobs_share_repo_root_and_lock_effective_worktrees(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    repo, _ = _init_repo_with_origin(tmp_path, "concurrent-repo")
    barrier = threading.Barrier(2, timeout=10.0)
    base = _make_coding_handler(repo, branch_name="feat/same-slug")

    def parallel_handler(ctx: FakeTurnContext) -> Any:
        res = base(ctx)
        if ctx.active_turn.expects_tool == "submit_assessment":
            barrier.wait()
        return res

    with Engine(
        state_dir=tmp_path / "st-conc", agent_layer=_fake_al(parallel_handler), workflows=_WORKFLOWS
    ) as eng:
        cfg = {"require_human_code_review": True}
        j1 = eng.start("code", _base_input(repo, config=cfg)).job_id
        j2 = eng.start("code", _base_input(repo, config=cfg)).job_id
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1, f2 = pool.submit(eng.run, j1), pool.submit(eng.run, j2)
            st1, st2 = f1.result(), f2.result()
        assert st1.phase == "waiting" and st2.phase == "waiting"
        assert st1.target_path and st2.target_path and st1.target_path != st2.target_path
        wt1 = Path(st1.target_path)

        reused = _init_worktree(tmp_path, "shared-wt", branch="feat/shared")
        ja = eng.start("code", _base_input(reused)).job_id
        for target, owner in ((wt1, j1), (reused, ja)):
            with pytest.raises(JobStateError, match=str(owner)):
                eng.start("ship", {"checkout": target, "difficulty": "low"})
        eng.abandon(j1)  # Releases lock while keeping the worktree directory intact.
        assert wt1.is_dir()
        assert eng.inspect(eng.start("code", _base_input(wt1)).job_id).target_path == str(wt1)


def test_worktree_safety_guards_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from castle_steward_coding.roles import CODER

    al_none = _fake_al(
        lambda _c: pytest.fail("agent must not run"),
        quota=lambda _wd: pytest.fail("invalid checkout must fail before quota lookup"),
    )
    primary = _init_repo(tmp_path, "primary-feat", checkout_branch="feat/local")
    wt = _init_worktree(tmp_path, "wt-guard", branch="feat/late")
    main_wt = tmp_path / "wt-guard-main"
    _git(main_wt, "checkout", "--detach", "HEAD")
    head = _commit(wt, "late.py", "v = 1\n", "late")
    _git(wt, "tag", "main")  # colliding tag must not fool symbolic-ref

    with Engine(state_dir=tmp_path / "st-bad", agent_layer=al_none, workflows=_WORKFLOWS) as eng:
        with pytest.raises(ValueError, match="primary repository checkout"):
            eng.run(eng.start("ship", {"checkout": primary, "difficulty": "low"}).job_id)
        with pytest.raises(ValueError, match="base_branch requires a new worktree"):
            eng.run(eng.start("code", _base_input(wt, base_branch="dev")).job_id)
        with pytest.raises(ValidationError, match="base_branch"):
            CODER.checks["pr"]({"checkout": str(wt), "expected_head": head, "base_branch": " dev"})
        with pytest.raises(ValueError, match="base_branch 'feat/late'"):
            CODER.checks["pr"](
                {"checkout": str(wt), "expected_head": head, "base_branch": "feat/late"}
            )
        _git(wt, "checkout", "main")
        with pytest.raises(ValueError, match="default branch 'main'"):
            eng.run(eng.start("ship", {"checkout": wt, "difficulty": "low"}).job_id)
        _git(wt, "checkout", "--detach", "HEAD")
        with pytest.raises(ValueError, match="detached HEAD"):
            eng.run(eng.start("code", _base_input(wt)).job_id)
    assert al_none.calls == []

    sha = _git(primary, "rev-parse", "HEAD")
    commit_ctx: dict[str, Any] = {
        "checkout": str(primary),
        "baseline": sha,
        "require_new_commit": False,
    }
    with pytest.raises(ValidationError, match="safe_worktree"):
        CODER.checks["commit"](commit_ctx)
    with pytest.raises(ValueError, match="primary repository checkout"):
        CODER.checks["commit"]({**commit_ctx, "safe_worktree": True})
    with pytest.raises(ValueError, match="primary repository checkout"):
        CODER.checks["pr"]({"checkout": str(primary), "expected_head": sha})

    _install_fake_gh(
        tmp_path / "gh-clean",
        monkeypatch,
        _gh_pr_state(91, head, state="MERGED", headRefName="feat/late"),
    )
    with pytest.raises(ValueError, match="primary repository checkout"):
        coding_worktree.cleanup_merged_branch(primary, 91)
    for git_args, exc_type, pat in (
        (("checkout", "main"), ValueError, "default branch 'main'"),
        (("checkout", "-b", "feat/unrelated"), GitHubError, "expected branch 'feat/late'"),
        (("checkout", "--detach", "feat/late"), GitHubError, "expected branch 'feat/late'"),
    ):
        _git(wt, *git_args)
        with pytest.raises(exc_type, match=pat):
            coding_worktree.cleanup_merged_branch(wt, 91, created_from=main_wt)
    assert coding_worktree.cleanup_merged_branch(wt, 91) == "feat/late"
    assert wt.is_dir() and _git(wt, "branch", "--list", "feat/late") == ""

    _git(main_wt, "branch", "feat/late", head)
    missing = main_wt / ".agent-layer/worktrees/feat-late"
    assert coding_worktree.cleanup_merged_branch(missing, 91, created_from=main_wt) == "feat/late"
    assert _git(main_wt, "branch", "--list", "feat/late") == ""


def _manual_setup_payload(**overrides: Any) -> dict[str, Any]:
    return {
        "assessment": {
            "difficulty": "medium",
            "rationale": "Scoped to two modules.",
            "branch_name": "feat/manual-job",
        },
        "orchestrator": {"agent": "claude", "model": "opus", "reasoning_effort": "high"},
        "coder": {"agent": "codex", "model": "gpt-6.3-astra", "reasoning_effort": "high"},
        "reviewers": [
            {"agent": "antigravity", "model": "gemini-4-neon-high"},
            {"agent": "muse", "model": "muse-wonder-1.0", "reasoning_effort": "high"},
        ],
        "simplifier": None,
        **overrides,
    }


def test_manual_setup_input_rejects_partial_invalid_and_conflicting_plans(tmp_path: Path) -> None:
    base = _manual_setup_payload()
    valid = CodeInput.model_validate({"task": "t", "checkout": tmp_path, "manual_setup": base})
    assert valid.manual_setup is not None and valid.manual_setup.simplifier is None

    neon, muse = base["reviewers"]
    bad_cases: list[tuple[dict[str, Any], str]] = [
        *(({"manual_setup": {k: v for k, v in base.items() if k != key}}, key) for key in base),
        ({"manual_setup": {**base, "extra": 1}}, "extra"),
        ({"manual_setup": {**base, "coder": {"agent": "codex"}}}, "explicit model"),
        ({"manual_setup": {**base, "simplifier": {"agent": "muse"}}}, "explicit model"),
        ({"manual_setup": {**base, "reviewers": [muse]}}, "at least 2"),
        ({"manual_setup": {**base, "reviewers": [base["coder"], muse]}}, "distinct providers"),
        ({"manual_setup": {**base, "reviewers": [muse, muse]}}, "distinct providers"),
        ({"base_branch": "feat/manual-job", "manual_setup": base}, "base_branch"),
        ({"orchestrator": neon, "manual_setup": base}, "combined with: orchestrator"),
        (
            {"config": {"orchestrator": neon, "routing": {}}, "manual_setup": base},
            "combined with: config.orchestrator, config.routing",
        ),
    ]
    for extra, pattern in bad_cases:
        with pytest.raises(ValidationError, match=pattern):
            CodeInput.model_validate({"task": "t", "checkout": tmp_path, **extra})


def test_manual_setup_runs_exact_team_without_coordination_or_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) code-and-ship from a primary checkout: a quota-blocked choice fails before any agent or
    #    worktree work; the resumed job skips coordinate/assign_agents and runs the exact team.
    monkeypatch.setenv(
        "STEW_ENGINE_CODING_ORCHESTRATOR", '{"agent": "muse", "model": "muse-wonder-1.0"}'
    )
    repo, _origin = _init_repo_with_origin(tmp_path, "manual-ship")
    gh_file = _install_fake_gh(
        tmp_path / "gh-manual", monkeypatch, _gh_pr_state(55, headRefName="feat/manual-job")
    )
    simplifier = {"agent": "antigravity", "model": "gemini-4-carbon-high"}
    manual = _manual_setup_payload(simplifier=simplifier)
    quota = _quota_snap(muse=(True, None))

    al = _fake_al(
        _make_coding_handler(repo, gh_file=gh_file),
        project_skills=("s0", "s1"),
        quota=lambda _wd: quota,
    )
    with Engine(state_dir=tmp_path / "st-manual", agent_layer=al, workflows=_WORKFLOWS) as eng:
        config = {
            "allow_unattended_merge": True,
            "simplify_min_lines": 0,
            "allowed_skills": {"orchestrator": ["s0"], "coder": ["s1"], "reviewer": []},
        }
        jid = eng.start(
            "code-and-ship", _base_input(repo, manual_setup=manual, config=config)
        ).job_id
        with pytest.raises(ValueError, match=r"reviewers\[1\]: .*quota-blocked"):
            eng.run(jid)
        assert al.calls == [] and not (repo / ".agent-layer/worktrees").exists()

        quota = QuotaSnapshot()
        eng.resume(jid)
        assert eng.run(jid).phase == "completed"
        summaries = _node_summaries(eng, jid)
        assert "coordinate" not in summaries and "assign_agents" not in summaries
        setup_summary = summaries["resolve_setup"][0].summary
        assert setup_summary is not None
        assert setup_summary.startswith(
            "Manual · `medium` · `feat/manual-job` · Orchestrator: opus"
        )

    def _starts(role: str) -> set[tuple[str | None, AgentSpec, tuple[str, ...] | None]]:
        return {
            (c.expects_tool, c.agent, c.allowed_skills)
            for c in al.calls
            if c.role == role and not c.is_continue
        }

    assert _starts("orchestrator") == {
        ("submit_gate_decision", AgentSpec.model_validate(manual["orchestrator"]), ("s0",))
    }
    assert {(agent, skills) for _tool, agent, skills in _starts("coder")} == {
        (AgentSpec.model_validate(manual["coder"]), ("s1",)),
        (AgentSpec.model_validate(simplifier), ("s1",)),
    }
    assert {(agent, skills) for _tool, agent, skills in _starts("reviewer")} == {
        (AgentSpec.model_validate(r), ()) for r in manual["reviewers"]
    }

    # 2) code in a linked worktree with simplifier=None: branch mismatches fail before probing
    #    quota (and again on prepare_worktree retry), and neither a reviewer failure nor a mid-run
    #    quota block substitutes or drops a reviewer.
    wt = _init_worktree(tmp_path, "manual-code", gitignore_path=None)
    reviewed_by: list[str] = []
    quota_calls = 0
    code_quota = QuotaSnapshot()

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
        code_quota = _quota_snap(muse=(True, None))  # Blocked mid-run: must not be substituted.

    al_code = _fake_al(
        _make_coding_handler(
            wt, overrides={"commit": _on_code_commit, "submit_code_review": _on_review}
        ),
        quota=_code_quota,
    )
    with Engine(state_dir=tmp_path / "st-code", agent_layer=al_code, workflows=_WORKFLOWS) as eng:
        mismatched = eng.start("code", _base_input(wt, manual_setup=_manual_setup_payload())).job_id
        with pytest.raises(ValueError, match="conflicts with linked worktree branch 'feat/task'"):
            eng.run(mismatched)
        assert al_code.calls == [] and quota_calls == 0
        eng.abandon(mismatched)

        assessment = {**_manual_setup_payload()["assessment"], "branch_name": "feat/task"}
        jid2 = eng.start(
            "code",
            _base_input(
                wt,
                manual_setup=_manual_setup_payload(assessment=assessment),
                config={"simplify_min_lines": 0},
            ),
        ).job_id
        # Switch branch after resolve_setup succeeds: prepare_worktree must recheck before running.
        real_should_create = coding_worktree.should_create_worktree
        switched = False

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
            patch.setattr(coding_worktree, "should_create_worktree", _switch_before_prepare)
            eng.run(jid2)
        assert al_code.calls == []
        _git(wt, "checkout", "feat/task")
        eng.resume(jid2)

        with pytest.raises(TurnFailedError, match="provider 503"):
            eng.run(jid2)
        eng.resume(jid2)
        done = eng.run(jid2)
        summaries2 = _node_summaries(eng, jid2)
        assert done.phase == "completed" and "simplify_pass" not in summaries2
        assert summaries2["resolve_setup"][0].summary is not None
        assert "Simplify: off" in summaries2["resolve_setup"][0].summary
        assert summaries2["simplify_gate"] == [
            NodeSummary(summary="`1 file, +1 / -0` · skipped (no simplifier assigned)")
        ]
        state = CodeState.model_validate(done.state)
        assert state.assignment is not None and state.review_failures == []
        assert [r.agent.agent for r in state.assignment.reviewers] == ["antigravity", "muse"]
    # The completed sibling review is replayed; only the failed reviewer is retried.
    assert sorted(reviewed_by) == ["antigravity", "muse", "muse"]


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


def test_pr_retrospective_skill_frontmatter_and_submission_validation() -> None:
    version, body = coding_retrospective.load_skill()
    assert version == 1 and body.startswith("# pr-retrospective") and not body.startswith("---")
    with pytest.raises(ValueError, match="rubric_version"):
        coding_retrospective._parse_skill("---\nname: x\n---\n# body\n")

    schema = coding_retrospective.PrRetrospectiveSubmission.model_json_schema()
    assert "higher is better" in schema["description"].lower()
    for axis in (
        "value",
        "correctness",
        "risk_control",
        "reversibility",
        "code_health",
        "verification",
        "strategy",
    ):
        assert "higher is better" in schema["properties"][axis]["description"].lower()
    for bad in (0, 11, True, 8.5):
        with pytest.raises(ValidationError):
            coding_retrospective.PrRetrospectiveSubmission.model_validate(
                {**_RETRO_PAYLOAD, "value": bad}
            )


def test_ship_pr_retrospective_persists_individual_ratings_and_stays_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Both raters succeed -> individual rows persisted and cleanup runs.
    repo, _h1, gh_file, ship_in = _ship_fixture(tmp_path, monkeypatch, "retro-ok", 81)
    by_model = {
        "gpt-6.3-astra": {**_RETRO_PAYLOAD, "correctness": 8, "summary": "Astra view."},
        "gemini-4-neon-medium": {**_RETRO_PAYLOAD, "correctness": 9, "summary": "Neon view."},
    }

    def _on_retro(ctx: FakeTurnContext) -> None:
        assert "rubric_version:" not in ctx.prompt and "check_done" in ctx.prompt
        _submit_retro(ctx, **by_model[ctx.agent.model or ""])

    h_ok = _make_coding_handler(
        repo, gh_file=gh_file, overrides={"submit_pr_retrospective": _on_retro}
    )
    with _ship_engine(tmp_path, "retro-ok", h_ok) as eng:
        jid = eng.start("ship", ship_in).job_id
        done = eng.run(jid)
        assert done.phase == "completed" and done.warning_count == 0
        assert "cleanup" in _node_summaries(eng, jid)
        assert _eval_rows(eng) == [
            ("astra_medium", "gpt-6.3-astra", "medium", 8.0),
            ("neon_medium", "gemini-4-neon-medium", None, 9.0),
        ]

    # Pricing can disappear between initial setup and post-merge preparation.
    job = Mock()
    job.available_agents.return_value = {
        **_AGENTS_WITH_SKILLS,
        "codex": AvailableAgent(agent="codex", session_mcp=True),
    }
    job.agent_quota.return_value = QuotaSnapshot()
    update = coding_retrospective.prepare(ShipState.model_validate(done.state), job)
    assert [item.rater for item in update["pr_retrospective_targets"]] == ["neon_medium"]
    code, message = job.warn.call_args.args
    assert (
        code == "pr_retrospective_skipped" and "astra_medium" in message and "al upgrade" in message
    )

    # 2. One rater fails with a provider error -> other rater still persists and cleanup runs.
    repo2, _h2, gh2, ship2 = _ship_fixture(tmp_path, monkeypatch, "retro-partial", 82)
    h_partial = _make_coding_handler(
        repo2,
        gh_file=gh2,
        overrides={
            "submit_pr_retrospective": lambda ctx: (
                FakeTurnOutcome(state="failed", error="provider 503")
                if ctx.agent.agent == "codex"
                else _submit_retro(ctx, correctness=9, summary="Neon only.")
            )
        },
    )
    with _ship_engine(tmp_path, "retro-partial", h_partial) as eng2:
        jid2 = eng2.start("ship", ship2).job_id
        done2 = eng2.run(jid2)
        assert done2.phase == "completed" and done2.active_turns == []
        assert "cleanup" in _node_summaries(eng2, jid2)
        assert _eval_rows(eng2) == [("neon_medium", "gemini-4-neon-medium", None, 9.0)]
        assert any(
            isinstance(e, events.JobWarningEvent)
            and e.code == "best_effort_failed"
            and e.node == "pr_retrospective"
            for e in eng2.events(jid2)
        )

    # 3. Both raters quota-blocked -> warn, skip fan-out via on_empty, still run cleanup.
    repo3, _h3, gh3, ship3 = _ship_fixture(tmp_path, monkeypatch, "retro-empty", 83)
    blocked = QuotaSnapshot(
        by_model={
            "codex": {"gpt-6.3-astra": QuotaReading(blocked=True)},
            "antigravity": {"gemini-4-neon-medium": QuotaReading(blocked=True)},
        }
    )
    with Engine(
        state_dir=tmp_path / "st-empty",
        agent_layer=_fake_al(_make_coding_handler(repo3, gh_file=gh3), quota=blocked),
        workflows=_WORKFLOWS,
    ) as eng3:
        jid3 = eng3.start("ship", ship3).job_id
        assert eng3.run(jid3).phase == "completed" and "cleanup" in _node_summaries(eng3, jid3)
        assert _eval_rows(eng3) == []
        assert any(
            isinstance(e, events.JobWarningEvent) and e.code == "pr_retrospective_skipped"
            for e in eng3.events(jid3)
        )

    # 4. Programmatic merge guard refuses unmerged PR; quota AgentLayerError warns and skips.
    unmerged = ShipState(input=ShipInput(checkout=repo3, difficulty="low")).model_copy(
        update={"pr": PullRequest.ship(None, number=83, head_sha="a" * 40)}
    )
    with pytest.raises(ValueError, match="verified merged"):
        coding_retrospective.prepare(unmerged, cast(Any, None))

    repo4, _h4, gh4, ship4 = _ship_fixture(tmp_path, monkeypatch, "retro-qerr", 84)
    al_err = _fake_al(_make_coding_handler(repo4, gh_file=gh4))
    real_quota = al_err.quota
    quota_calls = 0

    def _flaky_quota(wd: Path | None = None) -> QuotaSnapshot:
        nonlocal quota_calls
        quota_calls += 1
        if quota_calls > 1:
            raise AgentLayerError("quota timeout")
        return real_quota(wd)

    monkeypatch.setattr(al_err, "quota", _flaky_quota)
    with Engine(state_dir=tmp_path / "st-qerr", agent_layer=al_err, workflows=_WORKFLOWS) as eng4:
        jid4 = eng4.start("ship", ship4).job_id
        assert eng4.run(jid4).phase == "completed" and "cleanup" in _node_summaries(eng4, jid4)
        assert any(
            isinstance(e, events.JobWarningEvent)
            and e.code == "pr_retrospective_skipped"
            and "quota timeout" in e.message
            for e in eng4.events(jid4)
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
    repo, head, file, inputs = _ship_fixture(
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
    tree = _git(main, "merge-tree", "--write-tree", head, base)
    if move == "tampered":
        tree = _git(main, "rev-parse", "main^{tree}")
    new = _git(main, "commit-tree", tree, "-p", head, "-p", base, "-m", "merge")

    def change(**fields: Any) -> None:
        data = json.loads(file.read_text())
        file.write_text(json.dumps({**data, "baseRefOid": base, **fields}))

    if move == "adopt":
        change(headRefOid=new)
    elif move in ("in_turn", "no_poll", "refused"):
        change(mergeStateStatus="BEHIND", updated_head=new)
        if move == "refused":
            change(update_error="HTTP 403: missing permission")
        ready = pr_readiness(repo, head, 42)
        assert ready.needs_update and not ready.ready and not ready.reasons

    gates = []

    def gate(ctx: FakeTurnContext) -> None:
        if ctx.active_turn.expects_tool == "submit_pr_resolution":
            assert new in ctx.prompt
            if move == "fix":
                assert "confirm the test coverage" in ctx.prompt
            assert _git(repo, "rev-parse", "HEAD") == new
            ctx.call_tool("submit_pr_resolution", {"responses": []})
            return
        if ctx.active_turn.expects_tool == "submit_pr_retrospective":
            _submit_retro(ctx)
            return
        assert ctx.active_turn.expects_tool == "submit_gate_decision"
        gates.append(ctx.prompt)
        if len(gates) == 1 and move in ("unexpected_push", "gate_update"):
            change(headRefOid=base if move == "unexpected_push" else new)
            ctx.call_tool("submit_gate_decision", {"decision": "request_changes", "reason": "fix"})
            return
        ctx.call_tool("submit_gate_decision", {"decision": "merge", "reason": "approved"})

    al = _fake_al(gate)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as engine:
        job = engine.start("ship", inputs).job_id
        if move == "unexpected_push":
            with pytest.raises(coding_github.BranchChangedError, match="Unexpected PR history"):
                engine.run(job)
            assert _git(repo, "rev-parse", "HEAD") == head
            return
        result = engine.run(job)
        if move == "gate_update":
            state = ShipState.model_validate(result.state)
            assert state.pr and len(gates) == 2
            first = state.pr.attempts[0]
            assert (
                first.head_sha == head
                and first.verdict
                and first.verdict.decision == "request_changes"
            )
            assert first.readiness and first.readiness.head_sha == head
            assert first.repair_readiness and first.repair_readiness.head_sha == new
            return
        wait = result.pending_waits[0]
        assert "merges" not in json.loads(file.read_text())
        if move == "at_merge":
            change(merge_failure=[422, {"mergeStateStatus": "BEHIND"}], updated_head=new)
        elif move == "registering":
            # First observed while rechecking approval. CI appears on the next poll.
            change(
                headRefOid=new,
                pending_views=json.loads(file.read_text())["views"] + 2,
                pending_checks=[],
                pending_merge_state="BLOCKED",
            )
        elif move == "parked":
            delays: list[float] = []
            monkeypatch.setattr(
                coding_github, "time", SimpleNamespace(monotonic=lambda: sum(delays))
            )
            monkeypatch.setattr(
                _retry, "interruptible_sleep", lambda delay, stop: delays.append(delay)
            )
            change(
                merge_failure=[
                    422,
                    {
                        "headRefOid": new,
                        "mergeStateStatus": "BLOCKED",
                        "checks": [{"context": "policy", "state": "PENDING"}],
                    },
                ]
            )
        elif move in ("merged", "merged_in_turn"):
            change(merge_failure=[422, {"state": "MERGED", "headRefOid": new, "merges": 1}])
            if move == "merged":
                monkeypatch.setattr(
                    coding_ship,
                    "time",
                    SimpleNamespace(time=lambda: time.time() + 3600, monotonic=time.monotonic),
                )
        elif move == "retarget":
            change(baseRefName="release")
        elif move not in ("in_turn", "no_poll", "refused"):
            change(headRefOid=new)
        if move == "replay":
            _git(repo, "merge", "--ff-only", new)
        if move == "fix":
            engine.reply(
                job,
                wait.wait_id,
                {"answers": [{"choice": "fix", "text": "confirm the test coverage"}]},
            )
        else:
            engine.reply(job, wait.wait_id, {"answers": [{"choice": "merge"}]})
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as engine:
        if move in ("tampered", "retarget"):
            with pytest.raises(GitHubError, match=r"conflict-free|branches changed"):
                engine.run(job)
            assert _git(repo, "rev-parse", "HEAD") == head
            assert json.loads(file.read_text())["state"] == "OPEN"
            return
        done = engine.run(job)
        if move == "parked":
            assert done.phase == "waiting" and len(gates) == 2
            assert done.pending_waits[0].node == "ask_pr_decision"
            assert "CI check `policy` is still pending." in str(done.pending_waits[0].wait)
            assert cast(dict[str, Any], done.state)["retries"]["readiness_checks"] == 1
            assert sum(delays) == 120  # Idle window in merge turn, then gate refresh.
            assert json.loads(file.read_text())["merge_attempts"] == 1
            return
        if move in ("refused", "no_poll"):
            assert done.phase == "waiting" and len(gates) == 1
            assert "merge_attempts" not in json.loads(file.read_text())
            if move == "refused":
                assert done.pending_waits[0].node == "ask_pr_decision"
                assert "HTTP 403: missing permission" in str(done.pending_waits[0].wait)
            else:
                wait_ci = done.pending_waits[0]
                assert wait_ci.node == "ask_ci_wait"
                assert "merge approval is preserved" in str(wait_ci.wait)
                assert _git(repo, "rev-parse", "HEAD") == new
                # Once post-update checks pass, Keep waiting merges without re-gating or re-asking.
                change(mergeStateStatus="CLEAN", headRefOid=new)
                engine.reply(job, wait_ci.wait_id, {"answers": [{"choice": "wait"}]})
                assert engine.run(job).phase == "completed" and len(gates) == 1
                assert json.loads(file.read_text())["merges"] == 1
            return
        if move == "fix":
            assert done.phase == "waiting" and len(gates) == 2
            assert new in str(done.pending_waits[0].wait.version)
            return
        assert done.phase == "completed" and len(gates) == 1
        assert _git(repo, "rev-parse", "HEAD") == new
        data = cast(dict[str, Any], done.state)
        assert data["retries"]["auto_resolutions"] == 0
        assert data["pr_decisions"][0]["head_sha"] == (new if move == "adopt" else head)
        assert json.loads(file.read_text())["merges"] == 1


@pytest.mark.parametrize(
    ("conclusion", "expect_pending"),
    [(None, True), ("SUCCESS", True), ("FAILURE", False)],
)
def test_wait_for_checks_to_register_after_branch_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conclusion: str | None, expect_pending: bool
) -> None:
    checks = (
        [{"name": "optional", "status": "COMPLETED", "conclusion": conclusion}]
        if conclusion
        else []
    )
    _install_fake_gh(
        tmp_path, monkeypatch, _gh_pr_state(1, "updated", mergeStateStatus="BLOCKED", checks=checks)
    )
    result = wait_for_readiness(
        tmp_path, head="updated", pr_number=1, poll_seconds=1, timeout_seconds=0
    )
    assert result.pending is expect_pending and not result.eligible
    delays: list[float] = []
    monkeypatch.setattr(coding_github, "time", SimpleNamespace(monotonic=lambda: sum(delays)))
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda delay, stop: delays.append(delay))
    blocked = wait_for_readiness(
        tmp_path,
        head="updated",
        pr_number=1,
        poll_seconds=90,
        timeout_seconds=1800,
    )
    assert sum(delays) == (30 if expect_pending else 0)
    assert not blocked.pending and not blocked.eligible

    _install_fake_gh(
        tmp_path,
        monkeypatch,
        _gh_pr_state(1, "updated", mergeStateStatus="BLOCKED", reviewDecision="CHANGES_REQUESTED"),
    )
    blocked = pr_readiness(tmp_path, "updated", 1, head_seen_at=coding_github.utc_now())
    assert not blocked.pending and not blocked.eligible


def _gh_suite(
    name: str, slug: str = "ext", status: str = "queued", runs: int = 0
) -> dict[str, Any]:
    return {"status": status, "latest_check_runs_count": runs, "app": {"slug": slug, "name": name}}


def test_check_suite_and_workflow_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    delays: list[float] = []
    monkeypatch.setattr(coding_github, "time", SimpleNamespace(monotonic=lambda: sum(delays)))
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda delay, stop: delays.append(delay))
    gh = _install_fake_gh(tmp_path / "gh", monkeypatch, _gh_pr_state(10, "sha1"))
    old = coding_github.utc_now() - timedelta(hours=2)
    cases: tuple[tuple[dict[str, Any], float, Any, float, tuple[str, ...]], ...] = (
        ({"workflows": [{"state": "disabled_manually"}]}, 5, None, 0, ()),
        (
            {
                "check_suites_by_view": {
                    "1": [_gh_suite("Review App")],
                    "2": [_gh_suite("Review App", status="in_progress", runs=1)],
                    "3": [_gh_suite("Review App", status="completed", runs=1)],
                },
                "checks_by_view": {
                    "1": [],
                    "2": [{"name": "review", "status": "IN_PROGRESS", "conclusion": ""}],
                    "3": [{"name": "review", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                },
            },
            5,
            None,
            10,
            (),
        ),
        ({"check_suites": [_gh_suite("Preview App", "preview")]}, 90, None, 30, ("Preview App",)),
        ({"check_suites": [_gh_suite("Preview App", "preview")]}, 5, old, 0, ("Preview App",)),
        ({"workflows": [{"state": "active"}]}, 10, None, 30, ()),
        (
            {
                "workflows": [{"state": "active"}],
                "check_suites_by_view": {
                    "1": [],
                    "2": [_gh_suite("GitHub Actions", "github-actions", status="completed")],
                },
            },
            5,
            None,
            5,
            (),
        ),
    )
    with caplog.at_level(logging.WARNING, logger="castle_steward_coding.github"):
        for extra, poll_s, seen_at, expected_delay, expected_silent in cases:
            delays.clear()
            gh.write_text(json.dumps(_gh_pr_state(10, "sha1", **extra)))
            r = wait_for_readiness(
                tmp_path,
                head="sha1",
                pr_number=10,
                poll_seconds=poll_s,
                timeout_seconds=1800,
                head_seen_at=seen_at,
            )
            assert (r.ready, r.pending, sum(delays), r.silent_check_suites) == (
                True,
                False,
                expected_delay,
                expected_silent,
            )
            if extra == {"workflows": [{"state": "active"}]}:
                assert json.loads(gh.read_text())["workflow_calls"] == 1
    assert "Preview App" in caplog.text


def test_ship_registration_context_fix_commit_and_late_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = {
        "allow_unattended_merge": False,
        "max_auto_resolutions": 1,
        "readiness_poll_seconds": 10.0,
        "readiness_timeout_seconds": 1800.0,
    }
    repo, head1, gh, inputs = _ship_fixture(tmp_path, monkeypatch, "reg-flow", 44, config=cfg)
    delays: list[float] = []
    base_ts, offset = coding_github.utc_now(), 0.0
    monkeypatch.setattr(coding_github, "time", SimpleNamespace(monotonic=lambda: sum(delays)))
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda delay, stop: delays.append(delay))
    monkeypatch.setattr(coding_github, "utc_now", lambda: base_ts + timedelta(seconds=offset))

    def patch_gh(**fields: Any) -> dict[str, Any]:
        cur = {**json.loads(gh.read_text()), **fields}
        gh.write_text(json.dumps(cur))
        return cur

    silent = _gh_suite("Silent App")
    patch_gh(
        check_suites_by_head={head1: [silent]},
        review_threads=[_gh_thread(_gh_tcomment(301, "fix"))],
    )
    contexts: list[str] = []
    head2, delay_h1 = "", 0.0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal head2, delay_h1
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_gate_decision":
            ref = next(ln for ln in ctx.prompt.splitlines() if "merge-context-a" in ln).strip()
            contexts.append((ctx.workdir / ref).read_text(encoding="utf-8"))
            dec = "request_changes" if len(contexts) == 1 else "merge"
            ctx.call_tool(t, {"decision": dec, "reason": "ok"})
        elif t == "submit_pr_resolution":
            head2 = _commit(repo, "fix.txt", "fixed\n", "fix feedback")
            ctx.call_tool(t, {"responses": [{"comment_id": "thread-301", "disposition": "fixed"}]})
        elif t == "submit_pr_retrospective":
            _submit_retro(ctx)
        elif chk == "pr":
            delay_h1 = sum(delays)
            v = json.loads(gh.read_text()).get("views", 0) + 2
            patch_gh(
                headRefOid=head2,
                review_threads=[],
                check_suites_by_view={
                    str(v + 1): [_gh_suite("App")],
                    str(v + 2): [_gh_suite("App", status="in_progress", runs=1)],
                    str(v + 3): [_gh_suite("App", status="completed", runs=1)],
                },
                checks_by_view={
                    str(v + 1): [],
                    str(v + 2): [{"name": "app", "status": "IN_PROGRESS", "conclusion": ""}],
                    str(v + 3): [{"name": "app", "status": "COMPLETED", "conclusion": "SUCCESS"}],
                },
            )
            assert not ctx.call_tool("check_done", {}).is_error

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("ship", inputs).job_id
        paused = eng.run(jid)
        assert paused.phase == "waiting" and paused.pending_waits[0].node == "ask_pr_decision"
        assert delay_h1 == 30 and "Silent App" in contexts[0] and sum(delays) - delay_h1 == 20
        wait_id = paused.pending_waits[0].wait_id

    offset += 7200.0
    patch_gh(check_suites_by_view={}, checks_by_view={}, check_suites_by_head={head2: [silent]})
    before_reply = sum(delays)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        eng.reply(jid, wait_id, {"answers": [{"choice": "merge"}]})
        assert eng.run(jid).phase == "completed" and sum(delays) == before_reply
        assert json.loads(gh.read_text())["state"] == "MERGED"


@pytest.mark.parametrize(
    "case",
    ["pending_check", "open_suite", "late_suite", "new_comment", "head_moved", "retry_limit"],
)
def test_pre_prompt_recheck_between_merge_gate_and_ask_pr_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    cfg = {
        "allow_unattended_merge": False,
        "max_auto_resolutions": 1,
        "max_readiness_retries": 1,
        "readiness_poll_seconds": 0.01,
        "readiness_timeout_seconds": 5.0,
    }
    repo, head, gh, inputs = _ship_fixture(tmp_path, monkeypatch, f"recheck-{case}", 45, config=cfg)
    base_ts, offset = coding_github.utc_now(), 0.0
    if case == "late_suite":
        monkeypatch.setattr(coding_github, "utc_now", lambda: base_ts + timedelta(seconds=offset))
    new_head = ""
    if case == "head_moved":
        main = tmp_path / f"recheck-{case}-main"
        _git(repo, "remote", "add", "origin", str(main))
        base = _commit(main, "other.txt", "base\n", "base update")
        tree = _git(main, "merge-tree", "--write-tree", head, base)
        new_head = _git(main, "commit-tree", tree, "-p", head, "-p", base, "-m", "merge base")
        gh.write_text(json.dumps({**json.loads(gh.read_text()), "baseRefOid": base}))

    gates = resolutions = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal gates, resolutions, offset
        t = ctx.active_turn.expects_tool
        cur = json.loads(gh.read_text())
        if t == "submit_gate_decision":
            gates += 1
            v = cur.get("views", 0)
            if case == "retry_limit" or (case == "pending_check" and gates == 1):
                name = "flaky" if case == "retry_limit" else "late"
                cur["checks_by_view"] = {
                    str(v + 1): [{"name": name, "status": "IN_PROGRESS", "conclusion": ""}],
                    str(v + 2): [{"name": name, "status": "COMPLETED", "conclusion": "SUCCESS"}],
                }
            elif case == "open_suite" and gates == 1:
                cur["check_suites_by_view"] = {
                    str(v + 1): [_gh_suite("Review App")],
                    str(v + 2): [_gh_suite("Review App", status="in_progress", runs=1)],
                    str(v + 3): [_gh_suite("Review App", status="completed", runs=1)],
                }
                cur["checks_by_view"] = {
                    str(v + 1): [],
                    str(v + 2): [{"name": "review", "status": "IN_PROGRESS", "conclusion": ""}],
                    str(v + 3): [
                        {"name": "review", "status": "COMPLETED", "conclusion": "SUCCESS"}
                    ],
                }
            elif case == "late_suite" and gates == 1:
                offset = 90.0
                cur["check_suites"] = [_gh_suite("Late App")]
            elif case == "new_comment" and gates == 1:
                cur["review_threads"] = [_gh_thread(_gh_tcomment(901, "late blocker"))]
            elif case == "head_moved" and gates == 1:
                cur["headRefOid"] = new_head
            gh.write_text(json.dumps(cur))
            ctx.call_tool(t, {"decision": "merge", "reason": f"gate-{gates}"})
        elif t == "submit_pr_resolution":
            resolutions += 1
            gh.write_text(json.dumps({**cur, "review_threads": []}))
            ctx.call_tool(
                t,
                {
                    "responses": [
                        {"comment_id": "thread-901", "disposition": "disagreed", "reason": "ok"}
                    ]
                },
            )

    with Engine(
        state_dir=tmp_path / "st", agent_layer=_fake_al(handler), workflows=_WORKFLOWS
    ) as eng:
        jid = eng.start("ship", inputs).job_id
        paused = eng.run(jid)
        assert paused.phase == "waiting" and paused.pending_waits[0].node == "ask_pr_decision"
        w = paused.pending_waits[0].wait
        assert isinstance(w, waits.QuestionsWait) and gates == 2
        if case == "retry_limit":
            assert w.is_escalation and "flaky" in (w.context or "")
            assert cast(dict[str, Any], paused.state)["retries"]["readiness_checks"] == 2
        else:
            assert not w.is_escalation and resolutions == int(case == "new_comment")
            if case == "head_moved":
                assert _git(repo, "rev-parse", "HEAD") == new_head


def test_retarget_before_update_stops_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")
    data = _gh_pr_state(1, head, mergeStateStatus="BEHIND", updated_head="unexpected")
    gh = _install_fake_gh(tmp_path / "gh", monkeypatch, data)
    expected = pr_readiness(repo, head, 1)
    gh.write_text(json.dumps({**data, "baseRefName": "release"}))
    with pytest.raises(GitHubError, match="branches changed"):
        coding_github.request_base_update(repo, expected, poll_seconds=1, check_stop=lambda: None)
    assert json.loads(gh.read_text())["headRefOid"] == head


def test_coding_wait_gatekeeper_reviews_questions_and_html_waits(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path, "gk", gitignore_path=None)
    preview = repo / ".agent-layer/working/preview.html"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text("<h1>Before / After</h1>", encoding="utf-8")
    (repo / ".gitignore").write_text(".agent-layer/\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "ignore working")
    gate_calls: list[tuple[AgentSpec, str]] = []
    coder_agent: str | None = None
    asks = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal asks, coder_agent
        t = ctx.active_turn.expects_tool
        if t == "submit_wait_review":
            gate_calls.append((ctx.agent, ctx.prompt))
            assert not ctx.call_tool(t, {"approved": True}).is_error
            return
        if ctx.active_turn.expects_check == "commit" and asks < 2:
            coder_agent = ctx.agent.agent
            asks += 1
            if asks == 1:
                assert not ctx.call_tool(
                    "request_human_input", {"questions": [{"prompt": "Pick a layout?"}]}
                ).is_error
                return
            if asks == 2:
                assert not ctx.call_tool(
                    "request_human_html_review",
                    {
                        "question": "Check mobile layout",
                        "page": {"type": "file", "path": str(preview)},
                    },
                ).is_error
                return
        _make_coding_handler(repo)(ctx)

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st-gk", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo)).job_id
        p1 = eng.run(jid)
        assert p1.phase == "waiting" and len(gate_calls) == 1
        assert (
            "Pick a layout?" in gate_calls[0][1]
            and "Task:\n" in gate_calls[0][1]
            and "Do not edit, create, or delete any files in the repository." in gate_calls[0][1]
            and "Do not inspect repository files" not in gate_calls[0][1]
        )
        for field in ("links", "stats", "meta", "details", "is_escalation"):
            assert f'"{field}"' not in gate_calls[0][1]
        assert gate_calls[0][0].agent in ("codex", "antigravity")
        assert gate_calls[0][0].agent != coder_agent
        eng.reply(jid, p1.pending_waits[0].wait_id, {"answers": [{"text": "Compact"}]})

        p2 = eng.run(jid)
        assert p2.phase == "waiting" and len(gate_calls) == 2
        assert str(preview) in gate_calls[1][1] and "Check mobile layout" in gate_calls[1][1]
        assert '"page"' in gate_calls[1][1] and '"path"' in gate_calls[1][1]
        assert gate_calls[1][0].agent in ("codex", "antigravity")
        assert gate_calls[1][0].agent != coder_agent
        eng.reply(jid, p2.pending_waits[0].wait_id, {"approved": True})

        assert eng.run(jid).phase == "completed"


def test_idle_pending_status_settles_to_merge_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, "idle-status")
    head = _git(repo, "rev-parse", "HEAD")
    parked = [
        {"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"},
        {"context": "ready-for-merge", "state": "PENDING"},
    ]
    gh = _install_fake_gh(
        tmp_path / "gh",
        monkeypatch,
        _gh_pr_state(61, head, mergeStateStatus="BLOCKED", checks=parked),
    )
    delays: list[float] = []
    monkeypatch.setattr(coding_github, "time", SimpleNamespace(monotonic=lambda: sum(delays)))
    monkeypatch.setattr(_retry, "interruptible_sleep", lambda delay, stop: delays.append(delay))

    for extra in (
        {"name": "e2e", "status": "IN_PROGRESS"},
        {"context": "deploy", "state": "EXPECTED"},
    ):
        delays.clear()
        state = _gh_pr_state(61, head, mergeStateStatus="BLOCKED", checks=[*parked, extra])
        gh.write_text(json.dumps(state))
        waiting = wait_for_readiness(
            repo, head=head, pr_number=61, poll_seconds=90, timeout_seconds=120
        )
        assert waiting.pending and sum(delays) == 120

    delays.clear()
    gh.write_text(
        json.dumps(
            _gh_pr_state(
                61,
                head,
                mergeStateStatus="BLOCKED",
                checks=parked,
                pending_views=1,
                pending_merge_state="BLOCKED",
                pending_checks=[{"context": "other", "state": "PENDING"}],
            )
        )
    )
    changed = wait_for_readiness(
        repo, head=head, pr_number=61, poll_seconds=30, timeout_seconds=120
    )
    assert not changed.pending and not changed.ready and sum(delays) == 90

    # Parked status routes to merge_gate -> resolve_pr_feedback -> check_readiness -> merge.
    delays.clear()
    gh.write_text(json.dumps(_gh_pr_state(61, head, mergeStateStatus="BLOCKED", checks=parked)))
    seen: list[str] = []

    def handler(ctx: FakeTurnContext) -> None:
        tool = ctx.active_turn.expects_tool
        assert tool is not None
        seen.append(tool)
        if tool == "submit_gate_decision":
            if len(seen) == 1:
                ctx.call_tool(
                    "submit_gate_decision",
                    {"decision": "request_changes", "reason": "Apply ready-for-merge label"},
                )
            else:
                ctx.call_tool(
                    "submit_gate_decision", {"decision": "merge", "reason": "All checks green"}
                )
        elif tool == "submit_pr_resolution":
            passed = [parked[0], {"context": "ready-for-merge", "state": "SUCCESS"}]
            gh.write_text(
                json.dumps(_gh_pr_state(61, head, mergeStateStatus="CLEAN", checks=passed))
            )
            ctx.call_tool("submit_pr_resolution", {"responses": []})
        elif tool == "submit_pr_retrospective":
            _submit_retro(ctx)

    with Engine(
        state_dir=tmp_path / "st", agent_layer=_fake_al(handler), workflows=_WORKFLOWS
    ) as eng:
        cfg = {
            "allow_unattended_merge": True,
            "readiness_poll_seconds": 90.0,
            "readiness_timeout_seconds": 1800.0,
        }
        jid = eng.start(
            "ship", {"checkout": repo, "difficulty": "low", "pr_number": 61, "config": cfg}
        ).job_id
        assert eng.run(jid).phase == "completed"
    assert sum(delays) == 60
    assert seen[:3] == ["submit_gate_decision", "submit_pr_resolution", "submit_gate_decision"]
    assert json.loads(gh.read_text())["state"] == "MERGED"


def test_task_checker_high_only_continuation_and_override(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="summary is required"):
        TaskCheck(proceed=False)
    assert TaskCheck(proceed=True).summary is None

    # medium skips check_task completely.
    repo_med = _init_worktree(tmp_path, "tc-med")
    al_med = _fake_al(_make_coding_handler(repo_med, difficulty="medium"))
    with Engine(state_dir=tmp_path / "st-med", agent_layer=al_med, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo_med)).job_id
        assert eng.run(jid).phase == "completed"
    assert not any(c.expects_tool == "submit_task_check" for c in al_med.calls)

    # high + proceed=True continues the coordinate session and finishes without pausing.
    repo_ok = _init_worktree(tmp_path, "tc-ok")
    al_ok = _fake_al(_make_coding_handler(repo_ok, difficulty="high"))
    with Engine(state_dir=tmp_path / "st-ok", agent_layer=al_ok, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo_ok)).job_id
        assert eng.run(jid).phase == "completed"
    coord, check = (
        next(c for c in al_ok.calls if c.expects_tool == t)
        for t in ("submit_assessment", "submit_task_check")
    )
    assert check.is_continue and check.handle == coord.handle
    assert "at least two of the following" in check.prompt

    # high + proceed=False pauses before creating a worktree; stop ends cleanly, proceed overrides.
    summary = "Task bundles two unrelated changes; split it."
    for choice, expect_implement in (("stop", False), ("proceed", True)):
        repo, _ = _init_repo_with_origin(tmp_path, f"tc-{choice}")
        al = _fake_al(
            _make_coding_handler(
                repo,
                difficulty="high",
                overrides={
                    "submit_task_check": lambda c: c.call_tool(
                        "submit_task_check", {"proceed": False, "summary": summary}
                    )
                },
            )
        )
        with Engine(
            state_dir=tmp_path / f"st-{choice}", agent_layer=al, workflows=_WORKFLOWS
        ) as eng:
            jid = eng.start("code", _base_input(repo)).job_id
            paused = eng.run(jid)
            assert paused.phase == "waiting" and len(paused.pending_waits) == 1
            assert cast(dict[str, Any], paused.state).get("worktree") is None
            wait = paused.pending_waits[0].wait
            assert isinstance(wait, waits.QuestionsWait) and wait.is_escalation
            assert wait.badge == waits.WaitBadge(label="Task Check", tone="warning")
            assert wait.context is not None and summary in wait.context
            assert "stop this job and start over" in wait.context.lower()
            assert [o.id for o in wait.questions[0].options] == ["stop", "proceed"]
            eng.reply(jid, paused.pending_waits[0].wait_id, {"answers": [{"choice": choice}]})
            done = eng.run(jid)
            assert done.phase == "completed"
            assert (
                cast(dict[str, Any], done.state).get("worktree") is not None
            ) is expect_implement
            assert any(c.expects_check == "commit" for c in al.calls) is expect_implement
