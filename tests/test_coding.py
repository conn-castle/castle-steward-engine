"""End-to-end tests for `castle_steward_coding` against real isolated Git repos + fake `gh`."""

from __future__ import annotations

import ast
import json
import os
import stat
import string
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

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
    CoordinationAssessment,
    RoleSkills,
    ShipInput,
    ShipState,
    prompt_templates,
)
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
    pr_readiness,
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
)
from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    Engine,
    JobStateError,
    QuotaReading,
    QuotaSnapshot,
    TurnFailedError,
    events,
    waits,
)
from castle_steward_engine.mcp_server import SessionToolHost
from castle_steward_engine.testing import FakeAgentLayer, FakeTurnContext, FakeTurnOutcome
from tests.conftest import commit as _commit
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo
from tests.conftest import init_repo_with_origin as _init_repo_with_origin
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")

_ALL_AGENTS: dict[str, AvailableAgent] = {
    "antigravity": AvailableAgent(agent="antigravity", session_mcp=True),
    "claude": AvailableAgent(agent="claude", default_model="opus", session_mcp=True),
    "codex": AvailableAgent(agent="codex", default_model="gpt-6.2-sol", session_mcp=True),
    "grok": AvailableAgent(agent="grok", default_model="grok-4.7", session_mcp=True),
    "muse": AvailableAgent(agent="muse", default_model="muse-wonder-1.0", session_mcp=True),
}


_WORKFLOWS = {
    "code-and-ship": CODE_AND_SHIP_WORKFLOW,
    "code": CODE_WORKFLOW,
    "ship": SHIP_WORKFLOW,
}


def _fake_al(
    handler: Any,
    *,
    available_agents: dict[str, AvailableAgent] | None = None,
    quota: QuotaSnapshot | Callable[[Path | None], QuotaSnapshot] | None = None,
) -> FakeAgentLayer:
    return FakeAgentLayer(
        _WORKFLOWS,
        handler,
        available_agents=_ALL_AGENTS if available_agents is None else available_agents,
        quota=quota,
    )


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
        elif key == "commit":
            commits += 1
            _commit(ctx.workdir, commit_file, f"v = {commits}\n", f"c{commits}")
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_code_review":
            ctx.call_tool(key, {"approved": True, "summary": "ok"})
        elif key == "pr":
            assert gh_file is not None
            _sync_gh_head(gh_file, _git(ctx.workdir, "rev-parse", "HEAD"), merge_state=merge_state)
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_gate_decision":
            ctx.call_tool(key, {"decision": "merge", "reason": "clean"})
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
    if st.get("pending_views", 0) >= v:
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
    req = st.get("required_checks")
    if req is None:
        sys.stderr.write("no required checks reported\\n")
        sys.exit(1)
    print(json.dumps(req))
elif args[:1] == ["api"]:
    rest = args[1:]
    slurp = "--paginate" in rest and "--slurp" in rest
    rest = [a for a in rest if a not in ("--paginate", "--slurp")]
    endpoint = rest[0]
    if slurp:
        if endpoint == "graphql":
            pages = st.get("graphql_pages")
            if pages is None:
                pages = [{{"data": {{"repository": {{"pullRequest": {{
                    "reviewThreads": {{"nodes": st.get("review_threads", [])}},
                }}}}}}}}]
            print(json.dumps(pages))
        elif endpoint.endswith("/pulls/" + str(st["number"]) + "/reviews"):
            print(json.dumps(st.get("review_pages", [st.get("reviews", [])])))
        elif endpoint.endswith("/issues/" + str(st["number"]) + "/comments"):
            print(json.dumps(st.get("issue_comment_pages", [st.get("issue_comments", [])])))
        else:
            sys.stderr.write(f"unsupported gh api endpoint: {{endpoint}}\\n")
            sys.exit(2)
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


def test_setup_filters_session_mcp_and_idempotent_already_merged_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    al = _fake_al(
        lambda _c: None,
        available_agents={
            "legacy": AvailableAgent(agent="legacy", session_mcp=False),
            "codex": AvailableAgent(agent="codex", default_model="m1", session_mcp=True),
        },
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship", _base_input(repo, orchestrator=AgentSpec(agent="legacy"))
        ).job_id
        with pytest.raises(ValueError, match="session_mcp"):
            eng.run(jid)

    unignored = _init_worktree(tmp_path, "unignored", gitignore_path=None)
    al_unignored = _fake_al(
        lambda _c: (_ for _ in ()).throw(AssertionError("agent must not run on unignored checkout"))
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
    res, _ = merge_pr_exact_head(
        repo, 5, sha, expected_comment_keys=frozenset(), excluded_reply_ids={}
    )
    assert res.status == "merged" and res.merge_commit_sha == "abc123"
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
            assert ctx.call_tool(
                "submit_assessment",
                {"difficulty": "extreme", "rationale": "bad", "branch_name": "feat/ok"},
            ).is_error
            assert ctx.call_tool(
                "submit_assessment",
                {
                    "difficulty": "medium",
                    "unexpected": True,
                    "rationale": "extra field",
                    "branch_name": "feat/ok",
                },
            ).is_error
            assert ctx.call_tool(
                "submit_assessment",
                {"difficulty": "medium", "rationale": "missing branch"},
            ).is_error
            assert not ctx.call_tool(
                "submit_assessment",
                {
                    "difficulty": "medium",
                    "rationale": "multi-module change with targeted behavioral tests",
                    "branch_name": "feat/task",
                },
            ).is_error
        elif tool == "submit_code_review":
            findings = ["tighten check"] if code_commits == 1 else []
            assert not ctx.call_tool(
                tool,
                {"approved": not findings, "summary": "nit", "blocking_findings": findings},
            ).is_error
        elif check == "commit":
            assert ctx.agent == AgentSpec(
                agent="codex", model="gpt-6.2-sol", reasoning_effort="high"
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

    al = _fake_al(
        handler,
        quota=QuotaSnapshot(
            by_agent={
                "claude": QuotaReading(pace_ratio=0.3),
                "antigravity": QuotaReading(pace_ratio=0.7),
                "grok": QuotaReading(pace_ratio=0.2),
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
        assert data["assignment"]["coder_profile"] == "sol_high"
        assert [r["profile"] for r in data["assignment"]["reviewers"]] == ["opus_high", "grok"]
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
            assert "Coder's responses" not in handle_calls[0].prompt
            assert "tighten check — fixed" in handle_calls[1].prompt
        orch_calls = [c for c in al.calls if c.role == "orchestrator"]
        assert [c.expects_tool for c in orch_calls] == [
            "submit_assessment",
            "submit_gate_decision",
        ]
        assert all(not c.is_continue for c in orch_calls)
        assert len({c.handle for c in orch_calls}) == 2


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
                {"approved": True, "summary": "lgtm", "non_blocking_findings": ["code nit"]},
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
        assert all(r.non_blocking_findings == ("code nit",) for r in reloaded.code_reviews)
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
                assert isinstance(w.wait, waits.ChoiceWait) and w.wait.is_escalation is True
                eng.reply(jid, w.wait_id, {"choice": "stop"})
                aborted = eng.run(jid)
                assert aborted.phase == "completed"
                return st, json.loads(gh_file.read_text())
            w = st.pending_waits[0]
            assert st.phase == "waiting" and w.node == "ask_pr_decision"
            assert isinstance(w.wait, waits.ChoiceWait) and w.wait.is_escalation is False
            eng.reply(jid, w.wait_id, {"choice": "merge" if approve else "stop"})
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
    assert isinstance(esc_wait.wait, waits.ChoiceWait) and esc_wait.wait.is_escalation is True
    assert st_esc.state is not None
    esc_data = cast(dict[str, Any], st_esc.state)
    assert esc_data["retries"]["readiness_checks"] == 1
    assert len(esc_data["pr"]["attempts"]) == 2
    assert esc_wait.wait.context is not None
    assert "architecture mismatch" in esc_wait.wait.context
    assert "PR readiness changed" not in esc_wait.wait.context
    assert esc_wait.wait.version is not None and esc_wait.wait.version.startswith("pr#7@attempt2:")
    assert any(isinstance(r, waits.Link) and "/pr/7" in str(r.url) for r in esc_wait.wait.links)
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
            ctx.call_tool(
                "submit_assessment",
                {"difficulty": "low", "rationale": "small change", "branch_name": "feat/task"},
            )
        elif check == "commit":
            sha = _commit(repo, "f.txt", "v1\n", "commit 1")
            commits.append(sha)
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_pr_resolution":
            n = len(commits) + 1
            if n == 2:
                assert "PR not ready: check 'ci' concluded FAILURE" in ctx.prompt
                assert "stale-gate-1" not in ctx.prompt
            elif n == 3:
                assert "gate-2" in ctx.prompt and "add boundary guard" in ctx.prompt
                assert "PR not ready" not in ctx.prompt
            elif n == 4:
                assert "gate-3" in ctx.prompt
                assert "add boundary guard" not in ctx.prompt and "gate-2" not in ctx.prompt
            sha = _commit(repo, "f.txt", f"v{n}\n", f"commit {n}")
            commits.append(sha)
            assert not ctx.call_tool(tool, {"responses": []}).is_error
        elif tool == "submit_code_review":
            ctx.call_tool(tool, {"approved": True, "summary": "ok"})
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
            {"choice": "fix", "note": "add boundary guard"},
        )
        st2 = eng.run(jid)
        assert st2.phase == "waiting" and st2.pending_waits[0].node == "ask_pr_decision"
        assert gates == 3

        # A second Fix completes and merges without ever re-running local code review
        eng.reply(jid, st2.pending_waits[0].wait_id, {"choice": "fix"})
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


def test_settings_env_checkpoint_immunity_max_repairs_zero_and_bounded_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, gitignore="/.custom-cache/\n")
    monkeypatch.setenv("STEW_ENGINE_CODING_ALLOW_UNATTENDED_MERGE", "true")
    monkeypatch.setenv("STEW_ENGINE_CODING_MAX_AUTO_RESOLUTIONS", "0")
    monkeypatch.setenv("STEW_ENGINE_CODING_MAX_READINESS_RETRIES", "1")
    monkeypatch.setenv("STEW_ENGINE_CODING_READINESS_POLL_SECONDS", "0.01")
    monkeypatch.setenv("STEW_ENGINE_CODING_READINESS_TIMEOUT_SECONDS", "1.0")
    monkeypatch.setenv("STEW_ENGINE_CODING_ARTIFACT_MIRROR_DIR", ".custom-cache/steward")
    cfg = CodingSettings().to_config()
    assert type(cfg) is CodingConfig and cfg.max_auto_resolutions == 0
    assert cfg.artifact_mirror_dir == Path(".custom-cache/steward")
    assert set(CodingConfigOverrides.model_fields) == set(CodingConfig.model_fields)
    # Partial per-job override survives JSON round-trip, preserves unset env defaults,
    # and merges allowed_skills per role (explicit null clears only that role).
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
        # Flip DIRTY on both merge_exact_head views (7 & 9; bounce goes straight to check_readiness)
        _gh_pr_state(15, flip_dirty_on_views=[7, 9]),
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

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=_WORKFLOWS) as eng:
        # Omit explicit `config` so resolve_setup loads CodingSettings().to_config()
        jid = eng.start("code-and-ship", {"task": "Env test", "checkout": repo}).job_id
        st = eng.run(jid)
        # max_auto_resolutions=0 pauses immediately on first request_changes
        assert st.phase == "waiting" and st.pending_waits[0].node == "ask_pr_decision"
        assert st.state is not None
        assert cast(dict[str, Any], st.state)["retries"]["auto_resolutions"] == 0

        # Mutating env vars mid-run must NOT alter checkpointed state.setup.config
        monkeypatch.setenv("STEW_ENGINE_CODING_ALLOW_UNATTENDED_MERGE", "false")
        monkeypatch.setenv("STEW_ENGINE_CODING_MAX_AUTO_RESOLUTIONS", "99")
        monkeypatch.setenv("STEW_ENGINE_CODING_MAX_READINESS_RETRIES", "99")
        monkeypatch.setenv("STEW_ENGINE_CODING_ARTIFACT_MIRROR_DIR", ".other-cache/steward")
        eng.reply(jid, st.pending_waits[0].wait_id, {"choice": "fix", "note": "fix"})
        st = eng.run(jid)
        # After 1 readiness_changed retry (max_readiness_retries=1), the 2nd pauses at decision
        assert st.phase == "waiting" and st.pending_waits[0].node == "ask_pr_decision"
        assert "PR readiness changed" in (st.pending_waits[0].wait.context or "")
        assert st.state is not None
        env_data = cast(dict[str, Any], st.state)
        persisted_cfg = env_data["setup"]["config"]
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

        eng.reply(jid, st.pending_waits[0].wait_id, {"choice": "fix", "note": "ship"})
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
            pending_views=1,
            pending_merge_state="BLOCKED",
            mergeStateStatus="CLEAN",
            checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
        ),
    )
    ready = wait_for_readiness(repo, head=sha, pr_number=11, poll_seconds=0.01, timeout_seconds=1.0)
    assert ready.ready is True and ready.pending is False and ready.reasons == ()
    assert json.loads(gh_file.read_text())["views"] == 2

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

    base_pr = {
        "number": 11,
        "state": "OPEN",
        "isDraft": False,
        "headRefOid": sha,
        "headRefName": "feat/task",
    }
    monkeypatch.setattr(
        coding_github, "_view_pr", lambda _c, _n=None: coding_github._PrView.model_validate(base_pr)
    )
    assert verify_shipped_pr(repo, expected_head=sha, expected_pr=11) == (11, sha)
    for override, pattern in (
        ({"isDraft": True}, "draft"),
        ({"state": "CLOSED"}, "expected OPEN"),
        ({"headRefOid": "0" * 40}, "does not match expected commit"),
        ({"headRefName": "other-branch"}, "does not match checked-out branch"),
        ({"number": 99}, "does not match expected PR"),
    ):
        monkeypatch.setattr(
            coding_github,
            "_view_pr",
            lambda _c, _n=None, o=override: coding_github._PrView.model_validate({**base_pr, **o}),
        )
        with pytest.raises(ValueError, match=pattern):
            verify_shipped_pr(repo, expected_head=sha, expected_pr=11)
    monkeypatch.setattr(
        coding_github,
        "_view_pr",
        lambda _c, _n=None: (_ for _ in ()).throw(GitHubError("no pull requests found")),
    )
    with pytest.raises(ValueError, match="Could not read pull request via gh"):
        verify_shipped_pr(repo, expected_head=sha)


def test_repair_rejects_noop_after_address_review_and_stop_interrupts_ci_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    assert CodingConfig().readiness_timeout_seconds == 1800.0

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
    noop_rejected = False
    gates = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal commit_step, addressed_sha, noop_rejected, gates
        tool = ctx.active_turn.expects_tool
        check = ctx.active_turn.expects_check
        if tool == "submit_assessment":
            ctx.call_tool(
                "submit_assessment",
                {"difficulty": "low", "rationale": "small change", "branch_name": "feat/task"},
            )
        elif check == "commit":
            commit_step += 1
            _commit(repo, "f.txt", "impl\n", "implement")
            assert not ctx.call_tool("check_done", {}).is_error
        elif tool == "submit_pr_resolution":
            commit_step += 1
            assert addressed_sha in ctx.prompt
            noop = ctx.call_tool(tool, {"responses": []})
            assert noop.is_error and "equals baseline" in noop.text.lower()
            noop_rejected = True
            _commit(repo, "f.txt", "repaired\n", "repair")
            assert not ctx.call_tool(tool, {"responses": []}).is_error
        elif tool == "submit_review_response":
            commit_step += 1
            addressed_sha = _commit(repo, "f.txt", "addressed\n", "address review")
            assert not ctx.call_tool(tool, _fix_all(ctx)).is_error
        elif tool == "submit_code_review":
            # Emit a finding on round 1 so address_review executes and advances head
            bf = ["polish"] if commit_step == 1 else []
            ctx.call_tool(tool, {"approved": not bf, "summary": "nit", "blocking_findings": bf})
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
        assert noop_rejected is True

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
        task="Do task",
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
                reviewer="grok",
                approved=False,
                summary="fix edge",
                blocking_findings=(Finding(id="grok-0123456-1", text="check bounds"),),
                non_blocking_findings=("code polish",),
            ),
        ],
    )

    ar = address_review_prompt(state)
    assert all(tok in ar for tok in ("grok-0123456-1", "check bounds", "fix edge"))
    assert "code polish" not in ar
    rc = review_code_prompt(code_item)
    assert "None" not in rc
    ship_init = ship_pr_prompt(state)
    assert "aaa" in ship_init
    all_p = (coordinate_prompt(state), implement_prompt(state), rc, ar, ship_init)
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
        attempt=1,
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
    assert f"b0..{full_sha}" in simplify_prompt(st_rev0)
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
    assert (
        rev0_repair
        == resolve_pr_feedback_prompt(st_rev0, require_new_commit=True)
        != resolve_pr_feedback_prompt(st_rev0, require_new_commit=False)
    )

    revs1 = (
        CodeRevision(base_sha="b0", head_sha=full_sha),
        CodeRevision(base_sha=full_sha, head_sha="h2"),
    )
    st_rev1 = st_rev0.model_copy(update={"revisions": revs1})
    rev1_repair = resolve_pr_feedback_prompt(st_rev1)
    assert "retry-note" not in rev1_repair and str(tmp_path) not in rev1_repair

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

    # 1:1 constant + placeholder parity between prompt_templates.py and prompts.py
    defined = {k: v for k, v in vars(prompt_templates).items() if not k.startswith("_")}
    prm_path = Path(__file__).resolve().parent.parent / "castle_steward_coding" / "prompts.py"
    prm_tree = ast.parse(prm_path.read_text(encoding="utf-8"))

    def _tpl(e: ast.AST) -> str | None:
        return (
            e.attr
            if isinstance(e, ast.Attribute)
            and isinstance(e.value, ast.Name)
            and e.value.id == "tpl"
            else None
        )

    assert set(defined) == {n for node in ast.walk(prm_tree) if (n := _tpl(node))}
    fmt = string.Formatter()
    for call in (c for c in ast.walk(prm_tree) if isinstance(c, ast.Call)):
        fn = call.func
        name = (
            _tpl(call.args[0])
            if isinstance(fn, ast.Name) and fn.id == "_render" and call.args
            else (_tpl(fn.value) if isinstance(fn, ast.Attribute) and fn.attr == "format" else None)
        )
        if name is not None:
            expected_fields = {f for _, f, _, _ in fmt.parse(defined[name]) if f is not None}
            assert expected_fields == {kw.arg for kw in call.keywords}, f"tpl.{name}"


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
            attempt=1,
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
                    "attempt": 1,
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

    # Every custom submission tool exposes non-empty descriptions; reviewer has no ask*/gate tools.
    reviewer_tools = {
        t.name
        for t in SessionToolHost(
            tmp_path / "mcp-reviewer-scope", CODE_AND_SHIP_WORKFLOW.roles["reviewer"]
        ).list_tools()
    }
    assert reviewer_tools == {"submit_code_review", "check_done"}
    builtin = {"ask", "ask_choice", "ask_code_review", "ask_html_review", "check_done"}
    for role in CODE_AND_SHIP_WORKFLOW.roles.values():
        host = SessionToolHost(tmp_path / f"mcp-{role.name}", role)
        for tool in host.list_tools():
            if tool.name in builtin:
                continue
            assert tool.description and tool.description.strip()
            props = tool.input_schema["properties"]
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
            else ("Coder's responses" not in ctx.prompt)
        )
        ctx.call_tool(
            "submit_code_review",
            {
                "approved": clean,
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
    al_new = _fake_al(h_open)
    with Engine(state_dir=st_dir, agent_layer=al_new, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "ship",
            {
                "checkout": r_new,
                "difficulty": "low",
                "config": {**cfg, "allow_unattended_merge": False},
            },
        ).job_id
        paused = eng.run(jid)
        pw = paused.pending_waits[0]
        assert paused.phase == "waiting" and pw.node == "ask_pr_decision"
        assert isinstance(pw.wait, waits.ChoiceWait) and pw.wait.is_escalation is False
        wait_id = pw.wait_id
    with Engine(state_dir=st_dir, agent_layer=al_new, workflows=_WORKFLOWS) as eng2:
        eng2.reply(jid, wait_id, {"choice": "merge"})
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
        {**gh_base, "number": 55, "url": "https://example.test/pr/55", "headRefOid": ""},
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
        assert t == "submit_gate_decision" and prompt_templates.SHIP_DEFAULT_TASK in ctx.prompt
        ctx.call_tool(t, {"decision": "merge", "reason": "ok"})

    al_skip = _fake_al(h_skip)
    with Engine(state_dir=tmp_path / "st-open", agent_layer=al_skip, workflows=_WORKFLOWS) as eng:
        st3 = eng.run(
            eng.start("ship", {"checkout": r_open, "difficulty": "medium", "config": cfg}).job_id
        )
        assert st3.phase == "completed" and st3.state is not None
        d3 = cast(dict[str, Any], st3.state)
        assert "coordination" not in d3
        assert [c.role for c in al_skip.calls] == ["orchestrator"] and d3["pr"]["number"] == 77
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
            ctx.call_tool(
                t, {"difficulty": "low", "rationale": "small", "branch_name": "feat/task"}
            )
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
                assert "note-1" in ctx.prompt
            else:
                assert all(s not in ctx.prompt for s in ("note-1", "ship tweak"))
            bf = ["x"] if len(heads) <= 3 else ["y"]
            ctx.call_tool(t, {"approved": False, "summary": "r", "blocking_findings": bf})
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
                r_esc, config={"allow_unattended_merge": True, "max_code_review_rounds": 1}
            ),
        ).job_id
        limit_msg = "Reached the limit for code review rounds (1)."
        pwi = {"choice": "proceed_with_instructions", "note": "ship tweak"}
        steps: list[tuple[str, dict[str, Any]]] = [
            (limit_msg, {"choice": "retry", "note": "note-1"}),
            (limit_msg, {"choice": "retry"}),
            (limit_msg, pwi),
        ]
        seen_versions: set[str] = set()
        for expected_reason, reply_val in steps:
            p = eng.run(jid)
            w = p.pending_waits[0]
            assert p.phase == "waiting" and w.node == "escalate_code_review_stuck"
            assert isinstance(w.wait, waits.ChoiceWait) and w.wait.is_escalation is True
            assert w.wait.context is not None and expected_reason in w.wait.context
            assert w.wait.version is not None and w.wait.version not in seen_versions
            seen_versions.add(w.wait.version)
            assert len(w.wait.links) == 1 and isinstance(w.wait.links[0], waits.CommitDiff)
            assert w.wait.links[0].repo == r_esc
            eng.reply(jid, w.wait_id, reply_val, version=w.wait.version)
        # After direct PR repair (no Stage 1 re-review), ask_pr_decision carries rev-0 findings
        appr = eng.run(jid)
        aw = appr.pending_waits[0]
        assert appr.phase == "waiting" and aw.node == "ask_pr_decision"
        assert isinstance(aw.wait, waits.ChoiceWait) and aw.wait.is_escalation is False
        assert "#88" in aw.wait.question and aw.wait.context is not None
        assert "Human-accepted unresolved findings:" in aw.wait.context
        assert "x — fixed" in aw.wait.context
        assert "Deferred findings:" not in aw.wait.context
        eng.reply(jid, aw.wait_id, {"choice": "merge"}, version=aw.wait.version)
        done = eng.run(jid)
        assert done.phase == "completed" and json.loads(gh_file.read_text())["state"] == "MERGED"
        assert cast(dict[str, Any], done.state)["revisions"][0]["review_rounds"] == 1

    # 2. `code`: abort + proceed_with_instructions without a new commit (no re-review / no stall)
    r_ab = _init_worktree(tmp_path, "abort")
    h1 = ""

    def h_ab(ctx: FakeTurnContext) -> None:
        nonlocal h1
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(
                t, {"difficulty": "low", "rationale": "small", "branch_name": "feat/task"}
            )
        elif chk == "commit":
            h1 = _commit(r_ab, "a.py", f"v = {len(al_ab.calls)}\n", "c")
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            ctx.call_tool(t, {"approved": False, "summary": "r", "blocking_findings": ["x"]})
        elif t == "submit_review_response":
            assert "final touch" in ctx.prompt
            fids = cast(list[str], ctx.active_turn.context["finding_ids"])
            resps = [{"finding_id": f, "disposition": "deferred", "reason": "ok"} for f in fids]
            assert not ctx.call_tool(t, {"responses": resps}).is_error

    al_ab = _fake_al(h_ab)
    with Engine(state_dir=tmp_path / "st-ab", agent_layer=al_ab, workflows=_WORKFLOWS) as eng:
        jid_a = eng.start("code", _base_input(r_ab, config={"max_code_review_rounds": 1})).job_id
        pa = eng.run(jid_a)
        assert pa.phase == "waiting" and pa.pending_waits[0].node == "escalate_code_review_stuck"
        n_before = len(al_ab.calls)
        eng.reply(jid_a, pa.pending_waits[0].wait_id, {"choice": "abort"})
        ab = eng.run(jid_a)
        assert ab.phase == "completed" and len(al_ab.calls) == n_before
        assert cast(dict[str, Any], ab.state)["review_escalations"][-1]["action"] == "abort"

        jp = eng.start("code", _base_input(r_ab, config={"max_code_review_rounds": 1})).job_id
        wp = eng.run(jp).pending_waits[0].wait_id
        n_before = len(al_ab.calls)
        eng.reply(jp, wp, {"choice": "proceed_with_instructions", "note": "final touch"})
        done_p = eng.run(jp)
        st_p = cast(dict[str, Any], done_p.state)
        assert done_p.phase == "completed" and len(al_ab.calls) == n_before + 1
        assert st_p["revisions"][0]["head_sha"] == h1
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
    assert CodeReviewFindings(approved=True, summary="ok", non_blocking_findings=("nit",)).approved
    for bad_cr, ctx_cr, pat in (
        ({"approved": False, "summary": "x", "non_blocking_findings": ["nit"]}, None, "at least"),
        (
            {"approved": True, "summary": "x", "still_blocking": ["r-1"]},
            {"open_finding_ids": ["r-1"]},
            "empty",
        ),
        (
            {"approved": False, "summary": "x", "still_blocking": ["r-1", "r-1"]},
            {"open_finding_ids": ["r-1"]},
            "Duplicate",
        ),
        (
            {"approved": False, "summary": "x", "still_blocking": ["r-9"]},
            {"open_finding_ids": ["r-1"]},
            "Unknown",
        ),
        ({"approved": False, "summary": "x", "still_blocking": ["r-1"]}, None, "open_finding_ids"),
    ):
        with pytest.raises(ValidationError, match=pat):
            CodeReviewFindings.model_validate(bad_cr, context=ctx_cr)

    repo = _init_repo(tmp_path, "val")
    base = _git(repo, "rev-parse", "HEAD")
    ctx_val = {"checkout": str(repo), "baseline": base, "finding_ids": ["r-1", "r-2"]}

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

    # PrCommentStatus requires a reason for deferred/disagreed; contexts reject bool coercion.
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
    with pytest.raises(ValidationError):
        PrResolutionSubmission.model_validate(
            {"responses": []},
            context={
                "checkout": str(repo),
                "baseline": base,
                "required_comment_ids": [],
                "known_comment_ids": [],
                "require_new_commit": "false",
            },
        )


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
            ctx.call_tool(
                t, {"difficulty": "low", "rationale": "small", "branch_name": "feat/task"}
            )
        elif chk == "commit":
            _commit(repo, "f.py", "v = 1\n", "impl")
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            if ctx.handle not in rev_handles:
                rev_handles.append(ctx.handle)
            is_first = ctx.handle == rev_handles[0]
            open_ids = cast(list[str], ctx.active_turn.context["open_finding_ids"])
            if addressed == 0:
                assert "Coder's responses" not in ctx.prompt and open_ids == []
                bf = ["recheck-fix", "acc-defer", "no-fix"] if is_first else ["r1-only"]
                extra = {"non_blocking_findings": ["r1-nit"]} if is_first else {}
                ctx.call_tool(
                    t, {"approved": False, "summary": "r1", "blocking_findings": bf, **extra}
                )
            elif addressed == 1:
                # Declined findings are read-only context and rejected if placed in still_blocking.
                assert "Previously declined by the coder" in ctx.prompt
                assert "acc-defer — deferred: follow-up" in ctx.prompt
                assert "no-fix — disagreed: out of scope" in ctx.prompt
                for d_id in declined_ids:
                    assert d_id not in open_ids
                    assert ctx.call_tool(
                        t, {"approved": False, "summary": "bad", "still_blocking": [d_id]}
                    ).is_error
                if is_first:
                    assert "recheck-fix — fixed" in ctx.prompt and "r1-only" not in ctx.prompt
                    assert len(open_ids) == 1
                    res = ctx.call_tool(
                        t, {"approved": False, "summary": "r2", "still_blocking": [open_ids[0]]}
                    )
                    assert not res.is_error
                else:
                    assert "r1-only — fixed" in ctx.prompt and "recheck-fix" not in ctx.prompt
                    assert not ctx.call_tool(t, {"approved": True, "summary": "ok"}).is_error
            else:
                # Round 3 still carries Round 1 declined findings read-only.
                assert "acc-defer — deferred: follow-up" in ctx.prompt
                assert "no-fix — disagreed: out of scope" in ctx.prompt
                if is_first:
                    assert "recheck-fix — fixed" in ctx.prompt
                else:
                    assert "Coder's responses" not in ctx.prompt and open_ids == []
                assert not ctx.call_tool(t, {"approved": True, "summary": "clean"}).is_error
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
        assert w1.node == "ask_pr_decision" and isinstance(w1.wait, waits.ChoiceWait)
        assert w1.wait.is_escalation is False and "#61" in w1.wait.question
        assert w1.wait.context is not None
        assert "g1" in w1.wait.context and "acc-defer" in w1.wait.context
        assert "Disagreed findings:" in w1.wait.context and "no-fix" in w1.wait.context
        assert any(isinstance(r, waits.Link) and "/pr/61" in str(r.url) for r in w1.wait.links)
        assert any(
            isinstance(r, waits.Artifact) and r.name == "merge-context-a1.md" for r in w1.wait.links
        )
        # Flip dirty on the Merge re-check (view 4) -> voids snapshot -> merge_gate escalates
        eng.reply(jid, w1.wait_id, {"choice": "merge"})
        assert eng.run(jid).phase == "waiting"
        w2 = eng.inspect(jid).pending_waits[0]
        assert w2.node == "ask_pr_decision" and isinstance(w2.wait, waits.ChoiceWait)
        assert w2.wait.is_escalation is True and "#61" in w2.wait.question
        assert w2.wait.context is not None and "g2" in w2.wait.context
        eng.reply(jid, w2.wait_id, {"choice": "stop"})
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        reloaded = CodeAndShipState.model_validate(cast(dict[str, Any], done.state))
        assert {d.text for d in reloaded.deferred_findings()} == {"acc-defer"}
        assert {d.text for d in reloaded.disagreed_findings()} == {"no-fix"}

    # Declining every finding without committing exits Stage 1 cleanly (no escalation) and surfaces
    # deferred/disagreed findings on ask_human_code_review.
    repo_dec = _init_worktree(tmp_path, "decline-exit", gitignore_path=None)

    def h_decline(ctx: FakeTurnContext) -> None:
        t = ctx.active_turn.expects_tool
        if t == "submit_code_review":
            ctx.call_tool(t, {"approved": False, "summary": "r1", "blocking_findings": ["nit"]})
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
        assert w_h.wait.context is not None and "Disagreed findings:" in w_h.wait.context
        assert "not a bug" in w_h.wait.context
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
    base = _git(repo, "rev-parse", "HEAD")
    ctx: dict[str, Any] = {
        "checkout": str(repo),
        "baseline": base,
        "required_comment_ids": ["thread-1"],
        "known_comment_ids": ["thread-1", "comment-2"],
        "require_new_commit": False,
    }
    r1 = _pr_resp("thread-1", "deferred", "a")
    for resps, extra, pat in (
        ([], {}, "Missing disposition"),
        ([r1, _pr_resp("thread-1", "disagreed", "a")], {}, "Duplicate"),
        ([r1, _pr_resp("comment-99", "deferred", "a")], {}, "Unknown"),
        ([_pr_resp("thread-1")], {}, "equals baseline"),
        ([r1], {"require_new_commit": True}, "equals baseline"),
    ):
        with pytest.raises(ValidationError, match=pat):
            PrResolutionSubmission.model_validate({"responses": resps}, context={**ctx, **extra})
    PrResolutionSubmission.model_validate({"responses": [r1]}, context=ctx)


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
    res, updated = merge_pr_exact_head(
        repo,
        19,
        sha,
        expected_comment_keys=frozenset(c.key for c in comments),
        excluded_reply_ids={"thread": {11}, "comment": {41}},
    )
    assert res.status == "readiness_changed" and updated is not None
    assert updated[2].key != comments[2].key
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
    repo, head0, gh_file, ship_in = _ship_fixture(
        tmp_path,
        monkeypatch,
        "pr-fb-e2e",
        51,
        config={"max_auto_resolutions": 3},
        checks=[{"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}],
        review_threads=[_gh_thread(_gh_tcomment(101, "guard zero"))],
    )
    st0 = json.loads(gh_file.read_text())
    st0["reviews"] = [_gh_review(201, "CHANGES_REQUESTED", head0, "rename helper")]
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
        assert "Deferred PR comments:\n- [thread-101]" in w1.wait.context
        assert "Disagreed PR comments:\n- [review-201]" in w1.wait.context
        assert [c.expects_tool or c.expects_check for c in al.calls if c.role == "coder"] == [
            "submit_pr_resolution"
        ]

        eng.reply(jid, w1.wait_id, {"choice": "merge"})
        p2 = eng.run(jid)
        w2 = p2.pending_waits[0]
        assert p2.phase == "waiting" and w2.node == "ask_pr_decision"
        assert "Deferred PR comments" not in (w2.wait.context or "")
        eng.reply(jid, w2.wait_id, {"choice": "merge"})
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        assert (
            ShipState.model_validate(cast(dict[str, Any], done.state)).deferred_pr_comments() == ()
        )
        posted = json.loads(gh_file.read_text())["posted_replies"]
        assert [p["body"] for p in posted] == [
            "Deferred. later",
            "In response to https://example.test/r/201:\n\nDisagreed. clear",
            f"Fixed in {heads[-1]}.",
        ]
        assert posted[0]["endpoint"].endswith("/pulls/51/comments/101/replies")
        assert posted[1]["endpoint"].endswith("/issues/51/comments")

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

    # Fix instructions expire after reply-only round; gate request_changes with
    # only an optional comment still requires a new commit
    r_esc, _, gh_esc, ship_esc = _ship_fixture(
        tmp_path,
        monkeypatch,
        "reply-only-esc",
        53,
        config={"max_auto_resolutions": 2},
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
            payload: dict[str, Any] = {"responses": [_pr_resp("thread-30", "deferred", "later")]}
        else:
            assert "keep-scope-tight" not in ctx.prompt
            bypass = ctx.call_tool(
                "submit_pr_resolution",
                {"responses": [_pr_resp("comment-99", "deferred", "skip")]},
            )
            assert bypass.is_error and "equals baseline" in bypass.text.lower()
            _commit(r_esc, "app.py", "a = 2\n", "fix")
            payload = {"responses": []}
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
            {"choice": "fix", "note": "keep-scope-tight"},
        )
        # Fix grants 1 bounded turn, so gate-2 request_changes returns cleanly to ask_pr_decision
        paused2 = eng.run(jid)
        assert paused2.phase == "waiting" and paused2.pending_waits[0].node == "ask_pr_decision"
        eng.reply(jid, paused2.pending_waits[0].wait_id, {"choice": "fix"})
        assert eng.run(jid).phase == "completed" and esc_resolves == 2 and esc_gates == 3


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
                ctx.call_tool(
                    t, {"difficulty": "low", "rationale": "small", "branch_name": "feat/task"}
                )
            elif chk == "commit":
                heads.append(_commit(repo, "app.py", "v = 1\n", "impl"))
                assert not ctx.call_tool("check_done", {}).is_error
            elif t == "submit_code_review":
                if len(heads) == 2:
                    assert f"{heads[0]}..{heads[1]}" in ctx.prompt
                ctx.call_tool(t, {"approved": True, "summary": "ok"})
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

    _run_ship_comments("hcr-small", needs_cr=False, needs_hr=False)
    _run_ship_comments("hcr-big", needs_cr=True, needs_hr=True)


def test_human_code_review_request_changes_cap_and_zero_commit_loop(tmp_path: Path) -> None:
    # 1. Request changes + commit: triage cannot waive, delta review capped at 2 passes
    r_cap = _init_worktree(tmp_path, "hcr-cap", gitignore_path=None)
    heads: list[str] = []

    def h_cap(ctx: FakeTurnContext) -> None:
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(
                t, {"difficulty": "low", "rationale": "small", "branch_name": "feat/task"}
            )
        elif chk == "commit":
            heads.append(_commit(r_cap, "f.py", "v = 1\n", "impl"))
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            clean = len(heads) == 1
            ctx.call_tool(
                t, {"approved": clean, "summary": "r", "blocking_findings": [] if clean else ["x"]}
            )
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
                },
            ),
        ).job_id
        w1 = eng.run(jid).pending_waits[0]
        assert w1.node == "human_code_review"
        eng.reply(jid, w1.wait_id, {"approved": False, "summary": "add guard"})
        ws = eng.run(jid).pending_waits[0]
        assert ws.node == "escalate_code_review_stuck" and ws.wait.context is not None
        assert "Reached the limit for code review rounds (2)." in ws.wait.context
        assert "rounds 2/2" in ws.wait.context
        eng.reply(jid, ws.wait_id, {"choice": "proceed"})
        w2 = eng.run(jid).pending_waits[0]
        assert w2.node == "human_code_review" and isinstance(w2.wait, waits.CodeReviewWait)
        assert isinstance(w2.wait.diff, waits.CommitDiff)
        assert (w2.wait.diff.base, w2.wait.diff.head) == (heads[0], heads[-1])
        assert w2.wait.context is not None and "Added guard" in w2.wait.context
        assert "agent tried to waive" not in w2.wait.context
        eng.reply(jid, w2.wait_id, {"approved": True})
        assert eng.run(jid).phase == "completed"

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
        assert all(c.allowed_skills is None for c in al_zero.calls)
        eng.reply(jid, w2.wait_id, {"approved": True}, version=w2.wait.version)
        assert eng.run(jid).phase == "completed"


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
        n: i.model_copy(
            update={"session_mcp": n != "grok", "session_skills": n not in {"grok", "muse"}}
        )
        for n, i in _ALL_AGENTS.items()
    }
    quota = QuotaSnapshot(
        by_agent={"muse": QuotaReading(status="unavailable", reason="timeout", blocked=False)}
    )
    al_sc = _fake_al(handler, available_agents=no_sec, quota=quota)
    cfg = {"allowed_skills": {"orchestrator": ["s0"], "coder": ["s1", "s2"], "reviewer": []}}
    with Engine(state_dir=tmp_path / "sc", agent_layer=al_sc, workflows=_WORKFLOWS) as eng:
        jid = eng.start("code", _base_input(repo, config=cfg)).job_id
        assert eng.run(jid).phase == "completed"
        state = CodeState.model_validate(eng.inspect(jid).state)
    assert state.assignment is not None
    cands = {c.profile: c for c in state.assignment.candidates}
    assert cands["grok"].available == no_sec["grok"]
    assert cands["muse"].quota == QuotaReading(status="unavailable", reason="timeout")
    starts = [(c.role, c.allowed_skills) for c in al_sc.calls if not c.is_continue]
    assert all(c.agent.agent not in {"grok", "muse"} for c in al_sc.calls)
    assert ("orchestrator", ("s0",)) in starts and ("coder", ("s1", "s2")) in starts
    assert sum(1 for role, sk in starts if role == "reviewer" and sk == ()) == 2

    for role, skills in (("orchestrator", []), ("coder", ["s1"]), ("reviewer", [])):
        al_f = _fake_al(handler, available_agents=_ALL_AGENTS)
        with (
            Engine(state_dir=tmp_path / f"f-{role}", agent_layer=al_f, workflows=_WORKFLOWS) as eng,
            pytest.raises(ValueError, match=r"session_skills.*agent-layer"),
        ):
            eng.run(
                eng.start(
                    "code", _base_input(repo, config={"allowed_skills": {role: skills}})
                ).job_id
            )
        assert al_f.calls == []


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


def test_mid_run_reviewer_fallback_finding_handoff_drop_and_floor(tmp_path: Path) -> None:
    # 1) Runtime failure swaps immediately (preserving sibling & burning failed family), and a
    #    proactive round-2 quota block swaps again while handing off orphaned blocking findings.
    repo = _init_worktree(tmp_path, "fallback")
    commits = 0
    seen_prior: list[tuple[str, list[str]]] = []
    quota = _quota_snap(
        claude=(False, 0.2), antigravity=(False, 0.3), grok=(False, 0.2), muse=(False, 0.8)
    )

    def on_commit(ctx: FakeTurnContext) -> None:
        nonlocal commits
        commits += 1
        _commit(repo, "a.py", f"v = {commits}\n", f"a{commits}")
        assert not ctx.call_tool("check_done", {}).is_error

    def on_review(ctx: FakeTurnContext) -> FakeTurnOutcome | None:
        if ctx.agent.agent == "claude":
            return FakeTurnOutcome(state="failed", error="API error 429")
        pids = list(cast(list[str], ctx.active_turn.context.get("open_finding_ids", [])))
        seen_prior.append((ctx.agent.agent, pids))
        findings = ["fix edge"] if commits == 1 and ctx.agent.agent == "grok" else []
        assert not ctx.call_tool(
            "submit_code_review",
            {"approved": not findings, "summary": "ok", "blocking_findings": findings},
        ).is_error
        return None

    def on_response(ctx: FakeTurnContext) -> None:
        nonlocal commits, quota
        commits += 1
        _commit(repo, "a.py", f"v = {commits}\n", f"a{commits}")
        fids = cast(list[str], ctx.active_turn.context["finding_ids"])
        assert not ctx.call_tool(
            "submit_review_response",
            {"responses": [{"finding_id": f, "disposition": "fixed"} for f in fids]},
        ).is_error
        quota = _quota_snap(
            claude=(False, 0.1), antigravity=(False, 0.3), grok=(True, None), muse=(False, 0.9)
        )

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
        assert [r.profile for r in reloaded.assignment.reviewers] == ["neon_high", "muse"]
        assert reloaded.burned_reviewer_agents() == frozenset({"claude"})
        assert any(agent == "muse" and pids for agent, pids in seen_prior)
        assert any(
            isinstance(e, events.JobWarningEvent) and e.code == "reviewer_reassigned"
            for e in eng.events(jid)
        )
    assert [c.agent.agent for c in al.calls if c.role == "reviewer"].count("grok") == 1

    # 2) High difficulty (3 reviewers) degrades 3 -> 2 when no 4th family is usable.
    repo_b = _init_worktree(tmp_path, "drop")
    al_b = _fake_al(
        _make_coding_handler(
            repo_b,
            difficulty="high",
            overrides={
                "submit_code_review": lambda ctx: (
                    FakeTurnOutcome(state="failed", error="timeout")
                    if ctx.agent.agent == "grok"
                    else ctx.call_tool("submit_code_review", {"approved": True, "summary": "ok"})
                )
            },
        ),
        quota=_quota_snap(claude=(False, 0.6), grok=(False, 0.2), muse=(True, None)),
    )
    with Engine(state_dir=tmp_path / "st-b", agent_layer=al_b, workflows=_WORKFLOWS) as eng:
        st_b = eng.run(eng.start("code", _base_input(repo_b)).job_id)
        assert st_b.phase == "completed" and st_b.state is not None
        state_b = CodeState.model_validate(cast(dict[str, Any], st_b.state))
        assert state_b.assignment is not None
        assert [r.profile for r in state_b.assignment.reviewers] == ["sol_high", "opus_high"]

    # 3) < 2 surviving reviewers fails cleanly with the provider error.
    repo_c = _init_worktree(tmp_path, "floor")
    al_c = _fake_al(
        _make_coding_handler(
            repo_c,
            difficulty="medium",
            overrides={
                "submit_code_review": lambda ctx: (
                    FakeTurnOutcome(state="failed", error="API error 429")
                    if ctx.agent.agent == "claude"
                    else ctx.call_tool("submit_code_review", {"approved": True, "summary": "ok"})
                )
            },
        ),
        quota=_quota_snap(
            claude=(False, 0.2), grok=(False, 0.3), antigravity=(True, None), muse=(True, None)
        ),
    )
    with (
        Engine(state_dir=tmp_path / "st-c", agent_layer=al_c, workflows=_WORKFLOWS) as eng,
        pytest.raises(TurnFailedError, match="API error 429"),
    ):
        eng.run(eng.start("code", _base_input(repo_c)).job_id)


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

    assert github.cleanup_merged_branch(wt, 9) == "feat/clean-me"
    assert github.current_branch(wt) == "HEAD"
    assert github.current_branch(repo) == "main"
    assert _git(repo, "branch", "--list", "feat/clean-me") == ""


def test_github_wire_validation_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from castle_steward_coding import github

    repo = _init_repo(tmp_path, "fail-closed")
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
        github.cleanup_merged_branch(repo, 16)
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
    assert "#42" in w.question and "Fix timeout" in w.question and w.context is not None
    assert "Touches auth." in w.context and head not in w.context and head[:12] in w.context
    assert w.is_escalation is False and [o.id for o in w.options] == ["merge", "fix", "stop"]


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
        assert w1.node == "ask_pr_decision" and isinstance(w1.wait, waits.ChoiceWait)
        assert w1.wait.is_escalation is True
        assert w1.wait.question == "PR #55 needs a decision: Fix header"
        assert [o.id for o in w1.wait.options] == ["merge", "fix", "stop"]
        assert w1.wait.options[0].label == "Recheck and merge if ready"
        assert w1.wait.options[1].note is waits.NotePolicy.OPTIONAL

        # While still failing, Merge re-checks and returns via merge_gate without launching coder.
        eng.reply(jid, w1.wait_id, {"choice": "merge"})
        w2 = eng.run(jid).pending_waits[0]
        assert w2.node == "ask_pr_decision" and gates == 2

        # Once green with the same snapshot, Merge fast-paths straight to merge (skips merge_gate!).
        gh_data = json.loads(gh_file.read_text(encoding="utf-8"))
        gh_data["checks"] = [{"name": "mar", "status": "COMPLETED", "conclusion": "SUCCESS"}]
        gh_file.write_text(json.dumps(gh_data), encoding="utf-8")
        eng.reply(jid, w2.wait_id, {"choice": "merge"})
        assert eng.run(jid).phase == "completed" and gates == 2
        assert json.loads(gh_file.read_text(encoding="utf-8"))["state"] == "MERGED"

    # Pending readiness timeout routes directly to ask_pr_decision (0 coder turns, 0 gate turns);
    # a brand-new bot comment invalidates Merge snapshot certification and enters merge_gate.
    repo2 = _init_worktree(tmp_path, "pending-and-new-cmt")
    head2 = _git(repo2, "rev-parse", "HEAD")
    gh_p = _install_fake_gh(
        tmp_path / "gh-pending",
        monkeypatch,
        {**_gh_pr_state(56, head2), "pending_views": 2},
    )
    gates2 = 0

    def handler2(ctx: FakeTurnContext) -> None:
        nonlocal gates2
        assert ctx.active_turn.expects_tool == "submit_gate_decision"
        gates2 += 1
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
        assert (
            wp.node == "ask_pr_decision" and isinstance(wp.wait, waits.ChoiceWait) and gates2 == 0
        )
        assert wp.wait.options[0].label == "Merge PR when checks are green"
        # Before replying Merge, a new bot comment arrives and checks finish: snapshot must void.
        d = json.loads(gh_p.read_text(encoding="utf-8"))
        d["pending_views"] = 0
        d["review_threads"] = [_gh_thread(_gh_tcomment(701, "new blocker"))]
        gh_p.write_text(json.dumps(d), encoding="utf-8")
        eng2.reply(jid2, wp.wait_id, {"choice": "merge"})
        wp2 = eng2.run(jid2).pending_waits[0]
        assert wp2.node == "ask_pr_decision" and isinstance(wp2.wait, waits.ChoiceWait)
        assert gates2 == 1 and wp2.wait.options[0].label == "Merge PR"
        # Confirming Merge on the updated snapshot (now containing thread-701) merges cleanly.
        eng2.reply(jid2, wp2.wait_id, {"choice": "merge"})
        assert eng2.run(jid2).phase == "completed" and gates2 == 1
        assert json.loads(gh_p.read_text(encoding="utf-8"))["state"] == "MERGED"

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
        assert w_plan.node == "ask_pr_decision" and isinstance(w_plan.wait, waits.ChoiceWait)
        assert w_plan.wait.is_escalation is False
        assert w_plan.wait.options[0].label == "Merge PR"
        assert w_plan.wait.options[1].note is waits.NotePolicy.REQUIRED
        with pytest.raises(ValueError, match="note"):
            eng3.reply(jid3, w_plan.wait_id, {"choice": "fix"})


def test_simplify_pass_threshold_and_behavior(tmp_path: Path) -> None:
    def _run(
        name: str, *, lines: int, review_lines: int = 0, simplify_edits: bool
    ) -> tuple[CodingWorkflowStats, int, str, str]:
        repo = _init_worktree(tmp_path, name, gitignore_path=None)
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
            reviewed_heads.append(_git(repo, "rev-parse", "HEAD"))
            if review_lines and rounds == 0:
                rounds += 1
                ctx.call_tool(
                    "submit_code_review",
                    {"approved": False, "summary": "expand", "blocking_findings": ["add more"]},
                )
            else:
                ctx.call_tool("submit_code_review", {"approved": True, "summary": "clean"})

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
            state_dict = cast(dict[str, Any], st.state)
            final_head = state_dict["revisions"][0]["head_sha"]
            assert state_dict["revisions"][0]["pre_simplify_sha"] == pre_simplify_head
            assert reviewed_heads and reviewed_heads[-1] == pre_simplify_head
            assigned = AgentSpec.model_validate(state_dict["assignment"]["simplifier"])
            assert assigned in (AgentProfiles().fable_high, AgentProfiles().carbon_high)
            assert all(a == assigned for a in simplify_agents)
            stats = CodingWorkflowStats.model_validate(eng.stats()[0].workflow_stats)
            assert stats.simplifier_model == assigned.model
            return stats, len(simplify_agents), pre_simplify_head, final_head

    # <= 50 net lines skips simplify_pass entirely
    small, small_calls, small_pre, small_final = _run("small", lines=50, simplify_edits=False)
    assert small_calls == 0 and small_final == small_pre and small.post_simplify_diff is None
    assert small.pre_simplify_diff == small.final_diff == DiffStats(files=1, added=50, deleted=0)
    assert small.commit_count == 1

    # > 50 net lines runs simplify_pass after Stage 1 review (both no-op and simplifying commit)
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
    merged, _ = merge_pr_exact_head(
        repo,
        21,
        sha,
        merge_method="squash",
        expected_comment_keys=frozenset(),
        excluded_reply_ids={},
    )
    assert merged.status == "merged"

    # 2. Failing non-required check + still-running check -> stays pending instead of failing early.
    _install_fake_gh(
        tmp_path / "gh-pend",
        monkeypatch,
        _gh_pr_state(
            22,
            sha,
            mergeStateStatus="UNSTABLE",
            checks=[*rest_checks, {"name": "mar", "status": "IN_PROGRESS", "conclusion": ""}],
            required_checks=[{"name": "ci", "state": "SUCCESS", "bucket": "pass"}],
        ),
    )
    pend = pr_readiness(repo, sha, pr_number=22)
    assert pend.ready is False and pend.pending is True
    assert pend.reasons == ("check 'mar' is IN_PROGRESS",)

    # 3. Fails closed when no required checks exist or a required check failed.
    for tag, expected_substr, extra in (
        ("no-req", "mergeStateStatus is UNSTABLE", {}),
        ("empty-req", "mergeStateStatus is UNSTABLE", {"required_checks": []}),
        (
            "req-fail",
            "check 'ci' concluded FAILURE",
            {"required_checks": [{"name": "ci", "state": "FAILURE", "bucket": "fail"}]},
        ),
    ):
        _install_fake_gh(
            tmp_path / f"gh-{tag}",
            monkeypatch,
            _gh_pr_state(23, sha, mergeStateStatus="UNSTABLE", checks=rest_checks, **extra),
        )
        res = pr_readiness(repo, sha, pr_number=23)
        assert res.ready is False and res.pending is False
        assert any(expected_substr in r for r in res.reasons)


def test_merge_pr_exact_head_auto_detects_allowed_merge_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    cases: tuple[tuple[MergeMethodPreference, int], ...] = (("auto", 1), ("merge", 0))
    for method, views in cases:
        state = {**_gh_pr_state(7, sha), "squashMergeAllowed": False, "rebaseMergeAllowed": False}
        gh = _install_fake_gh(tmp_path / f"gh-{method}", monkeypatch, state)
        res, _ = merge_pr_exact_head(
            repo,
            7,
            sha,
            merge_method=method,
            expected_comment_keys=frozenset(),
            excluded_reply_ids={},
        )
        saved = json.loads(gh.read_text(encoding="utf-8"))
        assert res.status == "merged" and saved["merge_method"] == "--merge"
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
    ctx = w.context or ""
    assert w.is_escalation is True
    assert "https://example.test/t/1" in ctx and "a.py:9" in ctx and "Codex" not in ctx


def test_coding_diff_prefers_full_pr_range_on_ship_and_falls_back_to_working_tree(
    tmp_path: Path,
) -> None:
    from castle_steward_coding.workflows import coding_diff

    b, h1, h2 = "a" * 40, "b" * 40, "c" * 40
    r = PrReadiness(
        pr_number=9,
        title="Fix",
        url="https://x/9",
        head_sha=h1,
        head_branch="f",
        base_branch="main",
        ready=True,
    )
    ship_state = ShipState(
        input=ShipInput(checkout=tmp_path, difficulty="low"),
        revisions=(CodeRevision(base_sha=b, head_sha=h2),),
        pr=PullRequest(number=9, attempts=(PrAttempt(head_sha=h1, readiness=r),)),
    )
    assert coding_diff(ship_state) == waits.CommitDiff(
        repo=tmp_path, base="main", head=h2, merge_base=True, label=f"Diff main..{h2[:12]}"
    )
    code_state = CodeState(
        input=CodeInput(checkout=tmp_path, task="t"),
        worktree=tmp_path,
        revisions=(CodeRevision(base_sha=b, head_sha=h1),),
    )
    assert coding_diff(code_state) == waits.CommitDiff(
        repo=tmp_path, base=b, head=h1, label=f"Diff {b[:12]}..{h1[:12]}"
    )
    assert coding_diff(
        CodeState(input=CodeInput(checkout=tmp_path, task="t"), worktree=tmp_path)
    ) == waits.WorkingTreeDiff(repo=tmp_path, label="Working tree diff")
    assert coding_diff(CodeState(input=CodeInput(checkout=tmp_path, task="t"))) is None
    # After an engine-created worktree is removed on merge, CommitDiff falls back to input.checkout.
    removed_wt = tmp_path / "deleted-wt"
    assert coding_diff(
        CodeState(
            input=CodeInput(checkout=tmp_path, task="t"),
            worktree=removed_wt,
            worktree_created=True,
            revisions=(CodeRevision(base_sha=b, head_sha=h1),),
        )
    ) == waits.CommitDiff(repo=tmp_path, base=b, head=h1, label=f"Diff {b[:12]}..{h1[:12]}")
    assert (
        coding_diff(
            CodeState(
                input=CodeInput(checkout=tmp_path, task="t"),
                worktree=removed_wt,
                worktree_created=True,
            )
        )
        is None
    )


def test_engine_owned_worktree_creation_dirty_main_lifecycle_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, origin = _init_repo_with_origin(tmp_path, "main-dirty")
    # Advance origin/main via a second clone so prepare_worktree must fetch fresh origin/main.
    pusher = tmp_path / "pusher"
    _git(tmp_path, "clone", str(origin), str(pusher))
    origin_head = _commit(pusher, "upstream.txt", "from-origin\n", "upstream commit")
    _git(pusher, "push", "origin", "main")

    # Leave uncommitted tracked, untracked, and .gitignore WIP on the user's primary main checkout.
    local_main_sha = _git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_text("dirty wip\n", encoding="utf-8")
    (repo / ".gitignore").write_text("# temporarily removed ignore rule\n", encoding="utf-8")
    (repo / "wip.txt").write_text("untracked wip\n", encoding="utf-8")

    expected_wt = (repo / ".agent-layer/worktrees/feat-engine-owned-worktrees").resolve()
    gh_file = _install_fake_gh(
        tmp_path / "gh-wt-create",
        monkeypatch,
        _gh_pr_state(41, headRefName="feat/engine-owned-worktrees"),
    )
    seen_workdirs: list[tuple[str, Path]] = []

    def handler(ctx: FakeTurnContext) -> None:
        key = ctx.active_turn.expects_tool or ctx.active_turn.expects_check or ""
        seen_workdirs.append((key, ctx.workdir))
        if key == "submit_assessment":
            assert ctx.workdir == repo.resolve()
            assert not ctx.call_tool(
                key,
                {
                    "difficulty": "low",
                    "rationale": "focused change",
                    "branch_name": "feat/engine-owned-worktrees",
                },
            ).is_error
        elif key == "commit":
            assert ctx.workdir == expected_wt
            assert (ctx.workdir / "upstream.txt").read_text(encoding="utf-8") == "from-origin\n"
            assert not (ctx.workdir / "wip.txt").exists()
            _commit(ctx.workdir, "feature.py", "ok = True\n", "implement")
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_code_review":
            assert ctx.workdir == expected_wt
            ctx.call_tool(key, {"approved": True, "summary": "lgtm"})
        elif key == "pr":
            assert ctx.workdir == expected_wt
            _sync_gh_head(gh_file, _git(ctx.workdir, "rev-parse", "HEAD"))
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_gate_decision":
            assert ctx.workdir == expected_wt
            ctx.call_tool(key, {"decision": "merge", "reason": "clean"})

    al = _fake_al(handler)
    with Engine(state_dir=tmp_path / "st-create", agent_layer=al, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship",
            _base_input(
                repo,
                config={"allow_unattended_merge": True, "require_human_code_review": True},
            ),
        ).job_id
        assert eng.inspect(jid).target_path == str(repo.resolve())

        paused = eng.run(jid)
        assert paused.phase == "waiting" and paused.pending_waits[0].node == "human_code_review"
        assert paused.target_path == str(expected_wt)
        assert isinstance(paused.diff, waits.CommitDiff) and paused.diff.repo == expected_wt
        wait_spec = paused.pending_waits[0].wait
        assert isinstance(wait_spec, waits.CodeReviewWait)
        assert isinstance(wait_spec.diff, waits.CommitDiff) and wait_spec.diff.repo == expected_wt
        assert _git(expected_wt, "rev-parse", "--abbrev-ref", "HEAD") == (
            "feat/engine-owned-worktrees"
        )
        assert _git(expected_wt, "rev-parse", "HEAD~1") == origin_head
        # --no-track ensures the new branch does not track origin/main.
        from castle_steward_coding import github as coding_github

        assert (
            coding_github.run_git(
                expected_wt,
                "config",
                "--get",
                "branch.feat/engine-owned-worktrees.merge",
                check=False,
            ).returncode
            != 0
        )

        eng.reply(jid, paused.pending_waits[0].wait_id, {"approved": True})
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        reloaded = CodeAndShipState.model_validate(cast(dict[str, Any], done.state))
        assert reloaded.worktree == expected_wt and reloaded.worktree_created is True
        assert reloaded.pr is not None and reloaded.pr.current.merge is not None
        assert reloaded.pr.current.merge.cleaned_branch == "feat/engine-owned-worktrees"
        # Option 2: engine-created linked worktree is removed on verified clean merge.
        assert not expected_wt.exists()
        assert _git(repo, "branch", "--list", "feat/engine-owned-worktrees") == ""
        # Post-merge diff falls back cleanly to main repo's object store.
        post_diff = eng.resolve_job_diff(jid)
        assert isinstance(post_diff, waits.CommitDiff) and post_diff.repo == repo.resolve()

    # Main checkout remains completely untouched with all dirty WIP preserved.
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert _git(repo, "rev-parse", "HEAD") == local_main_sha
    assert (repo / "README.md").read_text(encoding="utf-8") == "dirty wip\n"
    assert (repo / ".gitignore").read_text(encoding="utf-8") == (
        "# temporarily removed ignore rule\n"
    )
    assert (repo / "wip.txt").read_text(encoding="utf-8") == "untracked wip\n"

    # Crash-resume cleanup: if engine-created worktree was already removed, branch still cleans
    # safely via fallback_repo even while the main repo holds dirty WIP.
    _git(repo, "branch", "feat/already-removed-wt", origin_head)
    _install_fake_gh(
        tmp_path / "gh-crash-clean",
        monkeypatch,
        _gh_pr_state(42, origin_head, state="MERGED", headRefName="feat/already-removed-wt"),
    )
    from castle_steward_coding import github as coding_github

    assert (
        coding_github.cleanup_merged_branch(
            repo / ".agent-layer/worktrees/feat-already-removed-wt",
            42,
            remove_worktree=True,
            fallback_repo=repo,
        )
        == "feat/already-removed-wt"
    )
    assert _git(repo, "branch", "--list", "feat/already-removed-wt") == ""

    # Failed or abandoned jobs NEVER auto-delete created worktrees.
    fail_wt = (repo / ".agent-layer/worktrees/fix-keep-on-fail").resolve()
    al_fail = _fake_al(
        _make_coding_handler(
            repo,
            branch_name="fix/keep-on-fail",
            overrides={
                "commit": lambda _ctx: FakeTurnOutcome(state="failed", error="provider crash")
            },
        )
    )
    with Engine(
        state_dir=tmp_path / "st-fail-keep", agent_layer=al_fail, workflows=_WORKFLOWS
    ) as e:
        jid_f = e.start("code", _base_input(repo)).job_id
        with pytest.raises(TurnFailedError):
            e.run(jid_f)
        assert fail_wt.is_dir()
        e.abandon(jid_f)
        assert fail_wt.is_dir()


@pytest.mark.parametrize("collision_kind", ["local_branch", "origin_branch", "directory"])
def test_worktree_branch_and_directory_collisions_append_job8(
    tmp_path: Path, collision_kind: str
) -> None:
    # Also validate CoordinationAssessment branch_name constraints once.
    if collision_kind == "local_branch":
        for good in (
            "fix/worktree-gitignore-coverage",
            "feat/engine-owned-worktrees",
            "chore/upgrade-cli-pins",
        ):
            assert (
                CoordinationAssessment(
                    difficulty="low", rationale="ok", branch_name=good
                ).branch_name
                == good
            )
        for bad in (
            "main",
            "Feat/Upper",
            "feat/bad_underscore",
            "feat/bad..dots",
            "feat/trailing-",
            "feat/-leading",
            "feat/a/b",
            "feat/" + "a" * 60,
        ):
            with pytest.raises(ValidationError):
                CoordinationAssessment(difficulty="low", rationale="ok", branch_name=bad)

    repo, origin = _init_repo_with_origin(tmp_path, f"col-{collision_kind}")
    branch = "fix/worktree-gitignore-coverage"
    base_dir = repo / ".agent-layer/worktrees/fix-worktree-gitignore-coverage"
    if collision_kind == "local_branch":
        _git(repo, "branch", branch)
    elif collision_kind == "origin_branch":
        remote_clone = tmp_path / "remote-clone"
        _git(tmp_path, "clone", str(origin), str(remote_clone))
        _git(remote_clone, "checkout", "-b", branch)
        _commit(remote_clone, "r.txt", "remote\n", "remote branch")
        _git(remote_clone, "push", "origin", branch)
    else:
        base_dir.mkdir(parents=True)
        (base_dir / "keep.txt").write_text("existing\n", encoding="utf-8")

    al = _fake_al(_make_coding_handler(repo, branch_name=branch))
    with Engine(
        state_dir=tmp_path / f"st-{collision_kind}", agent_layer=al, workflows=_WORKFLOWS
    ) as e:
        jid = e.start("code", _base_input(repo)).job_id
        st = e.run(jid)
        assert st.phase == "completed" and st.state is not None
        job8 = jid.hex[:8]
        expected_branch = f"{branch}-{job8}"
        expected_wt = (
            repo / f".agent-layer/worktrees/fix-worktree-gitignore-coverage-{job8}"
        ).resolve()
        reloaded = CodeState.model_validate(cast(dict[str, Any], st.state))
        assert reloaded.worktree == expected_wt and reloaded.worktree_created is True
        assert st.target_path == str(expected_wt)
        assert _git(expected_wt, "rev-parse", "--abbrev-ref", "HEAD") == expected_branch


def test_worktree_reuse_and_default_branch_worktree_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Existing linked feature worktree without `origin` is reused directly & not deleted on merge
    wt = _init_worktree(tmp_path, "reused-wt", branch="feat/existing-work")
    gh_file = _install_fake_gh(
        tmp_path / "gh-reuse", monkeypatch, _gh_pr_state(61, headRefName="feat/existing-work")
    )
    al_reuse = _fake_al(
        _make_coding_handler(wt, gh_file=gh_file, branch_name="feat/ignored-new-name")
    )
    with Engine(state_dir=tmp_path / "st-reuse", agent_layer=al_reuse, workflows=_WORKFLOWS) as eng:
        jid = eng.start(
            "code-and-ship", _base_input(wt, config={"allow_unattended_merge": True})
        ).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        reloaded = CodeAndShipState.model_validate(cast(dict[str, Any], st.state))
        assert reloaded.worktree == wt.resolve() and reloaded.worktree_created is False
        assert not (wt / ".agent-layer/worktrees").exists()
        # Option 2: user-created/reused worktree directory stays on disk (HEAD detached).
        assert wt.is_dir() and _git(wt, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"

    # 2. Linked worktree checked out on origin's custom default branch (`develop`), even when
    #    local `refs/remotes/origin/HEAD` is absent: `code` creates a sibling worktree (never
    #    nested) and `ship` refuses it.
    repo, _origin = _init_repo_with_origin(tmp_path, "dev-repo", default_branch="develop")
    _git(repo, "symbolic-ref", "-d", "refs/remotes/origin/HEAD")
    _git(repo, "checkout", "--detach", "HEAD")
    wt_dev = tmp_path / "wt-on-develop"
    _git(repo, "worktree", "add", str(wt_dev), "develop")
    al_dev = _fake_al(_make_coding_handler(wt_dev, branch_name="feat/from-develop"))
    with Engine(state_dir=tmp_path / "st-dev", agent_layer=al_dev, workflows=_WORKFLOWS) as eng:
        with pytest.raises(ValueError, match="default branch 'develop'"):
            eng.run(eng.start("ship", {"checkout": wt_dev, "difficulty": "low"}).job_id)
        st_dev = eng.run(eng.start("code", _base_input(wt_dev)).job_id)
        assert st_dev.phase == "completed" and st_dev.state is not None
        reloaded_dev = CodeState.model_validate(cast(dict[str, Any], st_dev.state))
        expected_dev_wt = (repo / ".agent-layer/worktrees/feat-from-develop").resolve()
        assert reloaded_dev.worktree == expected_dev_wt and reloaded_dev.worktree_created is True
        assert not (wt_dev / ".agent-layer/worktrees").exists()
        assert _git(expected_dev_wt, "rev-parse", "--abbrev-ref", "HEAD") == "feat/from-develop"


def test_concurrent_checkout_protection_allows_shared_repo_root_and_rejects_shared_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from uuid import uuid4

    repo, origin = _init_repo_with_origin(tmp_path, "concurrent-repo")
    # Advance origin/main so simultaneous parallel fetches would race on refs/remotes/origin/main.
    pusher = tmp_path / "conc-pusher"
    _git(tmp_path, "clone", str(origin), str(pusher))
    latest_origin = _commit(pusher, "bump.txt", "v2\n", "advance origin")
    _git(pusher, "push", "origin", "main")

    coord_barrier = threading.Barrier(2, timeout=10.0)
    base_handler = _make_coding_handler(repo, branch_name="feat/same-slug")

    def parallel_handler(ctx: FakeTurnContext) -> Any:
        if ctx.active_turn.expects_tool == "submit_assessment":
            res = base_handler(ctx)
            coord_barrier.wait()
            return res
        return base_handler(ctx)

    al = _fake_al(parallel_handler)
    with Engine(state_dir=tmp_path / "st-conc", agent_layer=al, workflows=_WORKFLOWS) as eng:
        # Two active jobs started on the same primary repo root run prepare_worktree in parallel
        # against an advanced origin/main and succeed with distinct worktrees.
        cfg = {"require_human_code_review": True}
        j1 = eng.start("code", _base_input(repo, config=cfg)).job_id
        j2 = eng.start("code", _base_input(repo, config=cfg)).job_id
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(eng.run, j1)
            f2 = pool.submit(eng.run, j2)
            st1, st2 = f1.result(), f2.result()
        assert st1.phase == "waiting" and st2.phase == "waiting"
        assert st1.target_path is not None and st2.target_path is not None
        wt1, wt2 = Path(st1.target_path), Path(st2.target_path)
        assert wt1 != wt2 and wt1.is_dir() and wt2.is_dir()
        assert _git(wt1, "rev-parse", "HEAD~1") == latest_origin
        assert _git(wt2, "rev-parse", "HEAD~1") == latest_origin
        names = {wt1.name, wt2.name}
        assert "feat-same-slug" in names
        assert any(name.startswith("feat-same-slug-") for name in names)

        # Another active job targeting j1's active engine-created worktree is rejected naming j1.
        with pytest.raises(JobStateError, match=str(j1)):
            eng.start("code", _base_input(wt1))
        with pytest.raises(JobStateError, match=str(j1)):
            eng.start("ship", {"checkout": wt1, "difficulty": "low"})

        # Abandoning j1 releases wt1 so a new job can target it.
        eng.abandon(j1)
        j3 = eng.start("code", _base_input(wt1)).job_id
        assert eng.inspect(j3).target_path == str(wt1)

        # Two active jobs targeting the same existing linked feature worktree are rejected.
        reused = _init_worktree(tmp_path, "shared-wt", branch="feat/shared")
        ja = eng.start("code", _base_input(reused)).job_id
        with pytest.raises(JobStateError, match=str(ja)):
            eng.start("code", _base_input(reused))
        with pytest.raises(JobStateError, match=str(ja)):
            eng.start("ship", {"checkout": reused, "difficulty": "low"})

    # Pre-migration in-flight `ship` waiter (NULL lock_path) participates in lock protection both
    # against new starts and on resume if another job claimed the worktree.
    wt_mig = _init_worktree(tmp_path, "mig-ship", branch="feat/mig")
    mig_head = _commit(wt_mig, "m.py", "m = 1\n", "ship commit")
    _install_fake_gh(
        tmp_path / "gh-mig", monkeypatch, _gh_pr_state(88, mig_head, headRefName="feat/mig")
    )
    al_mig = _fake_al(
        _make_coding_handler(
            wt_mig,
            overrides={
                "submit_gate_decision": lambda ctx: ctx.call_tool(
                    "submit_gate_decision", {"decision": "request_human_approval", "reason": "ok"}
                )
            },
        )
    )
    with Engine(state_dir=tmp_path / "st-mig", agent_layer=al_mig, workflows=_WORKFLOWS) as eng:
        ship_jid = eng.start(
            "ship",
            {
                "checkout": wt_mig,
                "difficulty": "low",
                "config": {"allow_unattended_merge": False, "readiness_poll_seconds": 0.01},
            },
        ).job_id
        paused_ship = eng.run(ship_jid)
        assert paused_ship.phase == "waiting"
        assert paused_ship.pending_waits[0].node == "ask_pr_decision"

        # Simulate a pre-migration DB row where lock_path was NULL after adding the column,
        # alongside a second unlocked job whose label lookup fails (e.g. Git timeout).
        broken_wt = _init_worktree(tmp_path, "mig-broken", branch="feat/broken")
        broken_jid = eng.store.create_job(
            job_id=uuid4(),
            workflow="ship",
            input_json=ShipInput(checkout=broken_wt, difficulty="low").model_dump_json(),
            target_path=str(broken_wt.resolve()),
            lock_path=None,
        ).job_id
        with eng.store._engine.begin() as conn:
            conn.exec_driver_sql("UPDATE jobs SET lock_path = NULL")

        from castle_steward_coding import github as coding_github

        orig_reusable = coding_github.is_reusable_feature_worktree

        def _flaky_reusable(path: Path) -> bool:
            if path.resolve() == broken_wt.resolve():
                raise GitHubError("git ls-remote origin timed out")
            return orig_reusable(path)

        monkeypatch.setattr(coding_github, "is_reusable_feature_worktree", _flaky_reusable)
        # Reconciliation isolates the broken job: surfaces failure on broken_jid, preserves
        # checkout exclusion on ship_jid, and does not block unrelated locked starts.
        with pytest.raises(JobStateError, match=str(ship_jid)):
            eng.start("code", _base_input(wt_mig))
        assert eng.store.get_job(ship_jid).lock_path == str(wt_mig.resolve())
        broken_row = eng.store.get_job(broken_jid)
        assert broken_row.last_error is not None and "timed out" in broken_row.last_error
        assert any(
            isinstance(ev, events.JobWarningEvent) and ev.code == "lock_reconcile_failed"
            for ev in eng.events(broken_jid)
        )
        unrelated_wt = _init_worktree(tmp_path, "mig-unrelated", branch="feat/unrelated")
        assert eng.start("code", _base_input(unrelated_wt)).job_id is not None
        monkeypatch.setattr(coding_github, "is_reusable_feature_worktree", orig_reusable)

        # Unborn linked worktree resolves its symbolic branch cleanly without raising GitHubError.
        unborn_main = _init_repo(tmp_path, "unborn-main", checkout_branch=None)
        unborn_wt = tmp_path / "unborn-wt"
        _git(unborn_main, "worktree", "add", "--orphan", "-b", "feat/unborn", str(unborn_wt))
        assert coding_github.current_branch(unborn_wt) == "feat/unborn"
        assert coding_github.is_reusable_feature_worktree(unborn_wt) is True

        # If lock_path is NULL and another job holds the lock, resuming the waiter fails before
        # running any agent turn.
        with eng.store._engine.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE jobs SET lock_path = NULL WHERE job_id = ?", (ship_jid.hex,)
            )
        other_jid = eng.store.create_job(
            job_id=uuid4(),
            workflow="code",
            input_json="{}",
            target_path=str(wt_mig.resolve()),
            lock_path=str(wt_mig.resolve()),
        ).job_id
        calls_before = len(al_mig.calls)
        eng.reply(ship_jid, paused_ship.pending_waits[0].wait_id, {"choice": "fix", "note": "go"})
        with pytest.raises(JobStateError, match=str(other_jid)):
            eng.run(ship_jid)
        assert len(al_mig.calls) == calls_before


def test_mutating_steps_and_ship_refuse_default_branch_and_primary_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    al_none = _fake_al(lambda _c: (_ for _ in ()).throw(AssertionError("agent must not run")))

    # 1. `ship` refuses primary checkout (on main or feature branch) and linked worktrees on
    #    default branches (main, master, origin/HEAD target).
    primary_feat = _init_repo(tmp_path, "ship-primary-feat", checkout_branch="feat/local")
    primary_main = _init_repo(tmp_path, "ship-primary-main", checkout_branch=None)
    wt_main = _init_worktree(tmp_path, "ship-wt-main", branch="feat/tmp")
    _git(tmp_path / "ship-wt-main-main", "checkout", "--detach", "HEAD")
    _git(wt_main, "checkout", "main")
    # Also create a tag named `main` so `rev-parse --abbrev-ref HEAD` would emit `heads/main`.
    _git(wt_main, "tag", "main")
    from castle_steward_coding import github as coding_github

    assert coding_github.current_branch(wt_main) == "main"
    assert coding_github.should_create_worktree(wt_main) is True
    wt_master = _init_worktree(tmp_path, "ship-wt-master", branch="master")
    dev_repo, _ = _init_repo_with_origin(tmp_path, "ship-dev", default_branch="develop")
    _git(dev_repo, "checkout", "--detach", "HEAD")
    wt_dev = tmp_path / "ship-wt-dev"
    _git(dev_repo, "worktree", "add", str(wt_dev), "develop")

    for idx, (bad_checkout, pattern) in enumerate(
        (
            (primary_feat, "primary repository checkout"),
            (primary_main, "primary repository checkout"),
            (wt_main, "default branch 'main'"),
            (wt_master, "default branch 'master'"),
            (wt_dev, "default branch 'develop'"),
        )
    ):
        with (
            Engine(
                state_dir=tmp_path / f"st-ship-bad-{idx}",
                agent_layer=al_none,
                workflows=_WORKFLOWS,
            ) as eng,
            pytest.raises(ValueError, match=pattern),
        ):
            eng.run(eng.start("ship", {"checkout": bad_checkout, "difficulty": "low"}).job_id)

    # 2. `code` rejects a detached linked worktree before coordinate runs, and fails loudly if
    #    creating a worktree from a primary checkout with no `origin` remote.
    wt_detached = _init_worktree(tmp_path, "wt-detached", branch="feat/det")
    _git(wt_detached, "checkout", "--detach", "HEAD")
    with (
        Engine(state_dir=tmp_path / "st-det", agent_layer=al_none, workflows=_WORKFLOWS) as eng,
        pytest.raises(ValueError, match="detached HEAD"),
    ):
        eng.run(eng.start("code", _base_input(wt_detached)).job_id)
    assert al_none.calls == []
    no_origin_repo = _init_repo(tmp_path, "no-origin", checkout_branch=None)
    al_no_origin = _fake_al(_make_coding_handler(no_origin_repo, branch_name="feat/no-origin"))
    with (
        Engine(
            state_dir=tmp_path / "st-no-origin", agent_layer=al_no_origin, workflows=_WORKFLOWS
        ) as eng,
        pytest.raises(GitHubError, match="no 'origin' remote"),
    ):
        eng.run(eng.start("code", _base_input(no_origin_repo)).job_id)

    # 3. Direct mutating commit/PR checks refuse primary checkout and default branch even mid-job.
    sha = _git(primary_feat, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="primary repository checkout"):
        verify_commit_lineage(
            primary_feat, baseline_sha=sha, require_new_commit=False, enforce_safe_worktree=True
        )
    with pytest.raises(ValueError, match="primary repository checkout"):
        verify_shipped_pr(primary_feat, expected_head=sha)
    wt_switch = _init_worktree(tmp_path, "wt-switch", branch="feat/switch")
    _git(tmp_path / "wt-switch-main", "checkout", "--detach", "HEAD")

    def _switch_to_main_in_implement(ctx: FakeTurnContext) -> None:
        _git(ctx.workdir, "checkout", "main")
        _commit(ctx.workdir, "bad.py", "x = 1\n", "bad on main")
        res = ctx.call_tool("check_done", {})
        assert res.is_error and "default branch 'main'" in res.text
        # Recover back onto feature branch so verify_commit_lineage accepts only non-default work.
        _git(ctx.workdir, "checkout", "feat/switch")
        _commit(ctx.workdir, "good.py", "x = 1\n", "good on feature")
        assert not ctx.call_tool("check_done", {}).is_error

    al_sw = _fake_al(
        _make_coding_handler(wt_switch, overrides={"commit": _switch_to_main_in_implement})
    )
    with Engine(state_dir=tmp_path / "st-sw", agent_layer=al_sw, workflows=_WORKFLOWS) as eng:
        assert eng.run(eng.start("code", _base_input(wt_switch)).job_id).phase == "completed"

    # 4. Late shipping mutations (check_readiness after wait, cleanup_merged_branch worktree
    #    removal) refuse when the worktree was switched to `main` or a different branch.
    wt_late = _init_worktree(tmp_path, "wt-late-ship", branch="feat/late")
    _git(tmp_path / "wt-late-ship-main", "checkout", "--detach", "HEAD")
    late_head = _commit(wt_late, "late.py", "v = 1\n", "late commit")
    _install_fake_gh(
        tmp_path / "gh-late", monkeypatch, _gh_pr_state(91, late_head, headRefName="feat/late")
    )
    al_late = _fake_al(
        _make_coding_handler(
            wt_late,
            overrides={
                "submit_gate_decision": lambda ctx: ctx.call_tool(
                    "submit_gate_decision", {"decision": "request_human_approval", "reason": "ok"}
                )
            },
        )
    )
    with Engine(state_dir=tmp_path / "st-late", agent_layer=al_late, workflows=_WORKFLOWS) as eng:
        jid_late = eng.start(
            "ship",
            {
                "checkout": wt_late,
                "difficulty": "low",
                "config": {"allow_unattended_merge": False, "readiness_poll_seconds": 0.01},
            },
        ).job_id
        paused_late = eng.run(jid_late)
        assert paused_late.phase == "waiting"
        _git(wt_late, "checkout", "main")
        eng.reply(jid_late, paused_late.pending_waits[0].wait_id, {"choice": "merge"})
        with pytest.raises(ValueError, match="default branch 'main'"):
            eng.run(jid_late)
        assert not (
            wt_late / ".agent-layer/cache/steward-engine" / str(jid_late) / "merge-context-a2.md"
        ).exists()

    # Engine-owned cleanup refuses removing a worktree switched to `main` or another branch,
    # while reused worktree cleanup can resume after detaching at the verified merged SHA.
    _install_fake_gh(
        tmp_path / "gh-late-merged",
        monkeypatch,
        _gh_pr_state(91, late_head, state="MERGED", headRefName="feat/late"),
    )
    with pytest.raises(GitHubError, match="default branch 'main'"):
        coding_github.cleanup_merged_branch(wt_late, 91, remove_worktree=True)
    assert wt_late.is_dir()
    _git(wt_late, "checkout", "-b", "feat/unrelated")
    with pytest.raises(GitHubError, match="expected branch 'feat/late'"):
        coding_github.cleanup_merged_branch(wt_late, 91, remove_worktree=True)
    assert wt_late.is_dir()
    _git(wt_late, "checkout", "feat/late")
    _git(wt_late, "checkout", "--detach", "HEAD")
    coding_github.require_safe_cleanup_worktree(
        wt_late, merged_head_sha=late_head, allow_detached=True
    )
    assert coding_github.cleanup_merged_branch(wt_late, 91, remove_worktree=False) == "feat/late"
    assert wt_late.is_dir() and _git(wt_late, "branch", "--list", "feat/late") == ""
    with pytest.raises(ValueError, match="detached HEAD"):
        coding_github.require_safe_cleanup_worktree(
            wt_late, merged_head_sha="0" * 40, allow_detached=True
        )
    with pytest.raises(ValueError, match="detached HEAD"):
        coding_github.require_safe_cleanup_worktree(
            wt_late, merged_head_sha=late_head, allow_detached=False
        )

    # 5. Late shipping guards also catch branch switches before post_pr_replies and DURING
    #    wait_for_readiness polling (before mirror write).
    from castle_steward_coding import ship as coding_ship

    wt_poll = _init_worktree(tmp_path, "wt-poll-switch", branch="feat/poll")
    _git(tmp_path / "wt-poll-switch-main", "checkout", "--detach", "HEAD")
    poll_head = _commit(wt_poll, "p.py", "p = 1\n", "poll commit")
    _install_fake_gh(
        tmp_path / "gh-poll",
        monkeypatch,
        _gh_pr_state(92, poll_head, headRefName="feat/poll"),
    )
    orig_wait = coding_github.wait_for_readiness

    def _switch_during_poll(checkout: Path, **kwargs: Any) -> PrReadiness:
        res = orig_wait(checkout, **kwargs)
        _git(checkout, "checkout", "main")
        return res

    monkeypatch.setattr(coding_github, "wait_for_readiness", _switch_during_poll)
    al_poll = _fake_al(_make_coding_handler(wt_poll))
    with Engine(state_dir=tmp_path / "st-poll", agent_layer=al_poll, workflows=_WORKFLOWS) as eng:
        jid_poll = eng.start(
            "ship",
            {
                "checkout": wt_poll,
                "difficulty": "low",
                "config": {"allow_unattended_merge": True, "readiness_poll_seconds": 0.01},
            },
        ).job_id
        with pytest.raises(ValueError, match="default branch 'main'"):
            eng.run(jid_poll)
        assert not (
            wt_poll / ".agent-layer/cache/steward-engine" / str(jid_poll) / "merge-context-a1.md"
        ).exists()
    monkeypatch.setattr(coding_github, "wait_for_readiness", orig_wait)

    # post_pr_replies refuses on default branch.
    reply_state = ShipState(
        input=ShipInput(checkout=wt_poll, difficulty="low"),
        pr=PullRequest.ship(None, number=92, head_sha=poll_head),
        pr_comment_responses=[
            PrCommentStatus(
                comment=PrComment(
                    kind="comment",
                    github_id=1,
                    updated_at="2026-01-01T00:00:00Z",
                    author="alice",
                    url="https://example.test/c/1",
                    body="check",
                    required=False,
                ),
                disposition="deferred",
                reason="later",
            )
        ],
    )
    with pytest.raises(ValueError, match="default branch 'main'"):
        coding_ship._step_post_pr_replies(reply_state, cast(Any, None))
