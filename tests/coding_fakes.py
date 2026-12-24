"""Shared fakes, payload builders, and test helpers for `castle_steward_coding` tests."""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from castle_steward_coding import CODE_AND_SHIP_WORKFLOW, CODE_WORKFLOW, SHIP_WORKFLOW, github
from castle_steward_coding.github import PrComment, PrReadiness
from castle_steward_engine import (
    AgentPricing,
    AvailableAgent,
    Engine,
    NodeSummary,
    PendingWait,
    QuotaReading,
    QuotaSnapshot,
    events,
    retry,
    waits,
)
from castle_steward_engine.testing import FakeAgentLayer, FakeTurnContext, FakeTurnOutcome
from tests.conftest import commit, fake_inspect, git, init_worktree, priced_agent

_FAKE_GH_SCRIPT = Path(__file__).with_name("_fake_gh_cli.py").resolve()
ASSESS_LOW: dict[str, Any] = {"difficulty": "low", "rationale": "small", "branch_name": "feat/task"}
RETRO_PAYLOAD: dict[str, Any] = {
    "value": 8,
    "correctness": 8,
    "risk_control": 8,
    "reversibility": 9,
    "code_health": 8,
    "verification": 8,
    "strategy": 9,
    "summary": "Clean merged PR.",
}
AGENTS_WITHOUT_SKILLS: dict[str, AvailableAgent] = {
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
AGENTS_WITH_SKILLS = {
    n: a.model_copy(update={"session_skills": True}) for n, a in AGENTS_WITHOUT_SKILLS.items()
}
WORKFLOWS = {"code-and-ship": CODE_AND_SHIP_WORKFLOW, "code": CODE_WORKFLOW, "ship": SHIP_WORKFLOW}


@dataclass(frozen=True)
class FakeGh:
    """Controller for the JSON state backing an installed fake `gh` binary."""

    path: Path

    def read(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.path.read_text(encoding="utf-8")))

    def write(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self.path)

    def update(self, **fields: Any) -> dict[str, Any]:
        data = {**self.read(), **fields}
        self.write(data)
        return data

    def sync_head(self, sha: str, *, merge_state: str | None = None) -> None:
        data = self.read()
        data["headRefOid"] = sha
        data.pop("no_pr", None)
        if merge_state is not None:
            data["mergeStateStatus"] = merge_state
        self.write(data)

    def append_thread_reply(self, root_id: int, reply: dict[str, Any]) -> None:
        data = self.read()
        for t in data.get("review_threads", []):
            nodes = t["comments"]["nodes"]
            if nodes and nodes[0]["fullDatabaseId"] == str(root_id):
                nodes.append(reply)
                break
        self.write(data)


def install_fake_gh(gh_dir: Path, monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]) -> FakeGh:
    gh_dir.mkdir(parents=True, exist_ok=True)
    gh = FakeGh(gh_dir / "gh_state.json")
    gh.write(state)
    bin_dir = gh_dir / "bin"
    bin_dir.mkdir(exist_ok=True)
    wrapper = bin_dir / "gh"
    wrapper.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"os.execv(sys.executable, [sys.executable, {str(_FAKE_GH_SCRIPT)!r}, "
        f"{str(gh.path)!r}, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return gh


def fake_al(
    handler: Any,
    *,
    project_skills: tuple[str, ...] = (),
    available_agents: dict[str, AvailableAgent] | None = None,
    quota: QuotaSnapshot | Callable[[Path | None], QuotaSnapshot] | None = None,
) -> FakeAgentLayer:
    return FakeAgentLayer(
        WORKFLOWS,
        handler,
        inspect=fake_inspect(*project_skills),
        available_agents=AGENTS_WITH_SKILLS if available_agents is None else available_agents,
        quota=quota,
    )


def coding_engine(tmp_path: Path, name: str, handler: Any, **al_kwargs: Any) -> Engine:
    return Engine(
        state_dir=tmp_path / f"st-{name}",
        agent_layer=fake_al(handler, **al_kwargs),
        workflows=WORKFLOWS,
    )


def run_error(
    eng: Engine, workflow: str, raw: dict[str, Any], exc: type[BaseException], match: str
) -> BaseException:
    with pytest.raises(exc, match=match) as info:
        eng.run(eng.start(workflow, raw).job_id)
    return info.value


def expect_wait(
    status: Any,
    node: str,
    wait_cls: type[waits.Wait] = waits.QuestionsWait,
    *,
    escalation: bool | None = None,
) -> PendingWait:
    assert status.phase == "waiting" and status.pending_waits
    w = cast(PendingWait, status.pending_waits[0])
    assert w.node == node and isinstance(w.wait, wait_cls)
    if escalation is not None:
        assert w.wait.is_escalation is escalation
    return w


def submit_retro(ctx: FakeTurnContext, **overrides: Any) -> None:
    assert not ctx.call_tool("submit_pr_retrospective", {**RETRO_PAYLOAD, **overrides}).is_error


def gate_tool(ctx: FakeTurnContext, decision: str = "merge", reason: str = "ok") -> None:
    assert not ctx.call_tool(
        "submit_gate_decision", {"decision": decision, "reason": reason}
    ).is_error


def reply_choice(
    eng: Engine,
    jid: UUID,
    wait: PendingWait,
    choice: str,
    text: str | None = None,
    *,
    version: str | None = None,
) -> None:
    ans: dict[str, Any] = {"choice": choice, **({"text": text} if text is not None else {})}
    eng.reply(jid, wait.wait_id, {"answers": [ans]}, version=version)


def ctx_doc(repo: Path, prompt: str) -> str:
    ref = prompt.split("Context file:\n", 1)[1].splitlines()[0].strip()
    return (repo / ref).read_text(encoding="utf-8")


def fix_all(ctx: FakeTurnContext) -> dict[str, Any]:
    fids = cast(list[str], ctx.active_turn.context["finding_ids"])
    return {"responses": [{"finding_id": fid, "disposition": "fixed"} for fid in fids]}


def make_coding_handler(
    repo: Path,
    *,
    gh: FakeGh | None = None,
    difficulty: str = "low",
    branch_name: str = "feat/task",
    commit_file: str = "f.py",
    merge_state: str | None = None,
    gates: Sequence[str | tuple[str, str]] | None = None,
    heads: list[str] | None = None,
    resolve_commits: bool = True,
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Default happy-path turn handler for coding workflow tests with per-tool/check overrides."""
    commits = 0
    gate_iter = iter(gates) if gates is not None else None
    custom = overrides or {}

    def _bump(workdir: Path) -> str:
        nonlocal commits
        commits += 1
        sha = commit(workdir, commit_file, f"auto = {commits}\n", f"c{commits}")
        if heads is not None:
            heads.append(sha)
        return sha

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome | str | None:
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
            if ctx.active_turn.context.get("require_new_commit", True):
                _bump(ctx.workdir)
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_code_review":
            ctx.call_tool(key, {"summary": "ok"})
        elif key == "submit_review_response":
            _bump(ctx.workdir)
            assert not ctx.call_tool(key, fix_all(ctx)).is_error
        elif key == "submit_pr_resolution":
            if resolve_commits:
                _bump(ctx.workdir)
            assert not ctx.call_tool(key, {"responses": []}).is_error
        elif key == "pr":
            assert gh is not None
            gh.sync_head(git(ctx.workdir, "rev-parse", "HEAD"), merge_state=merge_state)
            assert not ctx.call_tool("check_done", {}).is_error
        elif key == "submit_gate_decision":
            item = next(gate_iter) if gate_iter is not None else ("merge", "clean")
            dec, reason = item if isinstance(item, tuple) else (item, "ok")
            gate_tool(ctx, dec, reason)
        elif key == "submit_pr_retrospective":
            submit_retro(ctx)
        return None

    return handler


def base_input(repo: Path, *, config: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "readiness_poll_seconds": 0.01,
        "readiness_timeout_seconds": 1.0,
        **(config or {}),
    }
    return {"task": "Add feature", "checkout": repo, "config": cfg, **extra}


def gh_pr_state(num: int, head: str = "", **extra: Any) -> dict[str, Any]:
    return {
        "number": num,
        "url": f"https://example.test/pr/{num}",
        "state": "OPEN",
        "headRefOid": head,
        "headRefName": "feat/task",
        "baseRefName": "main",
        **extra,
    }


def gh_comment(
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


def gh_review(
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


def gh_tcomment(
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


def gh_thread(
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


def gh_suite(name: str) -> dict[str, Any]:
    return {"status": "queued", "latest_check_runs_count": 0, "app": {"name": name}}


def pr_resp(cid: str, disp: str = "fixed", reason: str | None = None) -> dict[str, Any]:
    return {"comment_id": cid, "disposition": disp, **({"reason": reason} if reason else {})}


def make_readiness(pr_number: int = 42, head_sha: str = "a" * 40, **overrides: Any) -> PrReadiness:
    return PrReadiness.model_validate(
        {
            "pr_number": pr_number,
            "url": f"https://github.com/org/repo/pull/{pr_number}",
            "head_sha": head_sha,
            "head_branch": "feat/task",
            "base_branch": "main",
            "ready": True,
            **overrides,
        }
    )


def make_comment(github_id: int = 1, **overrides: Any) -> PrComment:
    return PrComment.model_validate(
        {
            "kind": "thread",
            "github_id": github_id,
            "updated_at": "2026-01-01T00:00:00Z",
            "author": "alice",
            "url": f"https://example.test/c/{github_id}",
            "body": "fix",
            "required": True,
            **overrides,
        }
    )


def ship_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    num: int,
    *,
    config: dict[str, Any] | None = None,
    **gh_extra: Any,
) -> tuple[Path, str, FakeGh, dict[str, Any]]:
    repo = init_worktree(tmp_path, name)
    head0 = commit(repo, "app.py", "x = 1\n", "init")
    gh = install_fake_gh(tmp_path / f"gh-{name}", monkeypatch, gh_pr_state(num, head0, **gh_extra))
    cfg = base_input(repo, config={"allow_unattended_merge": True, **(config or {})})["config"]
    return repo, head0, gh, {"checkout": repo, "difficulty": "low", "config": cfg}


def quota_snap(**entries: tuple[bool, float | None]) -> QuotaSnapshot:
    return QuotaSnapshot(
        by_agent={
            a: QuotaReading(status="ok", blocked=b, pace_ratio=r) for a, (b, r) in entries.items()
        }
    )


def failing_reviewer(agent: str | None) -> dict[str, Any]:
    return {
        "submit_code_review": lambda ctx: (
            FakeTurnOutcome(state="failed", error="API error 429")
            if ctx.agent.agent == agent
            else ctx.call_tool("submit_code_review", {"summary": "ok"})
        )
    }


def manual_setup_payload(**overrides: Any) -> dict[str, Any]:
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


def node_summaries(eng: Engine, jid: UUID) -> dict[str, list[NodeSummary]]:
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


def fake_polling_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Patch `github.time`, `retry.time`, and `retry.interruptible_sleep` to a virtual clock."""
    delays: list[float] = []
    clock = SimpleNamespace(monotonic=lambda: sum(delays), sleep=delays.append)
    monkeypatch.setattr(github, "time", clock)
    monkeypatch.setattr(retry, "time", clock)
    monkeypatch.setattr(retry, "interruptible_sleep", lambda d, _s=None: delays.append(d))
    return delays
