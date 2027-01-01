"""Shared fakes, payload builders, and test helpers for `castle_steward_coding` tests."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from castle_steward_coding import CODE_AND_SHIP_WORKFLOW, github, ship
from castle_steward_coding.github import PrComment, PrReadiness
from castle_steward_engine import Engine, JobStatus, PendingWait, StartRejectedError
from castle_steward_engine.mcp_server import ToolCallResult
from castle_steward_engine.sdk import events, retry, waits
from castle_steward_engine.sdk.events import NodeSummary
from castle_steward_engine.sdk.providers import (
    AgentPricing,
    AvailableAgent,
    QuotaReading,
    QuotaSnapshot,
)
from castle_steward_engine.sdk.workflow import load_workflows
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeCallRecord,
    FakeTurnContext,
    FakeTurnOutcome,
)
from tests import _fake_gh_cli
from tests.conftest import commit, fake_inspect, git, init_worktree, priced_agent

MANUAL_LOW: dict[str, Any] = {"difficulty": "low", "rationale": "small", "branch_name": "feat/task"}
ASSESS_LOW = {**MANUAL_LOW, "title": "Add feature"}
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
WORKFLOWS = load_workflows()


@dataclass(frozen=True)
class FakeGh:
    """Controller for the JSON state backing an installed fake `gh` binary."""

    path: Path

    def read(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.path.read_text(encoding="utf-8")))

    def write(self, data: dict[str, Any]) -> None:
        _fake_gh_cli.save(self.path, data)

    def update(self, **fields: Any) -> None:
        self.write({**self.read(), **fields})


def install_fake_gh(gh_dir: Path, monkeypatch: pytest.MonkeyPatch, state: dict[str, Any]) -> FakeGh:
    gh_dir.mkdir(parents=True, exist_ok=True)
    gh = FakeGh(gh_dir / "gh_state.json")
    gh.write(state)
    binary = gh_dir / "gh"
    script = Path(_fake_gh_cli.__file__).read_text(encoding="utf-8")
    binary.write_text(f"#!{sys.executable}\n{script}", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{gh_dir}{os.pathsep}{os.environ['PATH']}")
    return gh


type TurnHandler = Callable[[FakeTurnContext], FakeTurnOutcome | str | None]
type Payload = dict[str, Any]


def fake_al(
    handler: TurnHandler | None = None,
    *,
    project_skills: tuple[str, ...] = (),
    available_agents: dict[str, AvailableAgent] | None = None,
    quota: QuotaSnapshot | Callable[[Path | None], QuotaSnapshot] | None = None,
    **turns: Any,
) -> FakeAgentLayer:
    if handler is None:
        handler = coding_handler(**turns)
    elif turns:
        raise ValueError("Custom handlers cannot be combined with coding turn overrides")
    return FakeAgentLayer(
        WORKFLOWS,
        handler,
        inspect=fake_inspect(*project_skills),
        available_agents=AGENTS_WITH_SKILLS if available_agents is None else available_agents,
        quota=quota,
    )


def coding_engine(tmp_path: Path, al: FakeAgentLayer) -> Engine:
    return Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=WORKFLOWS)


@contextmanager
def coding_job(
    tmp_path: Path, workflow: str, inputs: dict[str, Any], al: FakeAgentLayer
) -> Iterator[tuple[Engine, UUID]]:
    with coding_engine(tmp_path, al) as eng:
        yield eng, eng.start(workflow, inputs).job_id


def fresh_orchestrators(al: FakeAgentLayer) -> list[FakeCallRecord]:
    calls = [c for c in al.calls if c.role == "orchestrator"]
    assert all(not c.is_continue for c in calls)
    assert len({c.handle for c in calls}) == len(calls)
    return calls


def coder_session(al: FakeAgentLayer) -> list[FakeCallRecord]:
    calls = [c for c in al.calls if c.role == "coder"]
    assert len({c.handle for c in calls}) == 1
    assert not calls[0].is_continue and all(c.is_continue for c in calls[1:])
    return calls


def reviewer_sessions(al: FakeAgentLayer) -> list[tuple[FakeCallRecord, FakeCallRecord]]:
    pairs = []
    calls = [c for c in al.calls if c.role == "reviewer"]
    handles = {c.handle for c in calls}
    assert len(handles) == 2
    for handle in handles:
        first, second = (c for c in calls if c.handle == handle)
        assert not first.is_continue and second.is_continue
        pairs.append((first, second))
    return pairs


def run_error(
    eng: Engine, workflow: str, raw: dict[str, Any], exc: type[BaseException], match: str
) -> BaseException:
    with pytest.raises(exc, match=match) as info:
        eng.run(eng.start(workflow, raw).job_id)
    return info.value


def start_error(eng: Engine, workflow: str, raw: dict[str, Any], match: str) -> str:
    """Require `start` to reject the job without recording it."""
    before = eng.list_jobs()
    with pytest.raises(StartRejectedError, match=match) as info:
        eng.start(workflow, raw)
    assert eng.list_jobs() == before
    return str(info.value)


def expect_wait(
    status: JobStatus,
    node: str,
    wait_cls: type[waits.Wait] = waits.QuestionsWait,
    *,
    escalation: bool | None = None,
) -> PendingWait:
    assert status.phase == "waiting" and status.pending_waits
    w = status.pending_waits[0]
    assert w.node == node and isinstance(w.wait, wait_cls)
    if escalation is not None:
        assert w.wait.is_escalation is escalation
    return w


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


def respond_all(ctx: FakeTurnContext, disposition: str = "fixed", **extra: str) -> dict[str, Any]:
    fids = cast(list[str], ctx.active_turn.context["finding_ids"])
    return {"responses": [{"finding_id": fid, "disposition": disposition, **extra} for fid in fids]}


def coding_handler(
    *,
    gh: FakeGh | None = None,
    difficulty: str = "low",
    branch_name: str = "feat/task",
    commit_file: str = "f.py",
    failed_reviewer: str | None = None,
    gates: Sequence[str | tuple[str, str]] | None = None,
    heads: list[str] | None = None,
    gate_docs: list[str] | None = None,
    **overrides: Callable[
        [FakeTurnContext], Payload | FakeTurnOutcome | ToolCallResult | str | None
    ]
    | Payload,
) -> TurnHandler:
    """Override a turn with a tool payload or a callback that submits or returns one."""
    known = {
        key for role in CODE_AND_SHIP_WORKFLOW.roles.values() for key in (*role.tools, *role.checks)
    }
    if unknown := overrides.keys() - known:
        raise ValueError(f"Unknown coding turn overrides: {sorted(unknown)}")
    commits = 0
    gate_iter = iter(gates) if gates is not None else None

    def _bump(workdir: Path) -> str:
        nonlocal commits
        commits += 1
        return commit(workdir, commit_file, f"auto = {commits}\n", f"c{commits}")

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome | str | None:
        key = ctx.active_turn.expects_tool or ctx.active_turn.expects_check or ""
        sha = None
        if key == "submit_gate_decision" and gate_docs is not None:
            gate_docs.append(ctx_doc(ctx.workdir, ctx.prompt))
        payload: Payload
        if key in overrides:
            override = overrides[key]
            result = override(ctx) if callable(override) else override
            if isinstance(result, ToolCallResult):
                assert not result.is_error, result.text
                return None
            if not isinstance(result, dict):
                return result
            payload = result
        elif key == "submit_assessment":
            payload = {
                "difficulty": difficulty,
                "branch_name": branch_name,
                "title": "Add feature",
                "rationale": f"{difficulty} change",
            }
        elif key == "submit_task_check":
            payload = {"proceed": True}
        elif key == "commit":
            if ctx.active_turn.context.get("require_new_commit", True):
                sha = _bump(ctx.workdir)
            payload = {}
        elif key == "submit_code_review":
            if ctx.agent.agent == failed_reviewer:
                return FakeTurnOutcome(state="failed", error="API error 429")
            payload = {"summary": "ok"}
        elif key in ("submit_review_response", "submit_pr_resolution"):
            sha = _bump(ctx.workdir)
            payload = respond_all(ctx) if key == "submit_review_response" else {"responses": []}
        elif key == "pr":
            assert gh is not None
            gh.update(headRefOid=git(ctx.workdir, "rev-parse", "HEAD"), no_pr=False)
            payload = {}
        elif key == "submit_gate_decision":
            item = next(gate_iter, None) if gate_iter is not None else ("merge", "clean")
            if item is None:
                pytest.fail("Unexpected extra merge gate turn")
            dec, reason = item if isinstance(item, tuple) else (item, "ok")
            payload = {"decision": dec, "reason": reason}
        elif key == "submit_pr_retrospective":
            payload = RETRO_PAYLOAD
        else:
            pytest.fail(f"Unexpected coding turn: {key}")
        submission = ctx.call_tool(ctx.active_turn.expects_tool or "check_done", payload)
        assert not submission.is_error, submission.text
        if heads is not None and sha is not None:
            heads.append(sha)
        return None

    return handler


POLL_CONFIG = {"readiness_poll_seconds": 0.01, "readiness_timeout_seconds": 1.0}


def base_input(repo: Path, *, config: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    cfg = {**POLL_CONFIG, **(config or {})}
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
    num: int,
    *,
    config: dict[str, Any] | None = None,
    **gh_extra: Any,
) -> tuple[Path, str, FakeGh, dict[str, Any]]:
    repo = init_worktree(tmp_path)
    head0 = commit(repo, "app.py", "x = 1\n", "init")
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(num, head0, **gh_extra))
    cfg = {**POLL_CONFIG, "allow_unattended_merge": True, **(config or {})}
    return repo, head0, gh, {"checkout": repo, "difficulty": "low", "config": cfg}


def quota_snap(**entries: tuple[bool, float | None]) -> QuotaSnapshot:
    return QuotaSnapshot(
        by_agent={
            a: QuotaReading(status="ok", blocked=b, pace_ratio=r) for a, (b, r) in entries.items()
        }
    )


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


def job_warnings(eng: Engine, jid: UUID, code: str) -> list[events.JobWarningEvent]:
    return [e for e in eng.events(jid) if isinstance(e, events.JobWarningEvent) and e.code == code]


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
    """Use one virtual clock for shipping, GitHub polling and retries."""
    delays: list[float] = []
    clock = SimpleNamespace(time=ship.time.time, monotonic=lambda: sum(delays), sleep=delays.append)
    monkeypatch.setattr(ship, "time", clock)
    monkeypatch.setattr(github, "time", clock)
    monkeypatch.setattr(retry, "time", clock)
    monkeypatch.setattr(retry, "interruptible_sleep", lambda d, _s=None: delays.append(d))
    return delays
