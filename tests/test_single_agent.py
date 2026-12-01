"""Tests for the benchmark-only `single-agent-code` workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

import castle_steward_coding
from castle_steward_coding import AssignedReviewer, Assignment, CodingConfig
from castle_steward_coding.single_agent import (
    SINGLE_AGENT_CODE_WORKFLOW,
    SingleAgentAssignment,
    SingleAgentCodeState,
    assign_single_agent,
)
from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    Engine,
    QuotaReading,
    QuotaSnapshot,
    load_workflow,
)
from castle_steward_engine.mcp_server import SessionDir, SessionToolHost
from castle_steward_engine.testing import FakeAgentLayer, FakeTurnContext
from tests.conftest import commit as _commit
from tests.conftest import init_repo as _init_repo

pytestmark = pytest.mark.usefixtures("isolate_git_env")

_CODEX_ONLY: dict[str, AvailableAgent] = {
    "codex": AvailableAgent(
        agent="codex",
        default_model="gpt-6.2-sol",
        default_reasoning_effort="high",
        session_mcp=True,
    )
}


def test_assign_single_agent_resolves_defaults_and_rejects_unavailable_or_blocked() -> None:
    eligible = {
        **_CODEX_ONLY,
        "legacy": AvailableAgent(agent="legacy", session_mcp=False),
    }
    expected = AgentSpec(agent="codex", model="gpt-6.2-sol", reasoning_effort="high")
    assigned = assign_single_agent(
        AgentSpec(agent="codex"), eligible=eligible, quota=QuotaSnapshot()
    )
    assert assigned.coder_profile == "single_agent"
    assert assigned.coder == expected
    assert assigned.reviewers == (AssignedReviewer(profile="single_reviewer", agent=expected),)

    for bad_spec in (AgentSpec(agent="missing"), AgentSpec(agent="legacy")):
        with pytest.raises(ValueError, match="session_mcp"):
            assign_single_agent(bad_spec, eligible=eligible, quota=QuotaSnapshot())

    for blocked_quota in (
        QuotaSnapshot(by_agent={"codex": QuotaReading(blocked=True)}),
        QuotaSnapshot(by_model={"codex": {"gpt-6.2-sol": QuotaReading(blocked=True)}}),
    ):
        with pytest.raises(ValueError, match="quota-blocked"):
            assign_single_agent(AgentSpec(agent="codex"), eligible=eligible, quota=blocked_quota)


def test_single_agent_code_workflow_end_to_end_and_quota_gates(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    workflows = {"single-agent-code": SINGLE_AGENT_CODE_WORKFLOW}
    expected = AgentSpec(agent="codex", model="gpt-6.2-sol", reasoning_effort="high")

    def handler(ctx: FakeTurnContext) -> None:
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, {"difficulty": "medium", "needs_plan": True, "rationale": "plan"})
        elif t == "submit_plan":
            ctx.call_tool(t, {"plan": "# Plan\n- add feat\n"})
        elif t in ("submit_plan_review", "submit_code_review"):
            ctx.call_tool(t, {"approved": True, "summary": "lgtm", "blocking_findings": []})
        elif chk == "commit":
            _commit(repo, "feat.py", "v = 1\n", "feat")
            assert not ctx.call_tool("check_done", {}).is_error

    al = FakeAgentLayer(workflows, handler, available_agents=_CODEX_ONLY)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=workflows) as eng:
        jid = eng.start(
            "single-agent-code",
            {"task": "Add feature", "checkout": repo, "agent": AgentSpec(agent="codex")},
        )
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        reloaded = SingleAgentCodeState.model_validate(cast(dict[str, Any], st.state))
        assert reloaded.setup is not None and reloaded.setup.orchestrator == expected
        assert reloaded.assignment is not None
        assert reloaded.assignment.coder == expected
        assert [r.profile for r in reloaded.assignment.reviewers] == ["single_reviewer"]
        assert reloaded.assignment.reviewers[0].agent == expected
        assert [r.reviewer for r in reloaded.plan_reviews] == ["single_reviewer"]
        assert [r.reviewer for r in reloaded.code_reviews] == ["single_reviewer"]
        assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()

    assert all(c.agent == expected for c in al.calls)
    assert {c.role for c in al.calls} == {"orchestrator", "coder", "reviewer"}
    assert len({c.handle for c in al.calls}) == 3

    # Fail-fast quota block in resolve_setup before coordinate runs
    al_blocked = FakeAgentLayer(
        workflows,
        lambda _c: (_ for _ in ()).throw(AssertionError("must fail fast before coordinate")),
        available_agents=_CODEX_ONLY,
        quota=QuotaSnapshot(by_agent={"codex": QuotaReading(blocked=True)}),
    )
    with Engine(
        state_dir=tmp_path / "st-blocked", agent_layer=al_blocked, workflows=workflows
    ) as eng:
        jid_b = eng.start(
            "single-agent-code",
            {"task": "Add feature", "checkout": repo, "agent": AgentSpec(agent="codex")},
        )
        with pytest.raises(ValueError, match="quota-blocked"):
            eng.run(jid_b)
    assert al_blocked.calls == []

    # Second live quota check in assign_agents blocks before implement
    current_quota = QuotaSnapshot()

    def flip_after_coordinate(ctx: FakeTurnContext) -> None:
        nonlocal current_quota
        assert ctx.active_turn.expects_tool == "submit_assessment"
        ctx.call_tool(
            "submit_assessment",
            {"difficulty": "low", "needs_plan": False, "rationale": "quick"},
        )
        current_quota = QuotaSnapshot(by_agent={"codex": QuotaReading(blocked=True)})

    al_mid = FakeAgentLayer(
        workflows,
        flip_after_coordinate,
        available_agents=_CODEX_ONLY,
        quota=lambda _wd: current_quota,
    )
    with Engine(state_dir=tmp_path / "st-mid", agent_layer=al_mid, workflows=workflows) as eng:
        jid_m = eng.start(
            "single-agent-code",
            {"task": "Add feature", "checkout": repo, "agent": AgentSpec(agent="codex")},
        )
        with pytest.raises(ValueError, match="quota-blocked"):
            eng.run(jid_m)
    assert [c.expects_tool for c in al_mid.calls] == ["submit_assessment"]

    # Resolved setup.orchestrator (with model=None) stays pinned if defaults appear later
    repo_pin = _init_repo(tmp_path, "repo-pin")
    current_codex = AvailableAgent(agent="codex", default_model=None, session_mcp=True)

    class _ShiftingFakeAL(FakeAgentLayer):
        def options(self, workdir: Path | None = None) -> dict[str, AvailableAgent]:
            return {"codex": current_codex}

    def pin_handler(ctx: FakeTurnContext) -> None:
        nonlocal current_codex
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, {"difficulty": "low", "needs_plan": False, "rationale": "quick"})
            current_codex = AvailableAgent(
                agent="codex", default_model="later-model", session_mcp=True
            )
        elif chk == "commit":
            _commit(repo_pin, "pin.py", "x = 1\n", "pin")
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            ctx.call_tool(t, {"approved": True, "summary": "ok", "blocking_findings": []})

    al_pin = _ShiftingFakeAL(workflows, pin_handler, available_agents={"codex": current_codex})
    with Engine(state_dir=tmp_path / "st-pin", agent_layer=al_pin, workflows=workflows) as eng:
        jid_p = eng.start(
            "single-agent-code",
            {"task": "Quick fix", "checkout": repo_pin, "agent": AgentSpec(agent="codex")},
        )
        st_p = eng.run(jid_p)
        assert st_p.phase == "completed"
    pinned = AgentSpec(agent="codex")
    assert all(c.agent == pinned for c in al_pin.calls)
    assert {c.role for c in al_pin.calls} == {"orchestrator", "coder", "reviewer"}


def test_single_agent_entry_point_mcp_discovery_and_boundaries(tmp_path: Path) -> None:
    assert load_workflow("single-agent-code") is SINGLE_AGENT_CODE_WORKFLOW
    expected_tools = {
        "orchestrator": {
            "submit_assessment",
            "submit_repair_triage",
            "submit_gate_decision",
            "ask",
            "check_done",
        },
        "coder": {
            "submit_plan",
            "submit_review_response",
            "submit_pr_resolution",
            "ask",
            "check_done",
        },
        "reviewer": {"submit_plan_review", "submit_code_review", "check_done"},
    }
    for role, tools in expected_tools.items():
        sdir = tmp_path / f"session-{role}"
        SessionDir(sdir).init(workflow="single-agent-code", role=role)
        host = SessionToolHost.from_session_dir(sdir)
        assert host.role.name == role
        assert {t.name for t in host.list_tools()} == tools

    assert not hasattr(castle_steward_coding, "SINGLE_AGENT_CODE_WORKFLOW")
    assert "single_agent" not in CodingConfig.model_fields

    spec = AgentSpec(agent="codex", model="gpt-6.2-sol")
    one = (AssignedReviewer(profile="single_reviewer", agent=spec),)
    two = (
        AssignedReviewer(profile="r1", agent=spec),
        AssignedReviewer(profile="r2", agent=spec),
    )
    with pytest.raises(ValidationError):
        Assignment(coder_profile="c", coder=spec, reviewers=one, summary="s")
    for bad_reviewers in ((), two):
        with pytest.raises(ValidationError):
            SingleAgentAssignment(
                coder_profile="single_agent", coder=spec, reviewers=bad_reviewers, summary="s"
            )
    other = AgentSpec(agent="codex", model="other-model")
    with pytest.raises(ValidationError, match="must match coder"):
        SingleAgentAssignment(
            coder_profile="single_agent",
            coder=spec,
            reviewers=(AssignedReviewer(profile="single_reviewer", agent=other),),
            summary="s",
        )


def test_single_agent_code_exits_at_review_cap_and_stall_without_escalating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "review_escalations" not in SingleAgentCodeState.model_fields
    workflows = {"single-agent-code": SINGLE_AGENT_CODE_WORKFLOW}

    for name, cap, stall, expected_rounds in (("cap", 2, False, 2), ("stall", 3, True, 1)):
        repo = _init_repo(tmp_path, name)
        monkeypatch.setenv("STEW_ENGINE_CODING_MAX_CODE_REVIEW_ROUNDS", str(cap))
        commits = 0

        def handler(ctx: FakeTurnContext, *, _repo: Path = repo, _stall: bool = stall) -> None:
            nonlocal commits
            t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
            if t == "submit_assessment":
                ctx.call_tool(t, {"difficulty": "low", "needs_plan": False, "rationale": "quick"})
            elif t == "submit_code_review":
                ctx.call_tool(
                    t, {"approved": False, "summary": "bad", "blocking_findings": ["fix"]}
                )
            elif chk == "commit":
                commits += 1
                _commit(_repo, "f.py", f"v = {commits}\n", f"c{commits}")
                assert not ctx.call_tool("check_done", {}).is_error
            elif t == "submit_review_response":
                fids = cast(list[str], ctx.active_turn.context["finding_ids"])
                if _stall:
                    sha = str(ctx.active_turn.context["baseline"])
                    resp: dict[str, Any] = {
                        "head_sha": sha,
                        "responses": [
                            {"finding_id": fid, "disposition": "deferred", "reason": "ok"}
                            for fid in fids
                        ],
                    }
                else:
                    commits += 1
                    sha = _commit(_repo, "f.py", f"v = {commits}\n", f"c{commits}")
                    resp = {
                        "head_sha": sha,
                        "responses": [{"finding_id": fid, "disposition": "fixed"} for fid in fids],
                    }
                assert not ctx.call_tool(t, resp).is_error

        al = FakeAgentLayer(workflows, handler, available_agents=_CODEX_ONLY)
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=workflows) as eng:
            jid = eng.start(
                "single-agent-code",
                {"task": "Do work", "checkout": repo, "agent": AgentSpec(agent="codex")},
            )
            st = eng.run(jid)
            assert st.phase == "completed" and st.pending_waits == [] and st.state is not None
            reloaded = SingleAgentCodeState.model_validate(cast(dict[str, Any], st.state))
            assert reloaded.revisions[0].review_rounds == expected_rounds
            assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
