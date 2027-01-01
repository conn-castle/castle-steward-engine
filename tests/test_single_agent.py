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
from castle_steward_engine import AgentLayerError, Engine
from castle_steward_engine.sdk.providers import (
    AgentSpec,
    AvailableAgent,
    QuotaReading,
    QuotaSnapshot,
    ReadinessOption,
)
from castle_steward_engine.sdk.workflow import load_workflow
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeTurnContext,
    SimulatedCrash,
    fake_options,
)
from tests.coding_fakes import ASSESS_LOW, start_error
from tests.conftest import commit as _commit
from tests.conftest import fake_inspect, priced_agent
from tests.conftest import init_repo as _init_repo

pytestmark = pytest.mark.usefixtures("isolate_git_env")

_CODEX_ONLY: dict[str, AvailableAgent] = {
    "codex": priced_agent(
        agent="codex",
        default_model="gpt-6.2-sol",
        default_reasoning_effort="high",
        session_skills=True,
    )
}


def test_assign_single_agent_resolves_defaults_and_rejects_unavailable_or_blocked() -> None:
    available = {
        **_CODEX_ONLY,
        "legacy": AvailableAgent(agent="legacy", session_mcp=False),
    }
    expected = AgentSpec(agent="codex", model="gpt-6.2-sol", reasoning_effort="high")
    assigned = assign_single_agent(
        AgentSpec(agent="codex"), available=available, quota=QuotaSnapshot()
    )
    assert assigned.coder_profile == "single_agent"
    assert assigned.coder == expected
    assert assigned.reviewers == (AssignedReviewer(profile="single_reviewer", agent=expected),)

    for bad_spec in (AgentSpec(agent="missing"), AgentSpec(agent="legacy")):
        with pytest.raises(ValueError, match="session_mcp"):
            assign_single_agent(bad_spec, available=available, quota=QuotaSnapshot())

    for blocked_quota in (
        QuotaSnapshot(by_agent={"codex": QuotaReading(blocked=True)}),
        QuotaSnapshot(by_model={"codex": {"gpt-6.2-sol": QuotaReading(blocked=True)}}),
    ):
        with pytest.raises(ValueError, match="quota-blocked"):
            assign_single_agent(AgentSpec(agent="codex"), available=available, quota=blocked_quota)


def test_single_agent_code_workflow_end_to_end_and_quota_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, checkout_branch=None)
    workflows = {"single-agent-code": SINGLE_AGENT_CODE_WORKFLOW}
    expected = AgentSpec(agent="codex", model="gpt-6.2-sol", reasoning_effort="high")
    commits = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal commits
        assert ctx.workdir == repo.resolve()
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, dict(ASSESS_LOW, difficulty="medium", title="Add a new feature"))
        elif t == "submit_code_review":
            assert "## Human decisions" not in ctx.prompt
            ctx.call_tool(t, {"summary": "lgtm", "blocking_findings": []})
        elif chk == "commit":
            assert ctx.active_turn.context["safe_worktree"] is False
            commits += 1
            _commit(repo, "feat.py", f"v = {commits}\n", f"feat-{commits}")
            assert not ctx.call_tool("check_done", {}).is_error

    crash = iter([True])
    al = FakeAgentLayer(
        workflows,
        handler,
        inspect=fake_inspect(),
        available_agents=_CODEX_ONLY,
        crash_on_wait=lambda _: next(crash, False),
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows=workflows) as eng:
        jid = eng.start(
            "single-agent-code",
            {"task": "Add feature", "checkout": repo, "agent": AgentSpec(agent="codex")},
        ).job_id
        with pytest.raises(SimulatedCrash):
            eng.run(jid)
        eng.pause(jid)
        assert eng.inspect(jid).title == "Add feature"
        eng.resume(jid)
        st = eng.run(jid)
        assert eng.inspect(jid).title == "Add a new feature"
        assert [e.title for e in eng.events(jid) if e.type == "job_title_changed"] == [
            "Add a new feature"
        ]
        assert st.phase == "completed" and st.state is not None
        reloaded = SingleAgentCodeState.model_validate(cast(dict[str, Any], st.state))
        assert reloaded.setup is not None and reloaded.setup.orchestrator == expected
        assert reloaded.assignment is not None
        assert reloaded.assignment.coder == expected
        assert [r.profile for r in reloaded.assignment.reviewers] == ["single_reviewer"]
        assert reloaded.assignment.reviewers[0].agent == expected
        assert [r.reviewer for r in reloaded.code_reviews] == ["single_reviewer"]

    assert all(c.agent == expected and c.allowed_skills == () for c in al.calls)
    assert {c.role for c in al.calls} == {"orchestrator", "coder", "reviewer"}
    assert len({c.handle for c in al.calls}) == 3
    assert not (repo / ".agent-layer/worktrees").exists()

    job_in = {"task": "Add feature", "checkout": repo, "agent": AgentSpec(agent="codex")}

    claude = FakeAgentLayer(workflows, handler, inspect=fake_inspect())
    claude.discovery = fake_options(
        claude.discovery.agents, codex_trust=ReadinessOption(ready=False)
    )
    with Engine(state_dir=tmp_path / "claude", agent_layer=claude, workflows=workflows) as eng:
        jid = eng.start(
            "single-agent-code", dict(job_in, agent=AgentSpec(agent="claude"), title="My feature")
        ).job_id
        assert eng.run(jid).phase == "completed"
        assert eng.inspect(jid).title == "My feature"

    def fail_inspect(path: Path) -> Any:
        assert path == repo
        raise AgentLayerError("al inspect failed")

    failed = FakeAgentLayer(workflows, handler, inspect=fail_inspect)
    with Engine(state_dir=tmp_path / "inspect", agent_layer=failed, workflows=workflows) as eng:
        start_error(eng, "single-agent-code", job_in, "al inspect failed")
    assert not failed.calls

    monkeypatch.setenv("STEW_ENGINE_CODING_ALLOWED_SKILLS", '{"orchestrator":null,"coder":["s1"]}')
    codex_no_sk = {"codex": _CODEX_ONLY["codex"].model_copy(update={"session_skills": False})}
    al_no = FakeAgentLayer(
        workflows, handler, inspect=fake_inspect("s1"), available_agents=codex_no_sk
    )
    with Engine(state_dir=tmp_path / "no-sk", agent_layer=al_no, workflows=workflows) as eng:
        start_error(eng, "single-agent-code", job_in, r"session_skills.*agent-layer")
    assert al_no.calls == []
    al_sk = FakeAgentLayer(
        workflows, handler, inspect=fake_inspect("s1"), available_agents=_CODEX_ONLY
    )
    with Engine(state_dir=tmp_path / "sk", agent_layer=al_sk, workflows=workflows) as eng:
        assert eng.run(eng.start("single-agent-code", job_in).job_id).phase == "completed"
    expected_sk = [("orchestrator", None), ("coder", ("s1",)), ("reviewer", ())]
    assert [(c.role, c.allowed_skills) for c in al_sk.calls] == expected_sk
    monkeypatch.delenv("STEW_ENGINE_CODING_ALLOWED_SKILLS")

    # Fail-fast quota block in resolve_setup before coordinate runs
    al_blocked = FakeAgentLayer(
        workflows,
        lambda _c: (_ for _ in ()).throw(AssertionError("must fail fast before coordinate")),
        inspect=fake_inspect(),
        available_agents=_CODEX_ONLY,
        quota=QuotaSnapshot(by_agent={"codex": QuotaReading(blocked=True)}),
    )
    with Engine(
        state_dir=tmp_path / "st-blocked", agent_layer=al_blocked, workflows=workflows
    ) as eng:
        jid_b = eng.start(
            "single-agent-code",
            {"task": "Add feature", "checkout": repo, "agent": AgentSpec(agent="codex")},
        ).job_id
        with pytest.raises(ValueError, match="quota-blocked"):
            eng.run(jid_b)
    assert al_blocked.calls == []

    # Second live quota check in assign_agents blocks before implement
    current_quota = QuotaSnapshot()

    def flip_after_coordinate(ctx: FakeTurnContext) -> None:
        nonlocal current_quota
        assert ctx.active_turn.expects_tool == "submit_assessment"
        ctx.call_tool("submit_assessment", ASSESS_LOW)
        current_quota = QuotaSnapshot(by_agent={"codex": QuotaReading(blocked=True)})

    al_mid = FakeAgentLayer(
        workflows,
        flip_after_coordinate,
        inspect=fake_inspect(),
        available_agents=_CODEX_ONLY,
        quota=lambda _wd: current_quota,
    )
    with Engine(state_dir=tmp_path / "st-mid", agent_layer=al_mid, workflows=workflows) as eng:
        jid_m = eng.start(
            "single-agent-code",
            {"task": "Add feature", "checkout": repo, "agent": AgentSpec(agent="codex")},
        ).job_id
        with pytest.raises(ValueError, match="quota-blocked"):
            eng.run(jid_m)
    assert [c.expects_tool for c in al_mid.calls] == ["submit_assessment"]

    # Resolved setup.orchestrator stays pinned if configured defaults change mid-job.
    repo_pin = _init_repo(tmp_path, "repo-pin")
    current_codex = priced_agent(agent="codex", default_model="initial-model", session_skills=True)

    def pin_handler(ctx: FakeTurnContext) -> None:
        t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
        if t == "submit_assessment":
            ctx.call_tool(t, ASSESS_LOW)
            al_pin.discovery = fake_options(
                {"codex": current_codex.model_copy(update={"default_model": "later-model"})}
            )
        elif chk == "commit":
            _commit(repo_pin, "pin.py", "x = 1\n", "pin")
            assert not ctx.call_tool("check_done", {}).is_error
        elif t == "submit_code_review":
            ctx.call_tool(t, {"summary": "ok", "blocking_findings": []})

    al_pin = FakeAgentLayer(
        workflows, pin_handler, inspect=fake_inspect(), available_agents={"codex": current_codex}
    )
    with Engine(state_dir=tmp_path / "st-pin", agent_layer=al_pin, workflows=workflows) as eng:
        jid_p = eng.start(
            "single-agent-code",
            {"task": "Quick fix", "checkout": repo_pin, "agent": AgentSpec(agent="codex")},
        ).job_id
        st_p = eng.run(jid_p)
        assert st_p.phase == "completed"
    pinned = AgentSpec(agent="codex", model="initial-model")
    assert all(c.agent == pinned for c in al_pin.calls)
    assert {c.role for c in al_pin.calls} == {"orchestrator", "coder", "reviewer"}


def test_single_agent_entry_point_and_assignment_boundaries() -> None:
    assert load_workflow("single-agent-code") is SINGLE_AGENT_CODE_WORKFLOW
    assert not hasattr(castle_steward_coding, "SINGLE_AGENT_CODE_WORKFLOW")
    assert "single_agent" not in CodingConfig.model_fields

    spec = AgentSpec(agent="codex", model="gpt-6.2-sol")
    one = (AssignedReviewer(profile="single_reviewer", agent=spec),)
    two = (
        AssignedReviewer(profile="r1", agent=spec),
        AssignedReviewer(profile="r2", agent=spec),
    )
    with pytest.raises(ValidationError):
        Assignment(coder_profile="c", coder=spec, reviewers=one)
    for bad_reviewers in ((), two):
        with pytest.raises(ValidationError):
            SingleAgentAssignment(coder_profile="single_agent", coder=spec, reviewers=bad_reviewers)
    other = AgentSpec(agent="codex", model="other-model")
    with pytest.raises(ValidationError, match="must match coder"):
        SingleAgentAssignment(
            coder_profile="single_agent",
            coder=spec,
            reviewers=(AssignedReviewer(profile="single_reviewer", agent=other),),
        )


def test_single_agent_code_exits_at_review_cap_and_stall_without_escalating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflows = {"single-agent-code": SINGLE_AGENT_CODE_WORKFLOW}

    for name, cap, stall, expected_rounds in (("cap", 2, False, 2), ("stall", 3, True, 1)):
        repo = _init_repo(tmp_path, name)
        monkeypatch.setenv("STEW_ENGINE_CODING_MAX_CODE_REVIEW_ROUNDS", str(cap))
        commits = 0

        def handler(ctx: FakeTurnContext, *, _repo: Path = repo, _stall: bool = stall) -> None:
            nonlocal commits
            t, chk = ctx.active_turn.expects_tool, ctx.active_turn.expects_check
            if t == "submit_assessment":
                ctx.call_tool(t, ASSESS_LOW)
            elif t == "submit_code_review":
                ctx.call_tool(t, {"summary": "bad", "blocking_findings": ["fix"]})
            elif chk == "commit":
                commits += 1
                _commit(_repo, "f.py", f"v = {commits}\n", f"c{commits}")
                assert not ctx.call_tool("check_done", {}).is_error
            elif t == "submit_review_response":
                fids = cast(list[str], ctx.active_turn.context["finding_ids"])
                if _stall:
                    resp: dict[str, Any] = {
                        "responses": [
                            {"finding_id": fid, "disposition": "deferred", "reason": "ok"}
                            for fid in fids
                        ],
                    }
                else:
                    commits += 1
                    _commit(_repo, "f.py", f"v = {commits}\n", f"c{commits}")
                    resp = {
                        "responses": [{"finding_id": fid, "disposition": "fixed"} for fid in fids],
                    }
                assert not ctx.call_tool(t, resp).is_error

        al = FakeAgentLayer(
            workflows, handler, inspect=fake_inspect(), available_agents=_CODEX_ONLY
        )
        with Engine(state_dir=tmp_path / f"st-{name}", agent_layer=al, workflows=workflows) as eng:
            jid = eng.start(
                "single-agent-code",
                {"task": "Do work", "checkout": repo, "agent": AgentSpec(agent="codex")},
            ).job_id
            st = eng.run(jid)
            assert st.phase == "completed" and st.pending_waits == [] and st.state is not None
            reloaded = SingleAgentCodeState.model_validate(cast(dict[str, Any], st.state))
            assert reloaded.revisions[0].review_rounds == expected_rounds
            assert not (repo / ".agent-layer/cache/steward-engine" / str(jid)).exists()
