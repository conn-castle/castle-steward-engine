"""Tests for coding wait builders, prompts, policies, labels/diffs, and submission schemas."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from jinja2 import UndefinedError
from pydantic import ValidationError

from castle_steward_coding import (
    CODE_AND_SHIP_WORKFLOW,
    CODE_WORKFLOW,
    SHIP_WORKFLOW,
    CodeAndShipState,
    CodeInput,
    CodeState,
    CodingConfig,
    CodingConfigOverrides,
    CodingSettings,
    RoleSkills,
    ShipInput,
    ShipState,
    code,
    git_ops,
    github,
    markdown,
    prompt_templates,
    ship,
    summaries,
)
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.cleanup import CLEANUP_WORKFLOW
from castle_steward_coding.github import BaseUpdate, MergeResult, PrCheck, pr_readiness
from castle_steward_coding.history import (
    AnsweredQuestion,
    answered_agent_questions,
    failed_agents_since_resume,
)
from castle_steward_coding.models import (
    CodeReview,
    CodeReviewItem,
    CodeRevision,
    Finding,
    HumanCodeReview,
    PrAttempt,
    PrCommentStatus,
    PrDecisionAction,
    PrDecisionRecord,
    PullRequest,
    RepairCause,
    ReviewEscalationAction,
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
)
from castle_steward_coding.tools import (
    CodeReviewFindings,
    FindingResponse,
    MergeGateDecision,
    PrCommentResponse,
    PrResolutionSubmission,
    ReviewResponseSubmission,
)
from castle_steward_coding.workflows import coding_diff
from castle_steward_engine import Engine, Supervisor
from castle_steward_engine.mcp_server import SessionToolHost
from castle_steward_engine.review_bridge import ReviewBridge
from castle_steward_engine.sdk import events, waits
from castle_steward_engine.sdk.graph import END, Graph
from castle_steward_engine.sdk.job import JobInfo
from castle_steward_engine.sdk.providers import AgentSpec
from castle_steward_engine.sdk.workflow import Workflow
from castle_steward_engine.store import SessionRecord
from tests.coding_fakes import (
    gh_pr_state,
    install_fake_gh,
    make_comment,
    make_readiness,
    manual_setup_payload,
    pr_resp,
)
from tests.conftest import DemoInput, DemoState
from tests.conftest import commit as _commit
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")


def test_settings_overrides_repository_and_separate_git_dir_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    assert set(CodingConfigOverrides.model_fields) == set(CodingConfig.model_fields)
    for k, v in {
        "ALLOW_UNATTENDED_MERGE": "true",
        "MAX_AUTO_RESOLUTIONS": "0",
        "ARTIFACT_MIRROR_DIR": ".custom-cache/steward",
        "ALLOWED_SKILLS": '{"orchestrator": [], "reviewer": ["r"]}',
    }.items():
        monkeypatch.setenv(f"STEW_ENGINE_CODING_{k}", v)
    cfg = CodingSettings().to_config(repo)
    assert type(cfg) is CodingConfig and cfg.max_auto_resolutions == 0
    assert cfg.artifact_mirror_dir == Path(".custom-cache/steward")
    raw_in = {
        "task": "Env",
        "checkout": repo,
        "config": {"require_human_code_review": True, "allowed_skills": {"coder": ["x"]}},
    }
    partial_in = CodeInput.model_validate_json(CodeInput.model_validate(raw_in).model_dump_json())
    assert partial_in.config
    merged = partial_in.config.apply_to(cfg)
    assert (merged.require_human_code_review, merged.allow_unattended_merge) == (True, True)
    assert merged.allowed_skills == RoleSkills(orchestrator=(), coder=("x",), reviewer=("r",))
    cleared = CodingConfigOverrides.model_validate({"allowed_skills": {"orchestrator": None}})
    assert cleared.apply_to(merged).allowed_skills == RoleSkills(
        orchestrator=None, coder=("x",), reviewer=("r",)
    )
    assert (
        CodingConfigOverrides.model_validate(
            {"artifact_mirror_dir": None, "max_code_review_rounds": None, "allowed_skills": None}
        ).apply_to(cfg)
        == cfg
    )
    for bad_override in (
        {"artifact_mirror_dir": "/abs"},
        {"max_code_review_rounds": 0},
        {"readiness_poll_seconds": -0.5},
        {"unknown_key": 1},
    ):
        with pytest.raises(ValidationError):
            CodingConfigOverrides.model_validate(bad_override)
    monkeypatch.delenv("STEW_ENGINE_CODING_ALLOWED_SKILLS")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative")
    monkeypatch.setenv("STEW_ENGINE_CODING_POLICY_FILE", "")
    (tmp_path / ".config/castle-steward-engine/coding-policies.toml").mkdir(parents=True)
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
    for invalid, error in (
        ('[repos."A/B"]\n[repos."a/b"]', "Duplicate GitHub"),
        ('[repos."org/project.git"]', "without the .git suffix"),
        ("[", "Invalid"),
        ("[repos.other]\ntypo = true", "typo"),
        ('[defaults]\nmerge_method = "bad"', "merge_method"),
        (remote + "[repos.repo-main]", "Ambiguous"),
    ):
        path.write_text(invalid)
        with pytest.raises(ValueError, match=error):
            CodingSettings().to_config(repo)

    sep = _init_repo(tmp_path, "sep")
    _git(sep, "init", "--separate-git-dir", str(tmp_path / "metadata"))
    linked = tmp_path / "linked"
    _git(sep, "worktree", "add", str(linked))
    pol = tmp_path / "sep.toml"
    pol.write_text("[repos.sep]\nmerge_method='merge'\n[repos.metadata]\nmerge_method='squash'")
    settings = CodingSettings(policy_file=pol)
    assert settings.to_config(sep).merge_method == "merge"
    assert settings.to_config(linked).merge_method == "auto"


def test_code_prompts_omit_checkout_and_reject_undefined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, full_sha = AgentSpec(agent="codex"), "0123456789abcdef0123456789abcdef01234567"
    item = CodeReviewItem(
        reviewer="opus_high",
        agent=spec,
        checkout=tmp_path,
        task="Do <task> & keep {{ literal }}\n\n\nNext line",
        revision=0,
        baseline="aaa",
        reviewed_head="bbb",
    )
    rev0 = CodeReview(
        revision=0,
        head_sha=full_sha,
        reviewer="muse",
        approved=False,
        summary="fix edge",
        blocking_findings=(Finding(id="muse-0123456-1", text="check bounds"),),
        non_blocking_findings=("code polish",),
    )
    state = CodeAndShipState(
        input=CodeInput(task="Do task", checkout=tmp_path),
        setup=RunSetup(config=CodingConfig(), orchestrator=spec),
        revisions=(CodeRevision(base_sha="aaa", head_sha="aaa"),),
        code_reviews=[rev0],
    )
    ar = address_review_prompt(state)
    impl_p, ship_init = implement_prompt(state), ship_pr_prompt(state)
    assert all(
        t in ar for t in ("muse-0123456-1", "check bounds", "fix edge", "`request_human_input`")
    )
    assert "code polish" not in ar and "`ask`" not in ar and "follow-up review round" not in ar
    rev1 = CodeReview(
        revision=0,
        head_sha="b" * 40,
        reviewer="muse",
        approved=False,
        summary="reopened on draining edge",
        blocking_findings=(Finding(id="muse-0123456-1", text="check bounds"),),
    )
    r2_state = state.model_copy(
        update={
            "revisions": (CodeRevision(base_sha="aaa", head_sha="b" * 40, review_rounds=2),),
            "code_reviews": [rev0, rev1],
            "finding_responses": [
                FindingResponse(finding_id="muse-0123456-1", disposition="fixed", reason="patched")
            ],
        }
    )
    assert "follow-up review round" in address_review_prompt(r2_state)
    proceed_esc = ReviewEscalationRecord(
        revision=0,
        head_sha="b" * 40,
        action=ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS,
        instructions="rename flag",
    )
    assert "follow-up review round" not in address_review_prompt(
        r2_state.model_copy(update={"review_escalations": [proceed_esc]})
    )
    assert r2_state.fixed_findings() == ()
    assert (
        r2_state.model_copy(
            update={
                "revisions": (CodeRevision(base_sha="aaa", head_sha="c" * 40, review_rounds=2),),
                "review_escalations": [
                    proceed_esc.model_copy(update={"action": ReviewEscalationAction.PROCEED})
                ],
            }
        ).fixed_findings()
        == ()
    )
    stuck = coding_waits.ask_code_review_stuck(r2_state)
    assert stuck.context and "Blocking findings by round: 1 → 1." in stuck.context
    assert "**Latest reviewer feedback**" in stuck.context
    assert "`muse`: reopened on draining edge" in stuck.context
    assert "reopened (previously marked fixed: patched)" in stuck.details[0].body
    assert "— fixed:" not in stuck.details[0].body
    retry_stuck = coding_waits.ask_code_review_stuck(
        r2_state.model_copy(
            update={
                "revisions": (CodeRevision(base_sha="aaa", head_sha="b" * 40, review_rounds=1),)
            }
        )
    )
    assert (
        retry_stuck.context and "Blocking findings across all rounds: 1 → 1." in retry_stuck.context
    )
    assert "`request_human_input`" in impl_p and "`ask`" not in impl_p
    rc = review_code_prompt(item)
    assert rc.endswith(
        "Call `submit_code_review`, then confirm with `check_done`.\n\n"
        f"# Context\n\n## Original task\n\n{item.task}\n"
    )
    assert "approved" not in rc and str(tmp_path) not in rc
    assert "aaa" in ship_init and "--base" not in ship_init
    assert "gh pr edit" in ship_pr_prompt(
        state.model_copy(update={"pr": PullRequest.ship(None, number=7, head_sha="aaa")})
    )
    hcr = HumanCodeReview(
        head_sha="aaa", reply=waits.CodeReviewReply(approved=False, summary="Why?")
    )
    ahr = address_human_review_prompt(state.model_copy(update={"human_code_reviews": (hcr,)}))
    assert "`request_human_input`" in ahr and "`ask`" not in ahr
    for prompt in (coordinate_prompt(state), impl_p, ar, ahr, ship_init):
        assert str(tmp_path) not in prompt and "\n\n\n" not in prompt

    monkeypatch.setattr(
        prompt_templates, "COORDINATE", "{% if missing_task %}{{ task }}{% endif %}"
    )
    with pytest.raises(UndefinedError, match="'missing_task' is undefined"):
        coordinate_prompt(CodeState(input=CodeInput(task="Do task", checkout=tmp_path)))


def test_merge_prompts_isolate_retry_instructions(tmp_path: Path) -> None:
    full_sha = "0123456789abcdef0123456789abcdef01234567"
    ctx1 = ".agent-layer/cache/steward-engine/job-1/merge-context-a1.md"
    ctx2 = ".agent-layer/cache/steward-engine/job-1/merge-context-a2.md"
    r_fail = make_readiness(5, full_sha, ready=False, reasons=("check 'ci' concluded FAILURE",))
    att1 = PrAttempt(
        head_sha=full_sha,
        readiness=r_fail,
        context_ref=ctx1,
        verdict=MergeGateDecision(decision="request_changes", reason="fix bug"),
        gate_response="already covered",
        merge=MergeResult(
            status="readiness_changed", pr_number=5, head_sha=full_sha, reasons=("DIRTY",)
        ),
    )
    pr_bounced = PullRequest(number=5, attempts=(att1,))
    dec = PrDecisionRecord(
        revision=0,
        fix_round=0,
        target=r_fail.target,
        head_sha=full_sha,
        cause=RepairCause(kind="gate_verdict", details=("fix bug",)),
        action=PrDecisionAction.FIX,
        instructions="retry-note",
    )
    st0 = CodeAndShipState(
        input=CodeInput(task="Do task", checkout=tmp_path),
        revisions=(CodeRevision(base_sha="b0", head_sha=full_sha),),
        pr=pr_bounced,
        pr_decisions=[dec],
    )
    assert f"b0..{full_sha}" in simplify_prompt(st0)
    assert simplify_prompt(st0).endswith("# Original task\n\nDo task")
    assert ctx1 in merge_gate_prompt(st0) and str(tmp_path) not in merge_gate_prompt(st0)
    c0 = render_merge_gate_context(st0, pr_bounced)
    assert all(t in c0 for t in ("check 'ci' concluded FAILURE", "retry-note", "fix bug"))
    assert "retry-note" not in render_merge_gate_context(
        st0.model_copy(update={"pr_decisions": []}), pr_bounced
    )
    dec_plain = dec.model_copy(update={"instructions": None})
    no_instr = render_merge_gate_context(
        st0.model_copy(update={"pr_decisions": [dec_plain]}), pr_bounced
    )
    assert "fix bug" in no_instr and "context:" not in no_instr

    rev0_rep = resolve_pr_feedback_prompt(st0)
    assert "retry-note" in rev0_rep and "`request_human_html_review`" in rev0_rep
    assert str(tmp_path) not in rev0_rep and "\n\n\n" not in rev0_rep
    revs1 = (*st0.revisions, CodeRevision(base_sha=full_sha, head_sha="h2"))
    st1 = st0.model_copy(update={"revisions": revs1})
    rev1_rep = resolve_pr_feedback_prompt(st1)
    for absent in ("retry-note", "request_human_html_review", str(tmp_path), "## Open PR comments"):
        assert absent not in rev1_rep
    for present in (
        "## Original task\n\nDo task",
        "## Merge blockers",
        "- DIRTY",
        "## Why the PR was sent back",
        "fix bug",
    ):
        assert present in rev1_rep

    r_ok = r_fail.model_copy(update={"head_sha": "h3", "ready": True, "reasons": ()})
    pr2 = PullRequest(
        number=5, attempts=(att1, PrAttempt(head_sha="h3", readiness=r_ok, context_ref=ctx2))
    )
    rev_ok = CodeReview(
        revision=0,
        head_sha=full_sha,
        reviewer="opus_high",
        approved=True,
        summary="solid",
        non_blocking_findings=("code polish",),
    )
    st2 = st1.model_copy(
        update={
            "revisions": (*revs1, CodeRevision(base_sha="h2", head_sha="h3")),
            "code_reviews": [rev_ok],
            "pr": pr2,
        }
    )
    assert ctx2 in merge_gate_prompt(st2)
    q = waits.Question(
        prompt="Alias?", context="Old CLI flag", options=(waits.Option(id="d", label="Drop"),)
    )
    r = waits.QuestionsReply(answers=(waits.Answer(choice="d", text="old"),))
    aq = (AnsweredQuestion(node="implement", wait=waits.QuestionsWait(questions=(q,)), reply=r),)
    st_n = st2.model_copy(update={"pr_decisions": []})
    c2 = render_merge_gate_context(st_n, pr2, human_questions=aq)
    assert "opus_high" in c2 and "code polish" in c2 and "outrank" not in c2
    assert "## Human Instructions (from Agent Questions)\n- [implement] Alias?" in c2
    assert "  Context: Old CLI flag\n  Answer: Drop\n  Note: old" in c2
    assert "  Author reply: already covered" in c2
    att_appr = PrAttempt(
        head_sha="h4",
        verdict=MergeGateDecision(decision="request_human_approval", reason="review"),
    )
    st_appr = st_n.model_copy(update={"pr": PullRequest(number=5, attempts=(att_appr,))})
    assert "gate_response" not in resolve_pr_feedback_prompt(st_appr)


def test_history_matches_recorded_waits_and_failed_turns(tmp_path: Path) -> None:
    seen: list[Any] = []

    def read(_state: DemoState, job: JobInfo) -> dict[str, Any]:
        seen.extend((answered_agent_questions(job), failed_agents_since_resume(job, "review_code")))
        seen.extend((job.events(), job.events("job_resumed")))
        return {}

    graph = Graph[DemoState]().step("read", read).entry("read").edge("read", END)
    question = waits.QuestionsWait(questions=(waits.Question(prompt="Keep?"),))
    review = waits.CodeReviewWait(question="OK?", diff=waits.PatchFile(path=tmp_path / "p"))
    workflows = {"demo": Workflow("demo", DemoInput, DemoState, graph)}
    with Engine(state_dir=tmp_path, workflows=workflows) as eng:
        jid, store = eng.start("demo", {}).job_id, eng.store
        session = SessionRecord.model_construct(session_name="s", agent_json='{"agent": "codex"}')
        # "again" is withdrawn and reopened last. Replies arrive in a different order.
        for name in ("again", "first", "unanswered", "review", "wait_node", "second", "again"):
            store.delete_unanswered_wait(jid, name)
            store.record_wait(
                job_id=jid,
                wait_id=name,
                node=name,
                task_id=name,
                ordinal=0,
                wait=review if name == "review" else question,
                agent_session=None if name == "wait_node" else session,
            )
        answer = waits.QuestionsReply(answers=(waits.Answer(text="yes"),))
        for name in ("again", "second", "wait_node", "first"):
            store.record_reply(jid, name, answer)
        store.record_reply(jid, "review", waits.CodeReviewReply(approved=True))

        turn = {"session_name": "s", "turn_key": "t:0", "turn_index": 0, "attempt": 1}
        for node, agent, outcome in (
            ("review_code", "claude", "failed"),
            ("", "", "job_resumed"),
            ("review_code", "codex", "failed"),
            ("review_code", "muse", "cancelled"),
            ("review_code", "claude", "submission"),
            ("implement", "antigravity", "failed"),
        ):
            if not node:
                store.append_event(jid, events.JobEvent, type=outcome)
                continue
            status = "completed" if outcome == "submission" else outcome
            turn |= {"node": node, "agent": {"agent": agent}, "status": status, "outcome": outcome}
            store.append_event(jid, events.TurnCompletedEvent, **turn)

        assert eng.run(jid).phase == "completed"
        answered, failed, everything, resumed = seen
        rows = [r for r in store.list_waits(jid) if r.node in ("first", "second", "again")]
        assert [r.node for r in rows] == ["first", "second", "again"]
        assert answered == tuple(
            AnsweredQuestion(node=row.node, wait=question, reply=answer) for row in rows
        )
        assert failed == {"codex", "muse"}
        assert everything == tuple(eng.events(jid))[: len(everything)]
        assert [e.type for e in resumed] == ["job_resumed"]


def test_input_model_and_mcp_submission_constraints(tmp_path: Path) -> None:
    for rel in (Path("."), "relative/repo"):
        with pytest.raises(ValidationError, match="absolute path"):
            CodeInput.model_validate({"task": "t", "checkout": rel})
    assert CodeInput(task="t", checkout=tmp_path / "a" / "..").checkout == tmp_path.resolve()
    for bad_mirror in (Path("/tmp/cache"), Path("."), Path("../escape"), Path("a/../b")):
        with pytest.raises(ValidationError, match="artifact_mirror_dir"):
            CodingConfig.model_validate({"artifact_mirror_dir": bad_mirror})
    with pytest.raises(ValidationError):
        CodeInput.model_validate(
            {"task": "t", "checkout": tmp_path, "config": {"max_code_review_rounds": 0}}
        )
    cause = RepairCause(kind="gate_verdict", details=("r",))
    base_dec = {
        "revision": 0,
        "fix_round": 0,
        "target": "repo#main",
        "head_sha": "a",
        "cause": cause.model_dump(),
    }
    assert PrDecisionRecord.model_validate({**base_dec, "action": "fix"}).instructions is None
    for bad in (
        {"action": "fix", "instructions": "   "},
        {"action": "merge", "instructions": "x"},
        {"action": "stop", "instructions": "x"},
    ):
        with pytest.raises(ValidationError):
            PrDecisionRecord.model_validate({**base_dec, **bad})
    for bad in (
        {"action": "proceed_with_instructions"},
        {"action": "proceed_with_instructions", "instructions": "   "},
        {"action": "proceed", "instructions": "x"},
        {"action": "abort", "instructions": "x"},
    ):
        with pytest.raises(ValidationError):
            ReviewEscalationRecord.model_validate({"revision": 0, "head_sha": "a", **bad})
    with pytest.raises(ValueError, match="Cannot change PR number"):
        PullRequest.ship(PullRequest.ship(None, number=7, head_sha="a"), number=8, head_sha="b")
    with pytest.raises(ValidationError):
        ShipInput.model_validate({"checkout": tmp_path, "difficulty": "low", "pr_number": True})

    base = manual_setup_payload()
    assert CodeInput.model_validate(
        {"task": "t", "checkout": tmp_path, "manual_setup": base}
    ).manual_setup
    neon, muse = base["reviewers"]
    bad_manual: tuple[tuple[dict[str, Any], str], ...] = (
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
    )
    for extra, pattern in bad_manual:
        with pytest.raises(ValidationError, match=pattern):
            CodeInput.model_validate({"task": "t", "checkout": tmp_path, **extra})

    builtin = {
        "request_human_input",
        "request_human_code_review",
        "request_human_html_review",
        "check_done",
    }
    for role in CODE_AND_SHIP_WORKFLOW.roles.values():
        tools = SessionToolHost(tmp_path / f"mcp-{role.name}", role).list_tools()
        if role == CODE_AND_SHIP_WORKFLOW.roles["reviewer"]:
            assert {t.name for t in tools} == {"submit_code_review", "check_done"}
        for tool in tools:
            if tool.name in builtin:
                continue
            assert tool.description and tool.description.strip()
            props = tool.input_schema["properties"]
            if tool.name == "submit_code_review":
                assert "approved" not in props and tool.input_schema["required"] == ["summary"]
            assert props
            assert all(
                isinstance(p.get("description"), str) and p["description"].strip()
                for p in props.values()
            )


def test_review_and_pr_resolution_submission_validation(tmp_path: Path) -> None:
    fields = {"revision": 0, "head_sha": "a", "reviewer": "g", "summary": "x"}
    for bad in (
        {"approved": False, "non_blocking_findings": ("n",)},
        {"approved": True, "blocking_findings": (Finding(id="g-a-1", text="b"),)},
    ):
        with pytest.raises(ValidationError, match="approved"):
            CodeReview.model_validate({**fields, **bad})
    for disp in ("deferred", "disagreed"):
        for model, payload in (
            (FindingResponse, {"finding_id": "r-1", "disposition": disp}),
            (PrCommentResponse, {"comment_id": "thread-1", "disposition": disp}),
            (PrCommentStatus, {"comment": make_comment(1), "disposition": disp}),
        ):
            with pytest.raises(ValidationError, match="requires a non-empty reason"):
                model.model_validate(payload)
    assert FindingResponse(finding_id="r-1", disposition="fixed").reason is None
    assert PrCommentResponse(comment_id="thread-1", disposition="fixed").reason is None
    for bad_cr, ctx_cr, pat in (
        ({"summary": "ok", "approved": True}, None, "extra_forbidden"),
        (
            {"summary": "x", "still_blocking": ["r-1", "r-1"]},
            {"open_finding_ids": ["r-1"]},
            "Duplicate",
        ),
        ({"summary": "x", "still_blocking": ["r-9"]}, {"open_finding_ids": ["r-1"]}, "Unknown"),
        ({"summary": "x", "still_blocking": ["r-1"]}, None, "open_finding_ids"),
    ):
        with pytest.raises(ValidationError, match=pat):
            CodeReviewFindings.model_validate(bad_cr, context=ctx_cr)

    repo = _init_repo(tmp_path, "val")
    ctx_val = {
        "checkout": str(repo),
        "baseline": _git(repo, "rev-parse", "HEAD"),
        "finding_ids": ["r-1", "r-2"],
        "safe_worktree": False,
    }

    def _fr(fid: str, disp: str = "deferred") -> dict[str, Any]:
        return {"finding_id": fid, "disposition": disp, "reason": "r"}

    for bad_payload, pat in (
        ({"responses": [_fr("r-1")]}, "Missing"),
        ({"responses": [_fr("r-1"), _fr("r-1", "disagreed"), _fr("r-2")]}, "Duplicate"),
        ({"responses": [_fr("r-1"), _fr("r-2"), _fr("r-9")]}, "Unknown"),
        (
            {"responses": [{"finding_id": "r-1", "disposition": "fixed"}, _fr("r-2")]},
            "equals baseline",
        ),
    ):
        with pytest.raises(ValidationError, match=pat):
            ReviewResponseSubmission.model_validate(bad_payload, context=ctx_val)
    ReviewResponseSubmission.model_validate(
        {"responses": [_fr("r-1"), _fr("r-2", "disagreed")]}, context=ctx_val
    )

    c_t = make_comment(1, url="https://u/c1")
    c_r = c_t.model_copy(update={"kind": "review", "github_id": 2, "url": "https://u/r2"})
    for comment, disp, reason, expected in (
        (c_t, "fixed", None, "Fixed in abc."),
        (c_t, "fixed", "guard", "Fixed in abc. guard"),
        (c_r, "deferred", "later", "In response to https://u/r2:\n\nDeferred. later"),
        (c_r, "disagreed", "ok", "In response to https://u/r2:\n\nDisagreed. ok"),
    ):
        st = PrCommentStatus.model_validate(
            {"comment": comment, "disposition": disp, "reason": reason}
        )
        assert st.reply_body("abc") == expected

    wt = _init_worktree(tmp_path, "pr-res-val")
    base = _commit(wt, "app.py", "x = 1\n", "fix")
    pr_ctx: dict[str, Any] = {
        "checkout": str(wt),
        "baseline": base,
        "required_comment_ids": ["thread-1"],
        "known_comment_ids": ["thread-1", "comment-2"],
    }
    r1 = pr_resp("thread-1", "deferred", "a")
    for resps, pat in (
        ([], "Missing disposition"),
        ([r1, pr_resp("thread-1", "disagreed", "a")], "Duplicate"),
        ([r1, pr_resp("comment-99", "deferred", "a")], "Unknown"),
    ):
        with pytest.raises(ValidationError, match=pat):
            PrResolutionSubmission.model_validate({"responses": resps}, context=pr_ctx)
    fixed = {"responses": [pr_resp("thread-1")]}
    sub = PrResolutionSubmission.model_validate(fixed, context=pr_ctx)
    ship_st = ShipState(
        input=ShipInput(checkout=wt, difficulty="low"),
        pr=PullRequest.ship(None, number=42, head_sha="f" * 40),
        pr_comments=(c_t,),
    )
    summary = summaries.resolve_pr_feedback(ship_st, sub)
    assert summary and summary.summary == "1 fixed · 0 deferred · 0 disagreed · diff unavailable"
    assert summary.details and "@alice **fixed**" in summary.details.body
    g_ctx = {**pr_ctx, "required_comment_ids": [], "has_gate_feedback": True}
    with pytest.raises(ValidationError, match="only allowed"):
        PrResolutionSubmission.model_validate(
            {"gate_response": "x"}, context={**g_ctx, "has_gate_feedback": False}
        )
    with pytest.raises(ValidationError, match="at most 500 characters"):
        PrResolutionSubmission.model_validate({"gate_response": "x" * 501}, context=g_ctx)
    g_sub = PrResolutionSubmission.model_validate(
        {"responses": [pr_resp("thread-1")], "gate_response": "x" * 500},
        context={**pr_ctx, "has_gate_feedback": True},
    )
    g_sum = summaries.resolve_pr_feedback(ship_st, g_sub)
    assert g_sum and g_sum.body == "x" * 500 and g_sum.details
    (wt / "app.py").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="uncommitted changes"):
        PrResolutionSubmission.model_validate(fixed, context=pr_ctx)
    _git(wt, "reset", "--hard", "HEAD^")
    with pytest.raises(ValidationError, match="not a descendant"):
        PrResolutionSubmission.model_validate(fixed, context=pr_ctx)
    rewound_rr_ctx = {
        "checkout": str(wt),
        "baseline": base,
        "finding_ids": ["r-1"],
        "safe_worktree": True,
    }
    with pytest.raises(ValidationError, match="not a descendant"):
        ReviewResponseSubmission.model_validate(
            {"responses": [{"finding_id": "r-1", "disposition": "fixed"}]}, context=rewound_rr_ctx
        )


def test_coding_label_handles_repos_worktrees_and_untruncated_titles(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, "alpha-repo")
    wt = tmp_path / "external-wt" / "feature-branch"
    wt.parent.mkdir(parents=True)
    _git(repo, "worktree", "add", "-b", "feat/wt-label", str(wt))

    long_title = "Implement " + ("x" * 160)
    code_label = CODE_WORKFLOW.resolve_label(
        CodeInput(task=f"\n  {long_title}  \nSecond line", checkout=wt)
    )
    assert (code_label.group, code_label.title, code_label.lock_path) == (
        "alpha-repo",
        long_title,
        str(wt),
    )
    assert (
        CODE_WORKFLOW.resolve_label(CodeInput(task="t", checkout=wt, base_branch="dev")).lock_path
        is None
    )

    cleanup_label = CLEANUP_WORKFLOW.resolve_label(CLEANUP_WORKFLOW.input(checkout=wt))
    assert (cleanup_label.group, cleanup_label.title) == ("alpha-repo", "Codebase cleanup")

    def _ship_lbl(path: Path, pr: int | None = None) -> tuple[str | None, str | None]:
        lbl = SHIP_WORKFLOW.resolve_label(ShipInput(checkout=path, difficulty="low", pr_number=pr))
        return lbl.group, lbl.title

    assert _ship_lbl(repo, 42) == ("alpha-repo", "PR #42 (feat/task)")
    assert _ship_lbl(wt) == ("alpha-repo", "feat/wt-label")
    _git(wt, "checkout", "--detach", "HEAD")
    assert _ship_lbl(wt, 9) == ("alpha-repo", "PR #9")
    non_git = tmp_path / "plain-dir"
    non_git.mkdir()
    assert (_ship_lbl(non_git), _ship_lbl(non_git, 7)) == (
        ("plain-dir", None),
        ("plain-dir", "PR #7"),
    )


def _ask(repo: Path, pr: PullRequest, **kw: Any) -> waits.QuestionsWait:
    inputs = ShipInput(checkout=repo, difficulty="low", pr_number=pr.number)
    return ship.ask_pr_decision(ShipState(input=inputs, pr=pr, **kw))


def _started_at(sha: str) -> tuple[CodeRevision, ...]:
    return (CodeRevision(base_sha=sha, head_sha=sha),)


def _approval(sha: str, target: str) -> PrDecisionRecord:
    return PrDecisionRecord(
        revision=0, fix_round=0, target=target, head_sha=sha, action=PrDecisionAction.MERGE
    )


@pytest.mark.parametrize(
    ("head", "ready", "retry"),
    [("a" * 40, False, True), ("a" * 40, True, False), ("b" * 40, False, False)],
    ids=["blocked", "ready", "new_commit"],
)
def test_failed_admin_merge_offers_retry_only_while_its_commit_is_blocked(
    tmp_path: Path, head: str, ready: bool, retry: bool
) -> None:
    old = "a" * 40
    failure = MergeResult(
        status="readiness_changed", pr_number=42, head_sha=old, reasons=("Old failure",)
    )
    failed = PullRequest.ship(None, number=42, head_sha=old).update_current(merge=failure)
    readiness = make_readiness(42, head, ready=ready, reasons=() if ready else ("Blocked",))
    pr = PullRequest.ship(failed, number=42, head_sha=head).update_current(
        readiness=readiness, verdict=MergeGateDecision(decision="merge", reason="Gate view")
    )
    decision = _approval(old, readiness.target).model_copy(
        update={"action": PrDecisionAction.ADMIN_MERGE, "attempt": 1}
    )
    inputs = ShipInput(checkout=tmp_path, difficulty="low", pr_number=42)
    state = ShipState(input=inputs, pr=pr, pr_decisions=[decision])
    context = coding_waits.ask_pr_decision(state, coding_waits.GitSummary()).context or ""
    assert "Old failure" in context and ("To retry" in context) is retry
    assert ("**Merge gate assessment:** Gate view" in context) is not retry


def test_ask_pr_decision_plain_english_summary_and_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, "appr-copy")
    head = _git(repo, "rev-parse", "HEAD")
    compare = {
        "ahead_by": 3,
        "commits": [
            {"sha": "1" * 16, "commit": {"message": "First base commit\n\nBody"}},
            {"sha": "2" * 16, "commit": {"message": ""}},
            {"sha": "3" * 16, "commit": {"message": "Second base commit"}},
        ],
    }
    gh = install_fake_gh(
        tmp_path / "gh", monkeypatch, gh_pr_state(42, head, title="Fix timeout", compare=compare)
    )
    readiness = pr_readiness(repo, head, 42)

    pr = PullRequest.ship(None, number=42, head_sha=head).update_current(
        readiness=readiness,
        verdict=MergeGateDecision(decision="request_human_approval", reason="Touches auth."),
    )
    w = _ask(repo, pr)
    assert w.badge == waits.WaitBadge(label="Needs Judgment", tone="input")
    assert w.subject and w.subject.label == "PR #42: Fix timeout"
    assert w.questions[0].prompt == "Approve merging this PR?"
    assert (
        w.context and "Touches auth." in w.context and head not in w.context and head[:12] in w.meta
    )
    assert not w.is_escalation and not w.questions[0].allow_other
    assert [o.id for o in w.questions[0].options] == ["merge", "fix", "stop"]
    assert w.questions[0].options[0].label == "Approve & merge PR"

    behind_r = readiness.model_copy(update={"ready": False, "needs_update": True})
    behind_pr = PullRequest.ship(None, number=42, head_sha=head).update_current(
        readiness=behind_r, verdict=MergeGateDecision(decision="merge", reason="All checks passed.")
    )
    wb = _ask(repo, behind_pr)
    assert wb.badge == waits.WaitBadge(label="Ready to Merge", tone="ready")
    assert wb.context and "`main` moved ahead by 3 commits" in wb.context
    assert "rerun CI, and merge once checks pass" in wb.context
    base_sec = next(d for d in wb.details if d.label == "Base commits (3)")
    assert "Second base commit" in base_sec.body and "(no commit message)" in base_sec.body

    url = "https://example.test/ci"
    fail_chk = [
        {"name": "ci", "status": "COMPLETED", "conclusion": "FAILURE", "detailsUrl": url},
        {"context": "lint", "state": "SUCCESS", "targetUrl": "https://example.test/lint?b=fix)1"},
        {"context": "bare", "state": "SUCCESS"},
    ]
    gh.write(gh_pr_state(42, head, mergeStateStatus="BLOCKED", checks=fail_chk))
    failed = pr_readiness(repo, head, 42)
    assert any("mergeStateStatus is BLOCKED" in b for b in failed.blockers)
    card = _ask(repo, pr.update_current(readiness=failed))
    body = next(d.body for d in card.details if d.label == "Checks (3)")
    assert f"[`ci`]({url})" in body and "- `bare` — passed" in body
    assert r"[`lint`](https://example.test/lint?b=fix\)1)" in body

    run_chk = [{"name": "ci", "status": "IN_PROGRESS", "conclusion": None}]
    gh.write(gh_pr_state(42, head, mergeStateStatus="UNSTABLE", checks=run_chk))
    pending_r = pr_readiness(repo, head, 42)
    assert pending_r.pending and pending_r.blockers == ()
    assert not any("mergeStateStatus" in r for r in pending_r.reasons)

    parked = pending_r.model_copy(
        update={
            "pending": False,
            "checks": (PrCheck(name="policy", status="pending"),),
            "reasons": ("check 'policy' is PENDING", "PR #42 mergeability pending"),
        }
    )
    m_res = MergeResult(
        status="readiness_changed",
        pr_number=42,
        head_sha=head,
        reasons=(*parked.reasons, "Other blocker"),
    )
    blocked = _ask(repo, pr.update_current(readiness=parked, merge=m_res))
    assert blocked.context and "CI check `policy` is still pending." in blocked.context
    assert "Still pending" in blocked.context and "merge the PR there yourself" in blocked.context
    assert blocked.context.count("policy") == 1 and "Other blocker" in blocked.context
    assert "PR #42 mergeability pending" in blocked.context

    c = make_comment(
        1,
        author="bot",
        url="https://example.test/t/1",
        body="**Codex (primary)**\n\n### Title",
        location="a.py:9",
    )
    fixed = PrCommentStatus(comment=make_comment(1), disposition="fixed")
    wc = _ask(repo, pr.update_current(verdict=None), pr_comments=(c,), pr_comment_responses=[fixed])
    assert not any(d.label.startswith("Fixed") for d in wc.details)
    body = next(d.body for d in wc.details if d.label == "Open comment (1)")
    assert wc.is_escalation and "https://example.test/t/1" in body and "a.py:9" in body
    assert "Codex" not in body

    history = [_approval(sha, readiness.target) for sha in ("0" * 40, head)]
    assert _ask(repo, pr, pr_decisions=history).questions[0].prompt == "Approve merging this PR?"


def test_pr_decision_after_base_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path)
    # Base-branch merge followed by main advancing excludes main's commits and keeps exact diffs.
    base_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "checkout", "-b", "feat/delta-test")
    approved_sha = _commit(repo, "pr1.txt", "one\n", "PR initial change")
    _git(repo, "checkout", base_branch)
    for name in ("m1", "m2"):
        _commit(repo, f"{name}.txt", f"{name}\n", f"Main commit {name}")
    m1 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "feat/delta-test")
    _git(repo, "merge", "--no-ff", "-m", "Merge base", m1)
    auto_merge_sha = _git(repo, "rev-parse", "HEAD")
    new_head = _commit(repo, "pr2.txt", "two\n", "Coder follow-up fix")
    _git(repo, "checkout", base_branch)
    m2 = _commit(repo, "m3.txt", "m3\n", "Main moved ahead")
    _git(repo, "checkout", "feat/delta-test")

    snap = make_readiness(
        42, new_head, head_branch="feat/delta-test", base_branch=base_branch, base_sha=m2
    )
    pr = PullRequest.ship(None, number=42, head_sha=new_head).update_current(
        readiness=snap, verdict=MergeGateDecision(decision="merge", reason="Ready.")
    )
    prior = [_approval(approved_sha, snap.target)]
    manual = _ask(repo, pr, pr_decisions=prior)
    assert manual.context and "2 new commits landed since approval." in manual.context
    update = BaseUpdate(previous=approved_sha, base=m1, head=auto_merge_sha)
    merged = pr.model_copy(update={"updates": (update,)})
    earlier = _git(repo, "rev-parse", f"{approved_sha}^")
    for shipped, reviewed, head, expected in (
        (pr, earlier, new_head, ["pr1.txt", "pr2.txt"]),
        (merged, approved_sha, auto_merge_sha, []),
        (merged, approved_sha, new_head, ["pr2.txt"]),
        (merged, earlier, auto_merge_sha, ["pr1.txt"]),
        (merged, earlier, new_head, ["pr1.txt", "pr2.txt"]),
        (merged, new_head, new_head, []),
    ):
        review = HumanCodeReview(head_sha=reviewed, reply=waits.CodeReviewReply(approved=True))
        shipped = shipped.update_current(
            head_sha=head, readiness=snap.model_copy(update={"head_sha": head})
        )
        card = ship.ask_pr_decision(
            CodeAndShipState(
                input=CodeInput(checkout=repo, task="Fix"),
                revisions=(CodeRevision(base_sha=earlier, head_sha=approved_sha),),
                human_code_reviews=(review,),
                pr=shipped,
            )
        )
        assert card.diff == waits.CommitDiff(
            repo=repo, base=m2, head=head, merge_base=True, review_base=earlier, label="Full Diff"
        )
        ship_card = _ask(repo, shipped, revisions=_started_at(reviewed))
        assert ship_card.diff and ship_card.diff.label == "Full Diff"
        for wait, label in ((card, "Since Last Review"), (ship_card, "Since Ship Start")):
            inc = wait.alternate_diff
            if expected:
                assert inc and (inc.head, inc.label) == (head, label)
                names = _git(repo, "diff", "--name-only", inc.base, inc.head).splitlines()
                assert names == expected and "conflict markers" not in (wait.context or "")
            else:
                assert inc is None
    delta = _ask(repo, merged, pr_decisions=prior)
    assert delta.context and "1 new commit landed since approval." in delta.context
    assert "changed" not in delta.context
    full = _ask(repo, merged, revisions=_started_at(new_head))
    assert any(s.label == "2 commits" for s in full.stats)
    with monkeypatch.context() as patch:
        patch.setattr(coding_waits.git_ops, "list_commits", lambda *a, **kw: (0, ()))
        filtered = _ask(repo, merged)
    assert not any(d.label.startswith("Commit") for d in filtered.details)
    for decision in (delta, full, filtered):
        assert "Full diff: 2 files (+2/-0)" in decision.meta
    for decision, label in ((delta, "Commit (1)"), (full, "Commits (2)")):
        body = next(d.body for d in decision.details if d.label == label)
        assert (
            "Coder follow-up fix" in body and "Main commit" not in body and "Merge base" not in body
        )
        if decision is full:
            assert "2 files (`+2/-0`)" in body and "PR initial change" in body
    missing = snap.model_copy(update={"base_branch": "missing", "base_sha": "f" * 40})
    job = CodeAndShipState(
        input=CodeInput(checkout=repo, task="Fix"),
        revisions=(CodeRevision(base_sha=auto_merge_sha, head_sha=new_head),),
        human_code_reviews=(
            HumanCodeReview(head_sha=auto_merge_sha, reply=waits.CodeReviewReply(approved=True)),
        ),
        pr=pr.update_current(readiness=missing),
    )
    card = ship.ask_pr_decision(job)
    assert card.alternate_diff is None
    assert card.diff == waits.CommitDiff(
        repo=repo, base=auto_merge_sha, head=new_head, label="Since Last Review"
    )
    assert card.meta == ("feat/delta-test → missing", new_head[:12])
    ship_card = _ask(repo, job.require_pr(), revisions=job.revisions)
    assert ship_card.diff == card.diff.model_copy(update={"label": "Since Ship Start"})
    assert ship_card.alternate_diff is None
    assert _ask(repo, job.require_pr()).diff is None
    # Without a PR base, merged upstream changes cannot be separated from branch work.
    assert _ask(repo, job.require_pr(), revisions=_started_at(approved_sha)).diff is None
    unreadable = _ask(repo, pr, revisions=_started_at("e" * 40))
    assert unreadable.diff and unreadable.alternate_diff is None


def test_review_delta_reopens_resolved_conflict_after_gc(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    reviewed = _commit(repo, "README.md", "feature\n", "Reviewed")
    _git(repo, "checkout", "main")
    upstream = _commit(repo, "README.md", "upstream\n", "Main")
    _git(repo, "checkout", "feat/task")
    assert git_ops.run_git(repo, "merge", "main", check=False).returncode == 1
    head = _commit(repo, "README.md", "resolved\n", "Resolve conflict")
    pr = PullRequest.ship(None, number=42, head_sha=head).update_current(
        readiness=make_readiness(42, head, base_sha=upstream),
        verdict=MergeGateDecision(decision="merge", reason="Ready."),
    )
    review = HumanCodeReview(head_sha=reviewed, reply=waits.CodeReviewReply(approved=True))
    card = ship.ask_pr_decision(
        CodeAndShipState(
            input=CodeInput(checkout=repo, task="Fix"), human_code_reviews=(review,), pr=pr
        )
    )
    inc = card.alternate_diff
    assert inc and inc.head == head
    assert "Since Last Review may show conflict markers" in (card.context or "")
    ship_card = _ask(repo, pr, revisions=_started_at(reviewed))
    assert ship_card.alternate_diff == inc.model_copy(update={"label": "Since Ship Start"})
    assert "Since Ship Start may show conflict markers" in (ship_card.context or "")
    assert "<<<<<<<" in _git(repo, "show", f"{inc.base}:README.md")
    _git(repo, "prune", "--expire=now")
    assert git_ops.local_commit(repo, inc.base) is None
    with (
        Supervisor(
            tmp_path / "state", workflows={}, max_runners=1, poll_interval_seconds=60
        ) as sup,
        closing(ReviewBridge(sup)) as bridge,
    ):
        bridge.open_diff(uuid4(), inc)
        assert "resolved" in _git(repo, "diff", inc.base, head)
    assert _git(repo, "rev-parse", "HEAD") == head and not _git(repo, "status", "--porcelain")


def test_ship_delta_ignores_verified_updates_that_conflict_when_combined(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    head = start = _commit(repo, "README.md", "shared\n", "Before ship")
    updates = []
    for text in ("shared\n", "newer\n"):
        _git(repo, "checkout", "main")
        base = _commit(repo, "README.md", text, "Main")
        _git(repo, "checkout", "feat/task")
        _git(repo, "merge", "--no-ff", "-m", "Update branch", base)
        previous, head = head, _git(repo, "rev-parse", "HEAD")
        updates.append(BaseUpdate(previous=previous, base=base, head=head))
    pr = PullRequest.ship(None, number=42, head_sha=head).update_current(
        readiness=make_readiness(42, head, base_sha=base),
        verdict=MergeGateDecision(decision="merge", reason="Ready."),
    )
    pr = pr.model_copy(update={"updates": tuple(updates)})
    card = _ask(repo, pr, revisions=_started_at(start))
    assert card.alternate_diff is None and "conflict markers" not in (card.context or "")


def test_ci_timeout_summarizes_checks_and_blockers(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")
    checks = tuple(
        PrCheck(name=f"job-{i}", status="pending", detail="in progress") for i in range(4)
    )
    snap = make_readiness(
        42,
        head,
        ready=False,
        pending=True,
        checks=checks,
        blockers=("Merge conflicts must be resolved",),
    )
    ci_w = coding_waits.ask_ci_wait(
        ShipState(
            input=ShipInput(checkout=repo, difficulty="low", pr_number=42),
            setup=RunSetup(
                config=CodingConfig(readiness_timeout_seconds=3600),
                orchestrator=AgentSpec(agent="codex", model="gpt-test"),
            ),
            pr=PullRequest.ship(None, number=42, head_sha=head).update_current(readiness=snap),
        )
    )
    assert ci_w.context and "4 checks were still running at the 1 hour wait limit" in ci_w.context
    assert "Merge conflicts must be resolved" in ci_w.context
    assert any(d.label == "Checks (4)" for d in ci_w.details)
    assert not any(d.label.startswith("Blockers") for d in ci_w.details)


def test_coding_diff_and_human_code_review_diff_scopes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = _init_repo(tmp_path, checkout_branch=None)
    repo, wt = tmp_path / "clone", tmp_path / "feature"
    _git(tmp_path, "clone", str(upstream), str(repo))
    tracked = _commit(upstream, "merged", "merged", "Already merged")
    _git(repo, "fetch", "origin")
    _git(repo, "worktree", "add", "-b", "feat/task", str(wt), "origin/main")
    pushed = _commit(wt, "feature", "one", "PR change")
    local = _commit(wt, "feature", "two", "Local follow-up")
    live = _commit(upstream, "later", "later", "Main advanced")
    gh = install_fake_gh(
        tmp_path / "gh", monkeypatch, gh_pr_state(9, pushed, baseRefOid=live.upper())
    )
    refs = _git(repo, "show-ref")
    readiness = pr_readiness(wt, pushed, 9)
    assert _git(repo, "cat-file", "-t", live) == "commit" and _git(repo, "show-ref") == refs

    gh.write(gh_pr_state(9, pushed, baseRefOid="f" * 40))
    unavailable = pr_readiness(wt, pushed, 9)
    assert unavailable.ready and unavailable.base_sha == "f" * 40
    assert "Could not prefetch diff base" in caplog.text
    caplog.clear()
    gh.write(gh_pr_state(9, pushed, baseRefOid="f" * 40, state="MERGED"))
    assert isinstance(github.merge_readiness(wt, unavailable), MergeResult)
    assert "Could not prefetch diff base" not in caplog.text

    for snapshot, expected in ((readiness, live), (unavailable, tracked)):
        att = PrAttempt(
            head_sha=pushed,
            readiness=snapshot,
            verdict=MergeGateDecision(decision="merge", reason="Ready."),
        )
        state = ShipState(
            input=ShipInput(checkout=wt, difficulty="low"),
            revisions=(CodeRevision(base_sha=tracked, head_sha=local),),
            pr=PullRequest(number=9, attempts=(att,)),
        )
        want = waits.CommitDiff(
            repo=wt,
            base=expected,
            head=local,
            merge_base=True,
            label=f"Diff {expected[:12]}..{local[:12]}",
        )
        assert coding_diff(state) == want
        assert any(s.label == "1 commit" for s in ship.ask_pr_decision(state).stats)

    def _cs(**f: Any) -> CodeState:
        return CodeState(input=CodeInput(checkout=tmp_path, task="t"), **f)

    revs = (CodeRevision(base_sha=tracked, head_sha=pushed),)
    cdiff = waits.CommitDiff(
        repo=tmp_path, base=tracked, head=pushed, label=f"Diff {tracked[:12]}..{pushed[:12]}"
    )
    assert coding_diff(_cs(worktree=tmp_path, revisions=revs)) == cdiff
    assert coding_diff(_cs(worktree=tmp_path)) == waits.WorkingTreeDiff(
        repo=tmp_path, label="Working tree diff"
    )
    assert coding_diff(_cs()) is None
    gone = {"worktree": tmp_path / "deleted-wt", "worktree_created": True}
    assert coding_diff(_cs(**gone, revisions=revs)) == cdiff and coding_diff(_cs(**gone)) is None

    b, h1, h2 = tracked, pushed, local
    s1 = _cs(worktree=wt, revisions=(CodeRevision(base_sha=b, head_sha=h1),))
    w1 = code.ask_human_code_review(s1)
    assert w1.diff == waits.CommitDiff(repo=wt, base=b, head=h1, label="Full Diff")
    assert w1.alternate_diff is None
    prior = HumanCodeReview(head_sha=h1, reply=waits.CodeReviewReply(approved=False, summary="fix"))
    s2 = s1.model_copy(
        update={
            "revision": 2,
            "revisions": (*s1.revisions, CodeRevision(base_sha=h1, head_sha=h2)),
            "human_code_reviews": (prior,),
        }
    )
    w2 = code.ask_human_code_review(s2)
    assert w2.diff == waits.CommitDiff(repo=wt, base=h1, head=h2, label="Since Last Round")
    assert w2.alternate_diff == w1.diff.model_copy(update={"head": h2})
    for review in (w1, w2):
        assert "Full diff: 1 file (+1/-0)" in review.meta
    assert w2.context and "+1/-1" in w2.context
    for st in (
        s1.model_copy(update={"human_code_reviews": (prior,)}),
        s2.model_copy(update={"human_code_reviews": (prior.model_copy(update={"head_sha": b}),)}),
    ):
        w = code.ask_human_code_review(st)
        assert w.diff.label == "Full Diff" and w.alternate_diff is None


def test_wait_builders_use_fetched_git_data_and_human_fix_keeps_auto_budget(tmp_path: Path) -> None:
    head, base, missing = "a" * 40, "b" * 40, tmp_path / "no-checkout"
    diff = github.DiffStats(files=2, added=10, deleted=3)
    review = coding_waits.ask_human_code_review(
        CodeState(
            input=CodeInput(checkout=missing, task="t"),
            revisions=(CodeRevision(base_sha=base, head_sha=head),),
        ),
        coding_waits.GitSummary(commit_count=2, diff=diff, full_diff=diff),
    )
    assert review.context == "2 commits across the branch changed 2 files (`+10/-3`)."
    assert review.meta == (head[:12], "Full diff: 2 files (+10/-3)")

    state = ShipState(
        input=ShipInput(checkout=missing, difficulty="low", pr_number=12),
        setup=RunSetup(
            config=CodingConfig(max_auto_resolutions=2), orchestrator=AgentSpec(agent="codex")
        ),
        pr=PullRequest.ship(None, number=12, head_sha=head).update_current(
            readiness=make_readiness(12, head, ready=False, needs_update=True),
            verdict=MergeGateDecision(decision="merge", reason="Looks good."),
        ),
    )
    decision = coding_waits.ask_pr_decision(
        state,
        coding_waits.GitSummary(full_diff=diff, behind_base=(1, ((base[:12], "Main commit"),))),
    )
    assert decision.badge and decision.badge.label == "Ready to Merge"
    assert decision.context and "Main commit" in decision.context
    assert "Full diff: 2 files (+10/-3)" in decision.meta

    exhausted = state.model_copy(
        update={"retries": state.retries.model_copy(update={"auto_resolutions": 2})}
    )
    assert not exhausted.can_auto_resolve()
    fix = waits.QuestionsReply(answers=(waits.Answer(choice="fix", text="tighten"),))
    update = coding_waits.on_pr_decision(exhausted, fix)
    assert (
        update["retries"].auto_resolutions == 0
        and exhausted.model_copy(update=update).can_auto_resolve()
    )

    for bad_url in (None, "", "ftp://example.test", "https://", "http://bad host"):
        assert markdown.http_link(bad_url, "PR #1") is None
    assert markdown.http_link(" https://example.test/pr/1 ", "PR #1") is not None
