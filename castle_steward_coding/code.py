"""Implementation and pre-PR human code-review stages."""

from __future__ import annotations

from collections.abc import Callable

from castle_steward_coding import (
    git_ops,
    github,
    models,
    prompts,
    review,
    routing,
    setup,
    summaries,
    tools,
    worktree,
)
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.history import answered_waits, failed_agents_since_resume
from castle_steward_coding.roles import CODER, ORCHESTRATOR
from castle_steward_coding.state import (
    CodeBaseStateUpdate,
    CodeState,
    CodeStateBase,
    CodeStateUpdate,
    WorkflowState,
    WorkflowStateUpdate,
    final_diff_update,
    replace_latest_revision,
)
from castle_steward_engine import (
    END,
    AgentSpec,
    Graph,
    JobInfo,
    Turn,
    Wait,
    WaitGatekeeper,
    filter_for_skills,
    waits,
)


def _step_record_baseline(state: CodeStateBase, _job: JobInfo) -> WorkflowStateUpdate:
    sha = git_ops.head_sha(state.workdir)
    return {"revisions": (models.CodeRevision(base_sha=sha, head_sha=sha),)}


def _step_human_review_gate(_state: CodeState, _job: JobInfo) -> CodeStateUpdate:
    return {}


def _route_human_review_gate(state: CodeState) -> str:
    return "review" if state.needs_human_code_review() else "proceed"


def _route_human_code_review(state: CodeState) -> str:
    assert state.human_code_reviews
    reply = state.human_code_reviews[-1].reply
    return "address" if (reply.summary is not None or bool(reply.comments)) else "proceed"


def _route_address_human_review(state: CodeState) -> str:
    assert state.human_code_reviews
    return "triage" if state.head != state.human_code_reviews[-1].head_sha else "gate"


def _route_human_follow_up_triage(state: CodeState) -> str:
    triage = state.require_revision().human_triage
    assert triage is not None
    return "review" if triage.needs_code_review else "gate"


def _on_human_review_response(state: CodeState, resp: tools.HumanReviewResponse) -> CodeStateUpdate:
    prior_head = state.require_revision().head_sha
    head = git_ops.head_sha(state.workdir)
    updated_review = models.validated_replace(
        state.human_code_reviews[-1], coder_summary=resp.summary
    )
    update: CodeStateUpdate = {
        "human_code_reviews": (*state.human_code_reviews[:-1], updated_review)
    }
    if head != prior_head:
        cfg = state.require_config()
        update["revisions"] = (
            *state.revisions,
            models.CodeRevision(
                base_sha=prior_head,
                head_sha=head,
                max_review_rounds=min(cfg.max_follow_up_review_rounds, cfg.max_code_review_rounds),
            ),
        )
        update.update(final_diff_update(state, head=head))
    return update


def _refresh_simplifier(state: CodeStateBase, job: JobInfo) -> WorkflowStateUpdate:
    """Re-select the simplifier on live quota; a manual choice is only checked, never replaced."""
    assignment = state.assignment
    assert isinstance(assignment, routing.Assignment) and assignment.simplifier is not None
    config = state.require_config()
    needs_skills = config.allowed_skills.coder is not None
    quota = job.agent_layer.quota(state.workdir)
    available = job.agent_layer.available_agents(state.workdir)
    if state.is_manual_setup():
        # Every manual reviewer must succeed before this gate, so no failed provider remains.
        routing.require_manual_agent(
            assignment.simplifier, available, quota, needs_skills=needs_skills
        )
        return {}
    failed = failed_agents_since_resume(job, "review_code")
    capable = filter_for_skills("coder", available, required=needs_skills)
    usable = {name: agent for name, agent in capable.items() if name not in failed}
    profile, simplifier = routing.select_simplifier(
        coder=assignment.coder, policy=config.routing, available=usable, quota=quota
    )
    if simplifier == assignment.simplifier:
        return {}
    job.warn(
        "simplifier_reassigned",
        f"Updated simplifier: replaced {assignment.simplifier_profile}->{profile}",
        details={"previous": assignment.simplifier_profile, "replacement": profile},
    )
    return {
        "assignment": models.validated_replace(
            assignment, simplifier_profile=profile, simplifier=simplifier
        )
    }


def _should_simplify(state: CodeStateBase, diff: github.DiffStats | None) -> bool:
    return routing.should_simplify(
        revision=state.revision,
        has_simplifier=state.simplifier_agent() is not None,
        added_lines=diff.added if diff is not None else None,
        min_lines=state.require_config().simplify_min_lines,
    )


def _step_simplify_gate(state: CodeStateBase, job: JobInfo) -> CodeBaseStateUpdate:
    if state.revision != 0:
        return {}
    rev = state.require_revision()
    diff = github.DiffStats.from_counts(
        git_ops.diff_counts(state.workdir, rev.base_sha, rev.head_sha)
    )
    update: CodeBaseStateUpdate = {
        **replace_latest_revision(state, pre_simplify_sha=rev.head_sha, pre_simplify_diff=diff)
    }
    if _should_simplify(state, diff):
        update.update(_refresh_simplifier(state, job))
        decisions = prompts.format_human_waits(answered_waits(job, review.STUCK_REVIEW_NODE))
        if decisions != state.human_decisions:
            update["human_decisions"] = decisions
    return update


def _route_simplify_gate(state: CodeStateBase) -> str:
    diff = state.require_revision().pre_simplify_diff
    return "simplify" if _should_simplify(state, diff) else "proceed"


def _simplifier_agent(state: CodeStateBase) -> AgentSpec:
    simplifier = state.simplifier_agent()
    assert simplifier is not None
    return simplifier


def _on_simplified(state: CodeStateBase, commit: models.VerifiedCommit) -> WorkflowStateUpdate:
    diff = github.DiffStats.from_counts(
        git_ops.diff_counts(state.workdir, state.require_revision().base_sha, commit.head_sha)
    )
    return replace_latest_revision(state, head_sha=commit.head_sha, post_simplify_diff=diff)


def _commit_turn(
    state: CodeStateBase,
    *,
    session: str,
    prompt: str,
    agent: AgentSpec,
    require_new_commit: bool,
    safe_worktree: bool,
) -> Turn:
    checkout = state.workdir
    if safe_worktree:
        worktree.require_safe_worktree(checkout, state.base_branch)
    return Turn(
        session=session,
        prompt=prompt,
        context={
            "checkout": str(checkout),
            "base_branch": state.base_branch,
            "baseline": state.head,
            "require_new_commit": require_new_commit,
            "safe_worktree": safe_worktree,
        },
        agent=agent,
        workdir=checkout,
        allowed_skills=state.require_config().allowed_skills.coder,
    )


def _address_human_review_turn(state: CodeState) -> Turn:
    checkout = state.workdir
    worktree.require_safe_worktree(checkout, state.base_branch)
    return Turn(
        session="coder",
        prompt=prompts.address_human_review_prompt(state),
        context={
            "checkout": str(checkout),
            "base_branch": state.base_branch,
            "baseline": state.head,
        },
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=state.require_config().allowed_skills.coder,
    )


def gatekeeper_turn(state: WorkflowState, wait: Wait, caller: AgentSpec, job: JobInfo) -> Turn:
    """Build a fresh-context gatekeeper turn for an agent-authored wait."""
    workdir = state.workdir
    available = job.agent_layer.available_agents(workdir)
    _, spec = routing.select_gatekeeper(
        caller=caller,
        policy=state.require_config().routing,
        available=available,
        quota=job.agent_layer.quota(workdir),
    )
    nodes = (review.STUCK_REVIEW_NODE, "human_code_review", "ask_pr_decision", "ask_ci_wait")
    prior_waits = prompts.format_human_waits(answered_waits(job, *nodes))
    return Turn(
        session="gatekeeper",
        prompt=prompts.gatekeeper_prompt(state, wait, prior_waits),
        agent=spec,
        workdir=workdir,
        allowed_skills=(),
    )


WAIT_GATEKEEPER = WaitGatekeeper(ask=gatekeeper_turn)


def _route_setup(state: CodeStateBase) -> str:
    return "manual" if state.is_manual_setup() else "auto"


def _add_task_check[S: CodeStateBase](
    g: Graph[S], *, after: str, safe_worktree: bool, confirm_task_check: bool
) -> None:
    g.agent(
        "check_task",
        role=ORCHESTRATOR,
        expects=tools.TaskCheck,
        ask=lambda s: Turn(
            session="orchestrator:coordinate",
            prompt=prompts.task_check_prompt(),
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=s.require_config().allowed_skills.orchestrator,
        ),
        then=lambda _s, r: {"task_check": r},
        summary=summaries.task_check,
    )
    g.branch(
        "coordinate",
        lambda s: "check" if s.coordination and s.coordination.difficulty == "high" else "proceed",
        {"check": "check_task", "proceed": after},
    )

    def route(state: S) -> str:
        return "proceed" if state.task_check and state.task_check.proceed else "blocked"

    blocked = "confirm_task_check" if confirm_task_check else END
    if confirm_task_check:
        g.wait(blocked, ask=coding_waits.ask_task_check, then=coding_waits.on_task_check)
        g.branch(blocked, route, {"proceed": after, "blocked": END})
    if safe_worktree:
        g.step("remove_preflight", setup.step_remove_preflight)
        g.edge("remove_preflight", blocked)
        blocked = "remove_preflight"
    g.branch("check_task", route, {"proceed": after, "blocked": blocked})


def add_code_stage[S: CodeStateBase](
    g: Graph[S],
    *,
    after_review: str,
    on_review_limit: str,
    resolve_setup: Callable[[S, JobInfo], CodeBaseStateUpdate],
    assign_agents: Callable[[S, JobInfo], WorkflowStateUpdate],
    allow_reviewer_fallback: bool = True,
    enable_simplify: bool = True,
    enable_task_check: bool = True,
    confirm_task_check: bool = True,
    safe_worktree: bool = True,
) -> None:
    g.step("resolve_setup", resolve_setup, summary=summaries.resolve_setup)
    g.agent(
        "coordinate",
        role=ORCHESTRATOR,
        expects=tools.CoordinateAssessment,
        ask=lambda s: Turn(
            session="orchestrator:coordinate",
            prompt=prompts.coordinate_prompt(s),
            context={"base_branch": s.base_branch},
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=s.require_config().allowed_skills.orchestrator,
        ),
        then=lambda _s, r: {"coordination": r},
        summary=summaries.coordinate,
        job_title=lambda s, r: r.title if s.input.title is None else None,
    )
    if safe_worktree:
        g.step(
            "prepare_worktree",
            setup.step_prepare_worktree,
            summary=summaries.prepare_worktree,
        )
    g.step("assign_agents", assign_agents, summary=summaries.assign_agents)
    g.step("record_baseline", _step_record_baseline, summary=summaries.record_baseline)
    g.agent(
        "implement",
        role=CODER,
        expects=models.VerifiedCommit,
        check="commit",
        ask=lambda s: _commit_turn(
            s,
            session="coder",
            prompt=prompts.implement_prompt(s),
            agent=s.coder_agent(),
            require_new_commit=True,
            safe_worktree=safe_worktree,
        ),
        then=lambda s, r: replace_latest_revision(s, head_sha=r.head_sha),
        summary=summaries.implement,
    )
    review_exit = "simplify_gate" if enable_simplify else after_review
    review.add_code_review_loop(
        g,
        after_review=review_exit,
        on_limit=on_review_limit,
        allow_reviewer_fallback=allow_reviewer_fallback,
        safe_worktree=safe_worktree,
    )
    if on_review_limit == review.STUCK_REVIEW_NODE:
        review.add_review_escalation(g, after_review=review_exit)
    if enable_simplify:
        g.step("simplify_gate", _step_simplify_gate, summary=summaries.simplify_gate)
        g.agent(
            "simplify_pass",
            role=CODER,
            expects=models.VerifiedCommit,
            check="commit",
            ask=lambda s: _commit_turn(
                s,
                session="simplifier",
                prompt=prompts.simplify_prompt(s),
                agent=_simplifier_agent(s),
                require_new_commit=False,
                safe_worktree=safe_worktree,
            ),
            then=_on_simplified,
            summary=summaries.simplify_pass,
        )

    g.entry("resolve_setup")
    after_coordinate = "prepare_worktree" if safe_worktree else "assign_agents"
    if safe_worktree:
        g.step("prepare_preflight", setup.step_prepare_preflight)
        g.edge("prepare_preflight", "coordinate")
        g.branch(
            "resolve_setup",
            _route_setup,
            {"auto": "prepare_preflight", "manual": "prepare_worktree"},
        )
        g.branch(
            "prepare_worktree", _route_setup, {"auto": "assign_agents", "manual": "record_baseline"}
        )
    else:
        g.edge("resolve_setup", "coordinate")
    if enable_task_check:
        _add_task_check(
            g,
            after=after_coordinate,
            safe_worktree=safe_worktree,
            confirm_task_check=confirm_task_check,
        )
    else:
        g.edge("coordinate", after_coordinate)
    g.edge("assign_agents", "record_baseline")
    g.edge("record_baseline", "implement")
    g.edge("implement", "dispatch_code_review")
    if enable_simplify:
        g.branch(
            "simplify_gate",
            _route_simplify_gate,
            {"simplify": "simplify_pass", "proceed": after_review},
        )
        g.edge("simplify_pass", after_review)


def ask_human_code_review(state: CodeState) -> waits.CodeReviewWait:
    """Fetch the diff sizes the human code review wait displays, then build it."""
    head = state.require_revision().head_sha
    full_base = state.revisions[0].base_sha
    diff_base = coding_waits.human_code_review_diff_base(state)
    count, diff, _ = github.commit_delta(state.workdir, diff_base, head)
    full_diff = (
        diff if diff_base == full_base else github.diff_stats(state.workdir, full_base, head)
    )
    return coding_waits.ask_human_code_review(
        state, coding_waits.GitSummary(commit_count=count, diff=diff, full_diff=full_diff)
    )


def add_human_code_review_stage[S: CodeState](g: Graph[S], *, after_human_review: str) -> None:
    g.step("human_review_gate", _step_human_review_gate)
    g.wait(
        "human_code_review",
        ask=ask_human_code_review,
        then=coding_waits.on_human_code_review,
    )
    g.agent(
        "address_human_review",
        role=CODER,
        expects=tools.HumanReviewResponse,
        ask=_address_human_review_turn,
        then=_on_human_review_response,
        summary=summaries.address_human_review,
    )
    g.agent(
        "triage_human_follow_up",
        role=ORCHESTRATOR,
        expects=tools.HumanFollowUpTriage,
        ask=lambda s: Turn(
            session=f"orchestrator:human_triage:r{s.revision}",
            prompt=prompts.triage_human_follow_up_prompt(s),
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=s.require_config().allowed_skills.orchestrator,
        ),
        then=lambda s, r: replace_latest_revision(s, human_triage=r),
        summary=summaries.triage_human_follow_up,
    )
    g.branch(
        "human_review_gate",
        _route_human_review_gate,
        {"review": "human_code_review", "proceed": after_human_review},
    )
    g.branch(
        "human_code_review",
        _route_human_code_review,
        {"address": "address_human_review", "proceed": after_human_review},
    )
    g.branch(
        "address_human_review",
        _route_address_human_review,
        {"triage": "triage_human_follow_up", "gate": "human_review_gate"},
    )
    g.branch(
        "triage_human_follow_up",
        _route_human_follow_up_triage,
        {"review": "dispatch_code_review", "gate": "human_review_gate"},
    )
