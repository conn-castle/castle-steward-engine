"""Setup, implementation, and pre-PR human code-review stages."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from castle_steward_coding import github, models, prompts, review, routing, ship, tools
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.roles import (
    CODER,
    ORCHESTRATOR,
    REVIEWER,
    SINGLE_AGENT_ORCHESTRATOR,
    final_diff_update,
    replace_latest_revision,
    revision_of,
    setup_of,
)
from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    Graph,
    JobInfo,
    Turn,
    filter_for_skills,
    resolve_agent,
)


def require_session_skills(
    role_name: str,
    spec: AgentSpec,
    allowed_skills: tuple[str, ...] | None,
    available: Mapping[str, AvailableAgent],
) -> None:
    if allowed_skills is None:
        return
    avail = available.get(spec.agent)
    if avail is None or not avail.session_skills:
        raise ValueError(
            f"Role {role_name!r} configures allowed_skills={allowed_skills!r}, "
            f"but agent {spec.agent!r} does not report session_skills support "
            f"(session_skills=False). Upgrade agent-layer to a version supporting "
            f"per-session skill scoping or leave allowed_skills unset for this role."
        )


def prepare_checkout_and_available(
    checkout: Path, config: models.CodingConfig, job: JobInfo, *, require_mirror: bool = False
) -> tuple[Path, dict[str, AvailableAgent]]:
    verified_checkout = github.verify_checkout_root(checkout)
    if require_mirror:
        ship.require_ignored_artifact_path(
            verified_checkout,
            config.artifact_mirror_dir,
            ship.artifact_mirror_rel_path(
                config.artifact_mirror_dir, job.job_id, ship.PROBE_ARTIFACT_NAME
            ),
        )
    return verified_checkout, job.available_agents(verified_checkout)


def _resolve_common_setup(
    state: models.CodeState | models.ShipStateBase,
    job: JobInfo,
    *,
    require_mirror: bool = False,
) -> tuple[Path, models.CodingConfig, dict[str, AvailableAgent], AgentSpec]:
    base_config = models.CodingSettings().to_config()
    config = (
        state.input.config.apply_to(base_config) if state.input.config is not None else base_config
    )
    checkout, available = prepare_checkout_and_available(
        state.input.checkout, config, job, require_mirror=require_mirror
    )
    orchestrator = resolve_agent(state.input.orchestrator or config.orchestrator, available)
    require_session_skills(
        ORCHESTRATOR.name, orchestrator, config.allowed_skills.orchestrator, available
    )
    filter_for_skills(CODER.name, available, required=config.allowed_skills.coder is not None)
    filter_for_skills(
        REVIEWER.name, available, required=config.allowed_skills.reviewer is not None, min_count=2
    )
    return checkout, config, available, orchestrator


def step_resolve_code_setup(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    checkout, config, _available, orchestrator = _resolve_common_setup(state, job)
    github.should_create_worktree(checkout)
    return {"setup": models.RunSetup(config=config, orchestrator=orchestrator)}


def step_resolve_code_and_ship_setup(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    checkout, config, _available, orchestrator = _resolve_common_setup(state, job)
    if not github.should_create_worktree(checkout):
        ship.require_ignored_artifact_path(
            checkout,
            config.artifact_mirror_dir,
            ship.artifact_mirror_rel_path(
                config.artifact_mirror_dir, job.job_id, ship.PROBE_ARTIFACT_NAME
            ),
        )
    return {"setup": models.RunSetup(config=config, orchestrator=orchestrator)}


def step_resolve_ship_setup(state: models.ShipState, job: JobInfo) -> dict[str, Any]:
    checkout, config, available, orchestrator = _resolve_common_setup(
        state, job, require_mirror=True
    )
    github.require_safe_worktree(checkout)
    job.claim_target_path(checkout)
    head = github.head_sha(checkout)
    probed = github.probe_ship_pr(checkout, expected_head=head, expected_pr=state.input.pr_number)
    assignment = routing.assign_agents(
        difficulty=state.input.difficulty,
        policy=config.routing,
        available=available,
        quota=job.agent_quota(checkout),
        require_coder_skills=config.allowed_skills.coder is not None,
        require_reviewer_skills=config.allowed_skills.reviewer is not None,
    )
    update: dict[str, Any] = {
        "setup": models.RunSetup(config=config, orchestrator=orchestrator),
        "assignment": assignment,
        "revisions": (models.CodeRevision(base_sha=head, head_sha=head),),
    }
    if probed is not None:
        pr_num, pr_head = probed
        update["pr"] = models.PullRequest.ship(None, number=pr_num, head_sha=pr_head)
    return update


def _require_mirror_if_needed(
    checkout: Path, state: models.CodeState, job: JobInfo, *, require_mirror: bool
) -> None:
    if not require_mirror:
        return
    cfg = setup_of(state).config
    ship.require_ignored_artifact_path(
        checkout,
        cfg.artifact_mirror_dir,
        ship.artifact_mirror_rel_path(
            cfg.artifact_mirror_dir, job.job_id, ship.PROBE_ARTIFACT_NAME
        ),
    )


def _step_prepare_worktree(
    state: models.CodeStateBase, job: JobInfo, *, require_mirror: bool
) -> dict[str, Any]:
    assert isinstance(state, models.CodeState)
    if state.worktree is not None:
        github.require_safe_worktree(state.worktree)
        _require_mirror_if_needed(state.worktree, state, job, require_mirror=require_mirror)
        job.claim_target_path(state.worktree)
        return {}
    verified = github.verify_checkout_root(state.input.checkout)
    if github.should_create_worktree(verified):
        coord = state.coordination
        assert coord is not None
        worktree = github.create_linked_worktree(
            verified,
            branch_name=coord.branch_name,
            job_id=job.job_id,
            claim_path=job.claim_target_path,
            check_stop=job.check_stop,
        )
        _require_mirror_if_needed(worktree, state, job, require_mirror=require_mirror)
        return {"worktree": worktree, "worktree_created": True}
    github.require_safe_worktree(verified)
    _require_mirror_if_needed(verified, state, job, require_mirror=require_mirror)
    job.claim_target_path(verified)
    return {"worktree": verified, "worktree_created": False}


def step_assign_agents(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    setup = setup_of(state)
    coord = state.coordination
    assert coord is not None
    checkout = state.effective_checkout
    available = job.available_agents(checkout)
    quota = job.agent_quota(checkout)
    assignment = routing.assign_agents(
        difficulty=coord.difficulty,
        policy=setup.config.routing,
        available=available,
        quota=quota,
        require_coder_skills=setup.config.allowed_skills.coder is not None,
        require_reviewer_skills=setup.config.allowed_skills.reviewer is not None,
    )
    return {"assignment": assignment}


def _step_record_baseline(
    state: models.CodeStateBase, _job: JobInfo, *, enforce_safe_worktree: bool
) -> dict[str, Any]:
    checkout = state.effective_checkout
    if enforce_safe_worktree:
        github.require_safe_worktree(checkout)
    sha = github.head_sha(checkout)
    return {"revisions": (models.CodeRevision(base_sha=sha, head_sha=sha),)}


def _step_human_review_gate(_state: models.CodeState, _job: JobInfo) -> dict[str, Any]:
    return {}


def _route_human_review_gate(state: models.CodeState) -> str:
    return "review" if state.needs_human_code_review() else "proceed"


def _route_human_code_review(state: models.CodeState) -> str:
    assert state.human_code_reviews
    reply = state.human_code_reviews[-1].reply
    return "address" if (reply.summary is not None or bool(reply.comments)) else "proceed"


def _route_address_human_review(state: models.CodeState) -> str:
    assert state.human_code_reviews
    return "triage" if state.head != state.human_code_reviews[-1].head_sha else "gate"


def _route_human_follow_up_triage(state: models.CodeState) -> str:
    triage = revision_of(state).human_triage
    assert triage is not None
    return "review" if triage.needs_code_review else "gate"


def _on_human_review_response(
    state: models.CodeState, resp: tools.HumanReviewResponse
) -> dict[str, Any]:
    prior_head = revision_of(state).head_sha
    head = github.head_sha(state.effective_checkout)
    updated_review = models.validated_replace(
        state.human_code_reviews[-1], coder_summary=resp.summary
    )
    update: dict[str, Any] = {
        "human_code_reviews": (*state.human_code_reviews[:-1], updated_review)
    }
    if head != prior_head:
        cfg = setup_of(state).config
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


def _step_simplify_gate(state: models.CodeStateBase, _job: JobInfo) -> dict[str, Any]:
    if state.revision != 0 or state.proceed_with_instructions_escalation() is not None:
        return {}
    rev = revision_of(state)
    diff = github.diff_stats(state.effective_checkout, rev.base_sha, rev.head_sha)
    return replace_latest_revision(state, pre_simplify_sha=rev.head_sha, pre_simplify_diff=diff)


def _route_simplify_gate(state: models.CodeStateBase) -> str:
    rev = revision_of(state)
    threshold = setup_of(state).config.simplify_min_lines
    if (
        state.simplifier_agent() is not None
        and rev.pre_simplify_diff is not None
        and rev.pre_simplify_diff.total > threshold
    ):
        return "simplify"
    return "proceed"


def _simplifier_agent(state: models.CodeStateBase) -> AgentSpec:
    simplifier = state.simplifier_agent()
    assert simplifier is not None
    return simplifier


def _on_simplified(state: models.CodeStateBase, commit: models.VerifiedCommit) -> dict[str, Any]:
    diff = github.diff_stats(state.effective_checkout, revision_of(state).base_sha, commit.head_sha)
    return replace_latest_revision(state, head_sha=commit.head_sha, post_simplify_diff=diff)


def _commit_turn(
    state: models.CodeStateBase,
    *,
    session: str,
    prompt: str,
    agent: AgentSpec,
    require_new_commit: bool,
    enable_worktree: bool,
) -> Turn:
    checkout = state.effective_checkout
    if enable_worktree:
        github.require_safe_worktree(checkout)
    context: dict[str, Any] = {
        "checkout": str(checkout),
        "baseline": state.head,
        "require_new_commit": require_new_commit,
    }
    if enable_worktree:
        context["require_safe_worktree"] = True
    return Turn(
        session=session,
        prompt=prompt,
        context=context,
        agent=agent,
        workdir=checkout,
        allowed_skills=setup_of(state).config.allowed_skills.coder,
    )


def _address_human_review_turn(state: models.CodeState) -> Turn:
    checkout = state.effective_checkout
    github.require_safe_worktree(checkout)
    return Turn(
        session="coder",
        prompt=prompts.address_human_review_prompt(state),
        context={
            "checkout": str(checkout),
            "baseline": state.head,
            "require_safe_worktree": True,
        },
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=setup_of(state).config.allowed_skills.coder,
    )


def add_code_stage[S: models.CodeStateBase](
    g: Graph[S],
    *,
    after_review: str,
    on_review_limit: str,
    resolve_setup: Callable[[S, JobInfo], dict[str, Any]],
    assign_agents: Callable[[S, JobInfo], dict[str, Any]],
    allow_reviewer_fallback: bool = True,
    enable_simplify: bool = True,
    enable_worktree: bool = True,
    require_mirror: bool = False,
) -> None:
    g.step("resolve_setup", resolve_setup)
    g.agent(
        "coordinate",
        role=ORCHESTRATOR if enable_worktree else SINGLE_AGENT_ORCHESTRATOR,
        expects=tools.CoordinationAssessment if enable_worktree else tools.TaskAssessment,
        ask=lambda s: Turn(
            session="orchestrator:coordinate",
            prompt=prompts.coordinate_prompt(s, include_branch_name=enable_worktree),
            agent=setup_of(s).orchestrator,
            workdir=s.input.checkout,
            allowed_skills=setup_of(s).config.allowed_skills.orchestrator,
        ),
        then=lambda _s, r: {"coordination": r},
    )
    if enable_worktree:
        g.step(
            "prepare_worktree",
            lambda s, j: _step_prepare_worktree(s, j, require_mirror=require_mirror),
        )
    g.step("assign_agents", assign_agents)
    g.step(
        "record_baseline",
        lambda s, j: _step_record_baseline(s, j, enforce_safe_worktree=enable_worktree),
    )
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
            enable_worktree=enable_worktree,
        ),
        then=lambda s, r: replace_latest_revision(s, head_sha=r.head_sha),
    )
    review_exit = "simplify_gate" if enable_simplify else after_review
    review.add_code_review_loop(
        g,
        after_review=review_exit,
        on_limit=on_review_limit,
        allow_reviewer_fallback=allow_reviewer_fallback,
        require_safe_worktree=enable_worktree,
    )
    if enable_simplify:
        g.step("simplify_gate", _step_simplify_gate)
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
                enable_worktree=enable_worktree,
            ),
            then=_on_simplified,
        )

    g.entry("resolve_setup")
    g.edge("resolve_setup", "coordinate")
    if enable_worktree:
        g.edge("coordinate", "prepare_worktree")
        g.edge("prepare_worktree", "assign_agents")
    else:
        g.edge("coordinate", "assign_agents")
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


def add_human_code_review_stage[S: models.CodeState](
    g: Graph[S], *, after_human_review: str
) -> None:
    g.step("human_review_gate", _step_human_review_gate)
    g.wait(
        "human_code_review",
        ask=coding_waits.ask_human_code_review,
        then=coding_waits.on_human_code_review,
    )
    g.agent(
        "address_human_review",
        role=CODER,
        expects=tools.HumanReviewResponse,
        ask=_address_human_review_turn,
        then=_on_human_review_response,
    )
    g.agent(
        "triage_human_follow_up",
        role=ORCHESTRATOR,
        expects=tools.HumanFollowUpTriage,
        ask=lambda s: Turn(
            session=f"orchestrator:human_triage:r{s.revision}",
            prompt=prompts.triage_human_follow_up_prompt(s),
            agent=setup_of(s).orchestrator,
            workdir=s.effective_checkout,
            allowed_skills=setup_of(s).config.allowed_skills.orchestrator,
        ),
        then=lambda s, r: replace_latest_revision(s, human_triage=r),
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
