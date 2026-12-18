"""Setup, implementation, and pre-PR human code-review stages."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

from castle_steward_coding import (
    github,
    models,
    prompts,
    retrospective,
    review,
    routing,
    ship,
    summaries,
    tools,
    worktree,
)
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.roles import (
    CODER,
    ORCHESTRATOR,
    final_diff_update,
    replace_latest_revision,
    reroute_orchestrator,
    revision_of,
    setup_of,
)
from castle_steward_engine import (
    FAILURE_KIND_AUTH_REQUIRED,
    AgentSpec,
    AvailableAgent,
    Graph,
    JobInfo,
    QuotaReading,
    QuotaSnapshot,
    RerouteResult,
    Turn,
    TurnFailedError,
    Wait,
    WaitGatekeeper,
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
            f"Role {role_name!r} scopes repository skills (allowed_skills={allowed_skills!r}; "
            f"the default () disables them), but agent {spec.agent!r} does not report "
            f"session_skills support (session_skills=False). Upgrade agent-layer to a version "
            f"supporting per-session skill scoping or set allowed_skills.{role_name} to null "
            f"to load all repository skills."
        )


def _require_ignored_mirror(checkout: Path, config: models.CodingConfig, job: JobInfo) -> None:
    ship.require_ignored_artifact_path(
        checkout,
        config.artifact_mirror_dir,
        ship.artifact_mirror_rel_path(
            config.artifact_mirror_dir, job.job_id, ship.PROBE_ARTIFACT_NAME
        ),
    )


def prepare_checkout_and_available(
    checkout: Path, job: JobInfo
) -> tuple[Path, dict[str, AvailableAgent]]:
    verified_checkout = github.verify_checkout_root(checkout)
    return verified_checkout, job.available_agents(verified_checkout)


def _resolve_config(
    state: models.CodeState | models.ShipStateBase, job: JobInfo
) -> tuple[Path, models.CodingConfig, dict[str, AvailableAgent]]:
    base_config = models.CodingSettings().to_config()
    config = (
        state.input.config.apply_to(base_config) if state.input.config is not None else base_config
    )
    checkout, available = prepare_checkout_and_available(state.input.checkout, job)
    # Check every potential selection before quota routing or best-effort evaluation.
    profiles = () if state.is_manual_setup() else config.routing.profiles
    raters = retrospective.RATERS if isinstance(state, models.ShipStateBase) else ()
    for _, spec in (*profiles, *raters):
        agent = available.get(spec.agent)
        if agent is not None and agent.session_mcp:
            resolve_agent(spec, available)
    return checkout, config, available


def _resolve_orchestrator(
    state: models.CodeState | models.ShipStateBase,
    config: models.CodingConfig,
    available: dict[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> AgentSpec:
    explicit_orchestrator = state.input.orchestrator or config.orchestrator
    if explicit_orchestrator is not None:
        orchestrator = resolve_agent(explicit_orchestrator, available)
        require_session_skills(
            ORCHESTRATOR.name, orchestrator, config.allowed_skills.orchestrator, available
        )
    else:
        _, orchestrator = routing.select_orchestrator(
            policy=config.routing,
            available=available,
            quota=quota,
            require_skills=config.allowed_skills.orchestrator is not None,
        )
    return orchestrator


def _manual_assignment(
    manual: models.ManualSetup,
    skills: models.RoleSkills,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> routing.Assignment:
    choices = [
        ("orchestrator", manual.orchestrator, skills.orchestrator),
        ("coder", manual.coder, skills.coder),
        *([("simplifier", manual.simplifier, skills.coder)] if manual.simplifier else []),
        *((f"reviewers[{i}]", r, skills.reviewer) for i, r in enumerate(manual.reviewers)),
    ]
    errors: list[str] = []
    for label, spec, allowed_skills in choices:
        try:
            routing.require_manual_agent(
                spec, available, quota, needs_skills=allowed_skills is not None
            )
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
    if errors:
        raise ValueError("Manual setup invalid: " + "; ".join(errors))
    return routing.Assignment(
        coder_profile=manual.coder.agent,
        coder=manual.coder,
        simplifier_profile=manual.simplifier.agent if manual.simplifier else None,
        simplifier=manual.simplifier,
        reviewers=tuple(
            routing.AssignedReviewer(profile=r.agent, agent=r) for r in manual.reviewers
        ),
    )


def _require_matching_branch(checkout: Path, expected_branch: str) -> None:
    branch = github.current_branch(checkout)
    if branch != expected_branch:
        raise ValueError(
            f"Manual setup branch_name {expected_branch!r} conflicts with "
            f"linked worktree branch {branch!r} in {checkout}"
        )


def _resolve_code_setup(
    state: models.CodeState, job: JobInfo, *, require_mirror: bool
) -> dict[str, Any]:
    manual = state.input.manual_setup
    checkout, config, available = _resolve_config(state, job)
    reused = not worktree.should_create_worktree(checkout)  # Also rejects a detached worktree.
    if manual is None:
        if require_mirror and reused:
            _require_ignored_mirror(checkout, config, job)
        quota = job.agent_quota(checkout)
        orchestrator = _resolve_orchestrator(state, config, available, quota)
        routing.require_coding_team(
            policy=config.routing,
            available=available,
            quota=quota,
            require_coder_skills=config.allowed_skills.coder is not None,
            require_reviewer_skills=config.allowed_skills.reviewer is not None,
        )
        return {"setup": models.RunSetup(config=config, orchestrator=orchestrator)}

    if reused:
        _require_matching_branch(checkout, manual.assessment.branch_name)
        if require_mirror:
            _require_ignored_mirror(checkout, config, job)
    assignment = _manual_assignment(
        manual, config.allowed_skills, available, job.agent_quota(checkout)
    )
    return {
        "setup": models.RunSetup(config=config, orchestrator=manual.orchestrator),
        "coordination": manual.assessment,
        "assignment": assignment,
    }


def step_resolve_code_setup(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    return _resolve_code_setup(state, job, require_mirror=False)


def step_resolve_code_and_ship_setup(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    return _resolve_code_setup(state, job, require_mirror=True)


def step_resolve_ship_setup(state: models.ShipState, job: JobInfo) -> dict[str, Any]:
    checkout, config, available = _resolve_config(state, job)
    worktree.require_safe_worktree(checkout)
    job.claim_target_path(checkout)
    job.sync_worktree_if_unsynced(checkout)
    _require_ignored_mirror(checkout, config, job)
    head = github.head_sha(checkout)
    probed = github.probe_ship_pr(checkout, expected_head=head, expected_pr=state.input.pr_number)
    if probed is not None:
        head = probed.head
    quota = job.agent_quota(checkout)
    orchestrator = _resolve_orchestrator(state, config, available, quota)
    assignment = routing.assign_agents(
        difficulty=state.input.difficulty,
        policy=config.routing,
        available=available,
        quota=quota,
        require_coder_skills=config.allowed_skills.coder is not None,
        require_reviewer_skills=config.allowed_skills.reviewer is not None,
    )
    update: dict[str, Any] = {
        "setup": models.RunSetup(config=config, orchestrator=orchestrator),
        "assignment": assignment,
        "revisions": (models.CodeRevision(base_sha=head, head_sha=head),),
    }
    if probed is not None:
        update["pr"] = models.PullRequest(
            number=probed.number,
            attempts=(models.PrAttempt(head_sha=head, url=probed.url),),
            updates=probed.updates,
        )
    return update


def _step_prepare_worktree(
    state: models.CodeStateBase, job: JobInfo, *, require_mirror: bool
) -> dict[str, Any]:
    assert isinstance(state, models.CodeState)
    assert state.coordination is not None
    checkout = github.verify_checkout_root(state.input.checkout)
    created = worktree.should_create_worktree(checkout)
    if created:
        checkout = worktree.create_linked_worktree(
            checkout,
            branch_name=state.coordination.branch_name,
            job_id=job.job_id,
            claim_path=job.claim_target_path,
            claimed_path=job.claimed_target_path,
            check_stop=job.check_stop,
        )
        if require_mirror:
            job.sync_worktree_if_unsynced(checkout)
            _require_ignored_mirror(checkout, setup_of(state).config, job)
    else:
        if state.is_manual_setup():
            _require_matching_branch(checkout, state.coordination.branch_name)
        job.claim_target_path(checkout)
    return {"worktree": checkout, "worktree_created": created}


def _unblock_auth_providers(quota: QuotaSnapshot, providers: Collection[str]) -> QuotaSnapshot:
    """Return a copy of `quota` with auth-blocked entries for `providers` cleared."""
    by_agent = {
        agent: (
            QuotaReading(
                status="ok",
                blocked=False,
                reauth_required=False,
                pace_ratio=reading.pace_ratio,
                observed_at=reading.observed_at,
            )
            if agent in providers and reading.reauth_required
            else reading
        )
        for agent, reading in quota.by_agent.items()
    }
    by_model = {
        agent: (
            {
                mid: QuotaReading(
                    status=reading.status,
                    reason=reading.reason,
                    blocked=False,
                    reauth_required=False,
                    pace_ratio=reading.pace_ratio,
                    observed_at=reading.observed_at,
                )
                for mid, reading in models.items()
            }
            if agent in providers and any(r.reauth_required for r in models.values())
            else models
        )
        for agent, models in quota.by_model.items()
    }
    return QuotaSnapshot(by_agent=by_agent, by_model=by_model)


def _auth_blocking_provider(
    *,
    difficulty: routing.Difficulty,
    setup: models.RunSetup,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    auth_failed: frozenset[str],
) -> str | None:
    """Return an auth-excluded provider whose sign-in restores a valid coding team, or None."""
    policy = setup.config.routing
    policy_agents = {spec.agent for _, spec in policy.profiles}
    candidates = list(
        dict.fromkeys(
            [
                *sorted(auth_failed & policy_agents),
                *(
                    spec.agent
                    for _, spec in policy.profiles
                    if quota.for_spec(spec).reauth_required
                ),
            ]
        )
    )
    if not candidates:
        return None
    try:
        routing.assign_agents(
            difficulty=difficulty,
            policy=policy,
            available=available,
            quota=_unblock_auth_providers(quota, candidates),
            require_coder_skills=setup.config.allowed_skills.coder is not None,
            require_reviewer_skills=setup.config.allowed_skills.reviewer is not None,
        )
    except ValueError:
        return None
    return candidates[0]


def step_assign_agents(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    setup = setup_of(state)
    coord = state.coordination
    assert coord is not None
    checkout = state.workdir
    available = job.available_agents(checkout)
    quota = job.agent_quota(checkout)
    try:
        assignment = routing.assign_agents(
            difficulty=coord.difficulty,
            policy=setup.config.routing,
            available=available,
            quota=quota,
            require_coder_skills=setup.config.allowed_skills.coder is not None,
            require_reviewer_skills=setup.config.allowed_skills.reviewer is not None,
        )
    except ValueError as exc:
        provider = _auth_blocking_provider(
            difficulty=coord.difficulty,
            setup=setup,
            available=available,
            quota=quota,
            auth_failed=job.auth_failed_agents(),
        )
        if provider is not None:
            raise TurnFailedError(
                str(exc),
                provider=provider,
                failure_kind=FAILURE_KIND_AUTH_REQUIRED,
                workdir=checkout,
            ) from exc
        raise
    return {"assignment": assignment}


def _step_record_baseline(state: models.CodeStateBase, _job: JobInfo) -> dict[str, Any]:
    sha = github.head_sha(state.workdir)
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
    head = github.head_sha(state.workdir)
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
    if state.revision != 0:
        return {}
    rev = revision_of(state)
    diff = github.diff_stats(state.workdir, rev.base_sha, rev.head_sha)
    return replace_latest_revision(state, pre_simplify_sha=rev.head_sha, pre_simplify_diff=diff)


def _route_simplify_gate(state: models.CodeStateBase) -> str:
    diff = revision_of(state).pre_simplify_diff
    return (
        "simplify"
        if routing.should_simplify(
            revision=state.revision,
            has_simplifier=state.simplifier_agent() is not None,
            added_lines=diff.added if diff is not None else None,
            min_lines=setup_of(state).config.simplify_min_lines,
        )
        else "proceed"
    )


def _simplifier_agent(state: models.CodeStateBase) -> AgentSpec:
    simplifier = state.simplifier_agent()
    assert simplifier is not None
    return simplifier


def _on_simplified(state: models.CodeStateBase, commit: models.VerifiedCommit) -> dict[str, Any]:
    diff = github.diff_stats(state.workdir, revision_of(state).base_sha, commit.head_sha)
    return replace_latest_revision(state, head_sha=commit.head_sha, post_simplify_diff=diff)


def _commit_turn(
    state: models.CodeStateBase,
    *,
    session: str,
    prompt: str,
    agent: AgentSpec,
    require_new_commit: bool,
    safe_worktree: bool,
) -> Turn:
    checkout = state.workdir
    if safe_worktree:
        worktree.require_safe_worktree(checkout)
    return Turn(
        session=session,
        prompt=prompt,
        context={
            "checkout": str(checkout),
            "baseline": state.head,
            "require_new_commit": require_new_commit,
            "safe_worktree": safe_worktree,
        },
        agent=agent,
        workdir=checkout,
        allowed_skills=setup_of(state).config.allowed_skills.coder,
    )


def _address_human_review_turn(state: models.CodeState) -> Turn:
    checkout = state.workdir
    worktree.require_safe_worktree(checkout)
    return Turn(
        session="coder",
        prompt=prompts.address_human_review_prompt(state),
        context={"checkout": str(checkout), "baseline": state.head},
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=setup_of(state).config.allowed_skills.coder,
    )


def _auth_blocking_gatekeeper(
    *,
    caller: AgentSpec,
    policy: routing.RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    auth_failed: frozenset[str],
) -> str | None:
    """Return an auth-excluded provider whose sign-in restores a usable gatekeeper, or None."""
    specs = tuple(policy.profiles.entry(name)[1] for name in routing.GATEKEEPER_PAIR)
    agents = {spec.agent for spec in specs}
    candidates = list(
        dict.fromkeys(
            [
                *sorted(auth_failed & agents),
                *(spec.agent for spec in specs if quota.for_spec(spec).reauth_required),
            ]
        )
    )
    if not candidates:
        return None
    try:
        _, spec = routing.select_gatekeeper(
            caller=caller,
            policy=policy,
            available=available,
            quota=_unblock_auth_providers(quota, candidates),
        )
    except ValueError:
        return None
    return spec.agent


def gatekeeper_turn(
    state: models.WorkflowState, wait: Wait, caller: AgentSpec, job: JobInfo
) -> Turn:
    """Build a fresh-context gatekeeper turn for an agent-authored wait."""
    workdir = state.workdir
    policy = setup_of(state).config.routing
    available = job.available_agents(workdir)
    quota = job.agent_quota(workdir)
    try:
        _, spec = routing.select_gatekeeper(
            caller=caller,
            policy=policy,
            available=available,
            quota=quota,
        )
    except ValueError as exc:
        provider = _auth_blocking_gatekeeper(
            caller=caller,
            policy=policy,
            available=available,
            quota=quota,
            auth_failed=job.auth_failed_agents(),
        )
        if provider is not None:
            raise TurnFailedError(
                str(exc),
                provider=provider,
                failure_kind=FAILURE_KIND_AUTH_REQUIRED,
                workdir=workdir,
            ) from exc
        raise
    return Turn(
        session="gatekeeper",
        prompt=prompts.gatekeeper_prompt(state, wait),
        agent=spec,
        workdir=workdir,
        allowed_skills=(),
    )


WAIT_GATEKEEPER = WaitGatekeeper(ask=gatekeeper_turn)


def _route_setup(state: models.CodeStateBase) -> str:
    return "manual" if state.is_manual_setup() else "auto"


def _reroute_coder(
    state: models.CodeStateBase, _failed: AgentSpec, job: JobInfo
) -> RerouteResult | None:
    if not isinstance(state, models.CodeState) or state.is_manual_setup():
        return None
    setup = setup_of(state)
    coord = state.coordination
    assert coord is not None
    checkout = state.workdir
    try:
        assignment = routing.assign_agents(
            difficulty=coord.difficulty,
            policy=setup.config.routing,
            available=job.available_agents(checkout),
            quota=job.agent_quota(checkout),
            require_coder_skills=setup.config.allowed_skills.coder is not None,
            require_reviewer_skills=setup.config.allowed_skills.reviewer is not None,
        )
    except ValueError:
        return None
    return RerouteResult(agent=assignment.coder, state_update={"assignment": assignment})


def _reroute_simplifier(
    state: models.CodeStateBase, _failed: AgentSpec, job: JobInfo
) -> RerouteResult | None:
    if not isinstance(state, models.CodeState) or state.is_manual_setup():
        return None
    setup = setup_of(state)
    assignment = state.assignment
    assert assignment is not None
    checkout = state.workdir
    try:
        coder_available = filter_for_skills(
            "coder",
            job.available_agents(checkout),
            required=setup.config.allowed_skills.coder is not None,
        )
        pick = routing.select_simplifier(
            coder=assignment.coder,
            policy=setup.config.routing,
            available=coder_available,
            quota=job.agent_quota(checkout),
        )
    except ValueError:
        return None
    if pick is None:
        return None
    profile, spec = pick
    return RerouteResult(
        agent=spec,
        state_update={
            "assignment": models.validated_replace(
                assignment, simplifier_profile=profile, simplifier=spec
            )
        },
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
    safe_worktree: bool = True,
    require_mirror: bool = False,
) -> None:
    g.step("resolve_setup", resolve_setup, summary=summaries.resolve_setup)
    g.agent(
        "coordinate",
        role=ORCHESTRATOR,
        expects=tools.TaskAssessment,
        ask=lambda s: Turn(
            session="orchestrator:coordinate",
            prompt=prompts.coordinate_prompt(s),
            agent=setup_of(s).orchestrator,
            workdir=s.input.checkout,
            allowed_skills=setup_of(s).config.allowed_skills.orchestrator,
        ),
        then=lambda _s, r: {"coordination": r},
        reroute=reroute_orchestrator,
        summary=summaries.coordinate,
    )
    if safe_worktree:
        g.step(
            "prepare_worktree",
            lambda s, j: _step_prepare_worktree(s, j, require_mirror=require_mirror),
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
        reroute=_reroute_coder,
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
            reroute=_reroute_simplifier,
            summary=summaries.simplify_pass,
        )

    g.entry("resolve_setup")
    if safe_worktree:
        g.branch(
            "resolve_setup", _route_setup, {"auto": "coordinate", "manual": "prepare_worktree"}
        )
        g.edge("coordinate", "prepare_worktree")
        g.branch(
            "prepare_worktree", _route_setup, {"auto": "assign_agents", "manual": "record_baseline"}
        )
    else:
        g.edge("resolve_setup", "coordinate")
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
        summary=summaries.address_human_review,
    )
    g.agent(
        "triage_human_follow_up",
        role=ORCHESTRATOR,
        expects=tools.HumanFollowUpTriage,
        ask=lambda s: Turn(
            session=f"orchestrator:human_triage:r{s.revision}",
            prompt=prompts.triage_human_follow_up_prompt(s),
            agent=setup_of(s).orchestrator,
            workdir=s.workdir,
            allowed_skills=setup_of(s).config.allowed_skills.orchestrator,
        ),
        then=lambda s, r: replace_latest_revision(s, human_triage=r),
        reroute=reroute_orchestrator,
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
