"""Setup, implementation, and pre-PR human code-review stages."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from castle_steward_coding import (
    git_ops,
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
from castle_steward_coding.config import CodingConfig, CodingSettings, RoleSkills
from castle_steward_coding.roles import CODER, ORCHESTRATOR
from castle_steward_coding.state import (
    CodeBaseStateUpdate,
    CodeState,
    CodeStateBase,
    CodeStateUpdate,
    ShipState,
    ShipStateBase,
    ShipStateUpdate,
    WorkflowState,
    WorkflowStateUpdate,
    final_diff_update,
    replace_latest_revision,
)
from castle_steward_engine import (
    END,
    AgentLayerInspect,
    AgentSpec,
    AvailableAgent,
    Graph,
    JobInfo,
    QuotaSnapshot,
    Turn,
    Wait,
    WaitGatekeeper,
    filter_for_skills,
    resolve_agent,
    waits,
)

REQUIRED_USER_INSTRUCTIONS = ("rules.md", "rules-personal.md")
REQUIRED_SKILL = "playwright"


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


def _require_ignored_mirror(checkout: Path, config: CodingConfig, job: JobInfo) -> None:
    ship.require_ignored_artifact_path(
        checkout,
        config.artifact_mirror_dir,
        ship.artifact_mirror_rel_path(
            config.artifact_mirror_dir, job.job_id, ship.PROBE_ARTIFACT_NAME
        ),
    )


def _require_agent_layer_setup(
    checkout: Path, report: AgentLayerInspect, allowed_skills: RoleSkills
) -> None:
    problems: list[str] = []
    if report.user_config.status != "active":
        problems.append("enable Agent Layer User Config")
    skills = {REQUIRED_SKILL}.union(*(allowed or () for _, allowed in allowed_skills.items()))
    required = [("user instruction", n, report.instructions) for n in REQUIRED_USER_INSTRUCTIONS]
    required += [("skill", n, report.skills) for n in sorted(skills)]
    for kind, name, entries in required:
        matches = [e for e in entries if e.name == name]
        ok = any(
            e.status == "active"
            and (e.scope == "user" or (kind == "skill" and e.scope == "project"))
            for e in matches
        )
        if not ok:
            found = ", ".join(f"{e.scope} {e.status}" for e in matches) or "missing"
            problems.append(f"required active {kind} {name}: {found}")
    if problems:
        path = (report.user_config.path or "").strip()
        location = f", {path}" if path else ""
        raise ValueError(
            f"Agent Layer preflight failed in {checkout} "
            f"(user_config.status={report.user_config.status}{location}): " + "; ".join(problems)
        )


def checked_available_agents(
    checkout: Path, job: JobInfo, config: CodingConfig, *, uses_codex: bool
) -> dict[str, AvailableAgent]:
    _require_agent_layer_setup(checkout, job.agent_layer_inspect(checkout), config.allowed_skills)
    return _checked_dispatch(checkout, job, uses_codex=uses_codex)


def _checked_dispatch(
    checkout: Path, job: JobInfo, *, uses_codex: bool
) -> dict[str, AvailableAgent]:
    options = job.dispatch_options(checkout)
    if options.approvals_mode not in (None, "yolo"):
        raise ValueError(
            f'Preflight failed in {checkout}: approvals.mode = "{options.approvals_mode}". '
            'Set mode = "yolo" under [approvals] in .agent-layer/config.toml and run al sync.'
        )
    trust = next((a.linked_worktree_trust for a in options.agents if a.agent == "codex"), None)
    if uses_codex and trust is not None and not trust.ready:
        details = " ".join(part for part in (trust.reason, trust.fix) if part)
        raise ValueError(f"Codex linked worktree trust required in {checkout}. {details}".rstrip())
    return options.available_agents()


def _profile_specs(state: CodeState | ShipStateBase, config: CodingConfig) -> tuple[AgentSpec, ...]:
    profiles = () if state.is_manual_setup() else config.routing.profiles
    raters = retrospective.RATERS if isinstance(state, ShipStateBase) else ()
    return tuple(spec for _, spec in (*profiles, *raters))


def _uses_codex(state: CodeState | ShipStateBase, config: CodingConfig) -> bool:
    manual = state.input.manual_setup if isinstance(state.input, models.CodeInput) else None
    candidates: list[AgentSpec | None] = list(_profile_specs(state, config))
    if manual:
        candidates.extend(config.routing.profiles.entry(n)[1] for n in routing.GATEKEEPER_PAIR)
        candidates.extend((manual.orchestrator, manual.coder, manual.simplifier, *manual.reviewers))
    else:
        candidates.append(state.input.orchestrator or config.orchestrator)
    return any(spec.agent == "codex" for spec in candidates if spec)


def _resolve_config(
    state: CodeState | ShipStateBase, job: JobInfo
) -> tuple[Path, CodingConfig, dict[str, AvailableAgent]]:
    checkout = git_ops.verify_checkout_root(state.input.checkout)
    base_config = CodingSettings().to_config(checkout)
    config = (
        state.input.config.apply_to(base_config) if state.input.config is not None else base_config
    )
    if isinstance(state, ShipState):
        worktree.require_safe_worktree(checkout)
        job.claim_target_path(checkout)
        job.sync_worktree_if_unsynced(checkout)
    # Check every potential selection before quota routing or best-effort evaluation.
    available = checked_available_agents(
        checkout, job, config, uses_codex=_uses_codex(state, config)
    )
    for spec in _profile_specs(state, config):
        agent = available.get(spec.agent)
        if agent is not None and agent.session_mcp:
            resolve_agent(spec, available)
    return checkout, config, available


def _resolve_orchestrator(
    state: CodeState | ShipStateBase,
    config: CodingConfig,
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
    skills: RoleSkills,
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
    branch = git_ops.current_branch(checkout)
    if branch != expected_branch:
        raise ValueError(
            f"Manual setup branch_name {expected_branch!r} conflicts with "
            f"linked worktree branch {branch!r} in {checkout}"
        )


def _resolve_code_setup(
    state: CodeState, job: JobInfo, *, require_mirror: bool
) -> CodeBaseStateUpdate:
    manual = state.input.manual_setup
    checkout, config, available = _resolve_config(state, job)
    reused = not worktree.should_create_worktree(checkout, state.base_branch)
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


def step_resolve_code_setup(state: CodeState, job: JobInfo) -> CodeBaseStateUpdate:
    return _resolve_code_setup(state, job, require_mirror=False)


def step_resolve_code_and_ship_setup(state: CodeState, job: JobInfo) -> CodeBaseStateUpdate:
    return _resolve_code_setup(state, job, require_mirror=True)


def step_resolve_ship_setup(state: ShipState, job: JobInfo) -> ShipStateUpdate:
    checkout, config, available = _resolve_config(state, job)
    _require_ignored_mirror(checkout, config, job)
    head = git_ops.head_sha(checkout)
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
        needs_simplifier=False,
    )
    update: ShipStateUpdate = {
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
    state: CodeStateBase, job: JobInfo, *, require_mirror: bool
) -> CodeStateUpdate:
    assert isinstance(state, CodeState)
    assert state.coordination is not None
    checkout = git_ops.verify_checkout_root(state.input.checkout)
    created = worktree.should_create_worktree(checkout, state.base_branch)
    if created:
        cfg = state.require_config()
        checkout = worktree.create_linked_worktree(
            checkout,
            branch_name=state.coordination.branch_name,
            base_branch=state.base_branch,
            job_id=job.job_id,
            claim_path=job.claim_target_path,
            claimed_path=job.claimed_target_path,
            check_stop=job.check_stop,
        )
        if require_mirror:
            job.sync_worktree_if_unsynced(checkout)
            _require_ignored_mirror(checkout, cfg, job)
        _require_agent_layer_setup(checkout, job.agent_layer_inspect(checkout), cfg.allowed_skills)
        # Automatic jobs check discovery in assign_agents. Manual jobs skip that step.
        if state.is_manual_setup():
            _checked_dispatch(checkout, job, uses_codex=_uses_codex(state, cfg))
    else:
        if state.is_manual_setup():
            _require_matching_branch(checkout, state.coordination.branch_name)
        job.claim_target_path(checkout)
    return {"worktree": checkout, "worktree_created": created}


def step_assign_agents(state: CodeState, job: JobInfo) -> WorkflowStateUpdate:
    cfg = state.require_config()
    coord = state.coordination
    assert coord is not None
    checkout = state.workdir
    available = _checked_dispatch(checkout, job, uses_codex=_uses_codex(state, cfg))
    quota = job.agent_quota(checkout)
    assignment = routing.assign_agents(
        difficulty=coord.difficulty,
        policy=cfg.routing,
        available=available,
        quota=quota,
        require_coder_skills=cfg.allowed_skills.coder is not None,
        require_reviewer_skills=cfg.allowed_skills.reviewer is not None,
    )
    return {"assignment": assignment}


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
    quota = job.agent_quota(state.workdir)
    available = job.available_agents(state.workdir)
    if state.is_manual_setup():
        # Every manual reviewer must succeed before this gate, so no failed provider remains.
        routing.require_manual_agent(
            assignment.simplifier, available, quota, needs_skills=needs_skills
        )
        return {}
    failed = job.failed_agents_since_resume("review_code")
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


def _step_simplify_gate(state: CodeStateBase, job: JobInfo) -> WorkflowStateUpdate:
    if state.revision != 0:
        return {}
    rev = state.require_revision()
    diff = github.DiffStats.from_counts(
        git_ops.diff_counts(state.workdir, rev.base_sha, rev.head_sha)
    )
    update = replace_latest_revision(state, pre_simplify_sha=rev.head_sha, pre_simplify_diff=diff)
    if _should_simplify(state, diff):
        update.update(_refresh_simplifier(state, job))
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
    available = job.available_agents(workdir)
    _, spec = routing.select_gatekeeper(
        caller=caller,
        policy=state.require_config().routing,
        available=available,
        quota=job.agent_quota(workdir),
    )
    return Turn(
        session="gatekeeper",
        prompt=prompts.gatekeeper_prompt(state, wait),
        agent=spec,
        workdir=workdir,
        allowed_skills=(),
    )


WAIT_GATEKEEPER = WaitGatekeeper(ask=gatekeeper_turn)


def _route_setup(state: CodeStateBase) -> str:
    return "manual" if state.is_manual_setup() else "auto"


def _add_task_check[S: CodeStateBase](g: Graph[S], *, after: str) -> None:
    g.agent(
        "check_task",
        role=ORCHESTRATOR,
        expects=tools.TaskCheck,
        ask=lambda s: Turn(
            session="orchestrator:coordinate",
            prompt=prompts.task_check_prompt(),
            agent=s.require_setup().orchestrator,
            workdir=s.input.checkout,
            allowed_skills=s.require_config().allowed_skills.orchestrator,
        ),
        then=lambda _s, r: {"task_check": r},
        summary=summaries.task_check,
    )
    g.wait(
        "confirm_task_check",
        ask=coding_waits.ask_task_check,
        then=coding_waits.on_task_check,
    )
    g.branch(
        "coordinate",
        lambda s: "check" if s.coordination and s.coordination.difficulty == "high" else "proceed",
        {"check": "check_task", "proceed": after},
    )
    g.branch(
        "check_task",
        lambda s: "proceed" if s.task_check and s.task_check.proceed else "confirm",
        {"proceed": after, "confirm": "confirm_task_check"},
    )
    g.branch(
        "confirm_task_check",
        lambda s: "proceed" if s.task_check and s.task_check.proceed else "stop",
        {"proceed": after, "stop": END},
    )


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
            context={"base_branch": s.base_branch},
            agent=s.require_setup().orchestrator,
            workdir=s.input.checkout,
            allowed_skills=s.require_config().allowed_skills.orchestrator,
        ),
        then=lambda _s, r: {"coordination": r},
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
        g.branch(
            "resolve_setup", _route_setup, {"auto": "coordinate", "manual": "prepare_worktree"}
        )
        g.branch(
            "prepare_worktree", _route_setup, {"auto": "assign_agents", "manual": "record_baseline"}
        )
    else:
        g.edge("resolve_setup", "coordinate")
    if enable_task_check:
        _add_task_check(g, after=after_coordinate)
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


def fetch_human_code_review_context(state: CodeState) -> coding_waits.HumanCodeReviewContext:
    """Fetch local Git diff totals and commit count for `ask_human_code_review`."""
    full_base, diff_base, head = coding_waits.human_code_review_diff_bases(state)
    count, delta_counts, subjects = git_ops.commit_delta(state.workdir, diff_base, head)
    delta_diff = github.DiffStats.from_counts(delta_counts) if delta_counts is not None else None
    full_counts = (
        git_ops.safe_diff_counts(state.workdir, full_base, head)
        if diff_base != full_base
        else delta_counts
    )
    full_diff = github.DiffStats.from_counts(full_counts) if full_counts is not None else None
    return coding_waits.HumanCodeReviewContext(
        delta=coding_waits.CommitDelta(count=count, diff=delta_diff, subjects=subjects),
        full_diff=full_diff,
    )


def _ask_human_code_review(state: CodeState) -> waits.CodeReviewWait:
    return coding_waits.ask_human_code_review(state, fetch_human_code_review_context(state))


def add_human_code_review_stage[S: CodeState](g: Graph[S], *, after_human_review: str) -> None:
    g.step("human_review_gate", _step_human_review_gate)
    g.wait(
        "human_code_review",
        ask=_ask_human_code_review,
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
