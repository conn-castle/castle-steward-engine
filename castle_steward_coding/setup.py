"""Workflow setup, preflight, worktree preparation, and team assignment."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

from castle_steward_coding import (
    git_ops,
    github,
    models,
    retrospective,
    routing,
    ship,
    worktree,
)
from castle_steward_coding.config import CodingConfig, CodingSettings, RoleSkills
from castle_steward_coding.roles import ORCHESTRATOR
from castle_steward_coding.state import (
    CodeAndShipState,
    CodeBaseStateUpdate,
    CodeState,
    CodeStateBase,
    CodeStateUpdate,
    ShipState,
    ShipStateBase,
    ShipStateUpdate,
    WorkflowState,
    WorkflowStateUpdate,
)
from castle_steward_engine import (
    AgentLayerInspect,
    AgentSpec,
    AvailableAgent,
    JobInfo,
    QuotaSnapshot,
    StartAgentLayerAccess,
    StartInfo,
    resolve_agent,
)

REQUIRED_USER_INSTRUCTIONS = ("rules.md", "rules-personal.md")
REQUIRED_SKILL = "playwright"


def require_session_skills(
    role_name: str,
    spec: AgentSpec,
    allowed_skills: tuple[str, ...] | None,
    available: Mapping[str, AvailableAgent],
    *,
    configurable: bool = True,
) -> None:
    """Require skill scoping. `configurable` is False if the workflow sets `allowed_skills`."""
    if allowed_skills is None:
        return
    avail = available.get(spec.agent)
    if avail is None or not avail.session_skills:
        alternative = (
            f"set allowed_skills.{role_name} to null to load all repository skills"
            if configurable
            else f"choose a different {role_name}"
        )
        raise ValueError(
            f"Role {role_name!r} scopes repository skills (allowed_skills={allowed_skills!r}; "
            f"the default () disables them), but agent {spec.agent!r} does not report "
            f"session_skills support (session_skills=False). Upgrade agent-layer to a version "
            f"supporting per-session skill scoping or {alternative}."
        )


def _require_ignored_mirror(checkout: Path, config: CodingConfig, job_id: UUID) -> None:
    ship.require_ignored_artifact_path(
        checkout,
        config.artifact_mirror_dir,
        ship.artifact_mirror_rel_path(config.artifact_mirror_dir, job_id, ship.PROBE_ARTIFACT_NAME),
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
    checkout: Path, agent_layer: StartAgentLayerAccess, config: CodingConfig, *, uses_codex: bool
) -> dict[str, AvailableAgent]:
    _require_agent_layer_setup(checkout, agent_layer.inspect(checkout), config.allowed_skills)
    return _checked_dispatch(checkout, agent_layer, uses_codex=uses_codex)


def _checked_dispatch(
    checkout: Path, agent_layer: StartAgentLayerAccess, *, uses_codex: bool
) -> dict[str, AvailableAgent]:
    discovery = agent_layer.discover(checkout)
    mode = discovery.approvals_mode
    if mode != "yolo":
        raise ValueError(
            f'Preflight failed in {checkout}: approvals.mode = "{mode or "missing"}". '
            'Set mode = "yolo" under [approvals] in .agent-layer/config.toml and run al sync.'
        )
    trust = discovery.linked_worktree_trust.get("codex")
    if uses_codex and trust is not None and not trust.ready:
        details = " ".join(part for part in (trust.reason, trust.fix) if part)
        raise ValueError(f"Codex linked worktree trust required in {checkout}. {details}".rstrip())
    return discovery.agents


def _explicit_orchestrator(state: WorkflowState, config: CodingConfig) -> AgentSpec | None:
    given = state.input.orchestrator if isinstance(state.input, models._WorkflowInput) else None
    return given or config.orchestrator


def _uses_codex(state: WorkflowState, config: CodingConfig) -> bool:
    """Check trust for potential Codex sessions, including optional post-merge raters."""
    manual = state.input.manual_setup if isinstance(state.input, models.CodeInput) else None
    candidates: list[AgentSpec | None] = []
    if isinstance(state, ShipStateBase):
        candidates.extend(spec for _, spec in retrospective.RATERS)
    if manual:
        candidates.extend(config.routing.profiles.entry(n)[1] for n in routing.GATEKEEPER_PAIR)
        candidates.extend((manual.orchestrator, manual.coder, manual.simplifier, *manual.reviewers))
    else:
        candidates.extend(spec for _, spec in config.routing.profiles)
        candidates.append(_explicit_orchestrator(state, config))
    return any(spec.agent == "codex" for spec in candidates if spec)


def _setup_quota(job: StartInfo, checkout: Path) -> QuotaSnapshot:
    # Admission checks routing without contacting quota providers.
    return job.agent_layer.quota(checkout) if isinstance(job, JobInfo) else QuotaSnapshot()


def _resolve_config(
    state: WorkflowState, agent_layer: StartAgentLayerAccess
) -> tuple[CodingConfig, dict[str, AvailableAgent]]:
    assert isinstance(state.input, models._ConfigInput)
    checkout = state.input.checkout
    base_config = CodingSettings().to_config(checkout)
    config = (
        state.input.config.apply_to(base_config) if state.input.config is not None else base_config
    )
    available = checked_available_agents(
        checkout, agent_layer, config, uses_codex=_uses_codex(state, config)
    )
    return config, available


def _resolve_orchestrator(
    state: WorkflowState,
    config: CodingConfig,
    available: dict[str, AvailableAgent],
    quota: QuotaSnapshot,
    *,
    configurable_skills: bool = True,
) -> AgentSpec:
    allowed_skills = config.allowed_skills.orchestrator if configurable_skills else ()
    explicit_orchestrator = _explicit_orchestrator(state, config)
    if explicit_orchestrator is not None:
        orchestrator = resolve_agent(explicit_orchestrator, available)
        require_session_skills(
            ORCHESTRATOR.name,
            orchestrator,
            allowed_skills,
            available,
            configurable=configurable_skills,
        )
    else:
        _, orchestrator = routing.select_orchestrator(
            policy=config.routing,
            available=available,
            quota=quota,
            require_skills=allowed_skills is not None,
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


def step_resolve_code_setup(state: CodeState, job: StartInfo) -> CodeBaseStateUpdate:
    manual = state.input.manual_setup
    checkout = git_ops.verify_checkout_root(state.input.checkout)
    config, available = _resolve_config(state, job.agent_layer)
    reused = not worktree.should_create_worktree(checkout, state.base_branch)
    if reused:
        if manual is not None:
            _require_matching_branch(checkout, manual.assessment.branch_name)
        if isinstance(state, CodeAndShipState):
            _require_ignored_mirror(checkout, config, job.job_id)
    quota = _setup_quota(job, checkout)
    if manual is None:
        orchestrator = _resolve_orchestrator(state, config, available, quota)
        routing.require_coding_team(
            policy=config.routing,
            available=available,
            quota=quota,
            require_coder_skills=config.allowed_skills.coder is not None,
            require_reviewer_skills=config.allowed_skills.reviewer is not None,
        )
        return {"setup": models.RunSetup(config=config, orchestrator=orchestrator)}

    return {
        "setup": models.RunSetup(config=config, orchestrator=manual.orchestrator),
        "coordination": manual.assessment,
        "assignment": _manual_assignment(manual, config.allowed_skills, available, quota),
    }


def step_resolve_ship_setup(state: ShipState, job: StartInfo) -> ShipStateUpdate:
    checkout = state.input.checkout
    worktree.require_safe_worktree(checkout)
    if isinstance(job, JobInfo):
        job.target.claim(checkout)
        job.agent_layer.sync(checkout)
    config, available = _resolve_config(state, job.agent_layer)
    quota = _setup_quota(job, checkout)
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
    if not isinstance(job, JobInfo):
        return {}
    # The sync above can add the ignore rules, so this cannot be checked before the job runs.
    _require_ignored_mirror(checkout, config, job.job_id)
    head = git_ops.head_sha(checkout)
    probed = github.probe_ship_pr(checkout, expected_head=head, expected_pr=state.input.pr_number)
    if probed is not None:
        head = probed.head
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


def step_prepare_preflight(state: CodeStateBase, job: JobInfo) -> CodeStateUpdate:
    checkout = state.input.checkout
    if not worktree.should_create_worktree(checkout, state.base_branch):
        return {}
    path, _ = worktree.refresh_detached_worktree(
        checkout, state.base_branch, job_id=job.job_id, target=job.target, check_stop=job.check_stop
    )
    job.agent_layer.sync(path)
    cfg = state.require_config()
    checked_available_agents(path, job.agent_layer, cfg, uses_codex=_uses_codex(state, cfg))
    return {"preflight_worktree": path}


def step_remove_preflight(state: CodeStateBase, job: JobInfo) -> CodeStateUpdate:
    assert isinstance(state, CodeState)
    if state.preflight_worktree is not None:
        worktree.remove_detached_worktree(
            state.input.checkout, state.preflight_worktree, job.target, job.check_stop
        )
        if job.target.claimed() == state.preflight_worktree:
            job.target.release(state.input.checkout)
    return {"preflight_worktree": None}


def step_prepare_worktree(state: CodeStateBase, job: JobInfo) -> CodeStateUpdate:
    assert isinstance(state, CodeState)
    assert state.coordination is not None
    checkout = git_ops.verify_checkout_root(state.input.checkout)
    # Remove the detached checkout before either path replaces the job's target claim.
    update = step_remove_preflight(state, job)
    created = worktree.should_create_worktree(checkout, state.base_branch)
    if created:
        cfg = state.require_config()
        checkout = worktree.create_linked_worktree(
            checkout,
            branch_name=state.coordination.branch_name,
            base_branch=state.base_branch,
            job_id=job.job_id,
            target=job.target,
            check_stop=job.check_stop,
        )
        if isinstance(state, CodeAndShipState):
            job.agent_layer.sync(checkout)
            _require_ignored_mirror(checkout, cfg, job.job_id)
        _require_agent_layer_setup(checkout, job.agent_layer.inspect(checkout), cfg.allowed_skills)
        # Automatic jobs check discovery in assign_agents. Manual jobs skip that step.
        if state.is_manual_setup():
            _checked_dispatch(checkout, job.agent_layer, uses_codex=_uses_codex(state, cfg))
    else:
        if state.is_manual_setup():
            _require_matching_branch(checkout, state.coordination.branch_name)
        job.target.claim(checkout)
    return {**update, "worktree": checkout, "worktree_created": created}


def step_assign_agents(state: CodeState, job: JobInfo) -> WorkflowStateUpdate:
    cfg = state.require_config()
    coord = state.coordination
    assert coord is not None
    checkout = state.workdir
    available = _checked_dispatch(checkout, job.agent_layer, uses_codex=_uses_codex(state, cfg))
    quota = job.agent_layer.quota(checkout)
    assignment = routing.assign_agents(
        difficulty=coord.difficulty,
        policy=cfg.routing,
        available=available,
        quota=quota,
        require_coder_skills=cfg.allowed_skills.coder is not None,
        require_reviewer_skills=cfg.allowed_skills.reviewer is not None,
    )
    return {"assignment": assignment}
