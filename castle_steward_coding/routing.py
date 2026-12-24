"""Pure deterministic coder and cross-family reviewer routing for coding workflows."""

from __future__ import annotations

import random
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from castle_steward_engine import (
    ON_BUDGET_PACE_RATIO,
    AgentSpec,
    AvailableAgent,
    Candidate,
    NonBlankStr,
    QuotaSnapshot,
    agent_label,
    fill_agent_shortfall,
    filter_for_skills,
    is_usable,
    lowest_ratio,
    resolve_agent,
)

Difficulty = Literal["low", "medium", "high"]
ProfileEntry = tuple[str, AgentSpec]
_ROUTING_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class AgentProfiles(BaseModel):
    """Developer-editable default agent profiles for deterministic routing."""

    model_config = _ROUTING_MODEL_CONFIG

    astra_medium: AgentSpec = AgentSpec(
        agent="codex", model="gpt-6.3-astra", reasoning_effort="medium"
    )
    astra_high: AgentSpec = AgentSpec(agent="codex", model="gpt-6.3-astra", reasoning_effort="high")
    opus_high: AgentSpec = AgentSpec(agent="claude", model="opus", reasoning_effort="high")
    opus_xhigh: AgentSpec = AgentSpec(agent="claude", model="opus", reasoning_effort="xhigh")
    fable_high: AgentSpec = AgentSpec(agent="claude", model="fable", reasoning_effort="high")
    neon_high: AgentSpec = AgentSpec(agent="antigravity", model="gemini-4-neon-high")
    neon_xhigh: AgentSpec = AgentSpec(agent="antigravity", model="gemini-4-neon-xhigh")
    hydrogen_xhigh: AgentSpec = AgentSpec(agent="antigravity", model="gemini-4-hydrogen-xhigh")
    muse: AgentSpec = AgentSpec(agent="muse", model="muse-wonder-1.0", reasoning_effort="high")

    def entry(self, name: str) -> ProfileEntry:
        """Return `(profile_name, spec)` for a named profile."""
        if name not in type(self).model_fields:
            raise KeyError(f"Unknown agent profile: {name!r}")
        return name, cast(AgentSpec, getattr(self, name))


class RoutingPolicy(BaseModel):
    """Checkpointed routing profiles and burn-rate thresholds."""

    model_config = _ROUTING_MODEL_CONFIG

    profiles: AgentProfiles = Field(default_factory=AgentProfiles)
    medium_codex_max_ratio: float = Field(default=1.2, gt=0.0, allow_inf_nan=False)
    high_opus_max_ratio: float = Field(
        default=0.5,
        gt=0.0,
        allow_inf_nan=False,
        # Drop the old name once jobs checkpointed with the Fable gate have drained.
        validation_alias=AliasChoices("high_opus_max_ratio", "high_fable_max_ratio"),
    )


@dataclass(frozen=True, slots=True)
class _CoderRule:
    """Declarative coder priority order and pace-ratio gates for one difficulty."""

    order: tuple[str, ...]
    primary_max_ratio: Callable[[RoutingPolicy], float]
    spill_max_ratio: float | None
    retry_over_budget: bool
    primary_strict: bool = False
    primary_allow_unknown: bool = True


# Single source of truth for role assignments and pace-ratio gates.
_CODER_RULES: dict[Difficulty, _CoderRule] = {
    "low": _CoderRule(
        order=("astra_medium", "opus_high", "neon_high"),
        primary_max_ratio=lambda _: ON_BUDGET_PACE_RATIO,
        spill_max_ratio=ON_BUDGET_PACE_RATIO,
        retry_over_budget=True,
    ),
    "medium": _CoderRule(
        order=("astra_medium", "opus_high", "hydrogen_xhigh"),
        primary_max_ratio=lambda p: p.medium_codex_max_ratio,
        spill_max_ratio=ON_BUDGET_PACE_RATIO,
        retry_over_budget=True,
    ),
    "high": _CoderRule(
        order=("opus_xhigh", "neon_xhigh", "astra_high"),
        primary_max_ratio=lambda p: p.high_opus_max_ratio,
        primary_strict=True,
        primary_allow_unknown=False,
        spill_max_ratio=None,
        retry_over_budget=False,
    ),
}
_TOP_TIER_REVIEWERS: tuple[str, ...] = ("astra_medium", "opus_high", "neon_high")
_SECONDARY_REVIEWERS: tuple[str, ...] = ("muse",)
_SECONDARY_REVIEWER_MAX_RATIO = ON_BUDGET_PACE_RATIO
_SIMPLIFIER_PAIR: tuple[str, str] = ("fable_high", "astra_high")
_SIMPLIFIER_FALLBACK = "neon_high"  # Only when neither of `_SIMPLIFIER_PAIR` is usable
_ORCHESTRATOR_PAIR: tuple[str, str] = ("astra_high", "neon_high")
GATEKEEPER_PAIR: tuple[str, str] = ("astra_high", "neon_high")


class AssignedReviewer(BaseModel):
    """Resolved reviewer profile and agent specification."""

    model_config = _ROUTING_MODEL_CONFIG

    profile: NonBlankStr
    agent: AgentSpec


class _AssignmentBase(BaseModel):
    """Shared coder, simplifier, and reviewer assignment fields for coding workflows."""

    model_config = _ROUTING_MODEL_CONFIG

    coder_profile: NonBlankStr
    coder: AgentSpec
    simplifier_profile: NonBlankStr | None = None
    simplifier: AgentSpec | None = None
    reviewers: tuple[AssignedReviewer, ...]


class Assignment(_AssignmentBase):
    """Deterministic coder and cross-family reviewer assignment for a job."""

    reviewers: tuple[AssignedReviewer, ...] = Field(min_length=2)
    candidates: tuple[Candidate, ...] = ()


class ReviewerReplacement(BaseModel):
    """Single reviewer slot swapped during mid-run reassignment."""

    model_config = _ROUTING_MODEL_CONFIG

    previous: NonBlankStr
    replacement: NonBlankStr


class ReassignmentResult(BaseModel):
    """Structured outcome of mid-run reviewer reassignment."""

    model_config = _ROUTING_MODEL_CONFIG

    assignment: Assignment
    replaced: tuple[ReviewerReplacement, ...] = ()
    dropped_profiles: tuple[NonBlankStr, ...] = ()


@dataclass(frozen=True, slots=True)
class _CoderStep:
    profile: str
    spec: AgentSpec
    max_ratio: float | None = None
    strict: bool = False
    allow_unknown: bool = True


def _coder_steps(difficulty: Difficulty, policy: RoutingPolicy) -> tuple[_CoderStep, ...]:
    rule = _CODER_RULES[difficulty]
    p = policy.profiles
    primary, *rest = rule.order
    steps: list[_CoderStep] = [
        _CoderStep(
            *p.entry(primary),
            max_ratio=rule.primary_max_ratio(policy),
            strict=rule.primary_strict,
            allow_unknown=rule.primary_allow_unknown,
        ),
        *(
            _CoderStep(
                *p.entry(name),
                max_ratio=rule.spill_max_ratio,
                allow_unknown=rule.spill_max_ratio is None,
            )
            for name in rest
        ),
    ]
    if rule.retry_over_budget:
        steps.extend(_CoderStep(*p.entry(name)) for name in rule.order)
    return tuple(steps)


def _has_pricing(spec: AgentSpec, available: Mapping[str, AvailableAgent]) -> bool:
    agent = available.get(spec.agent)
    if agent is None:
        return False
    model = spec.model or agent.default_model
    return model is not None and agent.covers_model_pricing(model)


def _priced_profiles(
    policy: RoutingPolicy, names: Sequence[str], available: Mapping[str, AvailableAgent]
) -> tuple[ProfileEntry, ...]:
    return tuple(
        (name, spec)
        for name, spec in map(policy.profiles.entry, names)
        if _has_pricing(spec, available)
    )


def _is_step_eligible(
    step: _CoderStep,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> bool:
    if not is_usable(step.spec, available, quota) or not _has_pricing(step.spec, available):
        return False
    if step.max_ratio is None:
        return True
    ratio = quota.for_spec(step.spec).pace_ratio
    if ratio is None:
        return step.allow_unknown
    return ratio < step.max_ratio if step.strict else ratio <= step.max_ratio


def select_coder(
    *,
    difficulty: Difficulty,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> ProfileEntry:
    """Select the coder profile and resolved `AgentSpec`."""
    steps = _coder_steps(difficulty, policy)
    for step in steps:
        if _is_step_eligible(step, available, quota):
            return step.profile, resolve_agent(step.spec, available)
    tried = ", ".join(dict.fromkeys(step.profile for step in steps))
    raise ValueError(f"No usable coder available for {difficulty} task (tried {tried})")


def _select_primary_reviewers(
    *,
    difficulty: Difficulty,
    coder_agent: str,
    top_tier: Sequence[ProfileEntry],
    secondary_pool: Sequence[ProfileEntry],
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    picker: random.Random,
) -> tuple[list[ProfileEntry], set[str]]:
    chosen: list[ProfileEntry] = []
    used_agents: set[str] = {coder_agent}

    def _add(entry: ProfileEntry) -> None:
        chosen.append(entry)
        used_agents.add(entry[1].agent)

    other_top = [entry for entry in top_tier if entry[1].agent not in used_agents]
    if difficulty == "high":
        for entry in other_top:
            if entry[1].agent not in used_agents and is_usable(entry[1], available, quota):
                _add(entry)
    elif pick := lowest_ratio(other_top, available=available, quota=quota, rng=picker):
        _add(pick)

    secondary = [entry for entry in secondary_pool if entry[1].agent not in used_agents]
    if pick := lowest_ratio(secondary, available=available, quota=quota, rng=picker):
        ratio = quota.for_spec(pick[1]).pace_ratio
        # Defer over-budget secondary picks to shortfall so lowest_ratio compares them
        # against remaining top-tier candidates (on-budget, unknown, or less over-budget).
        if ratio is None or ratio <= _SECONDARY_REVIEWER_MAX_RATIO:
            _add(pick)
    return chosen, used_agents


def _reviewer_pools(
    policy: RoutingPolicy, available: Mapping[str, AvailableAgent]
) -> tuple[tuple[ProfileEntry, ...], tuple[ProfileEntry, ...]]:
    return (
        _priced_profiles(policy, _TOP_TIER_REVIEWERS, available),
        _priced_profiles(policy, _SECONDARY_REVIEWERS, available),
    )


def select_reviewers(
    *,
    difficulty: Difficulty,
    coder: AgentSpec,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
) -> tuple[AssignedReviewer, ...]:
    """Target three distinct cross-family reviewers for high difficulty and two otherwise.

    Return two for high difficulty when only two reviewer families are usable.
    Raise ValueError if fewer than two can be selected.
    """
    top_tier, secondary_pool = _reviewer_pools(policy, available)
    picker = rng if rng is not None else random.Random()
    target = 3 if difficulty == "high" else 2

    chosen, used_agents = _select_primary_reviewers(
        difficulty=difficulty,
        coder_agent=coder.agent,
        top_tier=top_tier,
        secondary_pool=secondary_pool,
        available=available,
        quota=quota,
        picker=picker,
    )
    fill_agent_shortfall(
        target=target,
        chosen=chosen,
        used_agents=used_agents,
        pool=(*top_tier, *secondary_pool),
        available=available,
        quota=quota,
        rng=picker,
    )
    if len(chosen) < 2:
        found = ", ".join(name for name, _ in chosen) or "none"
        raise ValueError(
            f"Need at least 2 distinct cross-family reviewers for coder {coder.agent!r}, "
            f"found {len(chosen)} ({found})"
        )

    return tuple(
        AssignedReviewer(profile=name, agent=resolve_agent(spec, available))
        for name, spec in chosen
    )


def select_orchestrator(
    *,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    require_skills: bool = False,
    rng: random.Random | None = None,
) -> ProfileEntry:
    """Select the lower-usage usable orchestrator from `_ORCHESTRATOR_PAIR`."""
    scoped = filter_for_skills("orchestrator", available, required=require_skills)
    pair = _priced_profiles(policy, _ORCHESTRATOR_PAIR, scoped)
    pick = lowest_ratio(pair, available=scoped, quota=quota, rng=rng)
    if pick is None:
        names = ", ".join(_ORCHESTRATOR_PAIR)
        raise ValueError(f"No usable orchestrator available in ({names})")
    return pick[0], resolve_agent(pick[1], scoped)


def select_gatekeeper(
    *,
    caller: AgentSpec,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
) -> ProfileEntry:
    """Select a fresh-eyes gatekeeper from `GATEKEEPER_PAIR`, preferring a cross-family model."""
    pair = tuple(
        entry
        for entry in _priced_profiles(policy, GATEKEEPER_PAIR, available)
        if available[entry[1].agent].session_skills
    )
    other = tuple(entry for entry in pair if entry[1].agent != caller.agent)
    pick = lowest_ratio(other, available=available, quota=quota, rng=rng) or lowest_ratio(
        pair, available=available, quota=quota, rng=rng
    )
    if pick is None:
        names = ", ".join(GATEKEEPER_PAIR)
        raise ValueError(
            f"No usable wait gatekeeper available in ({names}). "
            "Check session_mcp, session_skills, model pricing and quota."
        )
    return pick[0], resolve_agent(pick[1], available)


def select_simplifier(
    *,
    coder: AgentSpec,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
) -> ProfileEntry:
    """Select a simplifier from `_SIMPLIFIER_PAIR`, or `_SIMPLIFIER_FALLBACK` as a last resort.

    - Coder matches one family in `_SIMPLIFIER_PAIR` -> prefer the other family, falling back to
      the matching one.
    - Any other coder -> lower usage rate (`pace_ratio` tier) of `_SIMPLIFIER_PAIR`.

    Raise ValueError if none of the three is usable.
    """
    pair = _priced_profiles(policy, _SIMPLIFIER_PAIR, available)
    other_family = [entry for entry in pair if entry[1].agent != coder.agent]
    same_family = [entry for entry in pair if entry[1].agent == coder.agent]
    fallback = _priced_profiles(policy, (_SIMPLIFIER_FALLBACK,), available)
    for tier in (other_family, same_family, fallback):
        if pick := lowest_ratio(tier, available=available, quota=quota, rng=rng):
            return pick[0], resolve_agent(pick[1], available)
    names = ", ".join((*_SIMPLIFIER_PAIR, _SIMPLIFIER_FALLBACK))
    raise ValueError(f"No usable simplifier available in ({names})")


def should_simplify(
    *,
    revision: int,
    has_simplifier: bool,
    added_lines: int | None,
    min_lines: int,
) -> bool:
    """Return True iff the post-review simplify pass should run."""
    return revision == 0 and has_simplifier and added_lines is not None and added_lines > min_lines


def _skill_hint_error(
    exc: ValueError, *, role: str, required: bool, available_count: int, mcp_count: int
) -> ValueError | None:
    if not (required and available_count < mcp_count):
        return None
    return ValueError(
        f"{exc}; role {role!r} scopes repository skills (allowed_skills is not null; the default "
        f"[] disables them), so only agents with session_skills=True qualify (upgrade "
        f"agent-layer or set allowed_skills.{role} to null to load all repository skills)"
    )


def assign_agents(
    *,
    difficulty: Difficulty,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
    require_coder_skills: bool = False,
    require_reviewer_skills: bool = False,
    needs_simplifier: bool = True,
) -> Assignment:
    """Deterministically assign coder, simplifier, and cross-family reviewers for a task.

    Pass `needs_simplifier=False` for workflows that never run `simplify_pass`.
    """
    mcp_count = sum(1 for info in available.values() if info.session_mcp)
    coder_available = filter_for_skills("coder", available, required=require_coder_skills)
    try:
        coder_profile, coder = select_coder(
            difficulty=difficulty,
            policy=policy,
            available=coder_available,
            quota=quota,
        )
        simplifier_profile, simplifier = (
            select_simplifier(
                coder=coder, policy=policy, available=coder_available, quota=quota, rng=rng
            )
            if needs_simplifier
            else (None, None)
        )
    except ValueError as exc:
        if hint := _skill_hint_error(
            exc,
            role="coder",
            required=require_coder_skills,
            available_count=len(coder_available),
            mcp_count=mcp_count,
        ):
            raise hint from exc
        raise
    reviewer_available = filter_for_skills(
        "reviewer", available, required=require_reviewer_skills, min_count=2
    )
    try:
        reviewers = select_reviewers(
            difficulty=difficulty,
            coder=coder,
            policy=policy,
            available=reviewer_available,
            quota=quota,
            rng=rng,
        )
    except ValueError as exc:
        if hint := _skill_hint_error(
            exc,
            role="reviewer",
            required=require_reviewer_skills,
            available_count=len(reviewer_available),
            mcp_count=mcp_count,
        ):
            raise hint from exc
        raise
    return Assignment(
        coder_profile=coder_profile,
        coder=coder,
        simplifier_profile=simplifier_profile,
        simplifier=simplifier,
        reviewers=reviewers,
        candidates=tuple(
            Candidate(profile=name, available=available.get(spec.agent), quota=quota.for_spec(spec))
            for name, spec in policy.profiles
        ),
    )


def require_coding_team(
    *,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    require_coder_skills: bool,
    require_reviewer_skills: bool,
) -> None:
    """Before coordination, reject only setups that fail at every difficulty."""
    failures: dict[str, list[Difficulty]] = {}
    for difficulty in _CODER_RULES:
        try:
            assign_agents(
                difficulty=difficulty,
                policy=policy,
                available=available,
                quota=quota,
                rng=random.Random(0),
                require_coder_skills=require_coder_skills,
                require_reviewer_skills=require_reviewer_skills,
            )
        except ValueError as exc:
            failures.setdefault(str(exc), []).append(difficulty)
        else:
            return

    reasons = "; ".join(f"{', '.join(levels)}: {reason}" for reason, levels in failures.items())
    summary = _team_availability(
        policy, available, quota, require_skills=require_coder_skills or require_reviewer_skills
    )
    raise ValueError(
        "Need a usable coder, a usable simplifier, and at least 2 distinct cross-family reviewers. "
        f"Check routing and provider availability: {summary}. {reasons}"
    )


def _team_availability(
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    *,
    require_skills: bool,
) -> str:
    providers: dict[str, set[str]] = {}
    for _, spec in policy.profiles:
        agent = available.get(spec.agent)
        if agent is None:
            status = "disabled"
        elif not agent.session_mcp:
            status = "missing session_mcp"
        elif (reading := quota.for_spec(spec)).blocked:
            details = ", ".join(filter(None, (reading.status, reading.reason)))
            status = f"quota-blocked ({details})" if details else "quota-blocked"
        elif require_skills and not agent.session_skills:
            status = "missing session_skills"
        else:
            status = "usable" if _has_pricing(spec, available) else "missing model or pricing"
        providers.setdefault(spec.agent, set()).add(status)
    return "; ".join(
        f"{name}: {', '.join(sorted(statuses))}" for name, statuses in providers.items()
    )


def reassign_reviewers(
    assignment: Assignment,
    *,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    burned_agents: Collection[str] = (),
    completed_profiles: Collection[str] = (),
    require_reviewer_skills: bool = False,
    rng: random.Random | None = None,
) -> ReassignmentResult:
    """Replace unusable or burned reviewer slots via `fill_agent_shortfall` (>= 2 guarantee)."""
    burned = set(burned_agents)
    done = set(completed_profiles)
    reviewer_available = filter_for_skills(
        "reviewer", available, required=require_reviewer_skills, min_count=0
    )
    surviving: list[AssignedReviewer] = []
    removed: list[AssignedReviewer] = []
    for rev in assignment.reviewers:
        if rev.profile not in done and (
            rev.agent.agent in burned
            or not is_usable(rev.agent, reviewer_available, quota)
            or not _has_pricing(rev.agent, reviewer_available)
        ):
            removed.append(rev)
        else:
            surviving.append(rev)
    if not removed:
        return ReassignmentResult(assignment=assignment)

    top_tier, secondary_pool = _reviewer_pools(policy, reviewer_available)
    used_agents = {
        assignment.coder.agent,
        *(r.agent.agent for r in removed),
        *burned,
    }
    chosen = [(r.profile, r.agent) for r in surviving]
    added = fill_agent_shortfall(
        target=len(assignment.reviewers),
        chosen=chosen,
        used_agents=used_agents,
        pool=(*top_tier, *secondary_pool),
        available=reviewer_available,
        quota=quota,
        rng=rng,
    )
    if len(chosen) < 2:
        rem = ", ".join(r.profile for r in removed)
        left = ", ".join(name for name, _ in chosen) or "none"
        burned_note = f"; burned={', '.join(sorted(burned))}" if burned else ""
        raise ValueError(
            f"Need at least 2 distinct cross-family reviewers for coder {assignment.coder.agent!r} "
            f"after removing {rem}; found {len(chosen)} ({left}){burned_note} "
            "(restore credentials, pricing or quota and resume to retry, or abandon and run ship)"
        )

    replacements = [
        AssignedReviewer(profile=name, agent=resolve_agent(spec, reviewer_available))
        for name, spec in chosen[len(surviving) :]
    ]
    reviewers = (*surviving, *replacements)
    replaced = tuple(
        ReviewerReplacement(previous=prev.profile, replacement=added[i])
        for i, prev in enumerate(removed)
        if i < len(added)
    )
    dropped = tuple(prev.profile for i, prev in enumerate(removed) if i >= len(added))
    updated = Assignment.model_validate({**dict(assignment), "reviewers": reviewers})
    return ReassignmentResult(assignment=updated, replaced=replaced, dropped_profiles=dropped)


def require_manual_agent(
    spec: AgentSpec,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    *,
    needs_skills: bool,
) -> None:
    """Reject an explicit agent choice that cannot run exactly as specified."""
    if spec.model is None:
        raise ValueError(f"Agent {spec.agent!r} requires an explicit model")
    resolve_agent(spec, available)  # Rejects an unavailable agent or one without session_mcp.
    avail = available[spec.agent]
    if avail.reasoning_effort_supported is False and spec.reasoning_effort is not None:
        raise ValueError(f"Agent {spec.agent!r} does not support reasoning_effort")
    requires_reasoning = avail.reasoning_effort_supported is True or (
        avail.reasoning_effort_supported is None and avail.default_reasoning_effort is not None
    )
    if requires_reasoning and spec.reasoning_effort is None:
        raise ValueError(f"Agent {spec.agent!r} requires an explicit reasoning_effort")
    if needs_skills and not avail.session_skills:
        raise ValueError(
            f"Agent {spec.agent!r} lacks session_skills support, which its role needs because "
            f"it scopes repository skills (allowed_skills is not null)"
        )
    reading = quota.for_spec(spec)
    if reading.blocked:
        reason = f" ({reading.reason})" if reading.reason else ""
        raise ValueError(f"Agent {agent_label(spec)!r} is quota-blocked{reason}")
