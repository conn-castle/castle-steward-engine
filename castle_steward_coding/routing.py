"""Pure deterministic coder and cross-family reviewer routing for coding workflows."""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    NonBlankStr,
    QuotaReading,
    QuotaSnapshot,
)

Difficulty = Literal["low", "medium", "high"]
_ROUTING_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class AgentProfiles(BaseModel):
    """Developer-editable default agent profiles for deterministic routing."""

    model_config = _ROUTING_MODEL_CONFIG

    sol_high: AgentSpec = AgentSpec(agent="codex", model="gpt-6.2-sol", reasoning_effort="high")
    sol_xhigh: AgentSpec = AgentSpec(agent="codex", model="gpt-6.2-sol", reasoning_effort="xhigh")
    opus_high: AgentSpec = AgentSpec(agent="claude", model="opus", reasoning_effort="high")
    opus_xhigh: AgentSpec = AgentSpec(agent="claude", model="opus", reasoning_effort="xhigh")
    fable_high: AgentSpec = AgentSpec(agent="claude", model="fable", reasoning_effort="high")
    carbon_high: AgentSpec = AgentSpec(agent="antigravity", model="gemini-4-carbon-high")
    neon_high: AgentSpec = AgentSpec(agent="antigravity", model="gemini-4-neon-high")
    neon_xhigh: AgentSpec = AgentSpec(agent="antigravity", model="gemini-4-neon-xhigh")
    hydrogen_xhigh: AgentSpec = AgentSpec(agent="antigravity", model="gemini-4-hydrogen-xhigh")
    grok: AgentSpec = AgentSpec(agent="grok", model="grok-4.7", reasoning_effort="xhigh")
    muse: AgentSpec = AgentSpec(agent="muse", model="muse-wonder-1.0", reasoning_effort="high")


class RoutingPolicy(BaseModel):
    """Checkpointed routing profiles and burn-rate thresholds."""

    model_config = _ROUTING_MODEL_CONFIG

    profiles: AgentProfiles = Field(default_factory=AgentProfiles)
    low_grok_max_ratio: float = Field(default=0.4, gt=0.0, allow_inf_nan=False)
    low_codex_min_ratio: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    medium_codex_max_ratio: float = Field(default=1.2, gt=0.0, allow_inf_nan=False)
    high_fable_max_ratio: float = Field(default=0.5, gt=0.0, allow_inf_nan=False)


class AssignedReviewer(BaseModel):
    """Resolved reviewer profile and agent specification."""

    model_config = _ROUTING_MODEL_CONFIG

    profile: NonBlankStr
    agent: AgentSpec


class Candidate(BaseModel):
    """What routing knew about one configured profile when it assigned agents."""

    model_config = _ROUTING_MODEL_CONFIG

    profile: NonBlankStr
    available: AvailableAgent | None
    quota: QuotaReading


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


def agent_label(spec: AgentSpec) -> str:
    """Return a concise `agent/model` (or `agent`) display label."""
    return f"{spec.agent}/{spec.model}" if spec.model else spec.agent


def resolve_agent(spec: AgentSpec, available: Mapping[str, AvailableAgent]) -> AgentSpec:
    """Validate `spec.agent` is available with `session_mcp=True` and fill omitted defaults."""
    avail = available.get(spec.agent)
    if avail is None or not avail.session_mcp:
        eligible = sorted(k for k, v in available.items() if v.session_mcp)
        names = ", ".join(eligible) or "(none)"
        hint = (
            " — if this repository pins an older Agent Layer (< 1.6.0), run `al upgrade`"
            if not eligible and available
            else ""
        )
        raise ValueError(
            f"Agent {spec.agent!r} is unavailable or lacks session_mcp support "
            f"(eligible: {names}){hint}"
        )
    resolved_model = spec.model if spec.model is not None else avail.default_model
    if resolved_model is None:
        raise ValueError(
            f"Agent {avail.agent!r} has no configured default model; specify AgentSpec.model"
        )
    return AgentSpec(
        agent=avail.agent,
        model=resolved_model,
        reasoning_effort=(
            spec.reasoning_effort
            if spec.reasoning_effort is not None
            else avail.default_reasoning_effort
        ),
    )


def is_usable(
    spec: AgentSpec,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> bool:
    """Return True iff `spec.agent` is available with `session_mcp=True` and not quota-blocked."""
    avail = available.get(spec.agent)
    return avail is not None and avail.session_mcp and not quota.for_spec(spec).blocked


_ON_BUDGET_PACE_RATIO = 1.0  # 1.0x = spending at exact linear weekly budget pace


def _pick_lowest(
    entries: Sequence[tuple[str, AgentSpec, float]],
    rng: random.Random | None,
) -> tuple[str, AgentSpec]:
    min_ratio = min(ratio for _, _, ratio in entries)
    tied = [(name, spec) for name, spec, ratio in entries if ratio == min_ratio]
    if len(tied) == 1:
        return tied[0]
    picker = rng if rng is not None else random.Random()
    return picker.choice(tied)


def lowest_ratio(
    candidates: Sequence[tuple[str, AgentSpec]],
    *,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
) -> tuple[str, AgentSpec] | None:
    """Pick the best usable candidate by pace tier, breaking ties randomly via `rng`.

    Priority: known `pace_ratio <= 1.0` (lowest wins), then unknown (`None`), then
    over-budget `pace_ratio > 1.0` (lowest wins). Returns `None` if no candidate is usable.
    """
    usable = [
        (name, spec, quota.for_spec(spec).pace_ratio)
        for name, spec in candidates
        if is_usable(spec, available, quota)
    ]
    if not usable:
        return None

    on_budget = [
        (name, spec, ratio)
        for name, spec, ratio in usable
        if ratio is not None and ratio <= _ON_BUDGET_PACE_RATIO
    ]
    if on_budget:
        return _pick_lowest(on_budget, rng)

    unknown = [(name, spec) for name, spec, ratio in usable if ratio is None]
    if unknown:
        if len(unknown) == 1:
            return unknown[0]
        picker = rng if rng is not None else random.Random()
        return picker.choice(unknown)

    over_budget = [(name, spec, ratio) for name, spec, ratio in usable if ratio is not None]
    return _pick_lowest(over_budget, rng)


@dataclass(frozen=True, slots=True)
class _CoderStep:
    profile: str
    spec: AgentSpec
    max_ratio: float | None = None
    strict: bool = False
    allow_unknown: bool = True


def _coder_steps(difficulty: Difficulty, policy: RoutingPolicy) -> tuple[_CoderStep, ...]:
    p = policy.profiles
    if difficulty == "low":
        return (
            _CoderStep("sol_high", p.sol_high, max_ratio=policy.low_codex_min_ratio),
            _CoderStep(
                "grok",
                p.grok,
                max_ratio=policy.low_grok_max_ratio,
                strict=True,
                allow_unknown=False,
            ),
            _CoderStep("sol_high", p.sol_high),
            _CoderStep("grok", p.grok),
            _CoderStep("opus_high", p.opus_high),
            _CoderStep("neon_high", p.neon_high),
        )
    if difficulty == "medium":
        return (
            _CoderStep("sol_high", p.sol_high, max_ratio=policy.medium_codex_max_ratio),
            _CoderStep(
                "opus_high",
                p.opus_high,
                max_ratio=_ON_BUDGET_PACE_RATIO,
                allow_unknown=False,
            ),
            _CoderStep(
                "hydrogen_xhigh",
                p.hydrogen_xhigh,
                max_ratio=_ON_BUDGET_PACE_RATIO,
                allow_unknown=False,
            ),
            _CoderStep("sol_high", p.sol_high),
            _CoderStep("opus_high", p.opus_high),
            _CoderStep("hydrogen_xhigh", p.hydrogen_xhigh),
        )
    return (
        _CoderStep(
            "fable_high",
            p.fable_high,
            max_ratio=policy.high_fable_max_ratio,
            strict=True,
            allow_unknown=False,
        ),
        _CoderStep("neon_xhigh", p.neon_xhigh),
        _CoderStep("opus_xhigh", p.opus_xhigh),
        _CoderStep("sol_xhigh", p.sol_xhigh),
    )


def _is_step_eligible(
    step: _CoderStep,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> bool:
    avail = available.get(step.spec.agent)
    if avail is None or not avail.session_mcp:
        return False
    reading = quota.for_spec(step.spec)
    if reading.blocked:
        return False
    if step.max_ratio is None:
        return True
    ratio = reading.pace_ratio
    if ratio is None:
        return step.allow_unknown
    return ratio < step.max_ratio if step.strict else ratio <= step.max_ratio


def _select_coder(
    difficulty: Difficulty,
    steps: Sequence[_CoderStep],
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> tuple[str, AgentSpec]:
    for step in steps:
        if _is_step_eligible(step, available, quota):
            return step.profile, resolve_agent(step.spec, available)
    tried = ", ".join(dict.fromkeys(step.profile for step in steps))
    raise ValueError(f"No usable coder available for {difficulty} task (tried {tried})")


def select_coder(
    *,
    difficulty: Difficulty,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> tuple[str, AgentSpec]:
    """Select the coder profile and resolved `AgentSpec`."""
    return _select_coder(difficulty, _coder_steps(difficulty, policy), available, quota)


def _select_primary_reviewers(
    *,
    difficulty: Difficulty,
    coder_agent: str,
    grok_agent: str,
    top_tier: Sequence[tuple[str, AgentSpec]],
    secondary_pool: Sequence[tuple[str, AgentSpec]],
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    picker: random.Random,
) -> tuple[list[tuple[str, AgentSpec]], set[str]]:
    chosen: list[tuple[str, AgentSpec]] = []
    used_agents: set[str] = {coder_agent}

    def _add(entry: tuple[str, AgentSpec]) -> None:
        chosen.append(entry)
        used_agents.add(entry[1].agent)

    if coder_agent == grok_agent:
        for entry in top_tier[:2]:
            if entry[1].agent not in used_agents and is_usable(entry[1], available, quota):
                _add(entry)
        return chosen, used_agents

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
        if ratio is None or ratio <= _ON_BUDGET_PACE_RATIO:
            _add(pick)
    return chosen, used_agents


def _fill_reviewer_shortfall(
    *,
    target: int,
    chosen: list[tuple[str, AgentSpec]],
    used_agents: set[str],
    pool: Sequence[tuple[str, AgentSpec]],
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    picker: random.Random,
) -> list[str]:
    added: list[str] = []
    while len(chosen) < target:
        remaining = [entry for entry in pool if entry[1].agent not in used_agents]
        pick = lowest_ratio(remaining, available=available, quota=quota, rng=picker)
        if pick is None:
            break
        chosen.append(pick)
        used_agents.add(pick[1].agent)
        added.append(pick[0])
    return added


def _reviewer_pools(
    policy: RoutingPolicy,
) -> tuple[tuple[tuple[str, AgentSpec], ...], tuple[tuple[str, AgentSpec], ...]]:
    p = policy.profiles
    return (
        (("sol_high", p.sol_high), ("opus_high", p.opus_high), ("neon_high", p.neon_high)),
        (("grok", p.grok), ("muse", p.muse)),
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
    """Select distinct cross-family reviewers with shortfall substitution and >= 2 guarantee."""
    top_tier, secondary_pool = _reviewer_pools(policy)
    picker = rng if rng is not None else random.Random()
    target = 3 if difficulty == "high" else 2

    chosen, used_agents = _select_primary_reviewers(
        difficulty=difficulty,
        coder_agent=coder.agent,
        grok_agent=policy.profiles.grok.agent,
        top_tier=top_tier,
        secondary_pool=secondary_pool,
        available=available,
        quota=quota,
        picker=picker,
    )
    _fill_reviewer_shortfall(
        target=target,
        chosen=chosen,
        used_agents=used_agents,
        pool=(*top_tier, *secondary_pool),
        available=available,
        quota=quota,
        picker=picker,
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


def select_simplifier(
    *,
    coder: AgentSpec,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
) -> tuple[str, AgentSpec] | None:
    """Select the post-implement simplifier profile and resolved `AgentSpec` (or `None`).

    - Claude coder -> prefer `carbon_high` (fallback `fable_high`).
    - Gemini (`antigravity`) coder -> prefer `fable_high` (fallback `carbon_high`).
    - Any other coder -> lower usage rate (`pace_ratio` tier) of `fable_high` and `carbon_high`.
    """
    p = policy.profiles
    fable = ("fable_high", p.fable_high)
    carbon = ("carbon_high", p.carbon_high)
    if coder.agent == p.fable_high.agent:
        ordered: tuple[tuple[str, AgentSpec], ...] = (carbon, fable)
    elif coder.agent == p.carbon_high.agent:
        ordered = (fable, carbon)
    else:
        pick = lowest_ratio((fable, carbon), available=available, quota=quota, rng=rng)
        return (pick[0], resolve_agent(pick[1], available)) if pick is not None else None
    for name, spec in ordered:
        if is_usable(spec, available, quota):
            return name, resolve_agent(spec, available)
    return None


def filter_for_skills(
    role_name: str,
    available: Mapping[str, AvailableAgent],
    *,
    required: bool,
    min_count: int = 1,
) -> Mapping[str, AvailableAgent]:
    """Filter available agents to `session_mcp=True` and `session_skills=True` when `required`."""
    if not required:
        return available
    capable = {
        name: info for name, info in available.items() if info.session_mcp and info.session_skills
    }
    if len(capable) < min_count:
        need = f"at least {min_count} agents" if min_count > 1 else "an agent"
        raise ValueError(
            f"Role {role_name!r} configures allowed_skills, which requires {need} with "
            f"session_mcp=True and session_skills=True (found {len(capable)}). Upgrade "
            f"agent-layer to a version supporting per-session skill scoping or leave "
            f"allowed_skills unset for this role."
        )
    return capable


def assign_agents(
    *,
    difficulty: Difficulty,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
    require_coder_skills: bool = False,
    require_reviewer_skills: bool = False,
) -> Assignment:
    """Deterministically assign coder and cross-family reviewers from task classification."""
    mcp_count = sum(1 for info in available.values() if info.session_mcp)
    coder_available = filter_for_skills("coder", available, required=require_coder_skills)
    try:
        coder_profile, coder = select_coder(
            difficulty=difficulty,
            policy=policy,
            available=coder_available,
            quota=quota,
        )
    except ValueError as exc:
        if require_coder_skills and len(coder_available) < mcp_count:
            raise ValueError(
                f"{exc}; role 'coder' configures allowed_skills requiring session_skills=True "
                "(upgrade agent-layer or leave allowed_skills.coder unset)"
            ) from exc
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
        if require_reviewer_skills and len(reviewer_available) < mcp_count:
            raise ValueError(
                f"{exc}; role 'reviewer' configures allowed_skills requiring session_skills=True "
                "(upgrade agent-layer or leave allowed_skills.reviewer unset)"
            ) from exc
        raise
    simplifier_pick = select_simplifier(
        coder=coder,
        policy=policy,
        available=coder_available,
        quota=quota,
        rng=rng,
    )
    return Assignment(
        coder_profile=coder_profile,
        coder=coder,
        simplifier_profile=simplifier_pick[0] if simplifier_pick is not None else None,
        simplifier=simplifier_pick[1] if simplifier_pick is not None else None,
        reviewers=reviewers,
        candidates=tuple(
            Candidate(profile=name, available=available.get(spec.agent), quota=quota.for_spec(spec))
            for name, spec in policy.profiles
        ),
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
    """Replace blocked or burned reviewer slots via `_fill_reviewer_shortfall` (>= 2 guarantee)."""
    burned = set(burned_agents)
    done = set(completed_profiles)
    surviving: list[AssignedReviewer] = []
    removed: list[AssignedReviewer] = []
    for rev in assignment.reviewers:
        if rev.profile not in done and (
            rev.agent.agent in burned or quota.for_spec(rev.agent).blocked
        ):
            removed.append(rev)
        else:
            surviving.append(rev)
    if not removed:
        return ReassignmentResult(assignment=assignment)

    reviewer_available = filter_for_skills(
        "reviewer", available, required=require_reviewer_skills, min_count=0
    )
    top_tier, secondary_pool = _reviewer_pools(policy)
    used_agents = {
        assignment.coder.agent,
        *(r.agent.agent for r in surviving),
        *(r.agent.agent for r in removed),
        *burned,
    }
    chosen = [(r.profile, r.agent) for r in surviving]
    added = _fill_reviewer_shortfall(
        target=len(assignment.reviewers),
        chosen=chosen,
        used_agents=used_agents,
        pool=(*top_tier, *secondary_pool),
        available=reviewer_available,
        quota=quota,
        picker=rng if rng is not None else random.Random(),
    )
    if len(chosen) < 2:
        rem = ", ".join(r.profile for r in removed)
        left = ", ".join(name for name, _ in chosen) or "none"
        burned_note = f"; burned={', '.join(sorted(burned))}" if burned else ""
        raise ValueError(
            f"Need at least 2 distinct cross-family reviewers for coder {assignment.coder.agent!r} "
            f"after removing {rem}; found {len(chosen)} ({left}){burned_note} "
            "(resume once another family is usable, or abandon and run ship)"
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
    updated = Assignment(
        coder_profile=assignment.coder_profile,
        coder=assignment.coder,
        simplifier_profile=assignment.simplifier_profile,
        simplifier=assignment.simplifier,
        reviewers=reviewers,
        candidates=assignment.candidates,
    )
    return ReassignmentResult(assignment=updated, replaced=replaced, dropped_profiles=dropped)
