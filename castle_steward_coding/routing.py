"""Pure deterministic coder and cross-family reviewer routing for coding workflows."""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping, Sequence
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
    """Shared coder and reviewer assignment fields for coding workflows."""

    model_config = _ROUTING_MODEL_CONFIG

    coder_profile: NonBlankStr
    coder: AgentSpec
    reviewers: tuple[AssignedReviewer, ...]
    summary: NonBlankStr


class Assignment(_AssignmentBase):
    """Deterministic coder and cross-family reviewer assignment for a job."""

    reviewers: tuple[AssignedReviewer, ...] = Field(min_length=2)
    coder_summary: NonBlankStr | None = None
    candidates: tuple[Candidate, ...] = ()


class ReassignmentResult(BaseModel):
    """Structured outcome of mid-run reviewer reassignment."""

    model_config = _ROUTING_MODEL_CONFIG

    assignment: Assignment
    notes: tuple[NonBlankStr, ...] = ()
    dropped_profiles: tuple[NonBlankStr, ...] = ()


def agent_label(spec: AgentSpec) -> str:
    """Return a concise `agent/model` (or `agent`) display label."""
    return f"{spec.agent}/{spec.model}" if spec.model else spec.agent


def _fmt_ratio(ratio: float | None) -> str:
    return "unknown" if ratio is None else f"{ratio:.2f}"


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
    return AgentSpec(
        agent=avail.agent,
        model=spec.model if spec.model is not None else avail.default_model,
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


def _select_first_usable(
    label: str,
    candidates: Sequence[tuple[str, AgentSpec]],
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> tuple[str, AgentSpec, str]:
    skipped: list[str] = []
    for name, spec in candidates:
        if is_usable(spec, available, quota):
            ratio = _fmt_ratio(quota.for_spec(spec).pace_ratio)
            detail = (
                f"{label} fallback after {', '.join(skipped)}" if skipped else f"{label} primary"
            )
            return name, resolve_agent(spec, available), f"coder={name} ({detail}; pace={ratio})"
        skipped.append(name)
    tried = ", ".join(name for name, _ in candidates)
    raise ValueError(f"No usable coder available for {label} task (tried {tried})")


def _select_low_coder(
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> tuple[str, AgentSpec, str]:
    p = policy.profiles
    sol_ok = is_usable(p.sol_high, available, quota)
    grok_ok = is_usable(p.grok, available, quota)
    codex_r = quota.for_spec(p.sol_high).pace_ratio
    grok_r = quota.for_spec(p.grok).pace_ratio
    if sol_ok:
        if (
            grok_ok
            and grok_r is not None
            and codex_r is not None
            and grok_r < policy.low_grok_max_ratio
            and codex_r > policy.low_codex_min_ratio
        ):
            return (
                "grok",
                resolve_agent(p.grok, available),
                f"coder=grok (low pace swap: grok={grok_r:.2f} < {policy.low_grok_max_ratio:g}, "
                f"codex={codex_r:.2f} > {policy.low_codex_min_ratio:g})",
            )
        return (
            "sol_high",
            resolve_agent(p.sol_high, available),
            f"coder=sol_high (low default; codex={_fmt_ratio(codex_r)}, grok={_fmt_ratio(grok_r)})",
        )
    if grok_ok:
        return (
            "grok",
            resolve_agent(p.grok, available),
            f"coder=grok (low fallback; sol_high unavailable/blocked; grok={_fmt_ratio(grok_r)})",
        )
    raise ValueError("No usable coder available for low-difficulty task (tried sol_high, grok)")


def _select_high_coder(
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> tuple[str, AgentSpec, str]:
    p = policy.profiles
    fable_ok = is_usable(p.fable_high, available, quota)
    fable_r = quota.for_spec(p.fable_high).pace_ratio
    if fable_ok and fable_r is not None and fable_r < policy.high_fable_max_ratio:
        return (
            "fable_high",
            resolve_agent(p.fable_high, available),
            f"coder=fable_high (high pace gate: fable={fable_r:.2f} < "
            f"{policy.high_fable_max_ratio:g})",
        )
    if not fable_ok:
        fable_note = "fable unavailable/blocked"
    elif fable_r is None:
        fable_note = "fable pace unknown"
    else:
        fable_note = f"fable={fable_r:.2f} >= {policy.high_fable_max_ratio:g}"

    fallbacks = (
        ("neon_xhigh", p.neon_xhigh),
        ("opus_xhigh", p.opus_xhigh),
        ("sol_xhigh", p.sol_xhigh),
    )
    skipped = ["fable_high"]
    for name, spec in fallbacks:
        if is_usable(spec, available, quota):
            ratio = _fmt_ratio(quota.for_spec(spec).pace_ratio)
            detail = (
                f"high; {fable_note}"
                if len(skipped) == 1
                else f"high fallback after {', '.join(skipped)}; {fable_note}"
            )
            return name, resolve_agent(spec, available), f"coder={name} ({detail}; pace={ratio})"
        skipped.append(name)
    raise ValueError(
        "No usable coder available for high-difficulty task "
        "(tried fable_high, neon_xhigh, opus_xhigh, sol_xhigh)"
    )


def select_coder(
    *,
    difficulty: Difficulty,
    policy: RoutingPolicy,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> tuple[str, AgentSpec, str]:
    """Select the coder profile and resolved `AgentSpec` with a summary explanation."""
    if difficulty == "low":
        return _select_low_coder(policy, available, quota)
    if difficulty == "medium":
        p = policy.profiles
        return _select_first_usable(
            "medium",
            (
                ("sol_high", p.sol_high),
                ("opus_high", p.opus_high),
                ("hydrogen_xhigh", p.hydrogen_xhigh),
            ),
            available,
            quota,
        )
    return _select_high_coder(policy, available, quota)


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
) -> tuple[tuple[AssignedReviewer, ...], str]:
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
    shortfall_picks = _fill_reviewer_shortfall(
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

    reviewers = tuple(
        AssignedReviewer(profile=name, agent=resolve_agent(spec, available))
        for name, spec in chosen
    )
    parts = [f"{name}({_fmt_ratio(quota.for_spec(spec).pace_ratio)})" for name, spec in chosen]
    notes: list[str] = []
    if shortfall_picks:
        notes.append(f"shortfall filled by {', '.join(shortfall_picks)}")
    if len(reviewers) < target:
        notes.append(f"degraded from {target} to {len(reviewers)}")
    suffix = f" ({'; '.join(notes)})" if notes else ""
    return reviewers, f"reviewers=[{', '.join(parts)}]{suffix}"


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
        coder_profile, coder, coder_summary = select_coder(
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
        reviewers, reviewer_summary = select_reviewers(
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
    return Assignment(
        coder_profile=coder_profile,
        coder=coder,
        reviewers=reviewers,
        coder_summary=coder_summary,
        summary=f"{coder_summary}; {reviewer_summary}",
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
    notes = tuple(
        f"replaced {prev.profile}->{added[i]}" if i < len(added) else f"dropped {prev.profile}"
        for i, prev in enumerate(removed)
    )
    dropped = tuple(prev.profile for i, prev in enumerate(removed) if i >= len(added))
    coder_part = assignment.coder_summary or f"coder={assignment.coder_profile}"
    parts = [f"{r.profile}({_fmt_ratio(quota.for_spec(r.agent).pace_ratio)})" for r in reviewers]
    updated = Assignment(
        coder_profile=assignment.coder_profile,
        coder=assignment.coder,
        reviewers=reviewers,
        coder_summary=assignment.coder_summary,
        summary=f"{coder_part}; reviewers=[{', '.join(parts)}] ({'; '.join(notes)})",
        candidates=tuple(
            Candidate(profile=name, available=available.get(spec.agent), quota=quota.for_spec(spec))
            for name, spec in policy.profiles
        ),
    )
    return ReassignmentResult(assignment=updated, notes=notes, dropped_profiles=dropped)
