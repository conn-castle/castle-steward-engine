"""Profile and quota-aware agent routing primitives for workflow authors."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from castle_steward_engine.waits import NonBlankStr
from castle_steward_engine.workflow import AgentSpec, AvailableAgent, QuotaReading, QuotaSnapshot


class Candidate(BaseModel):
    """Point-in-time availability and quota for a configured agent profile."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    profile: NonBlankStr
    available: AvailableAgent | None
    quota: QuotaReading


def agent_label(spec: AgentSpec) -> str:
    """Return a concise `agent/model` (or `agent`) display label."""
    return f"{spec.agent}/{spec.model}" if spec.model else spec.agent


def resolve_agent(spec: AgentSpec, available: Mapping[str, AvailableAgent]) -> AgentSpec:
    """Resolve defaults and require an available agent with session MCP and model pricing."""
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
    if avail.pricing is None:
        raise ValueError(
            f"`al dispatch options` did not report pricing coverage for {avail.agent!r}. "
            "Run `al upgrade` (requires Agent Layer >= 1.9.5, >= 1.9.6 for Muse)."
        )
    if not avail.covers_model_pricing(resolved_model):
        reason = (avail.pricing.reason or "").strip()
        detail = f": {reason}" if reason else ""
        raise ValueError(
            f"No pricing coverage for {avail.agent}/{resolved_model} "
            f"({avail.pricing.kind}{detail}). "
            "Update Agent Layer pricing or choose a priced model."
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


ON_BUDGET_PACE_RATIO = 1.0  # 1.0x = spending at exact linear weekly budget pace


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
    over-budget `pace_ratio > 1.0` (lowest wins), then providers whose quota cannot be verified
    because the credential store is unavailable. Returns `None` if no candidate is usable.
    """
    readings = [
        (name, spec, quota.for_spec(spec))
        for name, spec in candidates
        if is_usable(spec, available, quota)
    ]
    if not readings:
        return None
    verified = [
        entry
        for entry in readings
        if (entry[2].status, entry[2].reason) != ("unsupported", "credential_store_unavailable")
    ]
    usable = [(name, spec, reading.pace_ratio) for name, spec, reading in verified or readings]

    on_budget = [
        (name, spec, ratio)
        for name, spec, ratio in usable
        if ratio is not None and ratio <= ON_BUDGET_PACE_RATIO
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


def fill_agent_shortfall(
    *,
    target: int,
    chosen: list[tuple[str, AgentSpec]],
    used_agents: set[str],
    pool: Sequence[tuple[str, AgentSpec]],
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    rng: random.Random | None = None,
) -> list[str]:
    """Append lowest-pace picks from unused agent families until `target` or exhaustion.

    Pass `rng` to control tie-breaking.
    Supply any additional excluded families in `used_agents`.
    Updates `chosen` and `used_agents` in place and returns the added profile names.
    """
    used_agents.update(spec.agent for _, spec in chosen)
    picker = rng if rng is not None else random.Random()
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
            f"Role {role_name!r} scopes repository skills (allowed_skills is not null), which "
            f"requires {need} with session_mcp=True and session_skills=True "
            f"(found {len(capable)}). Upgrade agent-layer to a version supporting per-session "
            f"skill scoping or set allowed_skills.{role_name} to null to load all repository "
            f"skills."
        )
    return capable
