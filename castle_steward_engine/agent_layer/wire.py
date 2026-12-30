"""Agent Layer CLI wire schemas and their projections onto SDK models."""

from __future__ import annotations

from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from castle_steward_engine.sdk.providers import (
    AgentDiscovery,
    AgentPricing,
    AvailableAgent,
    QuotaReading,
    QuotaSnapshot,
    ReadinessOption,
)
from castle_steward_engine.sdk.waits import NonBlankStr


class _DispatchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FieldOption(_DispatchModel):
    supported: bool | None = None
    configured: str = ""
    suggestions: tuple[str, ...] | None = None
    allow_custom: bool = False
    source: str | None = None
    discovery_error: str | None = None


class CapabilityOption(_DispatchModel):
    supported: bool = False
    reason: str | None = None


def _normalized_pricing(agent: str, pricing: AgentPricing | None) -> AgentPricing | None:
    """List every model name `agent` accepts: Codex also takes an `openai/` prefix."""
    if agent != "codex" or pricing is None:
        return pricing
    prefixed = tuple(f"openai/{model}" for model in pricing.models)
    return pricing.model_copy(update={"models": (*pricing.models, *prefixed)})


class DispatchAgentOption(_DispatchModel):
    agent: NonBlankStr
    available: bool = False
    unavailable_reason: str | None = None
    linked_worktree_trust: ReadinessOption | None = None
    pricing: AgentPricing | None = None
    model: FieldOption = Field(default_factory=FieldOption)
    reasoning_effort: FieldOption = Field(default_factory=FieldOption)
    session_mcp_servers: CapabilityOption = Field(default_factory=CapabilityOption)
    session_skills: CapabilityOption = Field(default_factory=CapabilityOption)


class DispatchOptions(_DispatchModel):
    approvals_mode: str | None = None
    agents: tuple[DispatchAgentOption, ...] = ()

    def to_discovery(self) -> AgentDiscovery:
        """Project the CLI payload onto the workflow-facing discovery model."""
        return AgentDiscovery(
            approvals_mode=self.approvals_mode,
            agents={
                entry.agent: AvailableAgent(
                    agent=entry.agent,
                    pricing=_normalized_pricing(entry.agent, entry.pricing),
                    default_model=entry.model.configured.strip() or None,
                    default_reasoning_effort=entry.reasoning_effort.configured.strip() or None,
                    reasoning_effort_supported=entry.reasoning_effort.supported,
                    session_mcp=entry.session_mcp_servers.supported,
                    session_skills=entry.session_skills.supported,
                )
                for entry in self.agents
                if entry.available
            },
            linked_worktree_trust={
                entry.agent: entry.linked_worktree_trust
                for entry in self.agents
                if entry.linked_worktree_trust is not None
            },
        )


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)


class _QuotaWindow(_WireModel):
    used_percent: float | int | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    duration_seconds: int | None = Field(default=None, ge=0)
    starts_at: AwareDatetime | None = None
    resets_at: AwareDatetime | None = None
    state: str = ""
    disabled: bool | None = None
    blocked: bool | None = None


class _QuotaPool(_WireModel):
    id: str = ""
    scope: str = ""
    blocked: bool | None = None
    windows: list[_QuotaWindow] | None = None


class _QuotaModel(_WireModel):
    id: NonBlankStr
    pools: list[str] | None = None
    blocked: bool | None = None


class _QuotaResult(_WireModel):
    agent: NonBlankStr
    status: NonBlankStr
    reason: str = ""
    attempted_at: AwareDatetime | None = None
    observed_at: AwareDatetime | None = None
    blocked: bool | None = None
    reauth_required: bool | None = None
    pools: list[_QuotaPool] | None = None
    models: list[_QuotaModel] | None = None


class _QuotaResponse(_WireModel):
    schema_version: int = Field(ge=1, le=1)
    results: list[_QuotaResult]


def _window_pace(w: _QuotaWindow, now: datetime | None) -> float | None:
    if w.used_percent is None or w.duration_seconds is None or w.duration_seconds <= 0:
        return None
    if w.state == "rolling":
        return w.used_percent / 100.0
    if w.state != "fixed":
        return None
    elapsed: float | None = None
    if now is not None:
        if w.starts_at is not None:
            elapsed = (now - w.starts_at).total_seconds()
        elif w.resets_at is not None:
            elapsed = w.duration_seconds - (w.resets_at - now).total_seconds()
    if elapsed is not None and elapsed <= 0.0:
        return None
    if w.used_percent == 0.0:
        return 0.0
    if elapsed is None:
        return None
    return (w.used_percent / 100.0) / max(1 / 7, min(1.0, elapsed / w.duration_seconds))


def _pool_pace(pool: _QuotaPool, now: datetime | None) -> float | None:
    active = [
        (w.duration_seconds, _window_pace(w, now))
        for w in (pool.windows or [])
        if w.disabled is not True
        and w.state != "not_started"
        and w.used_percent is not None
        and w.duration_seconds is not None
        and w.duration_seconds > 0
    ]
    eligible = [c for c in active if c[0] >= 86_400] or active
    if not eligible:
        return None
    return max(
        eligible, key=lambda c: (c[0], c[1] is not None, c[1] if c[1] is not None else -1.0)
    )[1]


def _window_blocked(w: _QuotaWindow) -> bool:
    if w.disabled is True or w.state == "not_started":
        return False
    if w.blocked is not None:
        return w.blocked
    return w.used_percent is not None and w.used_percent >= 100.0


def _pool_blocked(pool: _QuotaPool) -> bool:
    if pool.blocked is not None:
        return pool.blocked
    return any(_window_blocked(w) for w in (pool.windows or []))


def parse_quota_snapshot(stdout: str) -> QuotaSnapshot:
    response = _QuotaResponse.model_validate_json(stdout)
    by_agent: dict[str, QuotaReading] = {}
    by_model: dict[str, dict[str, QuotaReading]] = {}
    for res in response.results:
        obs = res.observed_at.isoformat() if res.observed_at is not None else None
        reason = res.reason or None
        reauth_required = res.reauth_required is True
        if res.status != "ok":
            by_agent[res.agent] = QuotaReading(
                status=res.status,
                reason=reason,
                blocked=(
                    res.blocked is True
                    or reauth_required
                    or res.status in ("credentials_unavailable", "login_expired")
                ),
                observed_at=obs,
            )
            continue
        now = res.observed_at or res.attempted_at
        pools = [p for p in (res.pools or []) if p.scope != "other_surface"]
        paces = [(p, _pool_pace(p, now)) for p in pools]
        by_id = {p.id: pace for p, pace in paces if p.id and pace is not None}
        blocked_by_id = {p.id: _pool_blocked(p) for p in pools if p.id}
        all_paces = [pace for p, pace in paces if p.scope == "all" and pace is not None]
        agent_blocked = reauth_required or (
            res.blocked
            if res.blocked is not None
            else any(_pool_blocked(p) for p in pools if p.scope == "all")
        )
        by_agent[res.agent] = QuotaReading(
            status=res.status,
            reason=reason,
            blocked=agent_blocked,
            pace_ratio=max(all_paces) if all_paces else None,
            observed_at=obs,
        )
        models: dict[str, QuotaReading] = {}
        for m in res.models or []:
            m_paces = [by_id[pid] for pid in (m.pools or []) if pid in by_id]
            m_blocked = reauth_required or (
                m.blocked
                if m.blocked is not None
                else agent_blocked or any(blocked_by_id.get(pid, False) for pid in (m.pools or []))
            )
            models[m.id] = QuotaReading(
                blocked=m_blocked,
                pace_ratio=max(m_paces) if m_paces else None,
                observed_at=obs,
            )
        if models:
            by_model[res.agent] = models
    return QuotaSnapshot(by_agent=by_agent, by_model=by_model)
