"""Agent provider specs, discovery, pricing, and quota models (stdlib + pydantic only)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from castle_steward_engine.sdk.waits import NonBlankStr


class AgentSpec(BaseModel):
    """Target agent configuration for a session."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    agent: NonBlankStr
    model: NonBlankStr | None = None
    reasoning_effort: NonBlankStr | None = None


class SandboxMode(StrEnum):
    """Execution sandbox mode enforced by Agent Layer for an agent session."""

    HOST = "host"
    ISOLATED = "isolated"


def validate_allowed_skills(skills: Sequence[str] | None) -> tuple[str, ...] | None:
    """Validate optional repository skill allowlist (tri-state: None, (), or non-empty unique)."""
    if skills is None:
        return None
    if isinstance(skills, (str, bytes)) or not isinstance(skills, Sequence):
        raise TypeError(
            f"allowed_skills must be a sequence of skill names or None, got {type(skills).__name__}"
        )
    seen: set[str] = set()
    validated: list[str] = []
    for raw in skills:
        if not isinstance(raw, str):
            raise TypeError(f"Skill name must be a str, got {type(raw).__name__}")
        if not raw or raw != raw.strip() or "\x00" in raw:
            raise ValueError(
                f"Skill name must be non-empty without NUL bytes or leading/trailing whitespace: "
                f"{raw!r}"
            )
        if raw in seen:
            raise ValueError(f"Duplicate skill name: {raw!r}")
        seen.add(raw)
        validated.append(raw)
    return tuple(validated)


class AgentPricing(BaseModel):
    """Model pricing coverage reported by Agent Layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: NonBlankStr
    provider_reported: bool = False
    models: tuple[NonBlankStr, ...] = ()
    reason: str | None = None


class AvailableAgent(BaseModel):
    """Agent availability reported by Agent Layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent: NonBlankStr
    default_model: NonBlankStr | None = None
    default_reasoning_effort: NonBlankStr | None = None
    reasoning_effort_supported: bool | None = None
    session_mcp: bool = False
    session_skills: bool = False
    pricing: AgentPricing | None = None

    def covers_model_pricing(self, model: str) -> bool:
        """Whether Agent Layer can report a USD cost for this model."""
        if self.pricing is None:
            return False
        if self.pricing.provider_reported:
            return True
        if self.agent == "codex":
            model = model.removeprefix("openai/")
        return self.pricing.kind == "estimated_api_equivalent" and model in self.pricing.models


class AgentLayerUserConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    path: str | None = None
    status: NonBlankStr


class AgentLayerEntry(BaseModel):
    """An instruction or skill reported by Agent Layer, including inactive copies."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: NonBlankStr
    scope: NonBlankStr
    source: NonBlankStr
    status: NonBlankStr


class AgentLayerInspect(BaseModel):
    """Effective configuration reported by `al inspect --json`."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: Literal[1]
    user_config: AgentLayerUserConfig
    instructions: tuple[AgentLayerEntry, ...]
    skills: tuple[AgentLayerEntry, ...]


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


class ReadinessOption(_DispatchModel):
    ready: bool
    reason: str | None = None
    fix: str | None = None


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

    def available_agents(self) -> dict[str, AvailableAgent]:
        """Project discovery results onto the providers available for routing."""
        result: dict[str, AvailableAgent] = {}
        for entry in self.agents:
            if not entry.available:
                continue
            agent = AvailableAgent(
                agent=entry.agent,
                pricing=entry.pricing,
                default_model=entry.model.configured.strip() or None,
                default_reasoning_effort=entry.reasoning_effort.configured.strip() or None,
                reasoning_effort_supported=entry.reasoning_effort.supported,
                session_mcp=entry.session_mcp_servers.supported,
                session_skills=entry.session_skills.supported,
            )
            result[agent.agent] = agent
        return result


class QuotaReading(BaseModel):
    """Point-in-time probe status, block flag, and weekly burn-rate pace for an agent or pool."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    status: NonBlankStr | None = None  # None when agent was absent from the quota response
    reason: NonBlankStr | None = None
    blocked: bool = False
    pace_ratio: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    observed_at: NonBlankStr | None = None


class QuotaSnapshot(BaseModel):
    """Quota telemetry keyed by provider agent and model pool."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    by_agent: dict[str, QuotaReading] = Field(default_factory=dict)
    by_model: dict[str, dict[str, QuotaReading]] = Field(default_factory=dict)

    def for_spec(self, spec: AgentSpec) -> QuotaReading:
        """Return quota reading for `spec`.

        Model-specific entries in `by_model` are authoritative for `blocked` (e.g., a model
        covered by credits while the included pool is exhausted stays unblocked), while unlisted
        models inherit `by_agent`. Probe `status` and `reason` come from `by_agent` when present;
        `pace_ratio` and `observed_at` fall back to `by_agent` when omitted on the model entry.
        """
        agent_reading = self.by_agent.get(spec.agent)
        model_reading = (
            models.get(spec.model)
            if spec.model is not None and (models := self.by_model.get(spec.agent)) is not None
            else None
        )
        if model_reading is None:
            return agent_reading if agent_reading is not None else QuotaReading()
        if agent_reading is None:
            return model_reading
        return QuotaReading(
            status=agent_reading.status,
            reason=agent_reading.reason,
            blocked=model_reading.blocked,
            pace_ratio=(
                model_reading.pace_ratio
                if model_reading.pace_ratio is not None
                else agent_reading.pace_ratio
            ),
            observed_at=(
                model_reading.observed_at
                if model_reading.observed_at is not None
                else agent_reading.observed_at
            ),
        )
