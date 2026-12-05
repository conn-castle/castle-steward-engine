"""Dedicated benchmark-only single-agent `code` workflow.

Not re-exported from `castle_steward_coding`; registered under its own explicit
`castle_steward_engine.workflows` entry point (`single-agent-code`) so live stdio MCP
subprocesses can resolve its roles while normal multi-agent workflows remain completely
separate and unaffected.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import Field, model_validator

from castle_steward_coding import models, routing, workflow
from castle_steward_coding.models import CodeStateBase, _TaskInput
from castle_steward_coding.routing import AssignedReviewer, _AssignmentBase
from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    JobInfo,
    QuotaReading,
    QuotaSnapshot,
    Workflow,
)


class SingleAgentAssignment(_AssignmentBase):
    """Single-agent coder and single-reviewer assignment for benchmark runs."""

    reviewers: tuple[AssignedReviewer, ...] = Field(min_length=1, max_length=1)

    @model_validator(mode="after")
    def _require_matching_agent(self) -> SingleAgentAssignment:
        if self.reviewers[0].agent != self.coder:
            raise ValueError("SingleAgentAssignment reviewer agent must match coder agent")
        return self


class SingleAgentCodeInput(_TaskInput):
    """Validated input accepted when starting a benchmark `single-agent-code` job."""

    agent: AgentSpec


class SingleAgentCodeState(CodeStateBase):
    """Durable checkpoint state for `single-agent-code`."""

    input: SingleAgentCodeInput
    assignment: SingleAgentAssignment | None = None


def _agent_label(spec: AgentSpec) -> str:
    return f"{spec.agent}/{spec.model}" if spec.model else spec.agent


def _check_single_agent(
    spec: AgentSpec,
    *,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> QuotaReading:
    routing.resolve_agent(spec, available)
    reading = quota.for_spec(spec)
    if reading.blocked:
        raise ValueError(f"Single-agent target {_agent_label(spec)!r} is quota-blocked")
    return reading


def assign_single_agent(
    spec: AgentSpec,
    *,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    resolve_defaults: bool = True,
) -> SingleAgentAssignment:
    """Validate `spec` against live availability & quota and assign it to coder and reviewer."""
    target = routing.resolve_agent(spec, available) if resolve_defaults else spec
    reading = _check_single_agent(target, available=available, quota=quota)
    return SingleAgentAssignment(
        coder_profile="single_agent",
        coder=target,
        reviewers=(AssignedReviewer(profile="single_reviewer", agent=target),),
        summary=(
            f"coder=single_agent ({_agent_label(target)}; "
            f"pace={routing._fmt_ratio(reading.pace_ratio)}); "
            "reviewers=[single_reviewer]"
        ),
    )


def _step_resolve_single_setup(state: SingleAgentCodeState, job: JobInfo) -> dict[str, Any]:
    config = models.CodingSettings().to_config()
    checkout, available = workflow._prepare_checkout_and_available(
        state.input.checkout, config, job
    )
    resolved = routing.resolve_agent(state.input.agent, available)
    _check_single_agent(resolved, available=available, quota=job.agent_quota(checkout))
    for role_name, skills in config.allowed_skills.items():
        workflow._require_session_skills(role_name, resolved, skills, available)
    return {"setup": models.RunSetup(config=config, orchestrator=resolved)}


def _step_assign_single_agent(state: SingleAgentCodeState, job: JobInfo) -> dict[str, Any]:
    return {
        "assignment": assign_single_agent(
            workflow._setup(state).orchestrator,
            available=job.available_agents(state.input.checkout),
            quota=job.agent_quota(state.input.checkout),
            resolve_defaults=False,
        )
    }


SINGLE_AGENT_CODE_WORKFLOW = Workflow(
    name="single-agent-code",
    version=models.WORKFLOW_VERSION,
    input=SingleAgentCodeInput,
    state=SingleAgentCodeState,
    graph=workflow._build_single_agent_code_graph(
        resolve_setup=_step_resolve_single_setup,
        assign_agents=_step_assign_single_agent,
    ),
)
