"""Dedicated benchmark-only single-agent `code` workflow.

Not re-exported from `castle_steward_coding`; registered under its own explicit
`castle_steward_engine.workflows` entry point (`single-agent-code`) so live stdio MCP
subprocesses can resolve its roles while normal multi-agent workflows remain completely
separate and unaffected.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import Field, model_validator

from castle_steward_coding import git_ops, models, setup, stats, workflows
from castle_steward_coding.config import CodingConfig, CodingSettings
from castle_steward_coding.models import _TaskInput
from castle_steward_coding.routing import AssignedReviewer, _AssignmentBase
from castle_steward_coding.state import CodeBaseStateUpdate, CodeStateBase, WorkflowStateUpdate
from castle_steward_engine import (
    AgentSpec,
    AvailableAgent,
    JobInfo,
    QuotaReading,
    QuotaSnapshot,
    StartInfo,
    Workflow,
    agent_label,
    resolve_agent,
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


def _check_single_agent(
    spec: AgentSpec,
    *,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
) -> QuotaReading:
    resolve_agent(spec, available)
    reading = quota.for_spec(spec)
    if reading.blocked:
        raise ValueError(f"Single-agent target {agent_label(spec)!r} is quota-blocked")
    return reading


def assign_single_agent(
    spec: AgentSpec,
    *,
    available: Mapping[str, AvailableAgent],
    quota: QuotaSnapshot,
    resolve_defaults: bool = True,
) -> SingleAgentAssignment:
    """Validate `spec` against live availability & quota and assign it to coder and reviewer."""
    target = resolve_agent(spec, available) if resolve_defaults else spec
    _check_single_agent(target, available=available, quota=quota)
    return SingleAgentAssignment(
        coder_profile="single_agent",
        coder=target,
        reviewers=(AssignedReviewer(profile="single_reviewer", agent=target),),
    )


def _resolve_single_agent(
    state: SingleAgentCodeState, job: StartInfo
) -> tuple[CodingConfig, AgentSpec, dict[str, AvailableAgent]]:
    config = CodingSettings().to_config()
    checkout = git_ops.verify_checkout_root(state.input.checkout)
    available = setup.checked_available_agents(
        checkout, job, config, uses_codex=state.input.agent.agent == "codex"
    )
    resolved = resolve_agent(state.input.agent, available)
    for role_name, skills in config.allowed_skills.items():
        setup.require_session_skills(role_name, resolved, skills, available)
    return config, resolved, available


def _validate_start(state: SingleAgentCodeState, info: StartInfo) -> None:
    _resolve_single_agent(state, info)


def _step_resolve_single_setup(state: SingleAgentCodeState, job: JobInfo) -> CodeBaseStateUpdate:
    config, resolved, available = _resolve_single_agent(state, job)
    quota = job.agent_quota(state.input.checkout)
    _check_single_agent(resolved, available=available, quota=quota)
    return {"setup": models.RunSetup(config=config, orchestrator=resolved)}


def _step_assign_single_agent(state: SingleAgentCodeState, job: JobInfo) -> WorkflowStateUpdate:
    return {
        "assignment": assign_single_agent(
            state.require_setup().orchestrator,
            available=job.available_agents(state.input.checkout),
            quota=job.agent_quota(state.input.checkout),
            resolve_defaults=False,
        )
    }


SINGLE_AGENT_CODE_WORKFLOW = Workflow(
    name="single-agent-code",
    input=SingleAgentCodeInput,
    state=SingleAgentCodeState,
    graph=workflows.build_single_agent_code_graph(
        resolve_setup=_step_resolve_single_setup,
        assign_agents=_step_assign_single_agent,
    ),
    label=workflows.coding_label,
    diff=workflows.coding_diff,
    stats=stats.coding_stats,
    validate_start=_validate_start,
)
