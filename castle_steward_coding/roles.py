"""Workflow roles, completion checks, and shared state accessors for coding workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, JsonValue, StrictBool, StrictInt

from castle_steward_coding import github, models, routing, tools, worktree
from castle_steward_engine import AgentSpec, JobInfo, NonBlankStr, RerouteResult, Role


class _CommitCheckContext(BaseModel):
    model_config = tools.STRICT_CONTEXT_CONFIG

    checkout: NonBlankStr
    baseline: NonBlankStr
    require_new_commit: StrictBool
    safe_worktree: StrictBool


class _PrCheckContext(BaseModel):
    model_config = tools.STRICT_CONTEXT_CONFIG

    checkout: NonBlankStr
    expected_head: NonBlankStr
    expected_pr: StrictInt | None = Field(default=None, gt=0)


def _check_commit(context: dict[str, JsonValue]) -> models.VerifiedCommit:
    ctx = _CommitCheckContext.model_validate(context)
    if ctx.safe_worktree:
        worktree.require_safe_worktree(Path(ctx.checkout))
    head = github.verify_commit_lineage(
        Path(ctx.checkout), baseline_sha=ctx.baseline, require_new_commit=ctx.require_new_commit
    )
    return models.VerifiedCommit(head_sha=head)


def _check_pr(context: dict[str, JsonValue]) -> github.ExistingPr:
    ctx = _PrCheckContext.model_validate(context)
    worktree.require_safe_worktree(Path(ctx.checkout))
    return github.verify_shipped_pr(
        Path(ctx.checkout), expected_head=ctx.expected_head, expected_pr=ctx.expected_pr
    )


ORCHESTRATOR = Role(
    name="orchestrator",
    tools={
        "submit_assessment": tools.TaskAssessment,
        "submit_human_follow_up_triage": tools.HumanFollowUpTriage,
        "submit_gate_decision": tools.MergeGateDecision,
    },
    can_ask_human=True,
)
CODER = Role(
    name="coder",
    tools={
        "submit_review_response": tools.ReviewResponseSubmission,
        "submit_human_review_response": tools.HumanReviewResponse,
        "submit_pr_resolution": tools.PrResolutionSubmission,
    },
    checks={"commit": _check_commit, "pr": _check_pr},
    can_ask_human=True,
)
REVIEWER = Role(
    name="reviewer",
    tools={"submit_code_review": tools.CodeReviewFindings},
    can_ask_human=False,
)


def setup_of(state: models.WorkflowState) -> models.RunSetup:
    assert state.setup is not None
    return state.setup


def reroute_orchestrator(
    state: models.WorkflowState, _failed: AgentSpec, job: JobInfo
) -> RerouteResult | None:
    """Select an eligible replacement orchestrator from the routing policy, or None."""
    if not isinstance(state, (models.CodeState, models.ShipState)) or state.is_manual_setup():
        return None
    setup = setup_of(state)
    if state.input.orchestrator is not None or setup.config.orchestrator is not None:
        return None
    workdir = state.workdir
    try:
        _, replacement = routing.select_orchestrator(
            policy=setup.config.routing,
            available=job.available_agents(workdir),
            quota=job.agent_quota(workdir),
            require_skills=setup.config.allowed_skills.orchestrator is not None,
        )
    except ValueError:
        return None
    return RerouteResult(
        agent=replacement,
        state_update={"setup": models.validated_replace(setup, orchestrator=replacement)},
    )


def revision_of(state: models.WorkflowState) -> models.CodeRevision:
    rev = state.current_revision
    assert rev is not None
    return rev


def replace_latest_revision(state: models.WorkflowState, **changes: Any) -> dict[str, Any]:
    updated = models.validated_replace(revision_of(state), **changes)
    update: dict[str, Any] = {"revisions": (*state.revisions[:-1], updated)}
    if "head_sha" in changes:
        update.update(final_diff_update(state, head=updated.head_sha))
    return update


def final_diff_update(state: models.WorkflowState, *, head: str | None = None) -> dict[str, Any]:
    """Measure the whole job so far, from its first baseline to `head` (or latest revision head)."""
    checkout = state.workdir
    base = state.revisions[0].base_sha
    if isinstance(state, models.ShipStateBase) and state.pr and state.pr.updates:
        base = state.pr.updates[-1].base
    target = head or revision_of(state).head_sha
    return {
        "final_diff": github.diff_stats(checkout, base, target),
        "commit_count": github.commit_count(checkout, base, target),
    }
