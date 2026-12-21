"""Workflow roles, completion checks, and shared state accessors for coding workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, JsonValue, StrictBool, StrictInt

from castle_steward_coding import github, models, tools, worktree
from castle_steward_engine import NonBlankStr, Role


class _CommitCheckContext(BaseModel):
    model_config = tools.STRICT_CONTEXT_CONFIG

    checkout: NonBlankStr
    base_branch: NonBlankStr | None = None
    baseline: NonBlankStr
    require_new_commit: StrictBool
    safe_worktree: StrictBool


class _PrCheckContext(BaseModel):
    model_config = tools.STRICT_CONTEXT_CONFIG

    checkout: NonBlankStr
    base_branch: NonBlankStr | None = None
    expected_head: NonBlankStr
    expected_pr: StrictInt | None = Field(default=None, gt=0)


def _check_commit(context: dict[str, JsonValue]) -> models.VerifiedCommit:
    ctx = _CommitCheckContext.model_validate(context)
    if ctx.safe_worktree:
        worktree.require_safe_worktree(Path(ctx.checkout), ctx.base_branch)
    head = github.verify_commit_lineage(
        Path(ctx.checkout), baseline_sha=ctx.baseline, require_new_commit=ctx.require_new_commit
    )
    return models.VerifiedCommit(head_sha=head)


def _check_pr(context: dict[str, JsonValue]) -> github.ExistingPr:
    ctx = _PrCheckContext.model_validate(context)
    worktree.require_safe_worktree(Path(ctx.checkout), ctx.base_branch)
    return github.verify_shipped_pr(
        Path(ctx.checkout),
        expected_head=ctx.expected_head,
        expected_pr=ctx.expected_pr,
        expected_base=ctx.base_branch,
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
