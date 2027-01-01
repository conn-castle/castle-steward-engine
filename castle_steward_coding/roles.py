"""Workflow roles and completion checks for coding workflows."""

from __future__ import annotations

from pydantic import Field, JsonValue, StrictBool, StrictInt

from castle_steward_coding import github, models, tools
from castle_steward_engine import NonBlankStr, Role


class _CommitCheckContext(tools.LineageContext):
    require_new_commit: StrictBool
    safe_worktree: StrictBool


class _PrCheckContext(tools.WorktreeContext):
    expected_head: NonBlankStr
    expected_pr: StrictInt | None = Field(default=None, gt=0)


def _check_commit(context: dict[str, JsonValue]) -> models.VerifiedCommit:
    ctx = _CommitCheckContext.model_validate(context)
    head = ctx.verify_commit(
        require_new_commit=ctx.require_new_commit, safe_worktree=ctx.safe_worktree
    )
    return models.VerifiedCommit(head_sha=head)


def _check_pr(context: dict[str, JsonValue]) -> github.ExistingPr:
    ctx = _PrCheckContext.model_validate(context)
    return github.verify_shipped_pr(
        ctx.checked_worktree(),
        expected_head=ctx.expected_head,
        expected_pr=ctx.expected_pr,
        expected_base=ctx.base_branch,
    )


ORCHESTRATOR = Role(
    name="orchestrator",
    tools={
        "submit_assessment": tools.CoordinateAssessment,
        "submit_task_check": tools.TaskCheck,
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
