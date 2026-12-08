"""Workflow roles, completion checks, and shared state accessors for coding workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import JsonValue

from castle_steward_coding import github, models, tools
from castle_steward_engine import Role


def _require_check_ctx(context: dict[str, JsonValue], key: str) -> JsonValue:
    val = context.get(key)
    if val is None:
        raise ValueError(f"Completion check context missing required key {key!r}")
    return val


def _check_commit(context: dict[str, JsonValue]) -> models.VerifiedCommit:
    checkout = Path(str(_require_check_ctx(context, "checkout")))
    baseline = str(_require_check_ctx(context, "baseline"))
    require_new = bool(_require_check_ctx(context, "require_new_commit"))
    head = github.verify_commit_lineage(
        checkout, baseline_sha=baseline, require_new_commit=require_new
    )
    return models.VerifiedCommit(head_sha=head)


def _check_pr(context: dict[str, JsonValue]) -> models.VerifiedPr:
    checkout = Path(str(_require_check_ctx(context, "checkout")))
    expected_head = str(_require_check_ctx(context, "expected_head"))
    raw_pr = context.get("expected_pr")
    if raw_pr is not None and type(raw_pr) is not int:
        raise ValueError(f"Completion check context 'expected_pr' must be int, got {raw_pr!r}")
    pr_number, head = github.verify_shipped_pr(
        checkout, expected_head=expected_head, expected_pr=raw_pr
    )
    return models.VerifiedPr(pr_number=pr_number, head_sha=head)


ORCHESTRATOR = Role(
    name="orchestrator",
    tools={
        "submit_assessment": tools.TaskAssessment,
        "submit_human_follow_up_triage": tools.HumanFollowUpTriage,
        "submit_repair_triage": tools.RepairTriage,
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
    return {"revisions": (*state.revisions[:-1], updated)}
