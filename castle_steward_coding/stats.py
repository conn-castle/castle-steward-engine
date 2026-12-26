"""Dashboard statistics schemas and projection for coding workflows."""

from __future__ import annotations

from collections import Counter
from textwrap import shorten

from pydantic import BaseModel, ConfigDict, Field

from castle_steward_coding.github import DiffStats
from castle_steward_coding.models import PrDecisionAction, ReviewEscalationAction
from castle_steward_coding.routing import Difficulty
from castle_steward_coding.state import CodeStateBase, ShipState, ShipStateBase, WorkflowState
from castle_steward_engine import NonBlankStr

_STATS_MODEL_CONFIG = ConfigDict(
    extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
)


class FindingCounts(BaseModel):
    """Local code-review findings and the coder's latest disposition of the blocking ones."""

    model_config = _STATS_MODEL_CONFIG

    blocking: int = Field(default=0, ge=0)
    non_blocking: int = Field(default=0, ge=0)
    fixed: int = Field(default=0, ge=0)
    deferred: int = Field(default=0, ge=0)
    disagreed: int = Field(default=0, ge=0)


class PrCommentCounts(BaseModel):
    """PR comments split into unanswered (`open`) and the coder's latest disposition."""

    model_config = _STATS_MODEL_CONFIG

    total: int = Field(default=0, ge=0)
    fixed: int = Field(default=0, ge=0)
    deferred: int = Field(default=0, ge=0)
    disagreed: int = Field(default=0, ge=0)
    open: int = Field(default=0, ge=0)


class CodingWorkflowStats(BaseModel):
    """Statistics projected from a coding workflow's durable state."""

    model_config = _STATS_MODEL_CONFIG

    difficulty: Difficulty | None = None
    stop_reason: NonBlankStr | None = None
    coder_model: NonBlankStr | None = None
    simplifier_model: NonBlankStr | None = None
    stage1_review_rounds: int = Field(default=0, ge=0)
    stage1_findings: FindingCounts = Field(default_factory=FindingCounts)
    stage3_fix_rounds: int = Field(default=0, ge=0)
    pr_number: int | None = None
    pr_url: NonBlankStr | None = None
    pr_merged: bool = False
    pr_comments: PrCommentCounts = Field(default_factory=PrCommentCounts)
    commit_count: int | None = None
    pre_simplify_diff: DiffStats | None = None
    post_simplify_diff: DiffStats | None = None
    final_diff: DiffStats | None = None


def _finding_counts(state: CodeStateBase) -> FindingCounts:
    valid_reviews = state.valid_code_reviews
    blocking = {finding.id for review in valid_reviews for finding in review.blocking_findings}
    dispositions = Counter(
        response.disposition
        for finding_id, response in state.latest_finding_responses().items()
        if finding_id in blocking
    )
    return FindingCounts(
        blocking=len(blocking),
        non_blocking=sum(len(review.non_blocking_findings) for review in valid_reviews),
        fixed=dispositions["fixed"],
        deferred=dispositions["deferred"],
        disagreed=dispositions["disagreed"],
    )


def _pr_comment_counts(state: ShipStateBase) -> PrCommentCounts:
    latest = state.latest_pr_comment_responses()
    # An answered comment that was edited afterward is open again, not resolved.
    open_ids = {comment.id for comment in state.open_pr_comments()}
    dispositions = Counter(
        status.disposition for comment_id, status in latest.items() if comment_id not in open_ids
    )
    return PrCommentCounts(
        total=len({comment.id for comment in state.pr_comments} | latest.keys()),
        fixed=dispositions["fixed"],
        deferred=dispositions["deferred"],
        disagreed=dispositions["disagreed"],
        open=len(open_ids),
    )


def _stop_reason(state: WorkflowState) -> str | None:
    """Project the current blocker at each checkpoint. Cleanup consumes it on completion."""
    if isinstance(state, ShipStateBase) and state.pr:
        pr = state.pr
        ready = pr.current.readiness
        if not ready or ready.merged:
            return None
        if ready.pending or not ready.eligible:
            reason = "CI still pending" if ready.pending else "not ready to merge"
        elif state.pr_decisions and state.pr_decisions[-1].action is PrDecisionAction.STOP:
            reason = "stopped by human at PR decision"
        else:
            return None
        if ready.reasons:
            reason += ": " + shorten("; ".join(ready.reasons), width=240)
        return f"PR #{pr.number} ({ready.url}) left open, {reason}"
    if not isinstance(state, CodeStateBase):
        return None
    if state.task_check and not state.task_check.proceed:
        return f"stopped by task check: {state.task_check.summary}"
    rev = state.current_revision
    if not rev or rev.review_rounds < state.review_round_limit():
        return None
    proceed = (ReviewEscalationAction.PROCEED, ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS)
    if any(e.revision == state.revision and e.action in proceed for e in state.review_escalations):
        return None
    findings = dict.fromkeys(f.text for f in state.blocking_findings())
    if findings:
        return "local review limit reached with blocking findings: " + shorten(
            "; ".join(findings), width=240
        )
    return None


def coding_stats(state: WorkflowState) -> CodingWorkflowStats:
    """Project dashboard metrics from a coding workflow state."""
    code_state = state if isinstance(state, CodeStateBase) else None
    ship_state = state if isinstance(state, ShipStateBase) else None
    difficulty: Difficulty | None = None
    if code_state is not None and code_state.coordination is not None:
        difficulty = code_state.coordination.difficulty
    elif isinstance(state, ShipState):
        difficulty = state.input.difficulty
    simplifier = state.assignment.simplifier if state.assignment else None
    stage1 = state.revisions[0] if state.revisions else None
    pr = ship_state.pr if ship_state is not None else None
    merged = bool(pr and pr.current.merge and pr.current.merge.status == "merged")
    return CodingWorkflowStats(
        difficulty=difficulty,
        stop_reason=None if merged else _stop_reason(state),
        coder_model=state.assignment.coder.model if state.assignment else None,
        simplifier_model=simplifier.model if simplifier else None,
        stage1_review_rounds=(
            len({(r.revision, r.head_sha) for r in code_state.valid_code_reviews})
            if code_state is not None
            else 0
        ),
        stage1_findings=_finding_counts(code_state) if code_state is not None else FindingCounts(),
        stage3_fix_rounds=ship_state.pr_fix_rounds if ship_state is not None else 0,
        pr_number=pr.number if pr is not None else None,
        pr_url=pr.url if pr else None,
        pr_merged=merged,
        pr_comments=_pr_comment_counts(ship_state) if ship_state is not None else PrCommentCounts(),
        commit_count=state.commit_count,
        pre_simplify_diff=stage1.pre_simplify_diff if stage1 else None,
        post_simplify_diff=stage1.post_simplify_diff if stage1 else None,
        final_diff=state.final_diff,
    )
