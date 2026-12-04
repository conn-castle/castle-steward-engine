"""Human wait definitions (`ask_*` and `on_*`) for coding workflows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import AnyHttpUrl

from castle_steward_coding import github, models, prompts
from castle_steward_engine import waits


def _require_pr(state: models.ShipStateBase) -> models.PullRequest:
    assert state.pr is not None
    return state.pr


def _require_pr_readiness(
    state: models.ShipStateBase,
) -> tuple[models.PullRequest, models.PrAttempt, github.PrReadiness]:
    pr = _require_pr(state)
    attempt = pr.current
    assert attempt.readiness is not None
    return pr, attempt, attempt.readiness


def _pr_links(
    state: models.ShipStateBase,
    attempt: models.PrAttempt,
    readiness: github.PrReadiness,
) -> tuple[waits.Reference, ...]:
    refs: list[waits.Reference] = []
    if readiness.url.strip():
        refs.append(waits.Link(url=AnyHttpUrl(readiness.url), label=f"PR #{readiness.pr_number}"))
    if attempt.context_ref is not None:
        refs.append(
            waits.File(
                path=state.input.checkout / attempt.context_ref,
                label="Merge gate context",
            )
        )
    return tuple(refs)


def _pr_version(pr: models.PullRequest, readiness: github.PrReadiness) -> str:
    return f"pr#{pr.number}@attempt{len(pr.attempts)}:{readiness.head_sha}"


def _format_pr_comment(item: models.PrCommentStatus) -> str:
    suffix = f": {item.reason}" if item.reason is not None else ""
    return f"- [{item.comment.id}] ({item.comment.author}) — {item.disposition}{suffix}"


def _context(summary: str, *sections: tuple[str, Sequence[str]]) -> str:
    parts = [summary, *(f"{heading}:\n" + "\n".join(lines) for heading, lines in sections if lines)]
    return "\n\n".join(parts)


def _code_review_stuck_reason(state: models.WorkflowState) -> str:
    rev = state.current_revision
    assert rev is not None and state.setup is not None
    if rev.review_rounds >= state.setup.config.max_code_review_rounds:
        return f"Reached the limit for code review rounds ({rev.review_rounds})."
    return "Coder made no changes to address blocking code review findings."


def ask_code_review_stuck(state: models.WorkflowState) -> waits.ChoiceWait:
    """Prompt the human when local code review stalls or hits its round limit."""
    rev = state.current_revision
    assert rev is not None and state.setup is not None
    reason = _code_review_stuck_reason(state)
    max_rounds = state.setup.config.max_code_review_rounds
    base_short, head_short = github.short_sha(rev.base_sha), github.short_sha(rev.head_sha)
    summary = (
        f"Reason: {reason}\n"
        f"Commit: {rev.head_sha} "
        f"(base {rev.base_sha}, rounds {rev.review_rounds}/{max_rounds})"
    )
    return waits.ChoiceWait(
        question=f"Code review is stuck at {head_short}. How should the workflow proceed?",
        context=_context(
            summary,
            (
                "Blocking findings",
                [prompts.format_finding_status(f) for f in state.blocking_findings()],
            ),
        ),
        links=(
            waits.CommitDiff(
                repo=state.input.checkout,
                base=rev.base_sha,
                head=rev.head_sha,
                label=f"Diff {base_short}..{head_short}",
            ),
        ),
        is_escalation=True,
        version=f"rev{state.revision}#{len(state.review_escalations) + 1}@{rev.head_sha}",
        options=(
            waits.Option(
                id=models.ReviewEscalationAction.RETRY,
                label="Retry code review",
                note=waits.NotePolicy.OPTIONAL,
            ),
            waits.Option(id=models.ReviewEscalationAction.PROCEED, label="Proceed as-is"),
            waits.Option(
                id=models.ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS,
                label="Apply final instructions and proceed",
                note=waits.NotePolicy.REQUIRED,
            ),
            waits.Option(id=models.ReviewEscalationAction.ABORT, label="Abort workflow"),
        ),
    )


def on_code_review_stuck(state: models.WorkflowState, reply: waits.ChoiceReply) -> dict[str, Any]:
    """Update workflow state from the code-review escalation reply."""
    rev = state.current_revision
    assert rev is not None
    action = models.ReviewEscalationAction(reply.choice)
    update: dict[str, Any] = {
        "review_escalations": [
            models.ReviewEscalationRecord(
                revision=state.revision,
                head_sha=rev.head_sha,
                reason=_code_review_stuck_reason(state),
                action=action,
                instructions=reply.note,
            )
        ]
    }
    if action is models.ReviewEscalationAction.RETRY:
        updated_rev = models.validated_replace(rev, review_rounds=0)
        update["revisions"] = (*state.revisions[:-1], updated_rev)
    return update


def ask_pr_approval(state: models.ShipStateBase) -> waits.ChoiceWait:
    """Request planned human approval to merge a ready PR."""
    pr, attempt, readiness = _require_pr_readiness(state)
    verdict = attempt.verdict
    assert verdict is not None
    summary = (
        f"Branch: {readiness.head_branch} -> {readiness.base_branch} ({readiness.head_sha})\n"
        f"Merge gate ({verdict.decision}): {verdict.reason}"
    )
    return waits.ChoiceWait(
        question=(
            f"Approve merging PR #{readiness.pr_number} ({github.short_sha(readiness.head_sha)})?"
        ),
        context=_context(
            summary,
            (
                "Human-accepted unresolved findings",
                [prompts.format_finding_status(f) for f in state.unresolved_findings()],
            ),
            (
                "Deferred findings",
                [prompts.format_finding_status(f) for f in state.deferred_findings()],
            ),
            (
                "Deferred PR comments",
                [_format_pr_comment(c) for c in state.deferred_pr_comments()],
            ),
            (
                "Disagreed PR comments",
                [_format_pr_comment(c) for c in state.disagreed_pr_comments()],
            ),
        ),
        links=_pr_links(state, attempt, readiness),
        is_escalation=False,
        version=_pr_version(pr, readiness),
        options=(
            waits.Option(id=models.PrApprovalAction.APPROVE, label="Approve and merge PR"),
            waits.Option(id=models.PrApprovalAction.DECLINE, label="Decline merge (end workflow)"),
        ),
    )


def on_pr_approval(state: models.ShipStateBase, reply: waits.ChoiceReply) -> dict[str, Any]:
    """Update the current PR attempt with the human merge approval decision."""
    pr = _require_pr(state)
    action = models.PrApprovalAction(reply.choice)
    return {
        "pr": pr.update_current(
            approval=models.MergeApproval(approved=action is models.PrApprovalAction.APPROVE)
        )
    }


def _pr_stuck_reason(state: models.ShipStateBase) -> str:
    cause = state.repair_cause()
    assert cause is not None
    return prompts.format_repair_cause(cause)


def ask_pr_stuck(state: models.ShipStateBase) -> waits.ChoiceWait:
    """Prompt the human when PR shipping, checks, comments, or merge gets stuck."""
    pr, attempt, readiness = _require_pr_readiness(state)
    reason = _pr_stuck_reason(state)
    lines = [
        f"Reason: {reason}",
        (
            f"Branch: {readiness.head_branch} -> {readiness.base_branch} "
            f"(revision {state.revision}, attempt {len(pr.attempts)})"
        ),
    ]
    if attempt.verdict is not None and attempt.verdict.reason != reason:
        lines.append(f"Merge gate ({attempt.verdict.decision}): {attempt.verdict.reason}")
    return waits.ChoiceWait(
        question=(
            f"PR #{readiness.pr_number} ({github.short_sha(readiness.head_sha)}) is stuck. "
            "How should the workflow proceed?"
        ),
        context="\n".join(lines),
        links=_pr_links(state, attempt, readiness),
        is_escalation=True,
        version=_pr_version(pr, readiness),
        options=(
            waits.Option(
                id=models.PrEscalationAction.RETRY,
                label="Retry resolving PR blockers",
                note=waits.NotePolicy.OPTIONAL,
            ),
            waits.Option(id=models.PrEscalationAction.ABORT, label="Abort workflow"),
        ),
    )


def on_pr_stuck(state: models.ShipStateBase, reply: waits.ChoiceReply) -> dict[str, Any]:
    """Update workflow state from the PR escalation reply."""
    pr = _require_pr(state)
    action = models.PrEscalationAction(reply.choice)
    update: dict[str, Any] = {
        "escalations": [
            models.EscalationRecord(
                revision=state.revision,
                attempt=len(pr.attempts),
                reason=_pr_stuck_reason(state),
                action=action,
                instructions=reply.note,
            )
        ]
    }
    if action is models.PrEscalationAction.RETRY:
        update["retries"] = models.RetryCounters()
    return update
