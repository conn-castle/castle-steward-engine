"""Human wait definitions (`ask_*` and `on_*`) for coding workflows."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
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
        refs.append(
            waits.Link(
                url=AnyHttpUrl(readiness.url),
                label=f"Open PR #{readiness.pr_number} on GitHub",
            )
        )
    if attempt.context_ref is not None:
        refs.append(
            waits.Artifact(
                name=Path(attempt.context_ref).name,
                label="Merge gate context",
            )
        )
    return tuple(refs)


def _pr_version(pr: models.PullRequest, readiness: github.PrReadiness) -> str:
    return f"pr#{pr.number}@attempt{len(pr.attempts)}:{readiness.head_sha}"


def _format_pr_comment(item: models.PrCommentStatus) -> str:
    loc = f", {item.comment.location}" if item.comment.location else ""
    suffix = f": {item.reason}" if item.reason is not None else ""
    return f"- [{item.comment.id}] ({item.comment.author}{loc}) — {item.disposition}{suffix}"


def _context(summary: str, *sections: tuple[str, Sequence[str]]) -> str:
    parts = [summary, *(f"{heading}:\n" + "\n".join(lines) for heading, lines in sections if lines)]
    return "\n\n".join(parts)


def _code_review_stuck_reason(state: models.WorkflowState) -> str:
    rev = state.current_revision
    assert rev is not None and state.setup is not None
    if rev.review_rounds >= (rev.max_review_rounds or state.setup.config.max_code_review_rounds):
        return f"Reached the limit for code review rounds ({rev.review_rounds})."
    return "Coder made no changes to address blocking code review findings."


def ask_code_review_stuck(state: models.WorkflowState) -> waits.ChoiceWait:
    """Prompt the human when local code review stalls or hits its round limit."""
    rev = state.current_revision
    assert rev is not None and state.setup is not None
    reason = _code_review_stuck_reason(state)
    max_rounds = rev.max_review_rounds or state.setup.config.max_code_review_rounds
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


def ask_human_code_review(state: models.CodeState) -> waits.CodeReviewWait:
    """Request planned pre-PR human code review of the current diff or follow-up delta."""
    rev = state.current_revision
    assert rev is not None
    head = rev.head_sha
    head_short = github.short_sha(head)
    last_review = state.human_code_reviews[-1] if state.human_code_reviews else None
    no_new_commits = last_review is not None and head == last_review.head_sha
    diff_base = (
        state.revisions[0].base_sha
        if last_review is None or no_new_commits
        else last_review.head_sha
    )
    if last_review is None:
        question = f"Review code changes at {head_short}."
    elif no_new_commits:
        question = f"Re-review code changes at {head_short} (no new commits)."
    else:
        question = f"Review follow-up changes at {head_short}."
    lines = [f"Commit: {head} (diff {diff_base}..{head})"]
    if no_new_commits:
        lines.append("No new commits since your previous review.")
    if last_review is not None and last_review.coder_summary is not None:
        lines.append(f"Coder summary: {last_review.coder_summary}")
    if (
        last_review is not None
        and not no_new_commits
        and last_review.reply.approved
        and rev.human_triage is not None
        and rev.human_triage.needs_human_review
    ):
        lines.append(f"Follow-up triage: {rev.human_triage.reason}")
    diff_base_short = github.short_sha(diff_base)
    return waits.CodeReviewWait(
        question=question,
        context=_context(
            "\n".join(lines),
            (
                "Human-accepted unresolved findings",
                [prompts.format_finding_status(f) for f in state.unresolved_findings()],
            ),
        ),
        diff=waits.CommitDiff(
            repo=state.input.checkout,
            base=diff_base,
            head=head,
            label=f"Diff {diff_base_short}..{head_short}",
        ),
        is_escalation=False,
        version=f"human-review:rev{state.revision}#{len(state.human_code_reviews) + 1}@{head}",
    )


def on_human_code_review(state: models.CodeState, reply: waits.CodeReviewReply) -> dict[str, Any]:
    """Append the human code review reply to workflow state."""
    rev = state.current_revision
    assert rev is not None
    return {
        "human_code_reviews": (
            *state.human_code_reviews,
            models.HumanCodeReview(head_sha=rev.head_sha, reply=reply),
        )
    }


def ask_pr_approval(state: models.ShipStateBase) -> waits.ChoiceWait:
    """Request planned human approval to merge a ready PR."""
    pr, attempt, readiness = _require_pr_readiness(state)
    verdict = attempt.verdict
    assert verdict is not None
    heading = (
        "Needs your judgment before merging"
        if verdict.decision == "request_human_approval"
        else "Ready to merge"
    )
    branch_range = f"{readiness.head_branch} -> {readiness.base_branch}"
    question = (
        f"Merge PR #{readiness.pr_number}: {readiness.title}?"
        if readiness.title
        else f"Merge PR #{readiness.pr_number} ({branch_range})?"
    )
    summary = (
        f"{heading} — {branch_range} ({github.short_sha(readiness.head_sha)})\n\n{verdict.reason}"
    )
    return waits.ChoiceWait(
        question=question,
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


_BOT_WRAPPER_PREFIXES = ("<!--", "<details", "</details", "<summary", "</summary", "---")


def _format_open_pr_comment(comment: github.PrComment) -> str:
    loc = f", {comment.location}" if comment.location else ""
    first_line = next(
        (
            s
            for line in comment.body.splitlines()
            if (s := line.strip()) and not s.startswith(_BOT_WRAPPER_PREFIXES)
        ),
        "",
    )
    preview = f"{first_line[:137]}..." if len(first_line) > 140 else first_line
    suffix = f": {preview}" if preview else ""
    return f"- [{comment.id}] ({comment.author}{loc}){suffix}"


def ask_pr_stuck(state: models.ShipStateBase) -> waits.ChoiceWait:
    """Prompt the human when PR shipping, checks, comments, or merge gets stuck."""
    pr, attempt, readiness = _require_pr_readiness(state)
    reason = _pr_stuck_reason(state)
    question = (
        f"PR #{readiness.pr_number} is stuck: {readiness.title}"
        if readiness.title
        else f"PR #{readiness.pr_number} ({readiness.head_branch}) is stuck"
    )
    lines = [
        f"Why it stopped: {reason}",
        (
            f"Branch: {readiness.head_branch} -> {readiness.base_branch} "
            f"({github.short_sha(readiness.head_sha)}, "
            f"revision {state.revision}, attempt {len(pr.attempts)})"
        ),
    ]
    if attempt.verdict is not None and attempt.verdict.reason != reason:
        lines.append(f"Merge gate verdict ({attempt.verdict.decision}): {attempt.verdict.reason}")
    return waits.ChoiceWait(
        question=question,
        context=_context(
            "\n\n".join(lines),
            (
                "Open PR comments needing replies",
                [_format_open_pr_comment(c) for c in state.open_required_pr_comments()],
            ),
        ),
        links=_pr_links(state, attempt, readiness),
        is_escalation=True,
        version=_pr_version(pr, readiness),
        options=(
            waits.Option(
                id=models.PrEscalationAction.RECHECK,
                label="Re-check PR (checks or comments updated externally)",
                note=waits.NotePolicy.OPTIONAL,
            ),
            waits.Option(
                id=models.PrEscalationAction.RETRY,
                label="Have coder fix or reply to blockers",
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
    elif action is models.PrEscalationAction.RECHECK:
        update["retries"] = models.validated_replace(state.retries, readiness_checks=0)
    return update
