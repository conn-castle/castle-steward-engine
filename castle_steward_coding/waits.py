"""Human wait definitions (`ask_*` and `on_*`) for coding workflows."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import AnyHttpUrl

from castle_steward_coding import github, models, prompts
from castle_steward_coding.roles import setup_of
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


def ask_code_review_stuck(state: models.WorkflowState) -> waits.QuestionsWait:
    """Prompt the human when local code review hits its round limit."""
    rev = state.current_revision
    assert rev is not None and state.setup is not None
    max_rounds = rev.max_review_rounds or state.setup.config.max_code_review_rounds
    reason = f"Reached the limit for code review rounds ({rev.review_rounds})."
    base_short, head_short = github.short_sha(rev.base_sha), github.short_sha(rev.head_sha)
    summary = (
        f"Reason: {reason}\n"
        f"Commit: {rev.head_sha} "
        f"(base {rev.base_sha}, rounds {rev.review_rounds}/{max_rounds})"
    )
    return waits.QuestionsWait(
        questions=(
            waits.Question(
                prompt=f"Code review is stuck at {head_short}. How should the workflow proceed?",
                allow_other=False,
                options=(
                    waits.Option(
                        id=models.ReviewEscalationAction.RETRY,
                        label="Retry code review",
                        note=waits.NotePolicy.OPTIONAL,
                    ),
                    waits.Option(
                        id=models.ReviewEscalationAction.PROCEED,
                        label="Proceed with unresolved findings",
                        note=waits.NotePolicy.NONE,
                    ),
                    waits.Option(
                        id=models.ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS,
                        label="Apply final instructions and proceed",
                        note=waits.NotePolicy.REQUIRED,
                    ),
                    waits.Option(
                        id=models.ReviewEscalationAction.ABORT,
                        label="Abort workflow",
                        note=waits.NotePolicy.NONE,
                    ),
                ),
            ),
        ),
        context=_context(
            summary,
            (
                "Blocking findings",
                [prompts.format_finding_status(f) for f in state.blocking_findings()],
            ),
        ),
        links=(
            waits.CommitDiff(
                repo=state.workdir,
                base=rev.base_sha,
                head=rev.head_sha,
                label=f"Diff {base_short}..{head_short}",
            ),
        ),
        is_escalation=True,
        version=f"rev{state.revision}#{len(state.review_escalations) + 1}@{rev.head_sha}",
    )


def on_code_review_stuck(
    state: models.WorkflowState, reply: waits.QuestionsReply
) -> dict[str, Any]:
    """Update workflow state from the code-review escalation reply."""
    rev = state.current_revision
    assert rev is not None
    answer = reply.answers[0]
    assert answer.choice is not None
    action = models.ReviewEscalationAction(answer.choice)
    update: dict[str, Any] = {
        "review_escalations": [
            models.ReviewEscalationRecord(
                revision=state.revision,
                head_sha=rev.head_sha,
                action=action,
                instructions=answer.text,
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
    full_base = state.revisions[0].base_sha
    no_new_commits = last_review is not None and head == last_review.head_sha
    diff_base = (
        last_review.head_sha
        if last_review is not None and not no_new_commits and last_review.head_sha != full_base
        else full_base
    )
    has_delta = diff_base != full_base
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
    return waits.CodeReviewWait(
        question=question,
        context=_context(
            "\n".join(lines),
            (
                "Human-accepted unresolved findings",
                [prompts.format_finding_status(f) for f in state.unresolved_findings()],
            ),
            (
                "Deferred findings",
                [prompts.format_finding_status(f) for f in state.deferred_findings()],
            ),
            (
                "Disagreed findings",
                [prompts.format_finding_status(f) for f in state.disagreed_findings()],
            ),
        ),
        diff=waits.CommitDiff(
            repo=state.workdir,
            base=diff_base,
            head=head,
            label="Since Last Round" if has_delta else "Full Diff",
        ),
        alternate_diff=(
            waits.CommitDiff(repo=state.workdir, base=full_base, head=head, label="Full Diff")
            if has_delta
            else None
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


def _format_open_pr_comment(comment: github.PrComment) -> str:
    loc = f", {comment.location}" if comment.location else ""
    url = comment.url.strip()
    label = f"[{comment.id}]({url})" if url else f"[{comment.id}]"
    return f"- {label} ({comment.author}{loc})"


def _pr_decision_copy(
    state: models.ShipStateBase,
    pr: models.PullRequest,
    attempt: models.PrAttempt,
    readiness: github.PrReadiness,
    cause: models.RepairCause | None,
) -> tuple[str, str]:
    branch_range = f"{readiness.head_branch} -> {readiness.base_branch}"
    short = github.short_sha(readiness.head_sha)
    if cause is not None:
        question = (
            f"PR #{readiness.pr_number} needs a decision: {readiness.title}"
            if readiness.title
            else f"PR #{readiness.pr_number} ({readiness.head_branch}) needs a decision"
        )
        lines = [
            f"Why it stopped: {prompts.format_repair_cause(cause)}",
            (
                f"Branch: {branch_range} "
                f"({short}, revision {state.revision}, attempt {len(pr.attempts)})"
            ),
        ]
        if attempt.verdict is not None and cause.kind != "gate_verdict":
            lines.append(
                f"Merge gate verdict ({attempt.verdict.decision}): {attempt.verdict.reason}"
            )
        return question, "\n\n".join(lines)

    verdict = attempt.verdict
    assert verdict is not None
    heading = (
        "Needs your judgment before merging"
        if verdict.decision == "request_human_approval"
        else "Ready for a branch update"
        if readiness.needs_update
        else "Ready to merge"
    )
    question = (
        f"Merge PR #{readiness.pr_number}: {readiness.title}?"
        if readiness.title
        else f"Merge PR #{readiness.pr_number} ({branch_range})?"
    )
    return question, f"{heading} — {branch_range} ({short})\n\n{verdict.reason}"


def _format_timeout_duration(seconds: float) -> str:
    total = round(seconds)
    if total <= 0:
        return f"{seconds:g}s"
    if total % 3600 == 0:
        hrs = total // 3600
        return f"{hrs} hour" if hrs == 1 else f"{hrs} hours"
    if total % 60 == 0:
        mins = total // 60
        return f"{mins} minute" if mins == 1 else f"{mins} minutes"
    return f"{total} second" if total == 1 else f"{total} seconds"


def ask_ci_wait(state: models.ShipStateBase) -> waits.QuestionsWait:
    """Pause when readiness polling stops while PR checks are still pending."""
    pr, attempt, readiness = _require_pr_readiness(state)
    branch_range = f"{readiness.head_branch} -> {readiness.base_branch}"
    short = github.short_sha(readiness.head_sha)
    timeout_s = setup_of(state).config.readiness_timeout_seconds
    stopped = (
        "Checks were still pending when the Engine paused (CI polling is disabled)."
        if timeout_s <= 0
        else (
            "Checks were still pending when the "
            f"{_format_timeout_duration(timeout_s)} wait limit expired."
        )
    )
    next_step = (
        "Your earlier merge approval is preserved — rechecking will merge once checks pass "
        "(if no new feedback arrives)."
        if state.has_merge_approval_for_current_head()
        else "Rechecking will run the merge gate once checks settle."
    )
    question = (
        f"PR #{readiness.pr_number} timed out waiting for CI: {readiness.title}"
        if readiness.title
        else f"PR #{readiness.pr_number} ({readiness.head_branch}) timed out waiting for CI"
    )
    recheck_label = (
        "Recheck PR status"
        if timeout_s <= 0
        else f"Recheck PR status (wait up to {_format_timeout_duration(timeout_s)})"
    )
    summary = "\n\n".join(
        (
            stopped,
            next_step,
            (
                f"Branch: {branch_range} "
                f"({short}, revision {state.revision}, attempt {len(pr.attempts)})"
            ),
        )
    )
    return waits.QuestionsWait(
        questions=(
            waits.Question(
                prompt=question,
                allow_other=False,
                options=(
                    waits.Option(
                        id=models.PrDecisionAction.WAIT,
                        label=recheck_label,
                        note=waits.NotePolicy.NONE,
                    ),
                    waits.Option(
                        id=models.PrDecisionAction.FIX,
                        label="Send back to the coding agent (1 turn)",
                        note=waits.NotePolicy.OPTIONAL,
                    ),
                    waits.Option(
                        id=models.PrDecisionAction.STOP,
                        label="Stop workflow",
                        note=waits.NotePolicy.NONE,
                    ),
                ),
            ),
        ),
        context=_context(
            summary,
            ("Pending or blocking reasons", [f"- {r}" for r in readiness.reasons]),
        ),
        links=_pr_links(state, attempt, readiness),
        is_escalation=True,
        version=_pr_version(pr, readiness),
    )


def _merge_button_label(readiness: github.PrReadiness) -> str:
    if readiness.needs_update:
        return "Update branch and merge when checks pass"
    if readiness.ready:
        return "Merge PR"
    return "Recheck and merge if ready"


def ask_pr_decision(state: models.ShipStateBase) -> waits.QuestionsWait:
    """Unified human PR checkpoint covering both planned merge approval and stuck escalations."""
    pr, attempt, readiness = _require_pr_readiness(state)
    cause = state.repair_cause()
    question, summary = _pr_decision_copy(state, pr, attempt, readiness, cause)
    fix_note = waits.NotePolicy.OPTIONAL if cause is not None else waits.NotePolicy.REQUIRED
    return waits.QuestionsWait(
        questions=(
            waits.Question(
                prompt=question,
                allow_other=False,
                options=(
                    waits.Option(
                        id=models.PrDecisionAction.MERGE,
                        label=_merge_button_label(readiness),
                        note=waits.NotePolicy.NONE,
                    ),
                    waits.Option(
                        id=models.PrDecisionAction.FIX,
                        label="Have coder fix or reply (1 turn)",
                        note=fix_note,
                    ),
                    waits.Option(
                        id=models.PrDecisionAction.STOP,
                        label="Stop workflow",
                        note=waits.NotePolicy.NONE,
                    ),
                ),
            ),
        ),
        context=_context(
            summary,
            (
                "Open PR comments needing replies",
                [_format_open_pr_comment(c) for c in state.open_required_pr_comments()],
            ),
            (
                "Human-accepted unresolved findings",
                [prompts.format_finding_status(f) for f in state.unresolved_findings()],
            ),
            (
                "Deferred findings",
                [prompts.format_finding_status(f) for f in state.deferred_findings()],
            ),
            (
                "Disagreed findings",
                [prompts.format_finding_status(f) for f in state.disagreed_findings()],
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
        is_escalation=cause is not None,
        version=_pr_version(pr, readiness),
    )


def on_pr_decision(state: models.ShipStateBase, reply: waits.QuestionsReply) -> dict[str, Any]:
    """Record the human PR decision and the exact snapshot it certified."""
    _, _, readiness = _require_pr_readiness(state)
    cfg = setup_of(state).config
    answer = reply.answers[0]
    assert answer.choice is not None
    action = models.PrDecisionAction(answer.choice)
    update: dict[str, Any] = {
        "pr_decisions": [
            models.PrDecisionRecord(
                revision=state.revision,
                head_sha=readiness.head_sha,
                target=readiness.target,
                fix_round=state.pr_fix_rounds,
                comment_keys=github.feedback_keys(state.pr_comments),
                cause=state.repair_cause(),
                action=action,
                instructions=answer.text,
            )
        ]
    }
    if action is models.PrDecisionAction.MERGE:
        update["retries"] = models.validated_replace(state.retries, readiness_checks=0)
    elif action is models.PrDecisionAction.FIX:
        update["retries"] = models.RetryCounters(
            auto_resolutions=max(cfg.max_auto_resolutions - 1, 0),
            readiness_checks=0,
        )
    return update
