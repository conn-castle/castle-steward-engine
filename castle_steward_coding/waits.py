"""Human wait definitions (`ask` and `apply`) for coding workflows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import AnyHttpUrl

from castle_steward_coding import github, models, prompts
from castle_steward_engine import waits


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


def _format_section(heading: str, lines: Sequence[str]) -> str | None:
    if not lines:
        return None
    return f"{heading}:\n" + "\n".join(lines)


def _format_pr_comment_status(item: models.PrCommentStatus) -> str:
    suffix = f": {item.reason}" if item.reason is not None else ""
    return f"- [{item.comment.id}] ({item.comment.author}) — {item.disposition}{suffix}"


def _join_sections(*sections: str | None) -> str:
    return "\n\n".join(section for section in sections if section)


class CodeReviewStuckWait:
    """Human escalation wait when local code review stalls or hits its round limit."""

    OPTIONS: tuple[waits.Option, ...] = (
        waits.Option(
            id=models.ReviewEscalationAction.RETRY,
            label="Retry code review",
            note=waits.NotePolicy.OPTIONAL,
        ),
        waits.Option(
            id=models.ReviewEscalationAction.PROCEED,
            label="Proceed as-is",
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
    )

    @classmethod
    def _reason(cls, state: models.ReviewEscalationState) -> str:
        rev = state.current_revision
        assert rev is not None and state.setup is not None
        if rev.review_rounds >= state.setup.config.max_code_review_rounds:
            return f"Reached the limit for code review rounds ({rev.review_rounds})."
        return "Coder made no changes to address blocking code review findings."

    @classmethod
    def ask(cls, state: models.ReviewEscalationState) -> waits.ChoiceWait:
        rev = state.current_revision
        assert rev is not None and state.setup is not None
        reason = cls._reason(state)
        max_rounds = state.setup.config.max_code_review_rounds
        base_short = github.short_sha(rev.base_sha)
        head_short = github.short_sha(rev.head_sha)
        summary = (
            f"Reason: {reason}\n"
            f"Commit: {rev.head_sha} "
            f"(base {rev.base_sha}, rounds {rev.review_rounds}/{max_rounds})"
        )
        findings = _format_section(
            "Blocking findings",
            [prompts.format_finding_status(item) for item in state.blocking_findings()],
        )
        return waits.ChoiceWait(
            question=(f"Code review is stuck at {head_short}. How should the workflow proceed?"),
            context=_join_sections(summary, findings),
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
            options=cls.OPTIONS,
        )

    @classmethod
    def apply(cls, state: models.ReviewEscalationState, reply: waits.ChoiceReply) -> dict[str, Any]:
        rev = state.current_revision
        assert rev is not None
        action = models.ReviewEscalationAction(reply.choice)
        update: dict[str, Any] = {
            "review_escalations": [
                models.ReviewEscalationRecord(
                    revision=state.revision,
                    head_sha=rev.head_sha,
                    reason=cls._reason(state),
                    action=action,
                    instructions=reply.note,
                )
            ]
        }
        if action is models.ReviewEscalationAction.RETRY:
            updated_rev = models.validated_replace(rev, review_rounds=0)
            update["revisions"] = (*state.revisions[:-1], updated_rev)
        return update


class PrApprovalWait:
    """Planned human checkpoint requesting approval to merge a ready PR."""

    OPTIONS: tuple[waits.Option, ...] = (
        waits.Option(
            id=models.PrApprovalAction.APPROVE,
            label="Approve and merge PR",
            note=waits.NotePolicy.NONE,
        ),
        waits.Option(
            id=models.PrApprovalAction.DECLINE,
            label="Decline merge (end workflow)",
            note=waits.NotePolicy.NONE,
        ),
    )

    @classmethod
    def ask(cls, state: models.ShipStateBase) -> waits.ChoiceWait:
        pr = state.pr
        assert pr is not None
        attempt = pr.current
        readiness = attempt.readiness
        verdict = attempt.verdict
        assert readiness is not None and verdict is not None
        summary = (
            f"Branch: {readiness.head_branch} -> {readiness.base_branch} ({readiness.head_sha})\n"
            f"Merge gate ({verdict.decision}): {verdict.reason}"
        )
        context = _join_sections(
            summary,
            _format_section(
                "Human-accepted unresolved findings",
                [prompts.format_finding_status(item) for item in state.unresolved_findings()],
            ),
            _format_section(
                "Deferred findings",
                [prompts.format_finding_status(item) for item in state.deferred_findings()],
            ),
            _format_section(
                "Deferred PR comments",
                [_format_pr_comment_status(item) for item in state.deferred_pr_comments()],
            ),
            _format_section(
                "Disagreed PR comments",
                [_format_pr_comment_status(item) for item in state.disagreed_pr_comments()],
            ),
        )
        head_short = github.short_sha(readiness.head_sha)
        return waits.ChoiceWait(
            question=f"Approve merging PR #{readiness.pr_number} ({head_short})?",
            context=context,
            links=_pr_links(state, attempt, readiness),
            is_escalation=False,
            version=_pr_version(pr, readiness),
            options=cls.OPTIONS,
        )

    @classmethod
    def apply(cls, state: models.ShipStateBase, reply: waits.ChoiceReply) -> dict[str, Any]:
        pr = state.pr
        assert pr is not None
        action = models.PrApprovalAction(reply.choice)
        return {
            "pr": pr.update_current(
                approval=models.MergeApproval(approved=action is models.PrApprovalAction.APPROVE)
            )
        }


class PrStuckWait:
    """Human escalation wait when PR shipping, checks, comments, or merge gets stuck."""

    OPTIONS: tuple[waits.Option, ...] = (
        waits.Option(
            id=models.PrEscalationAction.RETRY,
            label="Retry resolving PR blockers",
            note=waits.NotePolicy.OPTIONAL,
        ),
        waits.Option(
            id=models.PrEscalationAction.ABORT,
            label="Abort workflow",
            note=waits.NotePolicy.NONE,
        ),
    )

    @classmethod
    def _reason(cls, state: models.ShipStateBase) -> str:
        cause = state.repair_cause()
        assert cause is not None
        return prompts.format_repair_cause(cause)

    @classmethod
    def ask(cls, state: models.ShipStateBase) -> waits.ChoiceWait:
        pr = state.pr
        assert pr is not None
        attempt = pr.current
        readiness = attempt.readiness
        assert readiness is not None
        reason = cls._reason(state)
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
            options=cls.OPTIONS,
        )

    @classmethod
    def apply(cls, state: models.ShipStateBase, reply: waits.ChoiceReply) -> dict[str, Any]:
        pr = state.pr
        assert pr is not None
        action = models.PrEscalationAction(reply.choice)
        update: dict[str, Any] = {
            "escalations": [
                models.EscalationRecord(
                    revision=state.revision,
                    attempt=len(pr.attempts),
                    reason=cls._reason(state),
                    action=action,
                    instructions=reply.note,
                )
            ]
        }
        if action is models.PrEscalationAction.RETRY:
            update["retries"] = models.RetryCounters()
        return update
