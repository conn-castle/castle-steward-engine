"""Pure human wait builders (`ask_*`) and reply handlers (`on_*`) for coding workflows.

Wait builders accept already-fetched Git/GitHub context models and perform no live I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from castle_steward_coding import markdown as md
from castle_steward_coding import models, tools
from castle_steward_coding.github import (
    DiffStats,
    PrComment,
    PrReadiness,
    feedback_keys,
    pending_check_reason,
)
from castle_steward_coding.state import (
    CodeAndShipState,
    CodeBaseStateUpdate,
    CodeState,
    CodeStateBase,
    CodeStateUpdate,
    ShipStateBase,
    ShipStateUpdate,
    replace_latest_revision,
)
from castle_steward_engine import waits

_CONTEXT_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True)


# --- Pre-fetched wait context models ---


class CommitDelta(BaseModel):
    """Pre-fetched commit count, optional diff summary, and recent subjects for a range."""

    model_config = _CONTEXT_MODEL_CONFIG

    count: StrictInt = Field(default=0, ge=0)
    diff: DiffStats | None = None
    subjects: tuple[tuple[str, str], ...] = ()


class BehindBaseCommits(BaseModel):
    """Pre-fetched base-branch commits ahead of the PR head."""

    model_config = _CONTEXT_MODEL_CONFIG

    total: StrictInt = Field(default=0, ge=0)
    commits: tuple[tuple[str, str], ...] = ()


class HumanCodeReviewContext(BaseModel):
    """Pre-fetched Git diff summary passed into `ask_human_code_review`."""

    model_config = _CONTEXT_MODEL_CONFIG

    delta: CommitDelta = Field(default_factory=CommitDelta)
    full_diff: DiffStats | None = None


class PrDecisionContext(BaseModel):
    """Pre-fetched Git and GitHub metadata passed into PR decision wait builders."""

    model_config = _CONTEXT_MODEL_CONFIG

    delta: CommitDelta = Field(default_factory=CommitDelta)
    full_diff: DiffStats | None = None
    behind_base: BehindBaseCommits | None = None


# --- Diff-scope selectors shared with stage fetchers ---


def human_code_review_diff_bases(state: CodeState) -> tuple[str, str, str]:
    """Return `(full_base, diff_base, head)` for the next pre-PR human code review."""
    head = state.require_revision().head_sha
    full_base = state.revisions[0].base_sha
    last_review = state.human_code_reviews[-1] if state.human_code_reviews else None
    no_new_commits = last_review is not None and head == last_review.head_sha
    diff_base = (
        last_review.head_sha
        if last_review is not None and not no_new_commits and last_review.head_sha != full_base
        else full_base
    )
    return full_base, diff_base, head


def pr_decision_delta_base(
    state: ShipStateBase, prior_approval: models.PrDecisionRecord | None
) -> str | None:
    """Return the fallback baseline SHA used for commit-delta display on PR decisions."""
    if prior_approval is not None:
        return prior_approval.head_sha
    if isinstance(state, CodeAndShipState) and state.revisions:
        return state.revisions[0].base_sha
    return None


# --- Shared pure wait presentation helpers ---

_OPT_MERGE = waits.Option(
    id=models.PrDecisionAction.MERGE,
    label="Approve & merge PR",
    note=waits.NotePolicy.NONE,
)
_OPT_RECHECK = waits.Option(
    id=models.PrDecisionAction.WAIT,
    label="Recheck PR status",
    note=waits.NotePolicy.NONE,
)
_OPT_STOP = waits.Option(
    id=models.PrDecisionAction.STOP,
    label="Stop workflow",
    note=waits.NotePolicy.NONE,
)


def _fix_option(note: waits.NotePolicy) -> waits.Option:
    return waits.Option(
        id=models.PrDecisionAction.FIX,
        label="Send back to the coding agent (1 turn)",
        note=note,
    )


def _pr_subject(readiness: PrReadiness) -> waits.Link | None:
    label = (
        f"PR #{readiness.pr_number}: {readiness.title}"
        if readiness.title
        else f"PR #{readiness.pr_number}"
    )
    return md.http_link(readiness.url, label)


def _pr_meta(readiness: PrReadiness) -> tuple[str, ...]:
    short = md.short_sha(readiness.head_sha)
    if readiness.head_branch:
        branch_pair = (
            f"{readiness.head_branch} → {readiness.base_branch}"
            if readiness.base_branch
            else readiness.head_branch
        )
        return (branch_pair, short) if short else (branch_pair,)
    return (short,) if short else ()


def _pr_links(attempt: models.PrAttempt) -> tuple[waits.Artifact, ...]:
    artifact = md.merge_gate_context_artifact(attempt.context_ref)
    return (artifact,) if artifact is not None else ()


def _pr_version(pr: models.PullRequest, readiness: PrReadiness) -> str:
    return f"pr#{pr.number}@attempt{len(pr.attempts)}:{readiness.head_sha}"


def _full_diff_meta(diff: DiffStats | None) -> tuple[str, ...]:
    if diff is None:
        return ()
    return (f"Full diff: {md.plural(diff.files, 'file')} (+{diff.added}/-{diff.deleted})",)


def _check_counts(readiness: PrReadiness) -> tuple[int, int, int, int]:
    passed = sum(1 for c in readiness.checks if c.status == "passed")
    pending = sum(1 for c in readiness.checks if c.status == "pending")
    failed = sum(1 for c in readiness.checks if c.status == "failed" and c.required)
    optional_failed = sum(1 for c in readiness.checks if c.status == "failed" and not c.required)
    return passed, pending, failed, optional_failed


def _check_stats(readiness: PrReadiness) -> list[waits.WaitStat]:
    passed, pending, failed, optional_failed = _check_counts(readiness)
    stats: list[waits.WaitStat] = []
    if passed:
        stats.append(waits.WaitStat(label=f"{passed} passed", tone="ok"))
    if failed:
        stats.append(waits.WaitStat(label=f"{failed} failed", tone="blocked"))
    if pending:
        stats.append(waits.WaitStat(label=f"{pending} pending", tone="warning"))
    if optional_failed:
        stats.append(waits.WaitStat(label=f"{optional_failed} optional failed"))
    return stats


def _checks_detail(readiness: PrReadiness) -> waits.DetailSection | None:
    if readiness.checks:
        order = {"failed": 0, "pending": 1, "passed": 2}
        ordered = sorted(readiness.checks, key=lambda c: (not c.required, order[c.status]))
        return md.bullet_section(
            "Checks", [md.format_check(c) for c in ordered], count=len(ordered)
        )
    if readiness.reasons:
        return md.bullet_section("Readiness details", readiness.reasons)
    return None


def _commits_detail(
    label: str,
    *,
    baseline: str | None,
    head: str,
    delta: CommitDelta,
    approved_baseline: bool = False,
) -> waits.DetailSection | None:
    if not delta.subjects:
        return None
    lines: list[str] = []
    if baseline and approved_baseline:
        lines.append(f"Approved at `{md.short_sha(baseline)}`, now `{md.short_sha(head)}`")
    elif delta.diff is not None:
        lines.append(
            f"{md.plural(delta.diff.files, 'file')} (`+{delta.diff.added}/-{delta.diff.deleted}`)"
        )
    lines.extend(md.format_commit_bullets(delta.subjects, total=delta.count))
    return md.detail_section(label, lines, count=delta.count)


def _behind_base_info(
    readiness: PrReadiness,
    behind_base: BehindBaseCommits | None,
) -> tuple[str | None, waits.DetailSection | None]:
    if not readiness.needs_update:
        return None, None
    total = behind_base.total if behind_base is not None else 0
    commits = behind_base.commits if behind_base is not None else ()
    follow_up = (
        "If you approve, the Engine will update the branch, rerun CI, and merge once checks pass."
    )
    if commits and total > 2:
        summary = (
            f"**`{readiness.base_branch}` moved ahead by {md.plural(total, 'commit')}.** "
            f"{follow_up}"
        )
        return summary, md.detail_section(
            "Base commits", md.format_commit_bullets(commits, total=total), count=total
        )
    if commits:
        heading = f"**`{readiness.base_branch}` moved ahead by {md.plural(total, 'commit')}**"
        commit_bullets = "\n".join(md.format_commit_bullets(commits, total=total))
        return f"{heading}\n{commit_bullets}\n\n{follow_up}", None
    lead = (
        f"`{readiness.base_branch}` moved ahead by {md.plural(total, 'commit')}."
        if total > 0
        else f"`{readiness.base_branch}` has newer commits."
    )
    return f"**{lead}** {follow_up}", None


def _pause_reason_parts(bullets: Sequence[str], reason: str) -> list[str]:
    clean_reason = reason.strip()
    parts: list[str] = []
    if bullets:
        parts.append("**Why it paused**\n" + md.bullets(bullets))
        if clean_reason and clean_reason not in bullets:
            parts.append(clean_reason)
    elif clean_reason:
        parts.append(f"**Why it paused**\n\n{clean_reason}")
    return parts


# --- Code stage waits ---


def ask_task_check(state: CodeStateBase) -> waits.QuestionsWait:
    """Pause when the pre-implementation task check flags a high-difficulty task."""
    check = state.task_check
    assert check is not None and check.summary is not None
    context = "\n\n".join(
        (
            f"**Task check concerns**\n\n{check.summary}",
            (
                "**Strongly recommended: stop this job and start over.** "
                "Overriding a flagged task risks building a bloated, tangled, or wrong "
                "implementation that is far harder to unwind afterward. Stopping now leaves the "
                "repository untouched so you can tighten or split the task and launch a clean job."
            ),
        )
    )
    meta: tuple[str, ...] = (
        (f"difficulty: {state.coordination.difficulty}", state.coordination.branch_name)
        if state.coordination is not None
        else ()
    )
    return waits.QuestionsWait(
        questions=(
            waits.Question(
                prompt=(
                    "The task check flagged concerns before implementation. "
                    "How should the Engine proceed?"
                ),
                allow_other=False,
                options=(
                    waits.Option(
                        id="stop",
                        label="Stop job and start over (strongly recommended)",
                        note=waits.NotePolicy.NONE,
                    ),
                    waits.Option(
                        id="proceed",
                        label="Override warning and proceed anyway",
                        note=waits.NotePolicy.NONE,
                    ),
                ),
            ),
        ),
        context=context,
        badge=waits.WaitBadge(label="Task Check", tone="warning"),
        meta=meta,
        is_escalation=True,
        version="task-check:1",
    )


def on_task_check(state: CodeStateBase, reply: waits.QuestionsReply) -> CodeBaseStateUpdate:
    """Record the human override for a flagged task check."""
    assert state.task_check is not None
    if reply.answers[0].choice == "proceed":
        return {"task_check": models.validated_replace(state.task_check, proceed=True)}
    return {}


def ask_code_review_stuck(state: CodeStateBase) -> waits.QuestionsWait:
    """Prompt the human when local code review hits its round limit."""
    rev = state.require_revision()
    max_rounds = rev.max_review_rounds or state.require_config().max_code_review_rounds
    base_short, head_short = md.short_sha(rev.base_sha), md.short_sha(rev.head_sha)
    blocking = state.blocking_findings()
    latest_reviews = state.code_reviews_for(state.revision, rev.head_sha)
    unapproved = [r.reviewer for r in latest_reviews if not r.approved]
    approved = [r.reviewer for r in latest_reviews if r.approved]
    reviewer_parts: list[str] = []
    if unapproved:
        reviewer_parts.append(", ".join(f"`{r}`" for r in unapproved))
    if approved:
        reviewer_parts.append(", ".join(f"`{r}`" for r in approved) + " approved")
    reviewer_note = f" ({'; '.join(reviewer_parts)})" if reviewer_parts else ""
    remain_verb = "remains" if len(blocking) == 1 else "remain"
    summary = (
        f"Local review reached its {max_rounds}-round limit. "
        f"**{md.plural(len(blocking), 'blocking finding')} {remain_verb}**{reviewer_note}."
        if blocking
        else (
            f"Local review reached its {max_rounds}-round limit "
            f"without full approval{reviewer_note}."
        )
    )
    blocking_section = md.bullet_section(
        "Blocking findings", [md.format_finding_detail(f) for f in blocking]
    )
    stats: list[waits.WaitStat] = []
    if blocking:
        stats.append(waits.WaitStat(label=f"{len(blocking)} blocking", tone="blocked"))
    stats.append(waits.WaitStat(label=f"{rev.review_rounds}/{max_rounds} rounds"))
    return waits.QuestionsWait(
        questions=(
            waits.Question(
                prompt="How should the Engine handle the remaining findings?",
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
        context=summary,
        badge=waits.WaitBadge(label="Blocked", tone="blocked"),
        stats=tuple(stats),
        meta=(f"{base_short}..{head_short}",),
        details=(blocking_section,) if blocking_section is not None else (),
        is_escalation=True,
        version=f"rev{state.revision}#{len(state.review_escalations) + 1}@{rev.head_sha}",
    )


def on_code_review_stuck(state: CodeStateBase, reply: waits.QuestionsReply) -> CodeBaseStateUpdate:
    """Update workflow state from the code-review escalation reply."""
    rev = state.require_revision()
    answer = reply.answers[0]
    assert answer.choice is not None
    action = models.ReviewEscalationAction(answer.choice)
    update: CodeBaseStateUpdate = {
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
        update.update(replace_latest_revision(state, review_rounds=0))
    return update


def ask_human_code_review(
    state: CodeState, context: HumanCodeReviewContext
) -> waits.CodeReviewWait:
    """Request planned pre-PR human code review of the current diff or follow-up delta."""
    rev = state.require_revision()
    full_base, diff_base, head = human_code_review_diff_bases(state)
    last_review = state.human_code_reviews[-1] if state.human_code_reviews else None
    no_new_commits = last_review is not None and head == last_review.head_sha
    has_delta = diff_base != full_base
    if last_review is None:
        question = "Review the code changes before opening a PR?"
    elif no_new_commits:
        question = "Re-review the code changes? (no new commits)"
    else:
        question = "Review the follow-up changes?"

    lines: list[str] = []
    if no_new_commits:
        lines.append("No new commits since your previous review.")
    elif context.delta.diff is not None:
        scope = "since your previous review" if has_delta else "across the branch"
        diff = context.delta.diff
        lines.append(
            f"{md.plural(context.delta.count, 'commit')} {scope} changed "
            f"{md.plural(diff.files, 'file')} (`+{diff.added}/-{diff.deleted}`)."
        )
    if last_review is not None and last_review.coder_summary is not None:
        lines.append(f"**Coder summary:** {last_review.coder_summary}")
    if (
        last_review is not None
        and not no_new_commits
        and last_review.reply.approved
        and rev.human_triage is not None
        and rev.human_triage.needs_human_review
    ):
        lines.append(f"**Why another look:** {rev.human_triage.reason}")

    unresolved = state.unresolved_findings()
    deferred = state.deferred_findings()
    disagreed = state.disagreed_findings()
    stats: list[waits.WaitStat] = []
    if context.delta.count:
        stats.append(waits.WaitStat(label=md.plural(context.delta.count, "commit")))
    if disagreed:
        stats.append(waits.WaitStat(label=md.plural(len(disagreed), "disagreement"), tone="info"))
    if deferred:
        stats.append(waits.WaitStat(label=f"{len(deferred)} deferred"))
    if unresolved:
        stats.append(waits.WaitStat(label=f"{len(unresolved)} unresolved", tone="warning"))

    details = tuple(
        d
        for d in (
            md.bullet_section(
                "Unresolved findings",
                [md.format_finding_detail(f) for f in unresolved],
                count=len(unresolved),
            ),
            md.bullet_section(
                "Disagreed findings",
                [md.format_finding_detail(f) for f in disagreed],
                count=len(disagreed),
            ),
            md.bullet_section(
                "Deferred findings",
                [md.format_finding_detail(f) for f in deferred],
                count=len(deferred),
            ),
        )
        if d is not None
    )
    return waits.CodeReviewWait(
        question=question,
        context="\n\n".join(lines) or None,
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
        badge=waits.WaitBadge(label="Code Review", tone="input"),
        stats=tuple(stats),
        meta=(md.short_sha(head), *_full_diff_meta(context.full_diff)),
        details=details,
        is_escalation=False,
        version=f"human-review:rev{state.revision}#{len(state.human_code_reviews) + 1}@{head}",
    )


def on_human_code_review(state: CodeState, reply: waits.CodeReviewReply) -> CodeStateUpdate:
    """Append the human code review reply to workflow state."""
    rev = state.require_revision()
    return {
        "human_code_reviews": (
            *state.human_code_reviews,
            models.HumanCodeReview(head_sha=rev.head_sha, reply=reply),
        )
    }


# --- Ship stage waits ---


def ask_ci_wait(state: ShipStateBase) -> waits.QuestionsWait:
    """Pause when readiness polling stops while PR checks are still pending."""
    pr = state.require_pr()
    attempt = pr.current
    readiness = state.require_readiness()
    timeout_s = state.require_config().readiness_timeout_seconds
    passed, _pending, _failed, _opt_failed = _check_counts(readiness)
    pending_names = [c.name for c in readiness.checks if c.status == "pending"]
    failed_names = [c.name for c in readiness.checks if c.status == "failed" and c.required]

    when_stopped = (
        "when the Engine paused (CI polling is disabled)"
        if timeout_s <= 0
        else f"at the {md.format_duration(timeout_s)} wait limit"
    )
    if pending_names:
        if len(pending_names) <= 2:
            tally = ""
            if failed_names:
                tally = (
                    f" ({md.plural(passed, 'other check')} passed, "
                    f"{md.plural(len(failed_names), 'check')} failed)"
                    if passed
                    else f" ({md.plural(len(failed_names), 'check')} failed)"
                )
            elif passed:
                tally = f" ({md.plural(passed, 'other check')} passed, 0 failed)"
            verb = "was" if len(pending_names) == 1 else "were"
            stopped = (
                f"**Why it paused:** {md.format_code_list(pending_names)} {verb} still running "
                f"{when_stopped}{tally}."
            )
        else:
            count_tally = (
                f" ({passed} passed, {len(failed_names)} failed)"
                if failed_names
                else (f" ({passed} passed, 0 failed)" if passed else "")
            )
            stopped = (
                f"**Why it paused:** {md.plural(len(pending_names), 'check')} were still running "
                f"{when_stopped}{count_tally}."
            )
    else:
        stopped = f"**Why it paused:** Checks were still pending {when_stopped}."

    context_parts = [stopped]
    if readiness.blockers:
        context_parts.append("**Also blocking merge**\n" + md.bullets(readiness.blockers))
    next_step = (
        "Your earlier merge approval is preserved — continuing will merge once checks pass "
        "(if no new feedback arrives)."
        if state.has_merge_approval_for_current_head()
        else "If you continue, the Engine will run the merge gate once checks settle."
    )
    context_parts.append(next_step)
    recheck_label = (
        "Recheck PR status"
        if timeout_s <= 0
        else f"Recheck PR status (wait up to {md.format_duration(timeout_s)})"
    )
    checks_detail = _checks_detail(readiness)
    return waits.QuestionsWait(
        questions=(
            waits.Question(
                prompt="Should the Engine keep waiting for CI?",
                allow_other=False,
                options=(
                    waits.Option(
                        id=models.PrDecisionAction.WAIT,
                        label=recheck_label,
                        note=waits.NotePolicy.NONE,
                    ),
                    _fix_option(waits.NotePolicy.OPTIONAL),
                    _OPT_STOP,
                ),
            ),
        ),
        context="\n\n".join(context_parts),
        links=_pr_links(attempt),
        badge=waits.WaitBadge(
            label="CI Timeout" if timeout_s > 0 else "CI Pending",
            tone="warning",
        ),
        subject=_pr_subject(readiness),
        stats=tuple(_check_stats(readiness)),
        meta=_pr_meta(readiness),
        details=(checks_detail,) if checks_detail is not None else (),
        is_escalation=True,
        version=_pr_version(pr, readiness),
    )


@dataclass(frozen=True, slots=True)
class _PrFeedback:
    open_required: tuple[PrComment, ...]
    deferred_comments: tuple[models.PrCommentStatus, ...]
    disagreed_comments: tuple[models.PrCommentStatus, ...]
    unresolved_findings: tuple[models.FindingStatus, ...]
    deferred_findings: tuple[models.FindingStatus, ...]
    disagreed_findings: tuple[models.FindingStatus, ...]


def _collect_pr_feedback(state: ShipStateBase) -> _PrFeedback:
    code_state = state if isinstance(state, CodeAndShipState) else None
    return _PrFeedback(
        open_required=state.open_required_pr_comments(),
        deferred_comments=state.deferred_pr_comments(),
        disagreed_comments=state.disagreed_pr_comments(),
        unresolved_findings=code_state.unresolved_findings() if code_state is not None else (),
        deferred_findings=code_state.deferred_findings() if code_state is not None else (),
        disagreed_findings=code_state.disagreed_findings() if code_state is not None else (),
    )


def _blocked_bullets(
    state: ShipStateBase,
    readiness: PrReadiness,
    cause: models.RepairCause,
    open_required: Sequence[PrComment],
) -> list[str]:
    bullets: list[str] = []
    failed_names = [c.name for c in readiness.checks if c.status == "failed" and c.required]
    if failed_names:
        suffix = (
            f" after {md.plural(state.pr_fix_rounds, 'automated repair attempt')}"
            if state.pr_fix_rounds > 0
            else ""
        )
        noun = "CI check" if len(failed_names) == 1 else "CI checks"
        bullets.append(f"{noun} {md.format_code_list(failed_names)} failed{suffix}.")
    pending_names = [c.name for c in readiness.checks if c.status == "pending" and c.required]
    if pending_names:
        noun = "CI check" if len(pending_names) == 1 else "CI checks"
        verb = "is" if len(pending_names) == 1 else "are"
        bullets.append(f"{noun} {md.format_code_list(pending_names)} {verb} still pending.")
    bullets.extend(readiness.blockers)
    if open_required:
        verb = "needs" if len(open_required) == 1 else "need"
        bullets.append(
            f"{md.plural(len(open_required), 'open review comment')} still {verb} a reply."
        )
    if cause.kind == "readiness_changed":
        covered = {pending_check_reason(name, "PENDING") for name in pending_names}
        for detail in cause.details:
            if detail not in bullets and detail not in covered:
                bullets.append(detail)
    return bullets


def _approval_delta_line(
    prior_approval: models.PrDecisionRecord | None, delta: CommitDelta
) -> str | None:
    if prior_approval is None or delta.count <= 0:
        return None
    if delta.diff is not None:
        return (
            f"{md.plural(delta.count, 'commit')} changed {md.plural(delta.diff.files, 'file')} "
            f"since approval (`+{delta.diff.added}/-{delta.diff.deleted}`)."
        )
    return f"{md.plural(delta.count, 'new commit')} landed since approval."


def _approval_prompt(prior_approval: models.PrDecisionRecord | None) -> str:
    return (
        "Approve merging the updated PR?"
        if prior_approval is not None
        else "Approve merging this PR?"
    )


def _pr_decision_wait(
    state: ShipStateBase,
    context: PrDecisionContext,
    *,
    feedback: _PrFeedback,
    prior_approval: models.PrDecisionRecord | None,
    badge: waits.WaitBadge,
    prompt: str,
    stats: Sequence[waits.WaitStat],
    body_parts: Sequence[str],
    options: tuple[waits.Option, ...],
    is_escalation: bool,
) -> waits.QuestionsWait:
    pr = state.require_pr()
    attempt = pr.current
    readiness = state.require_readiness()
    behind_text, behind_detail = _behind_base_info(readiness, context.behind_base)
    body = "\n\n".join((*body_parts, behind_text) if behind_text else body_parts)
    disagreement_items = [
        *(md.format_pr_comment_status(c) for c in feedback.disagreed_comments),
        *(md.format_finding_detail(f) for f in feedback.disagreed_findings),
    ]
    deferred_items = [
        *(md.format_pr_comment_status(c) for c in feedback.deferred_comments),
        *(md.format_finding_detail(f) for f in feedback.deferred_findings),
    ]
    commit_label = "Commits" if context.delta.count != 1 else "Commit"
    open_label = "Open comments" if len(feedback.open_required) != 1 else "Open comment"
    details = tuple(
        d
        for d in (
            md.bullet_section("Disagreements", disagreement_items, count=len(disagreement_items)),
            md.bullet_section("Deferred", deferred_items, count=len(deferred_items)),
            md.bullet_section(
                "Unresolved findings",
                [md.format_finding_detail(f) for f in feedback.unresolved_findings],
                count=len(feedback.unresolved_findings),
            ),
            md.bullet_section(
                open_label,
                [md.format_open_pr_comment(c) for c in feedback.open_required],
                count=len(feedback.open_required),
            ),
            behind_detail,
            _commits_detail(
                commit_label,
                baseline=pr_decision_delta_base(state, prior_approval),
                head=readiness.head_sha,
                delta=context.delta,
                approved_baseline=prior_approval is not None,
            ),
            _checks_detail(readiness),
        )
        if d is not None
    )
    return waits.QuestionsWait(
        questions=(waits.Question(prompt=prompt, allow_other=False, options=options),),
        context=body,
        links=_pr_links(attempt),
        badge=badge,
        subject=_pr_subject(readiness),
        stats=tuple(stats),
        meta=_pr_meta(readiness) + _full_diff_meta(context.full_diff),
        details=details,
        is_escalation=is_escalation,
        version=_pr_version(pr, readiness),
    )


def ask_pr_blocked(
    state: ShipStateBase,
    context: PrDecisionContext,
    *,
    cause: models.RepairCause,
) -> waits.QuestionsWait:
    """Build the escalated `Blocked` PR decision wait when a PR cannot merge unattended."""
    attempt = state.require_pr().current
    readiness = state.require_readiness()
    feedback = _collect_pr_feedback(state)
    stats = _check_stats(readiness)
    if feedback.open_required:
        stats.append(
            waits.WaitStat(
                label=md.plural(len(feedback.open_required), "open comment"), tone="blocked"
            )
        )
    bullets = _blocked_bullets(state, readiness, cause, feedback.open_required)
    verdict_reason = attempt.verdict.reason.strip() if attempt.verdict is not None else ""
    if not bullets and not verdict_reason:
        bullets.append(md.format_repair_cause(cause))
    options = (
        (_OPT_MERGE, _fix_option(waits.NotePolicy.OPTIONAL), _OPT_STOP)
        if readiness.eligible
        else (_fix_option(waits.NotePolicy.OPTIONAL), _OPT_RECHECK, _OPT_STOP)
    )
    return _pr_decision_wait(
        state,
        context,
        feedback=feedback,
        prior_approval=state.prior_merge_approval(readiness),
        badge=waits.WaitBadge(label="Blocked", tone="blocked"),
        prompt="How should the Engine proceed?",
        stats=stats,
        body_parts=_pause_reason_parts(bullets, verdict_reason),
        options=options,
        is_escalation=True,
    )


def ask_pr_judgment(
    state: ShipStateBase,
    context: PrDecisionContext,
    *,
    verdict: tools.MergeGateDecision,
) -> waits.QuestionsWait:
    """Build the planned `Needs Judgment` PR decision wait when the gate asks for human review."""
    readiness = state.require_readiness()
    feedback = _collect_pr_feedback(state)
    prior_approval = state.prior_merge_approval(readiness)
    total_disagreed = len(feedback.disagreed_comments) + len(feedback.disagreed_findings)
    total_deferred = len(feedback.deferred_comments) + len(feedback.deferred_findings)
    stats: list[waits.WaitStat] = []
    if total_disagreed:
        stats.append(waits.WaitStat(label=md.plural(total_disagreed, "disagreement"), tone="info"))
    if total_deferred:
        stats.append(waits.WaitStat(label=f"{total_deferred} deferred"))
    if context.delta.count:
        stats.append(waits.WaitStat(label=md.plural(context.delta.count, "commit")))
    if not stats:
        stats = _check_stats(readiness)

    delta_line = _approval_delta_line(prior_approval, context.delta)
    bullets = [delta_line] if delta_line else []
    fixed_comments = len(state.pr_comments_by_disposition("fixed"))
    comment_bits: list[str] = []
    if fixed_comments:
        comment_bits.append(f"{fixed_comments} fixed")
    if feedback.disagreed_comments:
        comment_bits.append(f"**{len(feedback.disagreed_comments)} disagreed**")
    if feedback.deferred_comments:
        comment_bits.append(f"{len(feedback.deferred_comments)} deferred")
    if comment_bits:
        bullets.append(f"Review comments: {', '.join(comment_bits)}.")
    return _pr_decision_wait(
        state,
        context,
        feedback=feedback,
        prior_approval=prior_approval,
        badge=waits.WaitBadge(label="Needs Judgment", tone="input"),
        prompt=_approval_prompt(prior_approval),
        stats=stats,
        body_parts=_pause_reason_parts(bullets, verdict.reason),
        options=(_OPT_MERGE, _fix_option(waits.NotePolicy.REQUIRED), _OPT_STOP),
        is_escalation=False,
    )


def ask_pr_merge_approval(
    state: ShipStateBase,
    context: PrDecisionContext,
    *,
    verdict: tools.MergeGateDecision,
) -> waits.QuestionsWait:
    """Build the planned `Ready to Merge` PR decision wait for final human approval."""
    readiness = state.require_readiness()
    prior_approval = state.prior_merge_approval(readiness)
    stats = _check_stats(readiness)
    if context.delta.count:
        stats.append(waits.WaitStat(label=md.plural(context.delta.count, "commit")))

    parts: list[str] = []
    if delta_line := _approval_delta_line(prior_approval, context.delta):
        parts.append(delta_line)
    parts.append(verdict.reason)
    return _pr_decision_wait(
        state,
        context,
        feedback=_collect_pr_feedback(state),
        prior_approval=prior_approval,
        badge=waits.WaitBadge(label="Ready to Merge", tone="ready"),
        prompt=_approval_prompt(prior_approval),
        stats=stats,
        body_parts=parts,
        options=(_OPT_MERGE, _fix_option(waits.NotePolicy.REQUIRED), _OPT_STOP),
        is_escalation=False,
    )


def ask_pr_decision(state: ShipStateBase, context: PrDecisionContext) -> waits.QuestionsWait:
    """Dispatch the PR decision wait to its blocked, judgment, or merge-approval builder."""
    if (cause := state.repair_cause()) is not None:
        return ask_pr_blocked(state, context, cause=cause)
    verdict = state.require_pr().current.verdict
    assert verdict is not None
    if verdict.decision == "request_human_approval":
        return ask_pr_judgment(state, context, verdict=verdict)
    return ask_pr_merge_approval(state, context, verdict=verdict)


def on_pr_decision(state: ShipStateBase, reply: waits.QuestionsReply) -> ShipStateUpdate:
    """Record the human PR decision and the exact snapshot it certified."""
    readiness = state.require_readiness()
    answer = reply.answers[0]
    assert answer.choice is not None
    action = models.PrDecisionAction(answer.choice)
    update: ShipStateUpdate = {
        "pr_decisions": [
            models.PrDecisionRecord(
                revision=state.revision,
                head_sha=readiness.head_sha,
                target=readiness.target,
                fix_round=state.pr_fix_rounds,
                comment_keys=feedback_keys(state.pr_comments),
                cause=state.repair_cause(),
                action=action,
                instructions=answer.text,
            )
        ]
    }
    if action is not models.PrDecisionAction.STOP:
        update["retries"] = models.validated_replace(state.retries, readiness_checks=0)
    return update
