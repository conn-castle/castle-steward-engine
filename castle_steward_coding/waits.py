"""Human wait definitions (`ask_*` and `on_*`) for coding workflows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from castle_steward_coding import git_ops, github, models, prompts
from castle_steward_coding import markdown as md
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


class GitSummary(BaseModel):
    """Git and GitHub data fetched before a wait is built; wait builders make no live calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    commit_count: int = 0
    diff: github.DiffStats | None = None
    subjects: tuple[tuple[str, str], ...] = ()
    full_diff: github.DiffStats | None = None
    behind_base: tuple[int, tuple[tuple[str, str], ...]] = (0, ())


def _pr_subject(readiness: github.PrReadiness) -> waits.Link | None:
    label = (
        f"PR #{readiness.pr_number}: {readiness.title}"
        if readiness.title
        else f"PR #{readiness.pr_number}"
    )
    return md.http_link(readiness.url, label)


def _pr_meta(readiness: github.PrReadiness) -> tuple[str, ...]:
    short = git_ops.short_sha(readiness.head_sha)
    if readiness.head_branch:
        branch_pair = (
            f"{readiness.head_branch} → {readiness.base_branch}"
            if readiness.base_branch
            else readiness.head_branch
        )
        return (branch_pair, short) if short else (branch_pair,)
    return (short,) if short else ()


def _pr_links(attempt: models.PrAttempt) -> tuple[waits.Artifact, ...]:
    artifact = md.merge_gate_context(attempt.context_ref)
    return (artifact,) if artifact is not None else ()


def _pr_version(pr: models.PullRequest, readiness: github.PrReadiness) -> str:
    return f"pr#{pr.number}@attempt{len(pr.attempts)}:{readiness.head_sha}"


def _format_pr_comment(item: models.PrCommentStatus) -> str:
    loc = f", `{item.comment.location}`" if item.comment.location else ""
    suffix = f" — {item.reason}" if item.reason is not None else ""
    return f"- **{item.comment.id}** ({item.comment.author}{loc}){suffix}"


def _format_open_pr_comment(comment: github.PrComment) -> str:
    loc = f", `{comment.location}`" if comment.location else ""
    url = comment.url.strip()
    label = f"[{comment.id}]({url})" if url else f"**{comment.id}**"
    return f"- {label} ({comment.author}{loc})"


def _format_finding_detail(item: models.FindingStatus) -> str:
    suffix = ""
    if item.disposition is not None:
        suffix = f" — {item.disposition}" + (f": {item.reason}" if item.reason else "")
    return md.bullets([f"**`{item.id}`** {item.text}{suffix}"])


def _detail_section(
    label: str, lines: Sequence[str], *, count: int | None = None
) -> waits.DetailSection | None:
    if not lines:
        return None
    full_label = f"{label} ({count})" if count is not None else label
    return waits.DetailSection(label=full_label, body="\n".join(lines))


def _check_counts(readiness: github.PrReadiness) -> tuple[int, int, int, int]:
    passed = sum(1 for c in readiness.checks if c.status == "passed")
    pending = sum(1 for c in readiness.checks if c.status == "pending")
    failed = sum(1 for c in readiness.checks if c.status == "failed" and c.required)
    optional_failed = sum(1 for c in readiness.checks if c.status == "failed" and not c.required)
    return passed, pending, failed, optional_failed


def _check_stats(readiness: github.PrReadiness) -> list[waits.WaitStat]:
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


def _checks_detail(readiness: github.PrReadiness) -> waits.DetailSection | None:
    if readiness.checks:
        order = {"failed": 0, "pending": 1, "passed": 2}
        ordered = sorted(readiness.checks, key=lambda c: (not c.required, order[c.status]))
        lines = [
            f"- `{c.name}` — {c.detail or c.status}" + ("" if c.required else " (optional)")
            for c in ordered
        ]
        return _detail_section("Checks", lines, count=len(ordered))
    if readiness.reasons:
        return _detail_section("Readiness details", [f"- {r}" for r in readiness.reasons])
    return None


def _format_check_names(names: Sequence[str], *, limit: int = 3) -> str:
    shown = [f"`{name}`" for name in names[:limit]]
    if len(names) > limit:
        shown.append(f"{len(names) - limit} more")
    if len(shown) == 1:
        return shown[0]
    if len(shown) == 2:
        return f"{shown[0]} and {shown[1]}"
    return ", ".join(shown[:-1]) + f", and {shown[-1]}"


def _full_diff_meta(diff: github.DiffStats | None) -> tuple[str, ...]:
    if diff is None:
        return ()
    return (f"Full diff: {md.plural(diff.files, 'file')} (+{diff.added}/-{diff.deleted})",)


def _commits_detail(
    label: str,
    *,
    approved_at: str | None,
    head: str,
    total_count: int,
    diff: github.DiffStats | None,
    subjects: Sequence[tuple[str, str]],
) -> waits.DetailSection | None:
    if not subjects:
        return None
    lines: list[str] = []
    if approved_at:
        base_short, head_short = git_ops.short_sha(approved_at), git_ops.short_sha(head)
        lines.append(f"Approved at `{base_short}`, now `{head_short}`")
    elif diff is not None:
        lines.append(f"{md.plural(diff.files, 'file')} (`+{diff.added}/-{diff.deleted}`)")
    lines.extend(f"- `{sha}` — {subject}" for sha, subject in subjects)
    if total_count > len(subjects):
        lines.append(f"- … and {total_count - len(subjects)} more")
    return _detail_section(label, lines, count=total_count)


def _behind_base_info(
    readiness: github.PrReadiness,
    git: GitSummary,
) -> tuple[str | None, waits.DetailSection | None]:
    if not readiness.needs_update:
        return None, None
    total, commits = git.behind_base
    follow_up = (
        "If you approve, the Engine will update the branch, rerun CI, and merge once checks pass."
    )
    if commits and total > 2:
        lines = [f"- `{sha}` — {subject}" for sha, subject in commits]
        if total > len(commits):
            lines.append(f"- … and {total - len(commits)} more")
        summary = (
            f"**`{readiness.base_branch}` moved ahead by {md.plural(total, 'commit')}.** "
            f"{follow_up}"
        )
        return summary, _detail_section("Base commits", lines, count=total)
    if commits:
        heading = f"**`{readiness.base_branch}` moved ahead by {md.plural(total, 'commit')}**"
        bullets = "\n".join(f"- `{sha}` — {subject}" for sha, subject in commits)
        return f"{heading}\n{bullets}\n\n{follow_up}", None
    lead = (
        f"`{readiness.base_branch}` moved ahead by {md.plural(total, 'commit')}."
        if total > 0
        else f"`{readiness.base_branch}` has newer commits."
    )
    return f"**{lead}** {follow_up}", None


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
    base_short, head_short = git_ops.short_sha(rev.base_sha), git_ops.short_sha(rev.head_sha)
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
    details = tuple(
        d
        for d in (
            _detail_section(
                "Blocking findings",
                [_format_finding_detail(f) for f in blocking],
            ),
        )
        if d is not None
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
        details=details,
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


def human_code_review_diff_base(state: CodeState) -> str:
    """Return the base of the diff to review: the last reviewed head once commits follow it."""
    head = state.require_revision().head_sha
    full_base = state.revisions[0].base_sha
    last_review = state.human_code_reviews[-1] if state.human_code_reviews else None
    if last_review is None or last_review.head_sha in (head, full_base):
        return full_base
    return last_review.head_sha


def ask_human_code_review(state: CodeState, git: GitSummary) -> waits.CodeReviewWait:
    """Request planned pre-PR human code review of the current diff or follow-up delta."""
    rev = state.require_revision()
    head = rev.head_sha
    head_short = git_ops.short_sha(head)
    last_review = state.human_code_reviews[-1] if state.human_code_reviews else None
    full_base = state.revisions[0].base_sha
    no_new_commits = last_review is not None and head == last_review.head_sha
    diff_base = human_code_review_diff_base(state)
    has_delta = diff_base != full_base
    if last_review is None:
        question = "Review the code changes before opening a PR?"
    elif no_new_commits:
        question = "Re-review the code changes? (no new commits)"
    else:
        question = "Review the follow-up changes?"

    lines: list[str] = []
    count, diff = git.commit_count, git.diff
    if no_new_commits:
        lines.append("No new commits since your previous review.")
    elif diff is not None:
        scope = "since your previous review" if has_delta else "across the branch"
        lines.append(
            f"{md.plural(count, 'commit')} {scope} changed "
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
    if count:
        stats.append(waits.WaitStat(label=md.plural(count, "commit")))
    if disagreed:
        stats.append(waits.WaitStat(label=md.plural(len(disagreed), "disagreement"), tone="info"))
    if deferred:
        stats.append(waits.WaitStat(label=f"{len(deferred)} deferred"))
    if unresolved:
        stats.append(waits.WaitStat(label=f"{len(unresolved)} unresolved", tone="warning"))

    details = tuple(
        d
        for d in (
            _detail_section(
                "Unresolved findings",
                [_format_finding_detail(f) for f in unresolved],
                count=len(unresolved),
            ),
            _detail_section(
                "Disagreed findings",
                [_format_finding_detail(f) for f in disagreed],
                count=len(disagreed),
            ),
            _detail_section(
                "Deferred findings",
                [_format_finding_detail(f) for f in deferred],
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
        meta=(head_short, *_full_diff_meta(git.full_diff)),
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
        else f"at the {_format_timeout_duration(timeout_s)} wait limit"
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
                f"**Why it paused:** {_format_check_names(pending_names)} {verb} still running "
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
        context_parts.append(f"**Also blocking merge**\n{md.bullets(readiness.blockers)}")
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
        else f"Recheck PR status (wait up to {_format_timeout_duration(timeout_s)})"
    )
    subject = _pr_subject(readiness)
    checks_detail = _checks_detail(readiness)
    details = (checks_detail,) if checks_detail is not None else ()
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
        context="\n\n".join(context_parts),
        links=_pr_links(attempt),
        badge=waits.WaitBadge(
            label="CI Timeout" if timeout_s > 0 else "CI Pending",
            tone="warning",
        ),
        subject=subject,
        stats=tuple(_check_stats(readiness)),
        meta=_pr_meta(readiness),
        details=details,
        is_escalation=True,
        version=_pr_version(pr, readiness),
    )


def _blocked_bullets(
    state: ShipStateBase,
    readiness: github.PrReadiness,
    cause: models.RepairCause,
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
        bullets.append(f"{noun} {_format_check_names(failed_names)} failed{suffix}.")
    pending_names = [c.name for c in readiness.checks if c.status == "pending" and c.required]
    if pending_names:
        noun = "CI check" if len(pending_names) == 1 else "CI checks"
        verb = "is" if len(pending_names) == 1 else "are"
        bullets.append(f"{noun} {_format_check_names(pending_names)} {verb} still pending.")
    for blocker in readiness.blockers:
        bullets.append(blocker)
    open_req = state.open_required_pr_comments()
    if open_req:
        verb = "needs" if len(open_req) == 1 else "need"
        bullets.append(f"{md.plural(len(open_req), 'open review comment')} still {verb} a reply.")
    if cause.kind == "readiness_changed":
        covered = {github.pending_check_reason(name, "PENDING") for name in pending_names}
        for detail in cause.details:
            if detail not in bullets and detail not in covered:
                bullets.append(detail)
    return bullets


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


@dataclass(frozen=True, slots=True)
class _PrDecisionSpec:
    badge: waits.WaitBadge
    prompt: str
    stats: tuple[waits.WaitStat, ...]
    context: str
    options: tuple[waits.Option, ...]


def _blocked_pr_decision(
    state: ShipStateBase,
    attempt: models.PrAttempt,
    readiness: github.PrReadiness,
    cause: models.RepairCause,
    open_req: Sequence[github.PrComment],
) -> _PrDecisionSpec:
    badge = waits.WaitBadge(label="Blocked", tone="blocked")
    stats = _check_stats(readiness)
    if open_req:
        stats.append(waits.WaitStat(label=md.plural(len(open_req), "open comment"), tone="blocked"))
    bullets = _blocked_bullets(state, readiness, cause)
    verdict_reason = attempt.verdict.reason.strip() if attempt.verdict is not None else ""
    if not bullets and not verdict_reason:
        bullets.append(prompts.format_repair_cause(cause))
    context = "\n\n".join(_pause_reason_parts(bullets, verdict_reason))
    if readiness.eligible:
        options = (
            waits.Option(
                id=models.PrDecisionAction.MERGE,
                label="Approve & merge PR",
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
        )
    else:
        options = (
            waits.Option(
                id=models.PrDecisionAction.FIX,
                label="Send back to the coding agent (1 turn)",
                note=waits.NotePolicy.OPTIONAL,
            ),
            waits.Option(
                id=models.PrDecisionAction.WAIT,
                label="Recheck PR status",
                note=waits.NotePolicy.NONE,
            ),
            waits.Option(
                id=models.PrDecisionAction.STOP,
                label="Stop workflow",
                note=waits.NotePolicy.NONE,
            ),
        )
    return _PrDecisionSpec(
        badge=badge,
        prompt="How should the Engine proceed?",
        stats=tuple(stats),
        context=context,
        options=options,
    )


def _delta_since_approval(
    prior_approval: models.PrDecisionRecord | None, git: GitSummary
) -> list[str]:
    if prior_approval is None or git.commit_count <= 0:
        return []
    if git.diff is None:
        return [f"{md.plural(git.commit_count, 'new commit')} landed since approval."]
    return [
        f"{md.plural(git.commit_count, 'commit')} changed {md.plural(git.diff.files, 'file')} "
        f"since approval (`+{git.diff.added}/-{git.diff.deleted}`)."
    ]


def _approval_pr_decision(
    badge: waits.WaitBadge,
    stats: Sequence[waits.WaitStat],
    parts: Sequence[str],
    prior_approval: models.PrDecisionRecord | None,
) -> _PrDecisionSpec:
    return _PrDecisionSpec(
        badge=badge,
        prompt=(
            "Approve merging the updated PR?"
            if prior_approval is not None
            else "Approve merging this PR?"
        ),
        stats=tuple(stats),
        context="\n\n".join(parts),
        options=(
            waits.Option(
                id=models.PrDecisionAction.MERGE,
                label="Approve & merge PR",
                note=waits.NotePolicy.NONE,
            ),
            waits.Option(
                id=models.PrDecisionAction.FIX,
                label="Send back to the coding agent (1 turn)",
                note=waits.NotePolicy.REQUIRED,
            ),
            waits.Option(
                id=models.PrDecisionAction.STOP,
                label="Stop workflow",
                note=waits.NotePolicy.NONE,
            ),
        ),
    )


def _judgment_pr_decision(
    state: ShipStateBase,
    readiness: github.PrReadiness,
    reason: str,
    git: GitSummary,
    *,
    prior_approval: models.PrDecisionRecord | None,
    disagreed_comments: Sequence[models.PrCommentStatus],
    deferred_comments: Sequence[models.PrCommentStatus],
    disagreed_findings: Sequence[models.FindingStatus],
    deferred_findings: Sequence[models.FindingStatus],
) -> _PrDecisionSpec:
    total_disagreed = len(disagreed_comments) + len(disagreed_findings)
    total_deferred = len(deferred_comments) + len(deferred_findings)
    stats: list[waits.WaitStat] = []
    if total_disagreed:
        stats.append(waits.WaitStat(label=md.plural(total_disagreed, "disagreement"), tone="info"))
    if total_deferred:
        stats.append(waits.WaitStat(label=f"{total_deferred} deferred"))
    if git.commit_count:
        stats.append(waits.WaitStat(label=md.plural(git.commit_count, "commit")))
    bullets = _delta_since_approval(prior_approval, git)
    fixed_comments = len(state.pr_comments_by_disposition("fixed"))
    comment_bits: list[str] = []
    if fixed_comments:
        comment_bits.append(f"{fixed_comments} fixed")
    if disagreed_comments:
        comment_bits.append(f"**{len(disagreed_comments)} disagreed**")
    if deferred_comments:
        comment_bits.append(f"{len(deferred_comments)} deferred")
    if comment_bits:
        bullets.append(f"Review comments: {', '.join(comment_bits)}.")
    return _approval_pr_decision(
        waits.WaitBadge(label="Needs Judgment", tone="input"),
        stats or _check_stats(readiness),
        _pause_reason_parts(bullets, reason),
        prior_approval,
    )


def _ready_pr_decision(
    readiness: github.PrReadiness,
    reason: str,
    git: GitSummary,
    prior_approval: models.PrDecisionRecord | None,
) -> _PrDecisionSpec:
    stats = _check_stats(readiness)
    if git.commit_count:
        stats.append(waits.WaitStat(label=md.plural(git.commit_count, "commit")))
    return _approval_pr_decision(
        waits.WaitBadge(label="Ready to Merge", tone="ready"),
        stats,
        [*_delta_since_approval(prior_approval, git), reason],
        prior_approval,
    )


def ask_pr_decision(state: ShipStateBase, git: GitSummary) -> waits.QuestionsWait:
    """Human PR checkpoint: a Blocked escalation, Needs Judgment, or Ready to Merge approval."""
    pr = state.require_pr()
    attempt = pr.current
    readiness = state.require_readiness()
    cause = state.repair_cause()
    subject = _pr_subject(readiness)
    open_req = state.open_required_pr_comments()
    code_state = state if isinstance(state, CodeAndShipState) else None
    unresolved = code_state.unresolved_findings() if code_state is not None else ()
    deferred_findings = code_state.deferred_findings() if code_state is not None else ()
    disagreed_findings = code_state.disagreed_findings() if code_state is not None else ()
    deferred_comments = state.deferred_pr_comments()
    disagreed_comments = state.disagreed_pr_comments()

    prior_approval = state.prior_merge_approval(readiness)
    verdict = attempt.verdict
    if cause is not None:
        spec = _blocked_pr_decision(state, attempt, readiness, cause, open_req)
    else:
        assert verdict is not None
        if verdict.decision == "request_human_approval":
            spec = _judgment_pr_decision(
                state,
                readiness,
                verdict.reason,
                git,
                prior_approval=prior_approval,
                disagreed_comments=disagreed_comments,
                deferred_comments=deferred_comments,
                disagreed_findings=disagreed_findings,
                deferred_findings=deferred_findings,
            )
        else:
            spec = _ready_pr_decision(readiness, verdict.reason, git, prior_approval)
    behind_text, behind_detail = _behind_base_info(readiness, git)

    disagreement_lines = [
        *(_format_pr_comment(c) for c in disagreed_comments),
        *(_format_finding_detail(f) for f in disagreed_findings),
    ]
    deferred_lines = [
        *(_format_pr_comment(c) for c in deferred_comments),
        *(_format_finding_detail(f) for f in deferred_findings),
    ]
    commit_label = "Commits" if git.commit_count != 1 else "Commit"
    details = tuple(
        d
        for d in (
            _detail_section("Disagreements", disagreement_lines, count=len(disagreement_lines)),
            _detail_section("Deferred", deferred_lines, count=len(deferred_lines)),
            _detail_section(
                "Unresolved findings",
                [_format_finding_detail(f) for f in unresolved],
                count=len(unresolved),
            ),
            _detail_section(
                "Open comments" if len(open_req) != 1 else "Open comment",
                [_format_open_pr_comment(c) for c in open_req],
                count=len(open_req),
            ),
            behind_detail,
            _commits_detail(
                commit_label,
                approved_at=prior_approval.head_sha if prior_approval is not None else None,
                head=readiness.head_sha,
                total_count=git.commit_count,
                diff=git.diff,
                subjects=git.subjects,
            ),
            _checks_detail(readiness),
        )
        if d is not None
    )
    return waits.QuestionsWait(
        questions=(
            waits.Question(
                prompt=spec.prompt,
                allow_other=False,
                options=spec.options,
            ),
        ),
        context="\n\n".join(filter(None, (spec.context, behind_text))),
        links=_pr_links(attempt),
        badge=spec.badge,
        subject=subject,
        stats=spec.stats,
        meta=_pr_meta(readiness) + _full_diff_meta(git.full_diff),
        details=details,
        is_escalation=cause is not None,
        version=_pr_version(pr, readiness),
    )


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
                comment_keys=github.feedback_keys(state.pr_comments),
                cause=state.repair_cause(),
                action=action,
                instructions=answer.text,
            )
        ]
    }
    if action is not models.PrDecisionAction.STOP:
        update["retries"] = models.validated_replace(state.retries, readiness_checks=0)
    return update
