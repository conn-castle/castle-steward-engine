"""Human wait definitions (`ask_*` and `on_*`) for coding workflows."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import AnyHttpUrl

from castle_steward_coding import git_ops, github, models, prompts
from castle_steward_coding.roles import setup_of
from castle_steward_engine import waits

logger = logging.getLogger(__name__)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if abs(count) == 1 else 's'}"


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


def _pr_subject(readiness: github.PrReadiness) -> waits.Link | None:
    url = readiness.url.strip()
    if not url.startswith(("http://", "https://")):
        return None
    label = (
        f"PR #{readiness.pr_number}: {readiness.title}"
        if readiness.title
        else f"PR #{readiness.pr_number}"
    )
    return waits.Link(url=AnyHttpUrl(url), label=label)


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
    if attempt.context_ref is None:
        return ()
    return (
        waits.Artifact(
            name=Path(attempt.context_ref).name,
            label="Merge gate context",
        ),
    )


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
    body = f"**`{item.id}`** {item.text}{suffix}"
    lines = body.splitlines()
    if len(lines) <= 1:
        return f"- {body}"
    return "- " + "\n  ".join(lines)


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


def _prior_merge_approval(
    state: models.ShipStateBase,
    pr: models.PullRequest,
    readiness: github.PrReadiness,
) -> models.PrDecisionRecord | None:
    """Return the latest MERGE approval on this target only if newer coder commits landed since."""
    last = next(
        (d for d in reversed(state.pr_decisions) if d.action is not models.PrDecisionAction.WAIT),
        None,
    )
    if (
        last is None
        or last.action is not models.PrDecisionAction.MERGE
        or last.revision != state.revision
        or last.target != readiness.target
        or pr.covers_commit(last.head_sha)
    ):
        return None
    return last


def _diff_stats(
    state: models.WorkflowState, base: str, head: str, *, merge_base: bool = False
) -> github.DiffStats | None:
    if not head:
        return None
    counts = git_ops.merge_base_diff_counts if merge_base else git_ops.diff_counts
    try:
        return github.DiffStats.from_counts(counts(state.workdir, base, head))
    except git_ops.GitError as exc:
        logger.warning("Could not compute diff %s..%s: %s", base[:12], head[:12], exc)
        return None


def _full_diff_meta(diff: github.DiffStats | None) -> tuple[str, ...]:
    if diff is None:
        return ()
    return (f"Full diff: {_plural(diff.files, 'file')} (+{diff.added}/-{diff.deleted})",)


def _commit_delta(
    state: models.WorkflowState,
    baseline: str | None,
    head: str,
    *,
    pr_bases: Sequence[str] | None = None,
    exclude_shas: Sequence[str] = (),
    use_merge_base_diff: bool = False,
) -> tuple[int, github.DiffStats | None, tuple[tuple[str, str], ...]]:
    if not head:
        return 0, None, ()
    try:
        bases = pr_bases or ()
        merge_base = use_merge_base_diff and bool(bases)
        base = bases[0] if merge_base else baseline
        if not base or base == head:
            return 0, None, ()
        has_merges = (
            pr_bases is not None
            and not merge_base
            and git_ops.has_merges(state.workdir, base, head)
        )
        if has_merges and not bases:
            logger.warning(
                "Skipping commit delta %s..%s: merges present but no base ref exists locally",
                base[:12],
                head[:12],
            )
            return 0, None, ()
        count, subjects = git_ops.list_commits(
            state.workdir,
            base,
            head,
            exclude_refs=set(bases) - {base},
            exclude_shas=exclude_shas,
        )
        if count <= 0:
            return 0, None, ()
        diff = None if has_merges else _diff_stats(state, base, head, merge_base=merge_base)
        return count, diff, subjects
    except git_ops.GitError as exc:
        ref = baseline or head
        logger.warning("Could not compute commit delta %s..%s: %s", ref[:12], head[:12], exc)
        return 0, None, ()


def _commits_detail(
    label: str,
    *,
    baseline: str | None,
    head: str,
    total_count: int,
    diff: github.DiffStats | None,
    subjects: Sequence[tuple[str, str]],
    approved_baseline: bool = False,
) -> waits.DetailSection | None:
    if not subjects:
        return None
    lines: list[str] = []
    if baseline and approved_baseline:
        base_short, head_short = git_ops.short_sha(baseline), git_ops.short_sha(head)
        lines.append(f"Approved at `{base_short}`, now `{head_short}`")
    elif diff is not None:
        lines.append(f"{_plural(diff.files, 'file')} (`+{diff.added}/-{diff.deleted}`)")
    lines.extend(f"- `{sha}` — {subject}" for sha, subject in subjects)
    if total_count > len(subjects):
        lines.append(f"- … and {total_count - len(subjects)} more")
    return _detail_section(label, lines, count=total_count)


def _behind_base_info(
    state: models.ShipStateBase,
    readiness: github.PrReadiness,
) -> tuple[str | None, waits.DetailSection | None]:
    if not readiness.needs_update:
        return None, None
    total, commits = github.newer_base_commits(
        state.workdir, readiness.head_sha, readiness.base_branch
    )
    follow_up = (
        "If you approve, the Engine will update the branch, rerun CI, and merge once checks pass."
    )
    if commits and total > 2:
        lines = [f"- `{sha}` — {subject}" for sha, subject in commits]
        if total > len(commits):
            lines.append(f"- … and {total - len(commits)} more")
        summary = (
            f"**`{readiness.base_branch}` moved ahead by {_plural(total, 'commit')}.** {follow_up}"
        )
        return summary, _detail_section("Base commits", lines, count=total)
    if commits:
        heading = f"**`{readiness.base_branch}` moved ahead by {_plural(total, 'commit')}**"
        bullets = "\n".join(f"- `{sha}` — {subject}" for sha, subject in commits)
        return f"{heading}\n{bullets}\n\n{follow_up}", None
    lead = (
        f"`{readiness.base_branch}` moved ahead by {_plural(total, 'commit')}."
        if total > 0
        else f"`{readiness.base_branch}` has newer commits."
    )
    return f"**{lead}** {follow_up}", None


def _fixed_pr_comment_count(state: models.ShipStateBase) -> int:
    latest = {r.comment.id: r for r in state.pr_comment_responses}
    return sum(1 for r in latest.values() if r.disposition == "fixed")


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


def ask_task_check(state: models.CodeStateBase) -> waits.QuestionsWait:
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


def on_task_check(state: models.CodeStateBase, reply: waits.QuestionsReply) -> dict[str, Any]:
    """Record the human override for a flagged task check."""
    assert state.task_check is not None
    if reply.answers[0].choice == "proceed":
        return {"task_check": models.validated_replace(state.task_check, proceed=True)}
    return {}


def ask_code_review_stuck(state: models.WorkflowState) -> waits.QuestionsWait:
    """Prompt the human when local code review hits its round limit."""
    rev = state.current_revision
    assert rev is not None and state.setup is not None
    max_rounds = rev.max_review_rounds or state.setup.config.max_code_review_rounds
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
        f"**{_plural(len(blocking), 'blocking finding')} {remain_verb}**{reviewer_note}."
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
    head_short = git_ops.short_sha(head)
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
        question = "Review the code changes before opening a PR?"
    elif no_new_commits:
        question = "Re-review the code changes? (no new commits)"
    else:
        question = "Review the follow-up changes?"

    lines: list[str] = []
    count, diff, _ = _commit_delta(state, diff_base, head)
    full_diff = _diff_stats(state, full_base, head) if has_delta else diff
    if no_new_commits:
        lines.append("No new commits since your previous review.")
    elif diff is not None:
        scope = "since your previous review" if has_delta else "across the branch"
        lines.append(
            f"{_plural(count, 'commit')} {scope} changed "
            f"{_plural(diff.files, 'file')} (`+{diff.added}/-{diff.deleted}`)."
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
        stats.append(waits.WaitStat(label=_plural(count, "commit")))
    if disagreed:
        stats.append(waits.WaitStat(label=_plural(len(disagreed), "disagreement"), tone="info"))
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
        meta=(head_short, *_full_diff_meta(full_diff)),
        details=details,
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


def ask_ci_wait(state: models.ShipStateBase) -> waits.QuestionsWait:
    """Pause when readiness polling stops while PR checks are still pending."""
    pr, attempt, readiness = _require_pr_readiness(state)
    timeout_s = setup_of(state).config.readiness_timeout_seconds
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
                    f" ({_plural(passed, 'other check')} passed, "
                    f"{_plural(len(failed_names), 'check')} failed)"
                    if passed
                    else f" ({_plural(len(failed_names), 'check')} failed)"
                )
            elif passed:
                tally = f" ({_plural(passed, 'other check')} passed, 0 failed)"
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
                f"**Why it paused:** {_plural(len(pending_names), 'check')} were still running "
                f"{when_stopped}{count_tally}."
            )
    else:
        stopped = f"**Why it paused:** Checks were still pending {when_stopped}."

    context_parts = [stopped]
    if readiness.blockers:
        blocker_lines = "\n".join(f"- {b}" for b in readiness.blockers)
        context_parts.append(f"**Also blocking merge**\n{blocker_lines}")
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
    state: models.ShipStateBase,
    readiness: github.PrReadiness,
    cause: models.RepairCause,
) -> list[str]:
    bullets: list[str] = []
    failed_names = [c.name for c in readiness.checks if c.status == "failed" and c.required]
    if failed_names:
        suffix = (
            f" after {_plural(state.pr_fix_rounds, 'automated repair attempt')}"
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
        bullets.append(f"{_plural(len(open_req), 'open review comment')} still {verb} a reply.")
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
        parts.append("**Why it paused**\n" + "\n".join(f"- {b}" for b in bullets))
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
    behind_detail: waits.DetailSection | None = None


def _blocked_pr_decision(
    state: models.ShipStateBase,
    attempt: models.PrAttempt,
    readiness: github.PrReadiness,
    cause: models.RepairCause,
    open_req: Sequence[github.PrComment],
) -> _PrDecisionSpec:
    badge = waits.WaitBadge(label="Blocked", tone="blocked")
    stats = _check_stats(readiness)
    if open_req:
        stats.append(waits.WaitStat(label=_plural(len(open_req), "open comment"), tone="blocked"))
    bullets = _blocked_bullets(state, readiness, cause)
    verdict_reason = attempt.verdict.reason.strip() if attempt.verdict is not None else ""
    if not bullets and not verdict_reason:
        bullets.append(prompts.format_repair_cause(cause))
    parts = _pause_reason_parts(bullets, verdict_reason)
    behind_detail: waits.DetailSection | None = None
    if readiness.eligible:
        behind_text, behind_detail = _behind_base_info(state, readiness)
        if behind_text:
            parts.append(behind_text)
    context = "\n\n".join(parts)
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
        behind_detail=behind_detail,
    )


def _planned_pr_stats(
    readiness: github.PrReadiness,
    *,
    needs_judgment: bool,
    commit_count: int,
    total_disagreed: int,
    total_deferred: int,
) -> list[waits.WaitStat]:
    stats: list[waits.WaitStat] = []
    if needs_judgment:
        if total_disagreed:
            stats.append(
                waits.WaitStat(label=_plural(total_disagreed, "disagreement"), tone="info")
            )
        if total_deferred:
            stats.append(waits.WaitStat(label=f"{total_deferred} deferred"))
        if commit_count:
            stats.append(waits.WaitStat(label=_plural(commit_count, "commit")))
        if not stats:
            stats.extend(_check_stats(readiness))
        return stats
    stats.extend(_check_stats(readiness))
    if commit_count:
        stats.append(waits.WaitStat(label=_plural(commit_count, "commit")))
    return stats


def _planned_pr_decision(
    state: models.ShipStateBase,
    attempt: models.PrAttempt,
    readiness: github.PrReadiness,
    *,
    prior_approval: models.PrDecisionRecord | None,
    commit_count: int,
    diff: github.DiffStats | None,
    disagreed_comments: Sequence[models.PrCommentStatus],
    deferred_comments: Sequence[models.PrCommentStatus],
    disagreed_findings: Sequence[models.FindingStatus],
    deferred_findings: Sequence[models.FindingStatus],
) -> _PrDecisionSpec:
    verdict = attempt.verdict
    assert verdict is not None
    needs_judgment = verdict.decision == "request_human_approval"
    badge = (
        waits.WaitBadge(label="Needs Judgment", tone="input")
        if needs_judgment
        else waits.WaitBadge(label="Ready to Merge", tone="ready")
    )
    prompt = (
        "Approve merging the updated PR?"
        if prior_approval is not None
        else "Approve merging this PR?"
    )
    stats = _planned_pr_stats(
        readiness,
        needs_judgment=needs_judgment,
        commit_count=commit_count,
        total_disagreed=len(disagreed_comments) + len(disagreed_findings),
        total_deferred=len(deferred_comments) + len(deferred_findings),
    )

    fixed_comments = _fixed_pr_comment_count(state)
    delta_line: str | None = None
    if prior_approval is not None and commit_count > 0:
        if diff is not None:
            delta_line = (
                f"{_plural(commit_count, 'commit')} changed {_plural(diff.files, 'file')} "
                f"since approval (`+{diff.added}/-{diff.deleted}`)."
            )
        else:
            delta_line = f"{_plural(commit_count, 'new commit')} landed since approval."
    parts: list[str] = []
    if needs_judgment:
        bullets = [delta_line] if delta_line else []
        comment_bits: list[str] = []
        if fixed_comments:
            comment_bits.append(f"{fixed_comments} fixed")
        if disagreed_comments:
            comment_bits.append(f"**{len(disagreed_comments)} disagreed**")
        if deferred_comments:
            comment_bits.append(f"{len(deferred_comments)} deferred")
        if comment_bits:
            bullets.append(f"Review comments: {', '.join(comment_bits)}.")
        parts.extend(_pause_reason_parts(bullets, verdict.reason))
    else:
        if delta_line:
            parts.append(delta_line)
        parts.append(verdict.reason)
    behind_text, behind_detail = _behind_base_info(state, readiness)
    if behind_text:
        parts.append(behind_text)
    options = (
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
    )
    return _PrDecisionSpec(
        badge=badge,
        prompt=prompt,
        stats=tuple(stats),
        context="\n\n".join(parts),
        options=options,
        behind_detail=behind_detail,
    )


def ask_pr_decision(state: models.ShipStateBase) -> waits.QuestionsWait:
    """Unified human PR checkpoint covering both planned merge approval and stuck escalations."""
    pr, attempt, readiness = _require_pr_readiness(state)
    cause = state.repair_cause()
    subject = _pr_subject(readiness)
    open_req = state.open_required_pr_comments()
    unresolved = state.unresolved_findings()
    deferred_findings = state.deferred_findings()
    disagreed_findings = state.disagreed_findings()
    deferred_comments = state.deferred_pr_comments()
    disagreed_comments = state.disagreed_pr_comments()

    prior_approval = _prior_merge_approval(state, pr, readiness)
    fallback_base = (
        state.revisions[0].base_sha
        if isinstance(state, models.CodeAndShipState) and state.revisions
        else None
    )
    delta_base = prior_approval.head_sha if prior_approval is not None else fallback_base
    bases = tuple(github.pr_base_commits(state.workdir, readiness, pr.updates))
    commit_count, diff, subjects = _commit_delta(
        state,
        delta_base,
        readiness.head_sha,
        pr_bases=bases,
        exclude_shas=tuple(u.head for u in pr.updates),
        use_merge_base_diff=prior_approval is None,
    )

    full_diff = diff
    if prior_approval is not None:
        full_diff = (
            _diff_stats(state, bases[0], readiness.head_sha, merge_base=True) if bases else None
        )

    if cause is not None:
        spec = _blocked_pr_decision(state, attempt, readiness, cause, open_req)
    else:
        spec = _planned_pr_decision(
            state,
            attempt,
            readiness,
            prior_approval=prior_approval,
            commit_count=commit_count,
            diff=diff,
            disagreed_comments=disagreed_comments,
            deferred_comments=deferred_comments,
            disagreed_findings=disagreed_findings,
            deferred_findings=deferred_findings,
        )

    disagreement_lines = [
        *(_format_pr_comment(c) for c in disagreed_comments),
        *(_format_finding_detail(f) for f in disagreed_findings),
    ]
    deferred_lines = [
        *(_format_pr_comment(c) for c in deferred_comments),
        *(_format_finding_detail(f) for f in deferred_findings),
    ]
    commit_label = "Commits" if commit_count != 1 else "Commit"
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
            spec.behind_detail,
            _commits_detail(
                commit_label,
                baseline=delta_base,
                head=readiness.head_sha,
                total_count=commit_count,
                diff=diff,
                subjects=subjects,
                approved_baseline=prior_approval is not None,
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
        context=spec.context,
        links=_pr_links(attempt),
        badge=spec.badge,
        subject=subject,
        stats=spec.stats,
        meta=_pr_meta(readiness) + _full_diff_meta(full_diff),
        details=details,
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
    if action in (models.PrDecisionAction.MERGE, models.PrDecisionAction.WAIT):
        update["retries"] = models.validated_replace(state.retries, readiness_checks=0)
    elif action is models.PrDecisionAction.FIX:
        update["retries"] = models.RetryCounters(
            auto_resolutions=max(cfg.max_auto_resolutions - 1, 0),
            readiness_checks=0,
        )
    return update
