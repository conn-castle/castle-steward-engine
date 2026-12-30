"""Human wait definitions (`ask_*` and `on_*`) for coding workflows."""

from __future__ import annotations

import re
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

    pr_base: str | None = None
    review_delta: waits.CommitDiff | None = None
    review_conflicts: bool = False
    commit_count: int = 0
    diff: github.DiffStats | None = None
    subjects: tuple[tuple[str, str], ...] = ()
    full_diff: github.DiffStats | None = None
    behind_base: tuple[int, tuple[tuple[str, str], ...]] = (0, ())


def _present[T](*items: T | None) -> tuple[T, ...]:
    return tuple(item for item in items if item is not None)


def _option(
    option_id: str, label: str, note: waits.NotePolicy = waits.NotePolicy.NONE
) -> waits.Option:
    return waits.Option(id=option_id, label=label, note=note)


def _question(prompt: str, *options: waits.Option) -> tuple[waits.Question]:
    return (waits.Question(prompt=prompt, allow_other=False, options=options),)


_MERGE = _option(models.PrDecisionAction.MERGE, "Approve & merge PR")
_STOP = _option(models.PrDecisionAction.STOP, "Stop workflow")
_ADMIN_MERGE_LABEL = "Admin merge (bypass branch protection)"
_RECHECK = _option(models.PrDecisionAction.WAIT, "Recheck PR status")
_FIX = _option(
    models.PrDecisionAction.FIX, "Send back to the coding agent", waits.NotePolicy.OPTIONAL
)
_FIX_REQUIRED = _FIX.model_copy(update={"note": waits.NotePolicy.REQUIRED})


def _pr_subject(readiness: github.PrReadiness) -> waits.Link | None:
    label = f"PR #{readiness.pr_number}"
    if readiness.title:
        label += f": {readiness.title}"
    return md.http_link(readiness.url, label)


def _pr_meta(readiness: github.PrReadiness) -> tuple[str, ...]:
    branch = readiness.head_branch
    if branch and readiness.base_branch:
        branch += f" → {readiness.base_branch}"
    return tuple(filter(None, (branch, git_ops.short_sha(readiness.head_sha))))


def _pr_links(attempt: models.PrAttempt) -> tuple[waits.Artifact, ...]:
    return _present(md.merge_gate_context(attempt.context_ref))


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


def _format_stuck_finding(item: models.FindingStatus) -> str:
    if item.disposition is None:
        return _format_finding_detail(item)
    note = f": {item.reason}" if item.reason else ""
    return md.bullets(
        [f"**`{item.id}`** {item.text} — reopened (previously marked {item.disposition}{note})"]
    )


def _detail_section(
    label: str, lines: Sequence[str], *, count: int | None = None
) -> waits.DetailSection | None:
    if not lines:
        return None
    full_label = f"{label} ({count})" if count is not None else label
    return waits.DetailSection(label=full_label, body="\n".join(lines))


def _findings_section(
    label: str,
    findings: Sequence[models.FindingStatus],
    comments: Sequence[models.PrCommentStatus] = (),
) -> waits.DetailSection | None:
    lines = [*map(_format_pr_comment, comments), *map(_format_finding_detail, findings)]
    return _detail_section(label, lines, count=len(lines))


def _stat(
    count: int, label: str, tone: waits.WaitStatTone = "neutral", *, plural: bool = False
) -> waits.WaitStat | None:
    if not count:
        return None
    return waits.WaitStat(
        label=md.plural(count, label) if plural else f"{count} {label}", tone=tone
    )


def _check_stats(readiness: github.PrReadiness) -> tuple[waits.WaitStat, ...]:
    checks = readiness.checks
    return _present(
        _stat(sum(c.status == "passed" for c in checks), "passed", "ok"),
        _stat(sum(c.status == "failed" and c.required for c in checks), "failed", "blocked"),
        _stat(sum(c.status == "pending" for c in checks), "pending", "warning"),
        _stat(sum(c.status == "failed" and not c.required for c in checks), "optional failed"),
    )


def _checks_detail(readiness: github.PrReadiness) -> waits.DetailSection | None:
    if readiness.checks:
        order = {"failed": 0, "pending": 1, "passed": 2}
        ordered = sorted(readiness.checks, key=lambda c: (not c.required, order[c.status]))
        lines = []
        for c in ordered:
            label = f"`{c.name}`"
            if link := md.http_link(c.url, c.name):
                target = re.sub(r"([()\\])", r"\\\1", str(link.url))
                label = f"[{label}]({target})"
            optional = "" if c.required else " (optional)"
            lines.append(f"- {label} — {c.detail or c.status}{optional}")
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
    git: GitSummary, head: str, prior_approval: models.PrDecisionRecord | None
) -> waits.DetailSection | None:
    subjects, total_count, diff = git.subjects, git.commit_count, git.diff
    label = "Commit" if total_count == 1 else "Commits"
    approved_at = prior_approval.head_sha if prior_approval else None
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
        return md.plural(total // 3600, "hour")
    if total % 60 == 0:
        return md.plural(total // 60, "minute")
    return md.plural(total, "second")


def ask_task_check(state: CodeStateBase) -> waits.QuestionsWait:
    """Pause when the pre-implementation task check flags a high-difficulty task."""
    check = state.task_check
    assert check is not None and check.summary is not None
    context = (
        f"**Task check concerns**\n\n{check.summary}\n\n"
        "**Strongly recommended: stop this job and start over.** "
        "Overriding a flagged task risks building a bloated, tangled, or wrong "
        "implementation that is far harder to unwind afterward. Stopping now leaves the "
        "repository untouched so you can tighten or split the task and launch a clean job."
    )
    meta: tuple[str, ...] = (
        (f"difficulty: {state.coordination.difficulty}", state.coordination.branch_name)
        if state.coordination is not None
        else ()
    )
    return waits.QuestionsWait(
        questions=_question(
            "The task check flagged concerns before implementation. How should the Engine proceed?",
            _option("stop", "Stop job and start over (strongly recommended)"),
            _option("proceed", "Override warning and proceed anyway"),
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
    max_rounds = state.review_round_limit()
    base_short, head_short = git_ops.short_sha(rev.base_sha), git_ops.short_sha(rev.head_sha)
    blocking = state.blocking_findings()
    latest_reviews = state.code_reviews_for(state.revision, rev.head_sha)
    blocking_reviews = [r for r in latest_reviews if not r.approved]
    unapproved = [r.reviewer for r in blocking_reviews]
    approved = [r.reviewer for r in latest_reviews if r.approved]
    reviewer_parts: list[str] = []
    if unapproved:
        reviewer_parts.append(", ".join(f"`{r}`" for r in unapproved))
    if approved:
        reviewer_parts.append(", ".join(f"`{r}`" for r in approved) + " approved")
    reviewer_note = f" ({'; '.join(reviewer_parts)})" if reviewer_parts else ""
    remain_verb = "remains" if len(blocking) == 1 else "remain"
    round_counts = state.review_round_blocking_counts()
    trend_label = (
        "Blocking findings across all rounds"
        if len(round_counts) > rev.review_rounds
        else "Blocking findings by round"
    )
    trend = (
        f" {trend_label}: {' → '.join(map(str, round_counts))}." if len(round_counts) > 1 else ""
    )
    summary = (
        f"Local review reached its {max_rounds}-round limit. "
        f"**{md.plural(len(blocking), 'blocking finding')} {remain_verb}**{reviewer_note}.{trend}"
        if blocking
        else (
            f"Local review reached its {max_rounds}-round limit "
            f"without full approval{reviewer_note}.{trend}"
        )
    )
    feedback = (
        "**Latest reviewer feedback**\n"
        + md.bullets([f"`{r.reviewer}`: {r.summary}" for r in blocking_reviews])
        if blocking_reviews
        else None
    )
    context = "\n\n".join(filter(None, (summary, feedback)))
    action = models.ReviewEscalationAction
    return waits.QuestionsWait(
        questions=_question(
            "How should the Engine handle the remaining findings?",
            _option(action.RETRY, "Retry code review", waits.NotePolicy.OPTIONAL),
            _option(action.PROCEED, "Proceed with unresolved findings"),
            _option(
                action.PROCEED_WITH_INSTRUCTIONS,
                "Apply final instructions and proceed",
                waits.NotePolicy.REQUIRED,
            ),
            _option(action.ABORT, "Abort workflow"),
        ),
        context=context,
        badge=waits.WaitBadge(label="Blocked", tone="blocked"),
        stats=_present(
            _stat(len(blocking), "blocking", "blocked"),
            waits.WaitStat(label=f"{rev.review_rounds}/{max_rounds} rounds"),
        ),
        meta=(f"{base_short}..{head_short}",),
        details=_present(
            _detail_section("Blocking findings", list(map(_format_stuck_finding, blocking)))
        ),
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
        stats=_present(
            _stat(count, "commit", plural=True),
            _stat(len(disagreed), "disagreement", "info", plural=True),
            _stat(len(deferred), "deferred"),
            _stat(len(unresolved), "unresolved", "warning"),
        ),
        meta=(head_short, *_full_diff_meta(git.full_diff)),
        details=_present(
            _findings_section("Unresolved findings", unresolved),
            _findings_section("Disagreed findings", disagreed),
            _findings_section("Deferred findings", deferred),
        ),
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


def _failed_admin_merge(state: ShipStateBase, next_step: str) -> str | None:
    merge = state.failed_admin_merge()
    if merge is None:
        return None
    explanation = md.failed_admin_merge(merge.reasons, next_step)
    return f"**Why the Engine could not complete your admin merge**\n\n{explanation}"


def ask_ci_wait(state: ShipStateBase) -> waits.QuestionsWait:
    """Pause when readiness polling stops while PR checks are still pending."""
    pr = state.require_pr()
    attempt = pr.current
    readiness = state.require_readiness()
    timeout_s = state.require_config().readiness_timeout_seconds
    passed = sum(c.status == "passed" for c in readiness.checks)
    failed = sum(c.status == "failed" and c.required for c in readiness.checks)
    pending = [c.name for c in readiness.checks if c.status == "pending"]
    duration = _format_timeout_duration(timeout_s) if timeout_s > 0 else None
    when_stopped = (
        f"at the {duration} wait limit"
        if duration
        else "when the Engine paused (CI polling is disabled)"
    )
    tally = ""
    if not pending:
        status = "Checks were still pending"
    elif len(pending) <= 2:
        verb = "was" if len(pending) == 1 else "were"
        status = f"{_format_check_names(pending)} {verb} still running"
        if passed or failed:
            other = f"{md.plural(passed, 'other check')} passed, " if passed else ""
            failures = md.plural(failed, "check") if failed else "0"
            tally = f" ({other}{failures} failed)"
    else:
        status = f"{len(pending)} checks were still running"
        if passed or failed:
            tally = f" ({passed} passed, {failed} failed)"
    stopped = f"**Why it paused:** {status} {when_stopped}{tally}."

    failed_admin = _failed_admin_merge(state, "Another admin merge needs a new confirmation.")
    context_parts = [failed_admin, stopped] if failed_admin else [stopped]
    if readiness.blockers:
        context_parts.append(f"**Also blocking merge**\n{md.bullets(readiness.blockers)}")
    next_step = (
        "Your earlier merge approval is preserved — continuing will merge once checks pass "
        "(if no new feedback arrives)."
        if state.has_merge_approval_for_current_head()
        else "If you continue, the Engine will run the merge gate once checks settle."
    )
    context_parts.append(next_step)
    recheck = (
        _option(models.PrDecisionAction.WAIT, f"{_RECHECK.label} (wait up to {duration})")
        if duration
        else _RECHECK
    )
    return waits.QuestionsWait(
        questions=_question("Should the Engine keep waiting for CI?", recheck, _FIX, _STOP),
        context="\n\n".join(context_parts),
        links=_pr_links(attempt),
        badge=waits.WaitBadge(
            label="CI Timeout" if timeout_s > 0 else "CI Pending",
            tone="warning",
        ),
        subject=_pr_subject(readiness),
        stats=_check_stats(readiness),
        meta=_pr_meta(readiness),
        details=_present(_checks_detail(readiness)),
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
    bullets.extend(readiness.blockers)
    open_req = state.open_required_pr_comments()
    if open_req:
        verb = "needs" if len(open_req) == 1 else "need"
        bullets.append(f"{md.plural(len(open_req), 'open review comment')} still {verb} a reply.")
    # The card already explains a failed admin merge.
    if cause.kind == "readiness_changed" and (
        state.require_pr().current.merge != state.failed_admin_merge()
    ):
        # `detail` is GitHub's check state in lowercase words. Undo that to match the raw reason.
        covered = {
            github.pending_check_reason(c.name, (c.detail or c.status).upper().replace(" ", "_"))
            for c in readiness.checks
            if c.status == "pending" and c.required
        }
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


def _admin_merge_option(
    readiness: github.PrReadiness, open_req: Sequence[github.PrComment]
) -> waits.Option:
    skipped = list(readiness.reasons)
    if readiness.merge_state == "BEHIND":
        skipped.append(f"Branch is behind `{readiness.base_branch}`")
    if open_req:
        skipped.append(f"{md.plural(len(open_req), 'open review comment')} without a reply")
    return waits.Option(
        id=models.PrDecisionAction.ADMIN_MERGE,
        label=_ADMIN_MERGE_LABEL,
        note=waits.NotePolicy.NONE,
        confirm=(
            f"Merge PR #{readiness.pr_number} at `{git_ops.short_sha(readiness.head_sha)}` as a "
            f"repository admin. **This bypasses all branch protection on "
            f"`{readiness.base_branch}`, including any merge queue and rules GitHub doesn't name. "
            f"Known blockers:**\n\n{md.bullets(skipped)}"
        ),
    )


def _blocked_pr_decision(
    state: ShipStateBase,
    verdict_reason: str,
    readiness: github.PrReadiness,
    cause: models.RepairCause,
    open_req: Sequence[github.PrComment],
) -> _PrDecisionSpec:
    bullets = _blocked_bullets(state, readiness, cause)
    if not bullets and not verdict_reason:
        bullets.append(prompts.format_repair_cause(cause))
    parts = _pause_reason_parts(bullets, verdict_reason)
    admin = (_admin_merge_option(readiness, open_req),) if readiness.can_admin_merge else ()
    if not readiness.eligible:
        steps = []
        if readiness.blockers:
            steps.append("**Merge blocked:** clear the merge blockers listed above.")
        if readiness.pending or any(c.status == "pending" for c in readiness.checks):
            steps.append(
                "**Still pending:** wait for GitHub to finish its checks and merge status."
            )
        if any(c.status == "failed" and c.required for c in readiness.checks):
            steps.append("**Failed checks:** fix or rerun them until they pass.")
        parts.append(f"**Why a normal merge is blocked**\n{md.bullets(steps)}")
        parts.append(
            "Resolve this on GitHub, or merge the PR there yourself if GitHub allows it. "
            f"Then choose **{_RECHECK.label}**."
        )
    return _PrDecisionSpec(
        badge=waits.WaitBadge(label="Blocked", tone="blocked"),
        prompt="How should the Engine proceed?",
        stats=_present(
            *_check_stats(readiness), _stat(len(open_req), "open comment", "blocked", plural=True)
        ),
        context="\n\n".join(parts),
        options=(_MERGE, _FIX, _STOP) if readiness.eligible else (_FIX, _RECHECK, *admin, _STOP),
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
        options=(_MERGE, _FIX_REQUIRED, _STOP),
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
    stats = _present(
        _stat(total_disagreed, "disagreement", "info", plural=True),
        _stat(total_deferred, "deferred"),
        _stat(git.commit_count, "commit", plural=True),
    )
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
    return _approval_pr_decision(
        waits.WaitBadge(label="Ready to Merge", tone="ready"),
        _present(*_check_stats(readiness), _stat(git.commit_count, "commit", plural=True)),
        [*_delta_since_approval(prior_approval, git), reason],
        prior_approval,
    )


def ask_pr_decision(state: ShipStateBase, git: GitSummary) -> waits.QuestionsWait:
    """Human PR checkpoint: a Blocked escalation, Needs Judgment, or Ready to Merge approval."""
    pr = state.require_pr()
    attempt = pr.current
    readiness = state.require_readiness()
    cause = state.repair_cause()
    open_req = state.open_required_pr_comments()
    code_state = state if isinstance(state, CodeAndShipState) else None
    unresolved = code_state.unresolved_findings() if code_state is not None else ()
    deferred_findings = code_state.deferred_findings() if code_state is not None else ()
    disagreed_findings = code_state.disagreed_findings() if code_state is not None else ()
    deferred_comments = state.deferred_pr_comments()
    disagreed_comments = state.disagreed_pr_comments()

    head = readiness.head_sha
    full = (
        waits.CommitDiff(
            repo=state.workdir,
            base=git.pr_base,
            head=head,
            merge_base=True,
            label="Full Diff",
            review_base=code_state.revisions[0].base_sha
            if code_state and code_state.revisions
            else None,
        )
        if git.pr_base
        else None
    )

    delta = git.review_delta
    conflict_note = (
        f"{delta.label or 'The diff'} may show conflict markers "
        "on the removed side of conflicted files."
        if delta and git.review_conflicts
        else None
    )
    prior_approval = state.prior_merge_approval(readiness)
    verdict = state.effective_verdict()
    reason = verdict.reason.strip() if verdict else ""
    if readiness.eligible:
        next_step = f"To merge normally, choose **{_MERGE.label}**."
    elif readiness.can_admin_merge:
        next_step = f"To try again, choose **{_ADMIN_MERGE_LABEL}** and confirm the current status."
    else:
        next_step = "The Engine can't offer another admin merge for the PR's current status."
    failed_admin = _failed_admin_merge(state, next_step)
    if failed_admin and verdict:
        # The gate may believe the confirmation still applies. Its approval isn't why a blocked
        # PR paused, and anything else it says must read as its own view.
        approved_blocked = cause is not None and verdict.decision == "merge"
        reason = "" if approved_blocked else f"**Merge gate assessment:** {reason}"
    if cause is not None:
        spec = _blocked_pr_decision(state, reason, readiness, cause, open_req)
    else:
        assert verdict is not None
        if verdict.decision == "request_human_approval":
            spec = _judgment_pr_decision(
                state,
                readiness,
                reason,
                git,
                prior_approval=prior_approval,
                disagreed_comments=disagreed_comments,
                deferred_comments=deferred_comments,
                disagreed_findings=disagreed_findings,
                deferred_findings=deferred_findings,
            )
        else:
            spec = _ready_pr_decision(readiness, reason, git, prior_approval)
    behind_text, behind_detail = _behind_base_info(readiness, git)

    return waits.QuestionsWait(
        questions=_question(spec.prompt, *spec.options),
        diff=full or delta,
        alternate_diff=delta if full else None,
        context="\n\n".join(filter(None, (failed_admin, spec.context, behind_text, conflict_note))),
        links=_pr_links(attempt),
        badge=spec.badge,
        subject=_pr_subject(readiness),
        stats=spec.stats,
        meta=_pr_meta(readiness) + _full_diff_meta(git.full_diff),
        details=_present(
            _findings_section(
                "Fixed",
                code_state.fixed_findings() if code_state else (),
                state.pr_comments_by_disposition("fixed"),
            ),
            _findings_section("Disagreements", disagreed_findings, disagreed_comments),
            _findings_section("Deferred", deferred_findings, deferred_comments),
            _findings_section("Unresolved findings", unresolved),
            _detail_section(
                "Open comment" if len(open_req) == 1 else "Open comments",
                list(map(_format_open_pr_comment, open_req)),
                count=len(open_req),
            ),
            behind_detail,
            _commits_detail(git, readiness.head_sha, prior_approval),
            _checks_detail(readiness),
        ),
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
                attempt=len(state.require_pr().attempts),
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
    if action is models.PrDecisionAction.FIX:
        update["retries"] = models.validated_replace(
            state.retries, auto_resolutions=0, readiness_checks=0
        )
    elif action is not models.PrDecisionAction.STOP:
        update["retries"] = models.validated_replace(state.retries, readiness_checks=0)
    return update
