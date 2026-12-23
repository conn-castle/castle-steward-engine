"""Timeline summaries each coding node records on its completion event.

Each callback receives the node's pre-update state and its result (a step's state update or an
agent's submission).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import AnyHttpUrl

from castle_steward_coding import github, models, routing, tools
from castle_steward_coding.roles import replace_latest_revision, revision_of, setup_of
from castle_steward_engine import AgentSpec, DetailSection, NodeSummary, waits

logger = logging.getLogger(__name__)


def _summary(*parts: str | None, **fields: Any) -> NodeSummary:
    """Build a summary whose headline joins the non-empty `parts`."""
    return NodeSummary(summary=" · ".join(p for p in parts if p) or None, **fields)


def _sha(sha: str) -> str:
    return f"`{sha[:7]}`"


def _diff(diff: github.DiffStats) -> str:
    return f"`{_plural(diff.files, 'file')}, +{diff.added} / -{diff.deleted}`"


def _changes(
    state: models.WorkflowState, base: str, head: str | None = None, *, show_head: bool = False
) -> str | None:
    try:
        if head is None:
            head = github.head_sha(state.workdir)
        if base == head:
            return None
        diff = _diff(github.diff_stats(state.workdir, base, head))
    except github.GitHubError as exc:
        logger.warning("Cannot summarize changes from %s in %s: %s", base, state.workdir, exc)
        diff = "diff unavailable"
    return f"{_sha(head)} · {diff}" if show_head and head else diff


def _count(count: int, noun: str) -> str | None:
    return f"{count} {noun}" if count else None


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if abs(count) == 1 else 's'}"


def _agent(spec: AgentSpec, profile: str | None = None) -> str:
    label = " ".join(filter(None, (spec.model or spec.agent, spec.reasoning_effort)))
    return f"{profile} ({label})" if profile else label


def _bullets(items: Iterable[str]) -> str:
    return "\n".join("- " + item.replace("\n", "\n  ") for item in items)


def _section(label: str, items: Sequence[str]) -> DetailSection | None:
    return DetailSection(label=f"{label} ({len(items)})", body=_bullets(items)) if items else None


def _reasons(label: str, reasons: Sequence[str]) -> dict[str, Any]:
    """Show up to two reasons inline; collapse a longer list."""
    if len(reasons) > 2:
        return {"details": _section(label, reasons)}
    return {"body": _bullets(reasons) or None}


def _pr_summary(url: str | None, label: str, *parts: str | None, **fields: Any) -> NodeSummary:
    """Summarize with the PR as a link when its URL is known, else as headline text."""
    # `Link.url` accepts nothing else, and a malformed URL must not cost the node its summary.
    if not url or not url.startswith(("http://", "https://")):
        return _summary(*parts, label, **fields)
    return _summary(*parts, links=(waits.Link(url=AnyHttpUrl(url), label=label),), **fields)


def _dispositions(
    label: str,
    rows: Sequence[tuple[str, tools.FindingResponse | tools.PrCommentResponse]],
    changes: str | None,
) -> NodeSummary | None:
    if not rows:
        return _summary(changes) if changes else None
    given = [response.disposition for _, response in rows]
    return _summary(
        *(f"{given.count(d)} {d}" for d in ("fixed", "deferred", "disagreed")),
        changes,
        details=_section(
            label,
            [
                f"{head} **{r.disposition}**" + (f" — {r.reason}" if r.reason else "")
                for head, r in rows
            ],
        ),
    )


# --- Code stage ---


def _assignment_summary(a: routing.Assignment) -> str:
    simplifier = _agent(a.simplifier, a.simplifier_profile) if a.simplifier else "none"
    return " · ".join(
        (
            f"Coder: {_agent(a.coder, a.coder_profile)}",
            f"Simplifier: {simplifier}",
            f"Reviewers: {', '.join(_agent(r.agent, r.profile) for r in a.reviewers)}",
        )
    )


def resolve_setup(state: models.WorkflowState, update: dict[str, Any]) -> NodeSummary:
    setup: models.RunSetup = update["setup"]
    config = setup.config
    reviewed = isinstance(state, models.CodeState)  # Human code review and simplify stages
    ships = state if isinstance(state, models.ShipStateBase) else None
    pr: models.PullRequest | None = update.get("pr")
    pr_number = pr.number if pr else ships.initial_pr_number if ships else None
    manual: tools.TaskAssessment | None = update.get("coordination")
    on_off = {True: "on", False: "off"}
    simplify_part = (
        "Simplify: off"
        if manual and update["assignment"].simplifier is None
        else f"Simplify >{config.simplify_min_lines} added lines"
    )
    return _summary(
        *(("Manual", f"`{manual.difficulty}`", f"`{manual.branch_name}`") if manual else ()),
        f"Orchestrator: {_agent(setup.orchestrator)}",
        f"Human review: {on_off[config.require_human_code_review]}" if reviewed else None,
        f"Auto-merge: {on_off[config.allow_unattended_merge]}" if ships else None,
        simplify_part if reviewed else None,
        f"PR #{pr_number}" if pr_number else None,
        body=f"{manual.rationale}\n\n{_assignment_summary(update['assignment'])}"
        if manual
        else None,
    )


def coordinate(_state: models.CodeStateBase, result: tools.TaskAssessment) -> NodeSummary:
    return _summary(f"`{result.difficulty}`", f"`{result.branch_name}`", body=result.rationale)


def task_check(_state: models.CodeStateBase, result: tools.TaskCheck) -> NodeSummary:
    return _summary(
        "**Proceed**" if result.proceed else "**Flagged**",
        body=result.summary,
    )


def prepare_worktree(_state: models.CodeStateBase, update: dict[str, Any]) -> NodeSummary:
    return _summary(
        "created" if update["worktree_created"] else "reused",
        body=f"Worktree: `{update['worktree']}`",
    )


def assign_agents(_state: models.CodeStateBase, update: dict[str, Any]) -> NodeSummary:
    return _summary(_assignment_summary(update["assignment"]))


def record_baseline(_state: models.CodeStateBase, update: dict[str, Any]) -> NodeSummary:
    return _summary(f"base {_sha(update['revisions'][0].base_sha)}")


def implement(state: models.CodeStateBase, result: models.VerifiedCommit) -> NodeSummary:
    return _summary(_changes(state, state.revisions[0].base_sha, result.head_sha, show_head=True))


def review_code(item: models.CodeReviewItem, result: tools.CodeReviewFindings) -> NodeSummary:
    review = item.to_review(result)
    blocking, non_blocking = review.blocking_findings, review.non_blocking_findings
    findings = [
        *(f"`{f.id}` **blocking** — {f.text}" for f in blocking),
        *(f"non-blocking — {text}" for text in non_blocking),
    ]
    return _summary(
        "**Approved**" if review.approved else "**Changes requested**",
        _count(len(blocking), "blocking"),
        _count(len(non_blocking), "non-blocking"),
        body=review.summary,
        details=_section("Findings", findings),
    )


def collect_code_reviews(state: models.WorkflowState, _update: dict[str, Any]) -> NodeSummary:
    if invalidations := _update.get("review_invalidations"):
        return _summary("Reviews invalidated", body=invalidations[0].reason)
    at = (state.revision, revision_of(state).head_sha)
    reviews = state.code_reviews_for(*at)
    missing = {r.profile for r in state.missing_reviewers_for(*at)}
    failed = {
        f.reviewer
        for f in state.review_failures
        if (f.revision, f.head_sha) == at and f.reviewer in missing
    }
    return _summary(
        f"{sum(r.approved for r in reviews)}/{len(reviews)} approved" if reviews else None,
        _count(sum(len(r.blocking_findings) for r in reviews), "blocking"),
        _count(len(failed), "failed"),
    )


def address_review(
    state: models.WorkflowState, result: tools.ReviewResponseSubmission
) -> NodeSummary | None:
    rows = [(f"`{response.finding_id}`", response) for response in result.responses]
    changes = _changes(state, revision_of(state).head_sha)
    return _dispositions("Finding dispositions", rows, changes)


def simplify_gate(state: models.CodeStateBase, update: dict[str, Any]) -> NodeSummary:
    if state.revision != 0:
        return _summary("skipped (runs only on the first revision)")
    diff: github.DiffStats = update["revisions"][-1].pre_simplify_diff
    if state.simplifier_agent() is None:
        return _summary(_diff(diff), "skipped (no simplifier assigned)")
    min_lines = setup_of(state).config.simplify_min_lines
    simplify = routing.should_simplify(
        revision=state.revision,
        has_simplifier=True,
        added_lines=diff.added,
        min_lines=min_lines,
    )
    measured = f"{_diff(diff)} ({diff.added} added vs >{min_lines})"
    return _summary(measured, "→ simplify" if simplify else "skipped")


def simplify_pass(state: models.CodeStateBase, result: models.VerifiedCommit) -> NodeSummary:
    changes = _changes(state, revision_of(state).head_sha, result.head_sha)
    return _summary(changes or "unchanged")


def address_human_review(state: models.CodeState, result: tools.HumanReviewResponse) -> NodeSummary:
    changes = _changes(state, revision_of(state).head_sha, show_head=True)
    return _summary(changes or "no new commits", body=result.summary)


def triage_human_follow_up(
    state: models.CodeState, result: tools.HumanFollowUpTriage
) -> NodeSummary:
    yes_no = {True: "yes", False: "no"}
    triaged = models.validated_replace(state, **replace_latest_revision(state, human_triage=result))
    needs_human_review = triaged.needs_human_code_review()
    return _summary(
        f"Needs automated code review: {yes_no[result.needs_code_review]}",
        f"Needs human review: {yes_no[needs_human_review]}",
        body=result.reason,
    )


# --- Ship stage ---


def ship_pr(_state: models.ShipStateBase, result: github.ExistingPr) -> NodeSummary:
    return _pr_summary(result.url, f"PR #{result.number}", _sha(result.head))


def post_pr_replies(_state: models.ShipStateBase, update: dict[str, Any]) -> NodeSummary:
    replies: Sequence[models.PostedPrReply] = update.get("posted_pr_replies", ())
    return _summary(*(f"`{reply.comment_id}`" for reply in replies))


def check_readiness(state: models.ShipStateBase, update: dict[str, Any]) -> NodeSummary:
    pr: models.PullRequest = update["pr"]
    readiness = pr.current.readiness
    assert readiness is not None
    timeout_s = setup_of(state).config.readiness_timeout_seconds
    pending_label = "Checks still pending" if timeout_s <= 0 else "Timed out waiting for checks"
    status = (
        "Ready (behind base)"
        if readiness.needs_update
        else "Ready"
        if readiness.ready
        else pending_label
        if readiness.pending
        else "Not ready"
    )
    settled = readiness.ready and not readiness.pending
    open_comments = len(state.open_pr_comments(update["pr_comments"]))
    return _pr_summary(
        pr.url,
        f"PR #{readiness.pr_number}",
        f"**{status}**",
        _plural(open_comments, "open comment") if open_comments else None,
        **({} if settled else _reasons("Readiness reasons", readiness.reasons)),
    )


def refresh_pr_comments(state: models.ShipStateBase, update: dict[str, Any]) -> NodeSummary:
    assert state.pr is not None
    live_head = update["pr"].current.live_head
    open_comments = len(state.open_pr_comments(update["pr_comments"]))
    return _summary(
        _plural(open_comments, "open comment"),
        f"**PR head changed** to {_sha(live_head)}"
        if live_head != state.pr.current.live_head
        else None,
    )


def confirm_pr_ready(state: models.ShipStateBase, update: dict[str, Any]) -> NodeSummary:
    assert state.pr is not None
    attempt = state.pr.current
    live = update["pr"].current.readiness
    assert live is not None
    if live.head_sha != attempt.head_sha:
        return _summary(f"**PR head changed** to {_sha(live.head_sha)}")
    if live.pending:
        return _summary("**Checks pending**", **_reasons("Readiness reasons", live.reasons))
    if not live.eligible:
        return _summary("**Readiness changed**", **_reasons("Readiness reasons", live.reasons))
    expected_keys = frozenset(
        attempt.comment_keys
        if attempt.comment_keys is not None
        else github.feedback_keys(state.pr_comments)
    )
    if not expected_keys.issuperset(github.feedback_keys(update["pr_comments"])):
        open_comments = len(state.open_pr_comments(update["pr_comments"]))
        return _summary("**New PR comments**", _plural(open_comments, "open comment"))
    return _summary("**Unchanged**")


def merge_gate(state: models.ShipStateBase, result: tools.MergeGateDecision) -> NodeSummary:
    assert state.pr is not None
    ref = state.pr.current.context_ref
    context = waits.Artifact(name=Path(ref).name, label="Merge gate context") if ref else None
    return _summary(
        f"**{result.decision.replace('_', ' ')}**",
        body=result.reason,
        links=(context,) if context else (),
    )


def resolve_pr_feedback(
    state: models.ShipStateBase, result: tools.PrResolutionSubmission
) -> NodeSummary | None:
    assert state.pr is not None
    changes = _changes(state, state.pr.current.live_head, show_head=not result.responses)
    if not result.responses:
        return _summary(changes or "no comment replies")

    comments = {c.id: c for c in state.pr_comments}
    rows = []
    for response in result.responses:
        c = comments[response.comment_id]
        ident = f"[{c.id}]({c.url})" if c.url else f"`{c.id}`"
        rows.append((f"{ident} @{c.author}" + (f" `{c.location}`" if c.location else ""), response))
    return _dispositions("PR comment dispositions", rows, changes)


def merge_exact_head(_state: models.ShipStateBase, update: dict[str, Any]) -> NodeSummary:
    merge: github.MergeResult = update["pr"].current.merge
    status = {
        "merged": "Merged",
        "readiness_changed": "Readiness changed",
        "recheck_required": "Recheck required",
    }[merge.status]
    merged_at = merge.merge_commit_sha
    sha = f"`merge {merged_at[:7]}`" if merged_at else _sha(merge.head_sha)
    return _summary(f"**{status}**", sha, **_reasons("Merge details", merge.reasons))


def verify_merge(_state: models.ShipStateBase, update: dict[str, Any]) -> NodeSummary:
    pr: models.PullRequest = update["pr"]
    commits = _plural(update["commit_count"], "commit")
    return _pr_summary(pr.url, f"PR #{pr.number} merged", _diff(update["final_diff"]), commits)


def cleanup(_state: models.ShipStateBase, update: dict[str, Any]) -> NodeSummary | None:
    cleaned = update["pr"].current.merge.cleaned_branch
    return _summary(f"cleaned `{cleaned}`") if cleaned else None
