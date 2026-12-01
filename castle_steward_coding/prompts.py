"""Prompt assembly logic rendering templates from `prompt_templates.py`."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from castle_steward_coding import prompt_templates as tpl
from castle_steward_coding.github import PrComment
from castle_steward_coding.models import (
    CodeReview,
    CodeReviewItem,
    CodeStateBase,
    FindingStatus,
    PlanReview,
    PlanReviewItem,
    PrCommentStatus,
    PullRequest,
    ReviewEscalationCause,
    ReviewEscalationState,
    ShipStateBase,
    WorkflowState,
)
from castle_steward_coding.tools import FindingResponse

_STANDALONE_FIELD_RE = re.compile(r"\{(\w+)\}")


def _render(template: str, **fields: Any) -> str:
    """Dedent template, omit None standalone placeholder lines, and format values verbatim."""
    lines = textwrap.dedent(template).strip().splitlines()
    kept = [
        line
        for line in lines
        if not (
            (match := _STANDALONE_FIELD_RE.fullmatch(line.strip()))
            and match.group(1) in fields
            and fields[match.group(1)] is None
        )
    ]
    cleaned_template = re.sub(r"\n{3,}", "\n\n", "\n".join(kept))
    return cleaned_template.format(**fields)


def _verdict_label(approved: bool) -> str:
    return tpl.REVIEW_VERDICT_APPROVED if approved else tpl.REVIEW_VERDICT_CHANGES_REQUESTED


def _format_finding_status(item: FindingStatus) -> str:
    line = tpl.REVIEW_FINDING_LINE.format(finding_id=item.id, finding=item.text)
    if item.disposition is None:
        return line
    suffix = f"{item.disposition}: {item.reason}" if item.reason is not None else item.disposition
    return f"{line} — {suffix}"


def _format_plan_reviews(items: Sequence[PlanReview]) -> str:
    if not items:
        return tpl.NO_REVIEWS
    lines: list[str] = []
    for r in items:
        lines.append(
            tpl.REVIEW_LINE_PLAN.format(
                reviewer=r.reviewer,
                verdict=_verdict_label(r.approved),
                summary=r.summary,
            )
        )
        lines.extend(
            tpl.PLAN_FINDING_LINE.format(finding=finding) for finding in r.blocking_findings
        )
        lines.extend(
            tpl.NON_BLOCKING_FINDING_LINE.format(finding=finding)
            for finding in r.non_blocking_findings
        )
    return "\n".join(lines)


def _format_code_reviews(
    items: Sequence[CodeReview],
    responses: Mapping[str, FindingResponse] | None = None,
    *,
    include_non_blocking: bool = False,
) -> str:
    if not items:
        return tpl.NO_REVIEWS
    lines: list[str] = []
    for r in items:
        lines.append(
            tpl.REVIEW_LINE_CODE.format(
                reviewer=r.reviewer,
                verdict=_verdict_label(r.approved),
                head_sha=r.head_sha,
                summary=r.summary,
            )
        )
        for finding in r.blocking_findings:
            resp = responses.get(finding.id) if responses is not None else None
            lines.append(
                _format_finding_status(FindingStatus.from_finding(r.reviewer, finding, resp))
            )
        if include_non_blocking:
            lines.extend(
                tpl.NON_BLOCKING_FINDING_LINE.format(finding=finding)
                for finding in r.non_blocking_findings
            )
    return "\n".join(lines)


def _latest_code_review_target(state: WorkflowState) -> tuple[int, str] | None:
    if (head := state.latest_code_review_head()) is not None:
        return state.revision, head
    if state.code_reviews:
        last = state.code_reviews[-1]
        return last.revision, last.head_sha
    return None


def _format_review_context_note(state: ShipStateBase, pr_head_sha: str) -> str | None:
    rev = state.current_revision
    if rev is not None and rev.triage is not None and not rev.triage.needs_code_review:
        return tpl.MERGE_CONTEXT_TRIAGE_SKIPPED.format(
            pr_head_sha=pr_head_sha,
            reason=rev.triage.reason,
        )
    if (esc := state.proceed_with_instructions_escalation()) is not None:
        return tpl.MERGE_CONTEXT_PROCEED_WITH_INSTRUCTIONS.format(
            pr_head_sha=pr_head_sha,
            instructions=esc.instructions,
        )
    return None


def _render_pr_section(pr: PullRequest, pr_head_sha: str) -> str:
    readiness = pr.current.readiness
    url_suffix = (
        tpl.MERGE_CONTEXT_PR_URL.format(url=readiness.url) if readiness and readiness.url else ""
    )
    readiness_lines: list[str] = []
    if readiness is not None:
        if readiness.ready:
            status = tpl.MERGE_CONTEXT_READINESS_READY
        elif readiness.pending:
            status = tpl.MERGE_CONTEXT_READINESS_PENDING
        else:
            status = tpl.MERGE_CONTEXT_READINESS_NOT_READY
        readiness_lines.append(tpl.MERGE_CONTEXT_READINESS_LINE.format(status=status))
        if readiness.reasons:
            readiness_lines.append(tpl.MERGE_CONTEXT_REASONS_HEADING)
            readiness_lines.extend(
                tpl.MERGE_CONTEXT_REASON_LINE.format(reason=reason) for reason in readiness.reasons
            )
    return _render(
        tpl.MERGE_CONTEXT_PR_SECTION,
        pr_number=pr.number,
        url_suffix=url_suffix,
        head_sha=pr_head_sha,
        readiness_lines="\n".join(readiness_lines) or None,
    )


def _render_escalations_section(state: ShipStateBase) -> str:
    if not state.escalations:
        return ""
    entries: list[str] = []
    for e in state.escalations:
        if e.instructions is not None:
            entries.append(
                tpl.MERGE_CONTEXT_ESCALATION_LINE_WITH_INSTRUCTIONS.format(
                    revision=e.revision,
                    action=e.action,
                    instructions=e.instructions,
                    reason=e.reason,
                )
            )
        else:
            entries.append(
                tpl.MERGE_CONTEXT_ESCALATION_LINE.format(
                    revision=e.revision,
                    action=e.action,
                    reason=e.reason,
                )
            )
    return _render(tpl.MERGE_CONTEXT_ESCALATIONS_SECTION, entries="\n".join(entries))


def _render_prior_verdicts_section(pr: PullRequest) -> str:
    entries = [
        tpl.MERGE_CONTEXT_PRIOR_VERDICT_LINE.format(
            attempt=i,
            head_sha=a.head_sha,
            decision=a.verdict.decision,
            reason=a.verdict.reason,
        )
        for i, a in enumerate(pr.attempts[:-1], start=1)
        if a.verdict is not None
    ]
    return (
        _render(tpl.MERGE_CONTEXT_PRIOR_VERDICTS_SECTION, entries="\n".join(entries))
        if entries
        else ""
    )


def _render_reviews_section(state: ShipStateBase, pr_head_sha: str) -> str:
    target = _latest_code_review_target(state)
    heading = (
        tpl.MERGE_CONTEXT_REVIEWS_HEADING_PRIOR_REV
        if target is not None and target[0] != state.revision
        else tpl.MERGE_CONTEXT_REVIEWS_HEADING
    )
    reviews = (
        _format_code_reviews(
            state.code_reviews_for(*target),
            state.latest_finding_responses(),
            include_non_blocking=True,
        )
        if target is not None
        else tpl.NO_REVIEWS
    )
    return _render(
        tpl.MERGE_CONTEXT_REVIEWS_SECTION,
        heading=heading,
        review_note=_format_review_context_note(state, pr_head_sha),
        reviews=reviews,
    )


def _render_findings_section(template: str, items: Sequence[FindingStatus]) -> str:
    if not items:
        return ""
    return _render(template, entries="\n".join(_format_finding_status(item) for item in items))


def _format_pr_comments(items: Sequence[PrComment]) -> str:
    blocks: list[str] = []
    for c in items:
        meta = [c.author]
        if c.location:
            meta.append(c.location)
        if c.outdated:
            meta.append(tpl.PR_COMMENT_OUTDATED)
        header = tpl.PR_COMMENT_HEADER.format(
            comment_id=c.id,
            requirement=tpl.PR_COMMENT_REQUIRED if c.required else tpl.PR_COMMENT_OPTIONAL,
            meta=", ".join(meta),
        )
        blocks.append(f"{header}\n{textwrap.indent(c.body, '  ')}")
    return "\n".join(blocks)


def _render_open_pr_comments_section(state: ShipStateBase) -> str:
    items = state.open_pr_comments()
    if not items:
        return ""
    return _render(tpl.MERGE_CONTEXT_OPEN_PR_COMMENTS_SECTION, entries=_format_pr_comments(items))


def _render_pr_comment_statuses_section(template: str, items: Sequence[PrCommentStatus]) -> str:
    if not items:
        return ""
    entries = [
        tpl.PR_COMMENT_STATUS_LINE.format(
            comment_id=item.comment.id,
            author=item.comment.author,
            disposition=item.disposition,
            reason=item.reason,
            body=textwrap.indent(item.comment.body, "  "),
        )
        for item in items
    ]
    return _render(template, entries="\n".join(entries))


def render_merge_gate_context(state: ShipStateBase, pr: PullRequest) -> str:
    """Render the per-attempt Markdown context artifact read by `merge_gate`."""
    readiness = pr.current.readiness
    pr_head_sha = readiness.head_sha if readiness else pr.current.head_sha
    sections = [
        tpl.MERGE_CONTEXT_HEADER.format(pr_number=pr.number, attempt=len(pr.attempts)),
        _render_pr_section(pr, pr_head_sha),
        _render_escalations_section(state),
        _render_prior_verdicts_section(pr),
        _render_reviews_section(state, pr_head_sha),
        _render_findings_section(tpl.MERGE_CONTEXT_UNRESOLVED_SECTION, state.unresolved_findings()),
        _render_findings_section(tpl.MERGE_CONTEXT_DEFERRED_SECTION, state.deferred_findings()),
        _render_open_pr_comments_section(state),
        _render_pr_comment_statuses_section(
            tpl.MERGE_CONTEXT_DEFERRED_PR_COMMENTS_SECTION, state.deferred_pr_comments()
        ),
        _render_pr_comment_statuses_section(
            tpl.MERGE_CONTEXT_DISAGREED_PR_COMMENTS_SECTION, state.disagreed_pr_comments()
        ),
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def _format_prior_responses(items: Sequence[FindingStatus]) -> str | None:
    if not items:
        return None
    return _render(
        tpl.PRIOR_RESPONSES_SECTION,
        entries="\n".join(_format_finding_status(item) for item in items),
    )


def _format_human_instructions(raw: str | None) -> str | None:
    return tpl.HUMAN_INSTRUCTIONS_SECTION.format(instructions=raw) if raw is not None else None


def task_summary(state: WorkflowState) -> str:
    return state.task_text or tpl.SHIP_DEFAULT_TASK


def coordinate_prompt(state: CodeStateBase) -> str:
    return _render(tpl.COORDINATE, task=state.task_text)


def write_plan_prompt(state: CodeStateBase) -> str:
    return _render(tpl.WRITE_PLAN, task=state.task_text)


def review_plan_prompt(item: PlanReviewItem) -> str:
    return _render(
        tpl.REVIEW_PLAN,
        task=item.task,
        plan_ref=item.plan_ref,
    )


def revise_plan_prompt(state: CodeStateBase) -> str:
    plan = state.latest_plan
    assert plan is not None and plan.ref is not None
    return _render(
        tpl.REVISE_PLAN,
        plan_ref=plan.ref,
        reviews=_format_plan_reviews(state.plan_reviews),
    )


def implement_prompt(state: CodeStateBase) -> str:
    plan_ref = state.latest_plan.ref if state.latest_plan else None
    if plan_ref:
        return _render(
            tpl.IMPLEMENT_WITH_PLAN,
            plan_ref=plan_ref,
            implement_guidance=tpl.IMPLEMENT_GUIDANCE,
            head=state.head,
            task=state.task_text,
        )
    return _render(
        tpl.IMPLEMENT,
        implement_guidance=tpl.IMPLEMENT_GUIDANCE,
        head=state.head,
        task=state.task_text,
    )


def review_code_prompt(item: CodeReviewItem) -> str:
    prior_responses = _format_prior_responses(item.prior_findings)
    human_instructions = _format_human_instructions(item.human_instructions)
    if item.plan_ref:
        return _render(
            tpl.REVIEW_CODE_WITH_PLAN,
            baseline=item.baseline,
            reviewed_head=item.reviewed_head,
            review_focus=tpl.CODE_REVIEW_FOCUS,
            task=item.task,
            plan_ref=item.plan_ref,
            prior_responses=prior_responses,
            human_instructions=human_instructions,
        )
    return _render(
        tpl.REVIEW_CODE,
        baseline=item.baseline,
        reviewed_head=item.reviewed_head,
        review_focus=tpl.CODE_REVIEW_FOCUS,
        task=item.task,
        prior_responses=prior_responses,
        human_instructions=human_instructions,
    )


def address_review_prompt(state: WorkflowState) -> str:
    return _render(
        tpl.ADDRESS_REVIEW,
        head=state.head,
        reviews=_format_code_reviews(state.blocking_code_reviews()),
        human_instructions=_format_human_instructions(
            state.address_review_instructions()
            if isinstance(state, ReviewEscalationState)
            else None
        ),
    )


def review_escalation_cause(state: WorkflowState) -> ReviewEscalationCause:
    rev = state.current_revision
    assert rev is not None and state.setup is not None
    if rev.review_rounds >= state.setup.config.max_code_review_rounds:
        return "round_limit"
    return "stalled"


def review_escalation_reason(state: WorkflowState) -> str:
    rev = state.current_revision
    assert rev is not None
    if review_escalation_cause(state) == "round_limit":
        return tpl.REVIEW_ESCALATION_LIMIT_REASON.format(rounds=rev.review_rounds)
    return tpl.REVIEW_ESCALATION_STALLED_REASON


def ship_pr_prompt(state: ShipStateBase) -> str:
    pr_number = state.pr.number if state.pr is not None else state.initial_pr_number
    if pr_number is None:
        return _render(tpl.SHIP_PR_INITIAL, head=state.head)
    return _render(tpl.SHIP_PR_UPDATE, head=state.head, pr_number=pr_number)


def merge_gate_prompt(state: ShipStateBase) -> str:
    assert state.pr is not None and state.pr.current.context_ref is not None
    attempt = state.pr.current
    pr_head_sha = attempt.readiness.head_sha if attempt.readiness else attempt.head_sha
    return _render(
        tpl.MERGE_GATE,
        pr_number=state.pr.number,
        pr_head_sha=pr_head_sha,
        task=task_summary(state),
        context_ref=attempt.context_ref,
    )


def format_repair_reason(state: ShipStateBase, *, default: str = "") -> str:
    cause = state.repair_cause()
    if cause is None:
        return default
    joined = "; ".join(cause.details)
    if cause.kind == "readiness_changed":
        return tpl.REPAIR_CAUSE_READINESS_CHANGED.format(reasons=joined)
    if cause.kind == "pr_not_ready":
        return tpl.REPAIR_CAUSE_PR_NOT_READY.format(reasons=joined)
    if cause.kind == "pr_comments":
        return tpl.REPAIR_CAUSE_PR_COMMENTS.format(reasons=joined)
    return joined or default


def escalation_reason(state: ShipStateBase) -> str:
    return format_repair_reason(state, default=tpl.DEFAULT_ESCALATION_REASON)


def resolve_pr_blockers_prompt(
    state: ShipStateBase, *, require_new_commit: bool | None = None
) -> str:
    assert state.pr is not None
    if require_new_commit is None:
        require_new_commit = state.requires_pr_repair_commit()
    open_comments = state.open_pr_comments()
    pr_comments = (
        tpl.PR_COMMENTS_SECTION.format(entries=_format_pr_comments(open_comments))
        if open_comments
        else None
    )
    commit_requirement = (
        tpl.RESOLVE_PR_COMMIT_REQUIRED.format(head=state.head)
        if require_new_commit
        else tpl.RESOLVE_PR_COMMIT_OPTIONAL.format(head=state.head)
    )
    return _render(
        tpl.RESOLVE_PR_BLOCKERS,
        pr_number=state.pr.number,
        head=state.head,
        commit_requirement=commit_requirement,
        reason=format_repair_reason(state, default=tpl.DEFAULT_REPAIR_REASON),
        pr_comments=pr_comments,
        human_instructions=_format_human_instructions(state.repair_instructions()),
    )


def triage_repair_prompt(state: ShipStateBase) -> str:
    return _render(
        tpl.TRIAGE_REPAIR,
        diff_range=f"{state.diff_base}..{state.head}",
        task=task_summary(state),
        reason=format_repair_reason(state, default=tpl.EMPTY_REASON),
        human_instructions=_format_human_instructions(state.triage_instructions()),
        head=state.head,
    )
