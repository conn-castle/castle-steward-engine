"""Prompt assembly logic rendering templates from `prompt_templates.py`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from shlex import quote
from textwrap import indent
from typing import Any

from jinja2 import Environment, StrictUndefined, Template

from castle_steward_coding import markdown as md
from castle_steward_coding import prompt_templates as tpl
from castle_steward_coding.github import PrComment
from castle_steward_coding.history import (
    STUCK_REVIEW_NODE,
    AnsweredQuestion,
    AnsweredWait,
)
from castle_steward_coding.models import (
    CodeReview,
    CodeReviewItem,
    CodeRevision,
    FindingStatus,
    HumanCodeReview,
    PrDecisionAction,
    PrRetrospectiveItem,
    PullRequest,
    RepairCause,
    ReviewEscalationAction,
)
from castle_steward_coding.state import (
    CodeAndShipState,
    CodeState,
    CodeStateBase,
    ShipStateBase,
    WorkflowState,
)
from castle_steward_coding.tools import FindingResponse
from castle_steward_engine import Wait, waits

_ENV = Environment(
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=False,
)


@lru_cache
def _compile(template: str) -> Template:
    return _ENV.from_string(template.strip("\n"))


def _render(template: str, **fields: Any) -> str:
    return _compile(template).render(**fields)


def format_finding_status(item: FindingStatus) -> str:
    return _render(tpl.FINDING_STATUS, item=item)


def _render_code_reviews(
    items: Sequence[CodeReview],
    responses: Mapping[str, FindingResponse] | None = None,
    *,
    include_non_blocking: bool = False,
) -> str:
    responses = responses if responses is not None else {}
    reviews = [
        (
            review,
            [
                FindingStatus.from_finding(review.reviewer, finding, responses.get(finding.id))
                for finding in review.blocking_findings
            ],
        )
        for review in items
    ]
    return _render(
        tpl.CODE_REVIEWS,
        reviews=reviews,
        finding_line=format_finding_status,
        include_non_blocking=include_non_blocking,
    ).removesuffix("\n")


def _render_pr_comments(items: Sequence[PrComment]) -> str:
    return _render(tpl.PR_COMMENTS, comments=items, indent_body=indent).removesuffix("\n")


def format_human_waits(items: Sequence[AnsweredWait]) -> str | None:
    blocks: list[str] = []
    for item in items:
        if isinstance(item.wait, waits.QuestionsWait) and isinstance(
            item.reply, waits.QuestionsReply
        ):
            if item.node == STUCK_REVIEW_NODE:
                answer = item.reply.answers[0]
                if answer.text:
                    retry = answer.choice == ReviewEscalationAction.RETRY
                    label = "Retry note" if retry else "Final instructions"
                    blocks.append(f"- {label}\n" + indent(answer.text, "  "))
                continue
            for q, a in zip(item.wait.questions, item.reply.answers, strict=True):
                if not item.agent_authored:
                    if a.text:
                        text = indent(waits.format_answer(q, a), "  ")
                        blocks.append(f"- [{item.node}]\n{text}")
                    continue
                ctx = "\n\n".join(filter(None, (item.wait.context, q.context)))
                lines = [f"- [{item.node}] {q.prompt}"]
                if ctx:
                    lines.append(indent(f"Context: {ctx}", "  "))
                lines.append(indent(f"Answer: {waits.format_answer(q, a)}", "  "))
                blocks.append("\n".join(lines))
        else:
            assert isinstance(item.wait, (waits.HtmlReviewWait, waits.CodeReviewWait))
            assert isinstance(item.reply, (waits.HtmlReviewReply, waits.CodeReviewReply))
            lines = [f"- [{item.node}] {item.wait.question}"]
            if item.wait.context:
                lines.append(indent(f"Context: {item.wait.context}", "  "))
            target = item.wait.model_dump_json(
                include={"page", "diff", "alternate_diff"}, exclude_none=True
            )
            lines.append(f"  Review target: {target}")
            lines.append(indent(item.reply.model_dump_json(indent=2, exclude_none=True), "  "))
            blocks.append("\n".join(lines))
    return "\n".join(blocks) or None


def _human_review_follow_up(state: ShipStateBase) -> tuple[HumanCodeReview, CodeRevision] | None:
    if not isinstance(state, CodeAndShipState) or not state.human_code_reviews:
        return None
    rev = next((r for r in reversed(state.revisions) if r.human_triage is not None), None)
    last_review = state.human_code_reviews[-1]
    if (
        rev is None
        or rev.human_triage is None
        or rev.human_triage.needs_human_review
        or not last_review.reply.approved
        or last_review.head_sha == rev.head_sha
        or last_review.coder_summary is None
    ):
        return None
    return last_review, rev


def render_merge_gate_context(
    state: ShipStateBase,
    pr: PullRequest,
    *,
    pr_comments: Sequence[PrComment] | None = None,
    human_questions: Sequence[AnsweredQuestion] = (),
) -> str:
    """Render the per-attempt Markdown context artifact read by `merge_gate`."""
    readiness = pr.current.readiness
    code_state = state if isinstance(state, CodeAndShipState) else None
    target = code_state.latest_code_review_target() if code_state is not None else None
    reviews = code_state.code_reviews_for(*target) if code_state and target is not None else []
    finding_responses = code_state.latest_finding_responses() if code_state is not None else {}
    revision = state.current_revision
    return _render(
        tpl.MERGE_CONTEXT,
        pr_number=pr.number,
        attempt=len(pr.attempts),
        pr_head_sha=readiness.head_sha if readiness else pr.current.head_sha,
        readiness=readiness,
        pr_decisions=[d for d in state.pr_decisions if d.action is not PrDecisionAction.WAIT],
        human_questions=[
            (item.node, q.prompt, q.context, waits.format_answer(q, a))
            for item in human_questions
            for q, a in zip(item.wait.questions, item.reply.answers, strict=True)
        ],
        repair_cause=format_repair_cause,
        prior_verdicts=[
            (index, prior)
            for index, prior in enumerate(pr.attempts[:-1], start=1)
            if prior.verdict is not None
        ],
        reviews_from_prior_revision=target is not None and target[0] != state.revision,
        human_triage=revision.human_triage if revision is not None else None,
        escalation=(
            code_state.proceed_with_instructions_escalation() if code_state is not None else None
        ),
        reviews=_render_code_reviews(reviews, finding_responses, include_non_blocking=True),
        human_follow_up=_human_review_follow_up(state),
        unresolved_findings=code_state.unresolved_findings() if code_state is not None else (),
        deferred_findings=code_state.deferred_findings() if code_state is not None else (),
        disagreed_findings=code_state.disagreed_findings() if code_state is not None else (),
        finding_line=format_finding_status,
        open_comments=_render_pr_comments(state.open_pr_comments(pr_comments)),
        deferred_comments=state.deferred_pr_comments(),
        disagreed_comments=state.disagreed_pr_comments(),
        indent_body=indent,
    )


def task_summary(state: WorkflowState) -> str:
    return state.task_text or tpl.SHIP_DEFAULT_TASK


def coordinate_prompt(state: CodeStateBase) -> str:
    prompt = _render(tpl.COORDINATE, task=state.task_text)
    if state.base_branch is not None:
        prompt += f"\n\nChoose a branch_name different from the base branch {state.base_branch!r}."
    return prompt


def task_check_prompt() -> str:
    return _render(tpl.TASK_CHECKER)


def implement_prompt(state: CodeStateBase) -> str:
    return _render(tpl.IMPLEMENT, head=state.head, task=state.task_text)


def simplify_prompt(state: CodeStateBase) -> str:
    return _render(
        tpl.SIMPLIFY,
        baseline=state.diff_base,
        head=state.head,
        task=state.task_text,
        human_decisions=state.human_decisions,
    )


def review_code_prompt(item: CodeReviewItem) -> str:
    return _render(
        tpl.REVIEW_CODE,
        baseline=item.baseline,
        reviewed_head=item.reviewed_head,
        task=item.task,
        human_decisions=item.human_decisions,
        prior_findings=item.prior_findings,
        declined_findings=item.declined_findings,
        human_instructions=item.human_instructions,
        finding_line=format_finding_status,
    )


def address_review_prompt(state: CodeStateBase) -> str:
    head = state.latest_code_review_head()
    reviews = state.code_reviews_for(state.revision, head) if head is not None else []
    return _render(
        tpl.ADDRESS_REVIEW,
        head=state.head,
        reviews=_render_code_reviews(reviews),
        human_instructions=state.address_review_instructions(),
        repeat_round=(
            state.proceed_with_instructions_escalation() is None
            and len(state.review_round_blocking_counts()) >= 2
        ),
    )


def ship_pr_prompt(state: ShipStateBase) -> str:
    pr_number = state.pr.number if state.pr is not None else state.initial_pr_number
    if pr_number is None:
        prompt = _render(tpl.SHIP_PR_INITIAL, head=state.head)
    else:
        prompt = _render(tpl.SHIP_PR_UPDATE, head=state.head, pr_number=pr_number)
    if state.base_branch is not None:
        prompt += f"\n\nUse `--base {quote(state.base_branch)}` when creating or updating the PR."
    return prompt


def merge_gate_prompt(state: ShipStateBase) -> str:
    pr = state.require_pr()
    attempt = pr.current
    assert attempt.context_ref is not None
    pr_head_sha = attempt.readiness.head_sha if attempt.readiness else attempt.head_sha
    return _render(
        tpl.MERGE_GATE,
        pr_number=pr.number,
        pr_head_sha=pr_head_sha,
        task=task_summary(state),
        context_ref=attempt.context_ref,
    )


def format_repair_cause(cause: RepairCause) -> str:
    return _render(tpl.REPAIR_CAUSE, cause=cause)


def resolve_pr_feedback_prompt(state: ShipStateBase) -> str:
    pr = state.require_pr()
    attempt = pr.current
    comments_only = state.approval_pending()
    readiness = attempt.repair_readiness or attempt.readiness
    blockers = readiness.blockers if readiness else ()
    if attempt.merge and not attempt.repair_readiness:
        blockers = attempt.merge.reasons
    verdict = state.effective_verdict()
    return _render(
        tpl.RESOLVE_PR_FEEDBACK,
        comments_only=comments_only,
        pr_number=pr.number,
        head=attempt.live_head,
        task=state.task_text,
        human_instructions=state.repair_instructions(),
        blockers=md.bullets(blockers),
        failing_checks=md.bullets(
            f"`{check.name}` — {check.detail or check.status}"
            for check in (readiness.checks if readiness else ())
            if check.required and check.status == "failed"
        ),
        gate_feedback=(
            None
            if comments_only
            else (verdict.reason if verdict and verdict.decision != "merge" else None)
        ),
        can_reply_to_gate=state.can_reply_to_gate(),
        pr_comments=_render_pr_comments(state.open_pr_comments()),
    )


def address_human_review_prompt(state: CodeState) -> str:
    assert state.human_code_reviews
    return _render(
        tpl.ADDRESS_HUMAN_REVIEW,
        head=state.head,
        review=state.human_code_reviews[-1].reply.model_dump_json(indent=2, exclude_none=True),
    )


def triage_human_follow_up_prompt(state: CodeState) -> str:
    assert state.human_code_reviews
    last_review = state.human_code_reviews[-1]
    assert last_review.coder_summary is not None
    return _render(
        tpl.TRIAGE_HUMAN_FOLLOW_UP,
        diff_range=f"{state.diff_base}..{state.head}",
        task=task_summary(state),
        review=last_review.reply.model_dump_json(indent=2, exclude_none=True),
        coder_summary=last_review.coder_summary,
    )


def pr_retrospective_prompt(item: PrRetrospectiveItem, rubric: str) -> str:
    return _render(
        tpl.PR_RETROSPECTIVE,
        pr_number=item.pr_number,
        pr_url=item.pr_url,
        head_sha=item.head_sha,
        merge_commit_sha=item.merge_commit_sha,
        rubric=rubric,
    )


def post_merge_triage_prompt(state: ShipStateBase, triggers: Sequence[str]) -> str:
    pr = state.require_pr()
    readiness = state.require_readiness()
    merge = pr.current.merge
    assert merge is not None
    diff = state.final_diff
    diff_summary = (
        f"{md.plural(diff.files, 'file')} (+{diff.added}/-{diff.deleted}, {diff.total} total)"
        if diff is not None
        else None
    )
    retrospectives = [
        {
            "rater": rating.rater,
            "scores_text": ", ".join(f"{axis}={score}" for axis, score in rating.scores.items()),
            "summary": rating.summary,
        }
        for rating in state.pr_retrospectives
    ]
    return _render(
        tpl.POST_MERGE_TRIAGE,
        pr_number=pr.number,
        pr_url=pr.url,
        pr_title=readiness.title.strip() or None,
        base_branch=readiness.base_branch,
        head_sha=merge.head_sha,
        merge_commit_sha=merge.merge_commit_sha,
        diff_summary=diff_summary,
        commit_count=state.commit_count,
        task=state.task_text,
        triggers=triggers,
        retrospectives=retrospectives,
    )


def gatekeeper_prompt(state: WorkflowState, wait: Wait, prior_waits: str | None) -> str:
    if isinstance(wait, waits.QuestionsWait):
        target: str | None = None
    elif isinstance(wait, waits.HtmlReviewWait):
        target = str(wait.page.path) if isinstance(wait.page, waits.File) else str(wait.page.url)
    else:
        raise TypeError(f"Unsupported wait type for gatekeeper: {type(wait).__name__}")
    return _render(
        tpl.GATEKEEPER,
        wait_type=wait.type,
        task=task_summary(state),
        target=target,
        request_json=wait.model_dump_json(indent=2, exclude_none=True, exclude_defaults=True),
        prior_waits=prior_waits,
    )
