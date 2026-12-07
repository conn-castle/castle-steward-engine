"""Local multi-reviewer code-review loop and stuck-review escalation stage."""

from __future__ import annotations

from typing import Any

from castle_steward_coding import github, models, prompts, tools
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.roles import (
    CODER,
    REVIEWER,
    replace_latest_revision,
    revision_of,
    setup_of,
)
from castle_steward_engine import END, Graph, JobInfo, Turn


def _step_dispatch_code_review(_state: models.WorkflowState, _job: JobInfo) -> dict[str, Any]:
    return {}


def _step_collect_code_reviews(state: models.WorkflowState, _job: JobInfo) -> dict[str, Any]:
    return replace_latest_revision(state, review_rounds=revision_of(state).review_rounds + 1)


def _code_review_items(state: models.WorkflowState) -> list[models.CodeReviewItem]:
    assert state.assignment is not None
    rev = revision_of(state)
    blocking = state.blocking_findings()
    human_instructions = state.review_code_instructions()
    reviewer_skills = setup_of(state).config.allowed_skills.reviewer
    return [
        models.CodeReviewItem(
            reviewer=r.profile,
            agent=r.agent,
            checkout=state.input.checkout,
            task=prompts.task_summary(state),
            revision=state.revision,
            baseline=rev.base_sha,
            reviewed_head=rev.head_sha,
            human_instructions=human_instructions,
            prior_findings=tuple(f for f in blocking if f.reviewer == r.profile),
            allowed_skills=reviewer_skills,
        )
        for r in state.assignment.reviewers
    ]


def _route_code_reviews(state: models.WorkflowState) -> str:
    if state.code_reviews_clean(head_sha=state.head):
        return "clean"
    rev = revision_of(state)
    if rev.review_rounds < (rev.max_review_rounds or setup_of(state).config.max_code_review_rounds):
        return "address"
    return "limit"


def _route_address_review(state: models.WorkflowState) -> str:
    if state.proceed_with_instructions_escalation() is not None:
        return "proceed"
    return "review" if state.head != state.latest_code_review_head() else "stalled"


def _route_review_escalation(state: models.WorkflowState) -> str:
    assert state.review_escalations
    return state.review_escalations[-1].action.value


def _on_review_response(
    state: models.WorkflowState, resp: tools.ReviewResponseSubmission
) -> dict[str, Any]:
    head = github.head_sha(state.input.checkout)
    update: dict[str, Any] = {"finding_responses": list(resp.responses)}
    if head != state.head:
        update.update(replace_latest_revision(state, head_sha=head))
    return update


def add_code_review_loop[S: models.WorkflowState](
    g: Graph[S], *, after_review: str, on_limit: str
) -> None:
    g.step("dispatch_code_review", _step_dispatch_code_review)
    g.agent(
        "review_code",
        role=REVIEWER,
        expects=tools.CodeReviewFindings,
        ask=lambda item: Turn(
            session=f"reviewer:{item.reviewer}",
            prompt=prompts.review_code_prompt(item),
            context={"open_finding_ids": [f.id for f in item.prior_findings]},
            agent=item.agent,
            workdir=item.checkout,
            allowed_skills=item.allowed_skills,
        ),
        then=lambda item, r: {"code_reviews": [item.to_review(r)]},
    )
    g.step("collect_code_reviews", _step_collect_code_reviews)
    g.agent(
        "address_review",
        role=CODER,
        expects=tools.ReviewResponseSubmission,
        ask=lambda s: Turn(
            session="coder",
            prompt=prompts.address_review_prompt(s),
            context={
                "checkout": str(s.input.checkout),
                "baseline": s.head,
                "finding_ids": [
                    f.id for r in s.blocking_code_reviews() for f in r.blocking_findings
                ],
            },
            agent=s.coder_agent(),
            workdir=s.input.checkout,
            allowed_skills=setup_of(s).config.allowed_skills.coder,
        ),
        then=_on_review_response,
    )
    g.fan_out("dispatch_code_review", "review_code", models.CodeReviewItem, _code_review_items)
    g.edge("review_code", "collect_code_reviews")
    g.branch(
        "collect_code_reviews",
        _route_code_reviews,
        {"clean": after_review, "address": "address_review", "limit": on_limit},
    )
    g.branch(
        "address_review",
        _route_address_review,
        {"review": "dispatch_code_review", "proceed": after_review, "stalled": on_limit},
    )


def add_review_escalation[S: models.WorkflowState](g: Graph[S], *, after_review: str) -> None:
    g.wait(
        "escalate_code_review_stuck",
        ask=coding_waits.ask_code_review_stuck,
        then=coding_waits.on_code_review_stuck,
    )
    g.branch(
        "escalate_code_review_stuck",
        _route_review_escalation,
        {
            models.ReviewEscalationAction.RETRY.value: "address_review",
            models.ReviewEscalationAction.PROCEED.value: after_review,
            models.ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS.value: "address_review",
            models.ReviewEscalationAction.ABORT.value: END,
        },
    )
