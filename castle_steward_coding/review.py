"""Local multi-reviewer code-review loop and stuck-review escalation stage."""

from __future__ import annotations

from castle_steward_coding import git_ops, models, prompts, routing, summaries, tools, worktree
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.history import (
    STUCK_REVIEW_NODE,
    answered_waits,
    failed_agents_since_resume,
)
from castle_steward_coding.roles import CODER, REVIEWER
from castle_steward_coding.state import (
    CodeBaseStateUpdate,
    CodeStateBase,
    WorkflowStateUpdate,
    replace_latest_revision,
)
from castle_steward_engine import END, Graph, JobInfo, Turn, TurnFailedError, waits


def _reconcile_reviewers(state: CodeStateBase, job: JobInfo) -> WorkflowStateUpdate:
    if state.is_manual_setup():  # A manual team is never substituted or dropped.
        return {}
    assignment = state.assignment
    assert isinstance(assignment, routing.Assignment)
    rev = state.require_revision()
    checkout = state.workdir
    quota = job.agent_layer.quota(checkout)
    completed = state.completed_reviewer_profiles(state.revision, rev.head_sha)
    burned = failed_agents_since_resume(job, "review_code")
    cfg = state.require_config()
    try:
        reassigned = routing.reassign_reviewers(
            assignment,
            policy=cfg.routing,
            available=job.agent_layer.available_agents(checkout),
            quota=quota,
            burned_agents=burned,
            completed_profiles=completed,
            require_reviewer_skills=cfg.allowed_skills.reviewer is not None,
        )
    except ValueError as exc:
        recent = [
            f
            for f in state.review_failures
            if f.revision == state.revision
            and f.head_sha == rev.head_sha
            and f.agent.agent in burned
        ]
        if recent:
            raise TurnFailedError(
                f"{recent[-1].error} ({exc})", provider=recent[-1].agent.agent
            ) from exc
        raise
    if not reassigned.replaced and not reassigned.dropped_profiles:
        return {}
    summary_parts = [
        *(f"replaced {r.previous}->{r.replacement}" for r in reassigned.replaced),
        *(f"dropped {p}" for p in reassigned.dropped_profiles),
    ]
    job.warn(
        "reviewer_reassigned",
        f"Updated reviewers: {', '.join(summary_parts)}",
        details={
            "replaced": [
                {"previous": r.previous, "replacement": r.replacement} for r in reassigned.replaced
            ],
            "dropped": list(reassigned.dropped_profiles),
        },
    )
    if not any(r.profile not in completed for r in reassigned.assignment.reviewers):
        dropped = set(reassigned.dropped_profiles)
        if dropped and any(
            f.reviewer in dropped and f.disposition not in ("deferred", "disagreed")
            for f in state.blocking_findings(exclude_head=rev.head_sha)
        ):
            job.warn(
                "reviewer_dropped_blockers",
                "Dropped reviewer had prior blocking findings not reviewed by remaining reviewers",
                details={"dropped": [*sorted(dropped)]},
            )
    return {"assignment": reassigned.assignment}


def _step_dispatch_code_review(
    state: CodeStateBase, job: JobInfo, *, safe_worktree: bool, allow_reviewer_fallback: bool
) -> CodeBaseStateUpdate:
    update: CodeBaseStateUpdate = {}
    if safe_worktree:
        branch = worktree.require_safe_worktree(state.workdir, state.base_branch)
        rev = state.require_revision()
        if rev.review_branch is not None and branch != rev.review_branch:
            raise ValueError(f"Worktree is on {branch!r}, expected {rev.review_branch!r}.")
        worktree.require_clean_head(state.workdir, rev.head_sha)
        update.update(replace_latest_revision(state, review_branch=branch))
    if allow_reviewer_fallback:
        update.update(_reconcile_reviewers(state, job))
    items = [
        w
        for w in answered_waits(job, "human_code_review")
        if w.node != "human_code_review"
        or (isinstance(w.reply, waits.CodeReviewReply) and (w.reply.summary or w.reply.comments))
    ]
    decisions = prompts.format_human_waits(items)
    if decisions != state.human_decisions:
        update["human_decisions"] = decisions
    return update


def _step_collect_code_reviews(
    state: CodeStateBase, job: JobInfo, *, safe_worktree: bool, allow_reviewer_fallback: bool
) -> CodeBaseStateUpdate:
    rev = state.require_revision()
    if safe_worktree:
        try:
            restored, caches = worktree.verify_review_checkout(
                state.workdir, rev.head_sha, rev.review_branch, state.base_branch
            )
        except ValueError as exc:
            if not state.code_reviews_for(state.revision, rev.head_sha):
                raise
            # Raising here would replay collection with the same suspect verdicts.
            # Checkpoint their invalidation first. Dispatch blocks until the checkout is safe.
            return {
                "review_invalidations": [
                    models.ReviewInvalidation(
                        revision=state.revision,
                        head_sha=rev.head_sha,
                        review_count=len(state.code_reviews),
                        reason=str(exc),
                    )
                ]
            }
        if caches:
            job.warn(
                "review_python_caches_removed",
                f"Removed {len(caches)} untracked Python cache file(s) created during review: "
                f"{', '.join(caches[:5])}",
            )
        if restored:
            job.warn(
                "review_worktree_reattached",
                f"HEAD detached during review. Reattached {rev.review_branch!r} at {rev.head_sha}.",
            )
    if state.is_manual_setup():
        if missing := state.missing_reviewers_for(state.revision, rev.head_sha):
            names = ", ".join(r.profile for r in missing)
            raise ValueError(f"Manual code review missing completed reviewer(s): {names}")
        return {**replace_latest_revision(state, review_rounds=rev.review_rounds + 1)}
    if allow_reviewer_fallback and state.missing_reviewers_for(state.revision, rev.head_sha):
        update: CodeBaseStateUpdate = {**_reconcile_reviewers(state, job)}
        updated_assignment = update.get("assignment") or state.require_assignment()
        completed = state.completed_reviewer_profiles(state.revision, rev.head_sha)
        if any(r.profile not in completed for r in updated_assignment.reviewers):
            return update
        update.update(replace_latest_revision(state, review_rounds=rev.review_rounds + 1))
        return update
    return {**replace_latest_revision(state, review_rounds=rev.review_rounds + 1)}


def _code_review_items(state: CodeStateBase) -> list[models.CodeReviewItem]:
    assignment = state.require_assignment()
    rev = state.require_revision()
    blocking = state.blocking_findings(exclude_head=rev.head_sha)
    open_blocking = tuple(f for f in blocking if f.disposition not in ("deferred", "disagreed"))
    declined = state.declined_findings(revision=state.revision)
    human_instructions = state.review_code_instructions()
    reviewer_skills = state.require_config().allowed_skills.reviewer
    targets = state.missing_reviewers_for(state.revision, rev.head_sha)
    active_profiles = {r.profile for r in assignment.reviewers}
    orphaned = tuple(f for f in open_blocking if f.reviewer not in active_profiles)
    orphan_owner: str | None = None
    if orphaned and targets:
        prior_head = state.latest_code_review_head(exclude_head=rev.head_sha)
        prior_reviewers = (
            state.completed_reviewer_profiles(state.revision, prior_head)
            if prior_head is not None
            else frozenset()
        )
        orphan_owner = next(
            (r.profile for r in targets if r.profile not in prior_reviewers), targets[0].profile
        )
    return [
        models.CodeReviewItem(
            reviewer=r.profile,
            session=state.reviewer_session(r.profile),
            agent=r.agent,
            checkout=state.workdir,
            task=prompts.task_summary(state),
            revision=state.revision,
            baseline=rev.base_sha,
            reviewed_head=rev.head_sha,
            human_decisions=state.human_decisions,
            human_instructions=human_instructions,
            prior_findings=tuple(f for f in open_blocking if f.reviewer == r.profile)
            + (orphaned if r.profile == orphan_owner else ()),
            declined_findings=declined,
            allowed_skills=reviewer_skills,
            allow_fallback=not state.is_manual_setup(),
        )
        for r in targets
    ]


def _route_code_reviews(state: CodeStateBase) -> str:
    rev = state.require_revision()
    if state.missing_reviewers_for(state.revision, rev.head_sha):
        return "retry"
    if state.code_reviews_clean(head_sha=state.head):
        return "clean"
    return "limit" if rev.review_rounds >= state.review_round_limit() else "address"


def _route_address_review(state: CodeStateBase) -> str:
    if state.proceed_with_instructions_escalation() is not None:
        return "proceed"
    return "review" if state.head != state.latest_code_review_head() else "proceed"


def _route_review_escalation(state: CodeStateBase) -> str:
    assert state.review_escalations
    return state.review_escalations[-1].action.value


def _on_review_response(
    state: CodeStateBase, resp: tools.ReviewResponseSubmission
) -> CodeBaseStateUpdate:
    head = git_ops.head_sha(state.workdir)
    update: CodeBaseStateUpdate = {"finding_responses": list(resp.responses)}
    if head != state.head:
        update.update(replace_latest_revision(state, head_sha=head))
    return update


def _on_review_failed(item: models.CodeReviewItem, exc: TurnFailedError) -> CodeBaseStateUpdate:
    if not item.allow_fallback:
        raise exc
    return {
        "review_failures": [
            models.ReviewerFailure(
                revision=item.revision,
                head_sha=item.reviewed_head,
                reviewer=item.reviewer,
                agent=item.agent,
                error=str(exc).strip() or "Reviewer turn failed",
            )
        ]
    }


def _address_review_turn(state: CodeStateBase, *, safe_worktree: bool) -> Turn:
    checkout = state.workdir
    if safe_worktree:
        worktree.require_safe_worktree(checkout, state.base_branch)
    return Turn(
        session="coder",
        prompt=prompts.address_review_prompt(state),
        context={
            "checkout": str(checkout),
            "base_branch": state.base_branch,
            "baseline": state.head,
            "finding_ids": [
                f.id for r in state.blocking_code_reviews() for f in r.blocking_findings
            ],
            "safe_worktree": safe_worktree,
        },
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=state.require_config().allowed_skills.coder,
    )


def add_code_review_loop[S: CodeStateBase](
    g: Graph[S],
    *,
    after_review: str,
    on_limit: str,
    allow_reviewer_fallback: bool = True,
    safe_worktree: bool = True,
) -> None:
    g.step(
        "dispatch_code_review",
        lambda s, j: _step_dispatch_code_review(
            s, j, safe_worktree=safe_worktree, allow_reviewer_fallback=allow_reviewer_fallback
        ),
    )
    g.agent(
        "review_code",
        role=REVIEWER,
        expects=tools.CodeReviewFindings,
        ask=lambda item: Turn(
            session=item.session_name,
            prompt=prompts.review_code_prompt(item),
            context={"open_finding_ids": [f.id for f in item.prior_findings]},
            agent=item.agent,
            workdir=item.checkout,
            allowed_skills=item.allowed_skills,
        ),
        then=lambda item, r: {"code_reviews": [item.to_review(r)]},
        on_failed=_on_review_failed if allow_reviewer_fallback else None,
        summary=summaries.review_code,
    )
    g.step(
        "collect_code_reviews",
        lambda s, j: _step_collect_code_reviews(
            s, j, safe_worktree=safe_worktree, allow_reviewer_fallback=allow_reviewer_fallback
        ),
        summary=summaries.collect_code_reviews,
    )
    g.agent(
        "address_review",
        role=CODER,
        expects=tools.ReviewResponseSubmission,
        ask=lambda s: _address_review_turn(s, safe_worktree=safe_worktree),
        then=_on_review_response,
        summary=summaries.address_review,
    )
    g.fan_out("dispatch_code_review", "review_code", models.CodeReviewItem, _code_review_items)
    g.edge("review_code", "collect_code_reviews")
    targets = {"clean": after_review, "address": "address_review", "limit": on_limit}
    if allow_reviewer_fallback or safe_worktree:
        targets["retry"] = "dispatch_code_review"
    g.branch("collect_code_reviews", _route_code_reviews, targets)
    g.branch(
        "address_review",
        _route_address_review,
        {"review": "dispatch_code_review", "proceed": after_review},
    )


def add_review_escalation[S: CodeStateBase](g: Graph[S], *, after_review: str) -> None:
    g.wait(
        STUCK_REVIEW_NODE,
        ask=coding_waits.ask_code_review_stuck,
        then=coding_waits.on_code_review_stuck,
    )
    g.branch(
        STUCK_REVIEW_NODE,
        _route_review_escalation,
        {
            models.ReviewEscalationAction.RETRY.value: "address_review",
            models.ReviewEscalationAction.PROCEED.value: after_review,
            models.ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS.value: "address_review",
            models.ReviewEscalationAction.ABORT.value: END,
        },
    )
