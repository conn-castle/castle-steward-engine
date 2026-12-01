"""Declarative coding workflows built strictly on top-level `castle_steward_engine` exports."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import JsonValue

from castle_steward_coding import github, models, prompts, routing, tools
from castle_steward_engine import (
    END,
    AgentSpec,
    AvailableAgent,
    Graph,
    JobInfo,
    Role,
    Turn,
    Wait,
    Workflow,
)

_READ_ONLY_FILE_MODE = 0o444
_PROBE_ARTIFACT_NAME = "probe.md"
_PLAN_ARTIFACT_TEMPLATE = "plan-v{version}.md"
_MERGE_CONTEXT_ARTIFACT_TEMPLATE = "merge-context-a{attempt}.md"

# --- Completion checks ---


def _require_check_ctx(context: dict[str, JsonValue], key: str) -> JsonValue:
    val = context.get(key)
    if val is None:
        raise ValueError(f"Completion check context missing required key {key!r}")
    return val


def _check_commit(context: dict[str, JsonValue]) -> models.VerifiedCommit:
    checkout = Path(str(_require_check_ctx(context, "checkout")))
    baseline = str(_require_check_ctx(context, "baseline"))
    require_new = bool(_require_check_ctx(context, "require_new_commit"))
    head = github.verify_commit_lineage(
        checkout, baseline_sha=baseline, require_new_commit=require_new
    )
    return models.VerifiedCommit(head_sha=head)


def _check_pr(context: dict[str, JsonValue]) -> models.VerifiedPr:
    checkout = Path(str(_require_check_ctx(context, "checkout")))
    expected_head = str(_require_check_ctx(context, "expected_head"))
    raw_pr = context.get("expected_pr")
    if raw_pr is not None and type(raw_pr) is not int:
        raise ValueError(f"Completion check context 'expected_pr' must be int, got {raw_pr!r}")
    pr_number, head = github.verify_shipped_pr(
        checkout, expected_head=expected_head, expected_pr=raw_pr
    )
    return models.VerifiedPr(pr_number=pr_number, head_sha=head)


# --- Roles ---


ORCHESTRATOR = Role(
    name="orchestrator",
    tools={
        "submit_assessment": tools.TaskAssessment,
        "submit_repair_triage": tools.RepairTriage,
        "submit_gate_decision": tools.MergeGateDecision,
    },
    can_ask_human=True,
)
CODER = Role(
    name="coder",
    tools={
        "submit_plan": tools.WrittenPlan,
        "submit_review_response": tools.ReviewResponseSubmission,
        "submit_pr_resolution": tools.PrResolutionSubmission,
    },
    checks={"commit": _check_commit, "pr": _check_pr},
    can_ask_human=True,
)
REVIEWER = Role(
    name="reviewer",
    tools={
        "submit_plan_review": tools.PlanReviewFindings,
        "submit_code_review": tools.CodeReviewFindings,
    },
    can_ask_human=False,
)


# --- Step & routing helpers ---


def _setup(state: models.WorkflowState) -> models.RunSetup:
    assert state.setup is not None
    return state.setup


def _pr(state: models.ShipStateBase) -> models.PullRequest:
    assert state.pr is not None
    return state.pr


def _readiness(state: models.ShipStateBase) -> github.PrReadiness:
    readiness = _pr(state).current.readiness
    assert readiness is not None
    return readiness


def _revision(state: models.WorkflowState) -> models.CodeRevision:
    rev = state.current_revision
    assert rev is not None
    return rev


def _replace_latest_revision(state: models.WorkflowState, **changes: Any) -> dict[str, Any]:
    updated = models.validated_replace(_revision(state), **changes)
    return {"revisions": (*state.revisions[:-1], updated)}


def _artifact_mirror_rel_path(mirror_root: Path, job_id: UUID, name: str) -> Path:
    return mirror_root / str(job_id) / name


def _require_ignored_artifact_path(checkout: Path, mirror_root: Path, rel_path: Path) -> None:
    if not github.is_ignored(checkout, rel_path):
        raise ValueError(
            f"Artifact cache path {rel_path.as_posix()!r} is not gitignored in {checkout}; "
            f"ensure {mirror_root.as_posix()!r} is ignored by Git."
        )


def _atomic_write_text(path: Path, content: str, *, read_only: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
        if read_only:
            os.chmod(tmp_path, _READ_ONLY_FILE_MODE)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _mirror_artifact(
    checkout: Path, mirror_root: Path, job: JobInfo, name: str, content: str
) -> str:
    rel_path = _artifact_mirror_rel_path(mirror_root, job.job_id, name)
    _require_ignored_artifact_path(checkout, mirror_root, rel_path)
    _atomic_write_text(checkout / rel_path, content, read_only=True)
    return rel_path.as_posix()


def _write_artifact(
    checkout: Path, mirror_root: Path, job: JobInfo, name: str, content: str
) -> str:
    _atomic_write_text(job.artifacts_dir / name, content, read_only=False)
    return _mirror_artifact(checkout, mirror_root, job, name, content)


def _sync_latest_plan_mirror(state: models.WorkflowState, job: JobInfo) -> None:
    if (plan := state.latest_plan) is not None and plan.ref is not None:
        _mirror_artifact(
            state.input.checkout,
            _setup(state).config.artifact_mirror_dir,
            job,
            Path(plan.ref).name,
            plan.text,
        )


def _remove_mirror_dir(checkout: Path, mirror_root: Path, job_id: UUID) -> None:
    mirror_dir = checkout / mirror_root / str(job_id)
    if mirror_dir.exists():
        shutil.rmtree(mirror_dir)


def _step_collect_code_reviews(state: models.WorkflowState, _job: JobInfo) -> dict[str, Any]:
    return _replace_latest_revision(state, review_rounds=_revision(state).review_rounds + 1)


def _eligible_agents(job: JobInfo, checkout: Path) -> dict[str, AvailableAgent]:
    avail = job.available_agents(checkout)
    return {name: info for name, info in avail.items() if info.session_mcp}


def _prepare_checkout_and_eligible(
    checkout: Path, config: models.CodingConfig, job: JobInfo
) -> tuple[Path, dict[str, AvailableAgent]]:
    verified_checkout = github.verify_checkout_root(checkout)
    _require_ignored_artifact_path(
        verified_checkout,
        config.artifact_mirror_dir,
        _artifact_mirror_rel_path(config.artifact_mirror_dir, job.job_id, _PROBE_ARTIFACT_NAME),
    )
    eligible = _eligible_agents(job, verified_checkout)
    if not eligible:
        raise ValueError("No available agents support session-scoped MCP (session_mcp=True)")
    return verified_checkout, eligible


def _resolve_common_setup(
    state: models.CodeState | models.ShipStateBase, job: JobInfo
) -> tuple[Path, models.CodingConfig, dict[str, AvailableAgent], AgentSpec]:
    config = state.input.config or models.CodingSettings().to_config()
    checkout, eligible = _prepare_checkout_and_eligible(state.input.checkout, config, job)
    orchestrator = routing.resolve_agent(state.input.orchestrator or config.orchestrator, eligible)
    return checkout, config, eligible, orchestrator


def _step_resolve_setup(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    _checkout, config, _eligible, orchestrator = _resolve_common_setup(state, job)
    return {"setup": models.RunSetup(config=config, orchestrator=orchestrator)}


def _step_resolve_ship_setup(state: models.ShipState, job: JobInfo) -> dict[str, Any]:
    checkout, config, eligible, orchestrator = _resolve_common_setup(state, job)
    head = github.head_sha(checkout)
    probed = github.probe_ship_pr(checkout, expected_head=head, expected_pr=state.input.pr_number)
    assignment = routing.assign_agents(
        difficulty=state.input.difficulty,
        needs_plan=False,
        policy=config.routing,
        eligible=eligible,
        quota=job.agent_quota(checkout),
    )
    update: dict[str, Any] = {
        "setup": models.RunSetup(config=config, orchestrator=orchestrator),
        "assignment": assignment,
        "revisions": (models.CodeRevision(base_sha=head, head_sha=head),),
    }
    if probed is not None:
        pr_num, pr_head = probed
        update["pr"] = models.PullRequest.ship(None, number=pr_num, head_sha=pr_head)
    return update


def _step_assign_agents(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    setup = _setup(state)
    coord = state.coordination
    assert coord is not None
    eligible = _eligible_agents(job, state.input.checkout)
    quota = job.agent_quota(state.input.checkout)
    assignment = routing.assign_agents(
        difficulty=coord.difficulty,
        needs_plan=coord.needs_plan,
        policy=setup.config.routing,
        eligible=eligible,
        quota=quota,
    )
    return {"assignment": assignment}


def _step_save_plan(state: models.CodeStateBase, job: JobInfo) -> dict[str, Any]:
    plan = state.latest_plan
    assert plan is not None
    ref = _write_artifact(
        state.input.checkout,
        _setup(state).config.artifact_mirror_dir,
        job,
        _PLAN_ARTIFACT_TEMPLATE.format(version=len(state.plans)),
        plan.text,
    )
    updated = models.validated_replace(plan, ref=ref)
    return {"plans": (*state.plans[:-1], updated)}


def _step_collect_plan_reviews(state: models.CodeStateBase, job: JobInfo) -> dict[str, Any]:
    _sync_latest_plan_mirror(state, job)
    return {}


def _step_record_baseline(state: models.CodeStateBase, job: JobInfo) -> dict[str, Any]:
    _sync_latest_plan_mirror(state, job)
    sha = github.head_sha(state.input.checkout)
    return {"revisions": (models.CodeRevision(base_sha=sha, head_sha=sha),)}


def _step_dispatch_code_review(state: models.WorkflowState, job: JobInfo) -> dict[str, Any]:
    _sync_latest_plan_mirror(state, job)
    return {}


def _step_post_pr_replies(state: models.ShipStateBase, _job: JobInfo) -> dict[str, Any]:
    pending = state.unposted_pr_replies()
    if not pending:
        return {}
    pr = _pr(state)
    item = pending[0]
    reply_id = github.post_pr_comment_reply(
        state.input.checkout,
        pr.number,
        item.comment,
        item.reply_body(pr.current.head_sha),
    )
    return {
        "posted_pr_replies": [
            models.PostedPrReply(
                comment_id=item.comment.id,
                target_version=item.comment.version,
                kind=item.comment.kind,
                reply_id=reply_id,
            )
        ]
    }


def _step_check_readiness(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    if pr.current.readiness is not None:
        pr = models.PullRequest.ship(pr, number=pr.number, head_sha=pr.current.head_sha)
    cfg = _setup(state).config
    readiness = github.wait_for_readiness(
        state.input.checkout,
        head=pr.current.head_sha,
        pr_number=pr.number,
        poll_seconds=cfg.readiness_poll_seconds,
        timeout_seconds=cfg.readiness_timeout_seconds,
        check_stop=job.check_stop,
    )
    comments = github.fetch_pr_comments(
        state.input.checkout,
        pr.number,
        excluded_reply_ids=state.excluded_reply_ids(),
    )
    updated_pr = pr.update_current(readiness=readiness)
    preview_state = models.validated_replace(state, pr=updated_pr, pr_comments=comments)
    context_ref = _write_artifact(
        state.input.checkout,
        cfg.artifact_mirror_dir,
        job,
        _MERGE_CONTEXT_ARTIFACT_TEMPLATE.format(attempt=len(updated_pr.attempts)),
        prompts.render_merge_gate_context(preview_state, updated_pr),
    )
    return {
        "pr": updated_pr.update_current(context_ref=context_ref),
        "pr_comments": comments,
    }


def _step_merge_exact_head(state: models.ShipStateBase, _job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    readiness = _readiness(state)
    cfg = _setup(state).config
    result, live_comments = github.merge_pr_exact_head(
        state.input.checkout,
        readiness.pr_number,
        readiness.head_sha,
        merge_method=cfg.merge_method,
        expected_comment_keys=frozenset(c.key for c in state.pr_comments),
        excluded_reply_ids=state.excluded_reply_ids(),
    )
    update: dict[str, Any] = {"pr": pr.update_current(merge=result)}
    if live_comments is not None:
        update["pr_comments"] = live_comments
    if result.status == "readiness_changed":
        update["retries"] = models.validated_replace(
            state.retries, readiness_checks=state.retries.readiness_checks + 1
        )
    return update


def _step_verify_merge(state: models.ShipStateBase, _job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    readiness = pr.current.readiness
    assert readiness is not None
    verified = github.verify_pr_merged(
        state.input.checkout, readiness.pr_number, readiness.head_sha
    )
    return {"pr": pr.update_current(merge=verified)}


def _step_cleanup(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    readiness = pr.current.readiness
    merge = pr.current.merge
    assert readiness is not None and merge is not None
    cleaned = github.cleanup_merged_branch(state.input.checkout, readiness.pr_number)
    _remove_mirror_dir(state.input.checkout, _setup(state).config.artifact_mirror_dir, job.job_id)
    updated_merge = models.validated_replace(merge, cleaned_branch=cleaned)
    return {"pr": pr.update_current(merge=updated_merge)}


def _step_cleanup_mirror(state: models.WorkflowState, job: JobInfo) -> dict[str, Any]:
    _remove_mirror_dir(state.input.checkout, _setup(state).config.artifact_mirror_dir, job.job_id)
    return {}


def _plan_review_items(state: models.CodeStateBase) -> list[models.PlanReviewItem]:
    assert state.assignment is not None
    plan = state.latest_plan
    assert plan is not None and plan.ref is not None
    return [
        models.PlanReviewItem(
            reviewer=r.profile,
            agent=r.agent,
            checkout=state.input.checkout,
            task=prompts.task_summary(state),
            plan_ref=plan.ref,
        )
        for r in state.assignment.reviewers
    ]


def _code_review_items(state: models.WorkflowState) -> list[models.CodeReviewItem]:
    assert state.assignment is not None
    rev = _revision(state)
    plan = state.latest_plan
    blocking = state.blocking_findings()
    human_instructions = (
        state.review_code_instructions()
        if isinstance(state, models.ReviewEscalationState)
        else None
    )
    return [
        models.CodeReviewItem(
            reviewer=r.profile,
            agent=r.agent,
            checkout=state.input.checkout,
            task=prompts.task_summary(state),
            revision=state.revision,
            baseline=rev.base_sha,
            reviewed_head=rev.head_sha,
            plan_ref=plan.ref if plan else None,
            human_instructions=human_instructions,
            prior_findings=tuple(f for f in blocking if f.reviewer == r.profile),
        )
        for r in state.assignment.reviewers
    ]


def _pr_ref(readiness: github.PrReadiness) -> models.PrRef:
    return models.PrRef(
        number=readiness.pr_number,
        url=readiness.url,
        head_sha=readiness.head_sha,
        base_branch=readiness.base_branch,
        head_branch=readiness.head_branch,
    )


def _ask_approval(state: models.ShipStateBase) -> Wait:
    pr = _pr(state)
    readiness = _readiness(state)
    verdict = pr.current.verdict
    assert verdict is not None
    payload = models.MergeApprovalPayload(
        pr=_pr_ref(readiness),
        gate=verdict,
        unresolved_findings=state.unresolved_findings(),
        deferred_findings=state.deferred_findings(),
        deferred_pr_comments=state.deferred_pr_comments(),
        disagreed_pr_comments=state.disagreed_pr_comments(),
        context_ref=pr.current.context_ref,
    )
    return Wait(
        kind="merge_approval",
        prompt=(
            f"Approve merging PR #{readiness.pr_number} ({github.short_sha(readiness.head_sha)})?"
        ),
        payload=payload.model_dump(mode="json"),
    )


def _ask_review_escalation(state: models.ReviewEscalationState) -> Wait:
    cause = prompts.review_escalation_cause(state)
    reason = prompts.review_escalation_reason(state)
    rev = _revision(state)
    payload = models.ReviewEscalationPayload(
        cause=cause,
        base_sha=rev.base_sha,
        head_sha=rev.head_sha,
        review_rounds=rev.review_rounds,
        max_review_rounds=_setup(state).config.max_code_review_rounds,
        blocking_findings=state.blocking_findings(),
    )
    return Wait(
        kind="review_escalation",
        prompt=f"Code review escalated at {github.short_sha(rev.head_sha)}: {reason}",
        payload=payload.model_dump(mode="json"),
    )


def _ask_escalation(state: models.ShipStateBase) -> Wait:
    reason = prompts.escalation_reason(state)
    attempt = _pr(state).current
    readiness = _readiness(state)
    cause = state.repair_cause()
    assert cause is not None
    payload = models.PrEscalationPayload(
        pr=_pr_ref(readiness),
        cause=cause,
        gate=attempt.verdict,
        context_ref=attempt.context_ref,
    )
    return Wait(
        kind="escalation",
        prompt=f"Workflow escalated after revision {state.revision}: {reason}",
        payload=payload.model_dump(mode="json"),
    )


def _route_coordination(state: models.CodeStateBase) -> str:
    return "plan" if (state.coordination and state.coordination.needs_plan) else "implement"


def _route_plan_reviews(state: models.CodeStateBase) -> str:
    return "skip" if state.plan_reviews_clean() else "revise"


def _route_repair_triage(state: models.ShipStateBase) -> str:
    rev = state.current_revision
    assert rev is not None and rev.triage is not None and rev.triage.head_sha == rev.head_sha
    return "review" if rev.triage.needs_code_review else "skip"


def _route_code_reviews(state: models.WorkflowState) -> str:
    if state.code_reviews_clean(head_sha=state.head):
        return "clean"
    if _revision(state).review_rounds < _setup(state).config.max_code_review_rounds:
        return "address"
    return "limit"


def _route_address_review(state: models.WorkflowState) -> str:
    if (
        isinstance(state, models.ReviewEscalationState)
        and state.proceed_with_instructions_escalation() is not None
    ):
        return "proceed"
    return "review" if state.head != state.latest_code_review_head() else "stalled"


def _route_review_escalation(state: models.ReviewEscalationState) -> str:
    assert state.review_escalations
    return state.review_escalations[-1].action


def _route_post_pr_replies(state: models.ShipStateBase) -> str:
    return "more" if state.unposted_pr_replies() else "done"


def _route_resolve_pr_blockers(state: models.ShipStateBase) -> str:
    return "triage" if state.head != _pr(state).current.head_sha else "post_replies"


def _route_merge_gate(state: models.ShipStateBase) -> str:
    attempt = _pr(state).current
    cfg = _setup(state).config
    assert attempt.verdict is not None
    ready = bool(attempt.readiness and attempt.readiness.ready)
    if attempt.verdict.decision == "escalate":
        return "escalate"
    if (
        attempt.verdict.decision == "request_changes"
        or not ready
        or state.open_required_pr_comments()
    ):
        return (
            "resolve" if state.retries.auto_resolutions < cfg.max_auto_resolutions else "escalate"
        )
    if attempt.verdict.decision == "request_human_approval":
        return "approve"
    return "merge" if cfg.allow_unattended_merge else "approve"


def _route_approval(state: models.ShipStateBase) -> str:
    return (
        "merge"
        if (state.pr and state.pr.current.approval and state.pr.current.approval.approved)
        else "stop"
    )


def _route_escalation(state: models.ShipStateBase) -> str:
    return "stop" if (state.escalations and state.escalations[-1].action == "abort") else "retry"


def _route_merge_result(state: models.ShipStateBase) -> str:
    merge = _pr(state).current.merge
    cfg = _setup(state).config
    assert merge is not None
    if merge.status == "merged":
        return "merged"
    if state.retries.readiness_checks <= cfg.max_readiness_retries:
        return "readiness_changed"
    return "escalate"


def _route_ship_entry(state: models.ShipStateBase) -> str:
    return "check" if state.pr is not None else "ship"


# --- Declarative graph ---


def _apply_review_response(
    state: models.WorkflowState, resp: tools.ReviewResponseSubmission
) -> dict[str, Any]:
    update: dict[str, Any] = {"finding_responses": list(resp.responses)}
    if resp.head_sha != state.head:
        update.update(_replace_latest_revision(state, head_sha=resp.head_sha))
    return update


def _add_code_review_loop[S: models.WorkflowState](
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
        ),
        then=_apply_review_response,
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


def _add_review_escalation[S: models.ReviewEscalationState](
    g: Graph[S], *, after_review: str
) -> None:
    g.wait(
        "escalate_review",
        reply=models.ReviewEscalationReply,
        ask=_ask_review_escalation,
        then=lambda s, reply: {
            "review_escalations": [
                models.ReviewEscalationRecord(
                    revision=s.revision,
                    head_sha=_revision(s).head_sha,
                    reason=prompts.review_escalation_reason(s),
                    action=reply.action,
                    instructions=reply.instructions,
                )
            ],
            **(_replace_latest_revision(s, review_rounds=0) if reply.action == "retry" else {}),
        },
    )
    g.branch(
        "escalate_review",
        _route_review_escalation,
        {
            "retry": "address_review",
            "proceed": after_review,
            "proceed_with_instructions": "address_review",
            "abort": END,
        },
    )


def _add_code_stage[S: models.CodeStateBase](
    g: Graph[S],
    *,
    after_review: str,
    on_review_limit: str,
    resolve_setup: Callable[[S, JobInfo], dict[str, Any]],
    assign_agents: Callable[[S, JobInfo], dict[str, Any]],
) -> None:
    g.step("resolve_setup", resolve_setup)
    g.agent(
        "coordinate",
        role=ORCHESTRATOR,
        expects=tools.TaskAssessment,
        ask=lambda s: Turn(
            session="orchestrator:coordinate",
            prompt=prompts.coordinate_prompt(s),
            agent=_setup(s).orchestrator,
            workdir=s.input.checkout,
        ),
        then=lambda _s, r: {
            "coordination": models.TaskClassification(
                difficulty=r.difficulty, needs_plan=r.needs_plan, rationale=r.rationale
            )
        },
    )
    g.step("assign_agents", assign_agents)
    g.agent(
        "write_plan",
        role=CODER,
        expects=tools.WrittenPlan,
        ask=lambda s: Turn(
            session="coder",
            prompt=prompts.write_plan_prompt(s),
            agent=s.coder_agent(),
            workdir=s.input.checkout,
        ),
        then=lambda s, r: {"plans": (*s.plans, models.PlanVersion(text=r.plan))},
    )
    g.step("save_plan", _step_save_plan)
    g.agent(
        "review_plan",
        role=REVIEWER,
        expects=tools.PlanReviewFindings,
        ask=lambda item: Turn(
            session=f"reviewer:{item.reviewer}",
            prompt=prompts.review_plan_prompt(item),
            agent=item.agent,
            workdir=item.checkout,
        ),
        then=lambda item, r: {"plan_reviews": [item.to_review(r)]},
    )
    g.step("collect_plan_reviews", _step_collect_plan_reviews)
    g.agent(
        "revise_plan",
        role=CODER,
        expects=tools.WrittenPlan,
        ask=lambda s: Turn(
            session="coder",
            prompt=prompts.revise_plan_prompt(s),
            agent=s.coder_agent(),
            workdir=s.input.checkout,
        ),
        then=lambda s, r: {"plans": (*s.plans, models.PlanVersion(text=r.plan))},
    )
    g.step("save_revised_plan", _step_save_plan)
    g.step("record_baseline", _step_record_baseline)
    g.agent(
        "implement",
        role=CODER,
        expects=models.VerifiedCommit,
        check="commit",
        ask=lambda s: Turn(
            session="coder",
            prompt=prompts.implement_prompt(s),
            context={
                "checkout": str(s.input.checkout),
                "baseline": s.head,
                "require_new_commit": True,
            },
            agent=s.coder_agent(),
            workdir=s.input.checkout,
        ),
        then=lambda s, r: _replace_latest_revision(s, head_sha=r.head_sha),
    )
    _add_code_review_loop(g, after_review=after_review, on_limit=on_review_limit)

    g.entry("resolve_setup")
    g.edge("resolve_setup", "coordinate")
    g.edge("coordinate", "assign_agents")
    g.branch(
        "assign_agents",
        _route_coordination,
        {"plan": "write_plan", "implement": "record_baseline"},
    )
    g.edge("write_plan", "save_plan")
    g.fan_out("save_plan", "review_plan", models.PlanReviewItem, _plan_review_items)
    g.edge("review_plan", "collect_plan_reviews")
    g.branch(
        "collect_plan_reviews",
        _route_plan_reviews,
        {"skip": "record_baseline", "revise": "revise_plan"},
    )
    g.edge("revise_plan", "save_revised_plan")
    g.edge("save_revised_plan", "record_baseline")
    g.edge("record_baseline", "implement")
    g.edge("implement", "dispatch_code_review")


def _resolve_pr_blockers_turn(state: models.ShipStateBase) -> Turn:
    shown = state.open_pr_comments()
    require_new_commit = state.requires_pr_repair_commit()
    return Turn(
        session="coder",
        prompt=prompts.resolve_pr_blockers_prompt(state, require_new_commit=require_new_commit),
        context={
            "checkout": str(state.input.checkout),
            "baseline": state.head,
            "required_comment_ids": [c.id for c in shown if c.required],
            "known_comment_ids": [c.id for c in shown],
            "require_new_commit": require_new_commit,
        },
        agent=state.coder_agent(),
        workdir=state.input.checkout,
    )


def _apply_pr_resolution(
    state: models.ShipStateBase, resp: tools.PrResolutionSubmission
) -> dict[str, Any]:
    by_id = {c.id: c for c in state.pr_comments}
    statuses = [
        models.PrCommentStatus(
            comment=by_id[r.comment_id],
            disposition=r.disposition,
            reason=r.reason,
        )
        for r in resp.responses
    ]
    update: dict[str, Any] = {
        "retries": models.validated_replace(
            state.retries, auto_resolutions=state.retries.auto_resolutions + 1
        )
    }
    if statuses:
        update["pr_comment_responses"] = statuses
    if resp.head_sha != state.head:
        update["revisions"] = (
            *state.revisions,
            models.CodeRevision(base_sha=_revision(state).head_sha, head_sha=resp.head_sha),
        )
    return update


def _add_ship_stage[S: models.ShipStateBase](g: Graph[S]) -> None:
    g.agent(
        "triage_repair",
        role=ORCHESTRATOR,
        expects=tools.RepairTriage,
        ask=lambda s: Turn(
            session=f"orchestrator:triage:r{s.revision}",
            prompt=prompts.triage_repair_prompt(s),
            context={"expected_head": s.head},
            agent=_setup(s).orchestrator,
            workdir=s.input.checkout,
        ),
        then=lambda s, r: _replace_latest_revision(
            s,
            triage=models.RepairTriageVerdict(
                head_sha=r.head_sha, needs_code_review=r.needs_code_review, reason=r.reason
            ),
        ),
    )
    g.agent(
        "ship_pr",
        role=CODER,
        expects=models.VerifiedPr,
        check="pr",
        ask=lambda s: Turn(
            session="coder",
            prompt=prompts.ship_pr_prompt(s),
            context={
                "checkout": str(s.input.checkout),
                "expected_head": s.head,
                "expected_pr": s.pr.number if s.pr else s.initial_pr_number,
            },
            agent=s.coder_agent(),
            workdir=s.input.checkout,
        ),
        then=lambda s, r: {
            "pr": models.PullRequest.ship(s.pr, number=r.pr_number, head_sha=r.head_sha)
        },
    )
    g.step("post_pr_replies", _step_post_pr_replies)
    g.step("check_readiness", _step_check_readiness)
    g.agent(
        "merge_gate",
        role=ORCHESTRATOR,
        expects=tools.MergeGateDecision,
        ask=lambda s: Turn(
            session=f"orchestrator:merge_gate:a{len(_pr(s).attempts)}",
            prompt=prompts.merge_gate_prompt(s),
            context={"expected_head": _readiness(s).head_sha},
            agent=_setup(s).orchestrator,
            workdir=s.input.checkout,
        ),
        then=lambda s, r: {
            "pr": _pr(s).update_current(
                verdict=models.MergeGateVerdict(
                    decision=r.decision, head_sha=r.head_sha, reason=r.reason
                )
            )
        },
    )
    g.wait(
        "ask_approval",
        reply=models.MergeApprovalReply,
        ask=_ask_approval,
        then=lambda s, reply: {"pr": _pr(s).update_current(approval=reply)},
    )
    g.agent(
        "resolve_pr_blockers",
        role=CODER,
        expects=tools.PrResolutionSubmission,
        ask=_resolve_pr_blockers_turn,
        then=_apply_pr_resolution,
    )
    g.wait(
        "escalate",
        reply=models.EscalationReply,
        ask=_ask_escalation,
        then=lambda s, reply: {
            "escalations": [
                models.EscalationRecord(
                    revision=s.revision,
                    attempt=len(_pr(s).attempts),
                    reason=prompts.escalation_reason(s),
                    action=reply.action,
                    instructions=reply.instructions,
                )
            ],
            **({"retries": models.RetryCounters()} if reply.action == "retry" else {}),
        },
    )
    g.step("merge_exact_head", _step_merge_exact_head)
    g.step("verify_merge", _step_verify_merge)
    g.step("cleanup", _step_cleanup)

    g.branch(
        "triage_repair",
        _route_repair_triage,
        {"review": "dispatch_code_review", "skip": "ship_pr"},
    )
    g.edge("ship_pr", "post_pr_replies")
    g.branch(
        "post_pr_replies",
        _route_post_pr_replies,
        {"more": "post_pr_replies", "done": "check_readiness"},
    )
    g.edge("check_readiness", "merge_gate")
    g.branch(
        "merge_gate",
        _route_merge_gate,
        {
            "merge": "merge_exact_head",
            "approve": "ask_approval",
            "resolve": "resolve_pr_blockers",
            "escalate": "escalate",
        },
    )
    g.branch("ask_approval", _route_approval, {"merge": "merge_exact_head", "stop": END})
    g.branch(
        "resolve_pr_blockers",
        _route_resolve_pr_blockers,
        {"post_replies": "post_pr_replies", "triage": "triage_repair"},
    )
    g.branch("escalate", _route_escalation, {"retry": "resolve_pr_blockers", "stop": END})
    g.branch(
        "merge_exact_head",
        _route_merge_result,
        {
            "readiness_changed": "check_readiness",
            "merged": "verify_merge",
            "escalate": "escalate",
        },
    )
    g.edge("verify_merge", "cleanup")
    g.edge("cleanup", END)


def _build_code_and_ship_graph() -> Graph[models.CodeAndShipState]:
    g: Graph[models.CodeAndShipState] = Graph()
    _add_code_stage(
        g,
        after_review="ship_pr",
        on_review_limit="escalate_review",
        resolve_setup=_step_resolve_setup,
        assign_agents=_step_assign_agents,
    )
    _add_review_escalation(g, after_review="ship_pr")
    _add_ship_stage(g)
    return g


def _build_code_graph() -> Graph[models.CodeState]:
    g: Graph[models.CodeState] = Graph()
    _add_code_stage(
        g,
        after_review="cleanup_mirror",
        on_review_limit="escalate_review",
        resolve_setup=_step_resolve_setup,
        assign_agents=_step_assign_agents,
    )
    _add_review_escalation(g, after_review="cleanup_mirror")
    g.step("cleanup_mirror", _step_cleanup_mirror)
    g.edge("cleanup_mirror", END)
    return g


def _build_single_agent_code_graph[S: models.CodeStateBase](
    *,
    resolve_setup: Callable[[S, JobInfo], dict[str, Any]],
    assign_agents: Callable[[S, JobInfo], dict[str, Any]],
) -> Graph[S]:
    g: Graph[S] = Graph()
    _add_code_stage(
        g,
        after_review="cleanup_mirror",
        on_review_limit="cleanup_mirror",
        resolve_setup=resolve_setup,
        assign_agents=assign_agents,
    )
    g.step("cleanup_mirror", _step_cleanup_mirror)
    g.edge("cleanup_mirror", END)
    return g


def _build_ship_graph() -> Graph[models.ShipState]:
    g: Graph[models.ShipState] = Graph()
    g.step("resolve_ship_setup", _step_resolve_ship_setup)
    _add_code_review_loop(g, after_review="ship_pr", on_limit="escalate_review")
    _add_review_escalation(g, after_review="ship_pr")
    _add_ship_stage(g)
    g.entry("resolve_ship_setup")
    g.branch(
        "resolve_ship_setup",
        _route_ship_entry,
        {"ship": "ship_pr", "check": "check_readiness"},
    )
    return g


CODE_AND_SHIP_WORKFLOW = Workflow(
    name="code-and-ship",
    version=models.WORKFLOW_VERSION,
    input=models.CodeInput,
    state=models.CodeAndShipState,
    graph=_build_code_and_ship_graph(),
)
CODE_WORKFLOW = Workflow(
    name="code",
    version=models.WORKFLOW_VERSION,
    input=models.CodeInput,
    state=models.CodeState,
    graph=_build_code_graph(),
)
SHIP_WORKFLOW = Workflow(
    name="ship",
    version=models.WORKFLOW_VERSION,
    input=models.ShipInput,
    state=models.ShipState,
    graph=_build_ship_graph(),
)
