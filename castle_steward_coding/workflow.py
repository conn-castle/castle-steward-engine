"""Declarative coding workflows built strictly on top-level `castle_steward_engine` exports."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import JsonValue

from castle_steward_coding import github, models, prompts, routing, tools
from castle_steward_coding import waits as coding_waits
from castle_steward_engine import (
    END,
    AgentSpec,
    AvailableAgent,
    Graph,
    JobInfo,
    JobLabel,
    Role,
    Turn,
    Workflow,
)

_READ_ONLY_FILE_MODE = 0o444
_PROBE_ARTIFACT_NAME = "probe.md"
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
        "submit_human_follow_up_triage": tools.HumanFollowUpTriage,
        "submit_repair_triage": tools.RepairTriage,
        "submit_gate_decision": tools.MergeGateDecision,
    },
    can_ask_human=True,
)
CODER = Role(
    name="coder",
    tools={
        "submit_review_response": tools.ReviewResponseSubmission,
        "submit_human_review_response": tools.HumanReviewResponse,
        "submit_pr_resolution": tools.PrResolutionSubmission,
    },
    checks={"commit": _check_commit, "pr": _check_pr},
    can_ask_human=True,
)
REVIEWER = Role(
    name="reviewer",
    tools={"submit_code_review": tools.CodeReviewFindings},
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


def _write_artifact(
    checkout: Path, mirror_root: Path, job: JobInfo, name: str, content: str
) -> str:
    _atomic_write_text(job.artifacts_dir / name, content, read_only=False)
    rel_path = _artifact_mirror_rel_path(mirror_root, job.job_id, name)
    _require_ignored_artifact_path(checkout, mirror_root, rel_path)
    _atomic_write_text(checkout / rel_path, content, read_only=True)
    return rel_path.as_posix()


def _remove_mirror_dir(checkout: Path, mirror_root: Path, job_id: UUID) -> None:
    mirror_dir = checkout / mirror_root / str(job_id)
    if mirror_dir.exists():
        shutil.rmtree(mirror_dir)


def _step_collect_code_reviews(state: models.WorkflowState, _job: JobInfo) -> dict[str, Any]:
    return _replace_latest_revision(state, review_rounds=_revision(state).review_rounds + 1)


def _require_session_skills(
    role_name: str,
    spec: AgentSpec,
    allowed_skills: tuple[str, ...] | None,
    available: Mapping[str, AvailableAgent],
) -> None:
    if allowed_skills is None:
        return
    avail = available.get(spec.agent)
    if avail is None or not avail.session_skills:
        raise ValueError(
            f"Role {role_name!r} configures allowed_skills={allowed_skills!r}, "
            f"but agent {spec.agent!r} does not report session_skills support "
            f"(session_skills=False). Upgrade agent-layer to a version supporting "
            f"per-session skill scoping or leave allowed_skills unset for this role."
        )


def _prepare_checkout_and_available(
    checkout: Path, config: models.CodingConfig, job: JobInfo, *, require_mirror: bool = False
) -> tuple[Path, dict[str, AvailableAgent]]:
    verified_checkout = github.verify_checkout_root(checkout)
    if require_mirror:
        _require_ignored_artifact_path(
            verified_checkout,
            config.artifact_mirror_dir,
            _artifact_mirror_rel_path(config.artifact_mirror_dir, job.job_id, _PROBE_ARTIFACT_NAME),
        )
    return verified_checkout, job.available_agents(verified_checkout)


def _resolve_common_setup(
    state: models.CodeState | models.ShipStateBase, job: JobInfo, *, require_mirror: bool = False
) -> tuple[Path, models.CodingConfig, dict[str, AvailableAgent], AgentSpec]:
    config = state.input.config or models.CodingSettings().to_config()
    checkout, available = _prepare_checkout_and_available(
        state.input.checkout, config, job, require_mirror=require_mirror
    )
    orchestrator = routing.resolve_agent(state.input.orchestrator or config.orchestrator, available)
    _require_session_skills(
        ORCHESTRATOR.name, orchestrator, config.allowed_skills.orchestrator, available
    )
    routing.filter_for_skills(
        CODER.name, available, required=config.allowed_skills.coder is not None
    )
    routing.filter_for_skills(
        REVIEWER.name, available, required=config.allowed_skills.reviewer is not None, min_count=2
    )
    return checkout, config, available, orchestrator


def _step_resolve_code_setup(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    _checkout, config, _available, orchestrator = _resolve_common_setup(state, job)
    return {"setup": models.RunSetup(config=config, orchestrator=orchestrator)}


def _step_resolve_code_and_ship_setup(state: models.CodeState, job: JobInfo) -> dict[str, Any]:
    _checkout, config, _available, orchestrator = _resolve_common_setup(
        state, job, require_mirror=True
    )
    return {"setup": models.RunSetup(config=config, orchestrator=orchestrator)}


def _step_resolve_ship_setup(state: models.ShipState, job: JobInfo) -> dict[str, Any]:
    checkout, config, available, orchestrator = _resolve_common_setup(
        state, job, require_mirror=True
    )
    head = github.head_sha(checkout)
    probed = github.probe_ship_pr(checkout, expected_head=head, expected_pr=state.input.pr_number)
    assignment = routing.assign_agents(
        difficulty=state.input.difficulty,
        policy=config.routing,
        available=available,
        quota=job.agent_quota(checkout),
        require_coder_skills=config.allowed_skills.coder is not None,
        require_reviewer_skills=config.allowed_skills.reviewer is not None,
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
    available = job.available_agents(state.input.checkout)
    quota = job.agent_quota(state.input.checkout)
    assignment = routing.assign_agents(
        difficulty=coord.difficulty,
        policy=setup.config.routing,
        available=available,
        quota=quota,
        require_coder_skills=setup.config.allowed_skills.coder is not None,
        require_reviewer_skills=setup.config.allowed_skills.reviewer is not None,
    )
    return {"assignment": assignment}


def _step_record_baseline(state: models.CodeStateBase, _job: JobInfo) -> dict[str, Any]:
    sha = github.head_sha(state.input.checkout)
    return {"revisions": (models.CodeRevision(base_sha=sha, head_sha=sha),)}


def _step_dispatch_code_review(_state: models.WorkflowState, _job: JobInfo) -> dict[str, Any]:
    return {}


def _step_human_review_gate(_state: models.CodeState, _job: JobInfo) -> dict[str, Any]:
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


def _code_review_items(state: models.WorkflowState) -> list[models.CodeReviewItem]:
    assert state.assignment is not None
    rev = _revision(state)
    blocking = state.blocking_findings()
    human_instructions = state.review_code_instructions()
    reviewer_skills = _setup(state).config.allowed_skills.reviewer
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


def _route_repair_triage(state: models.ShipStateBase) -> str:
    triage = _revision(state).triage
    assert triage is not None
    return "review" if triage.needs_code_review else "skip"


def _route_code_reviews(state: models.WorkflowState) -> str:
    if state.code_reviews_clean(head_sha=state.head):
        return "clean"
    rev = _revision(state)
    if rev.review_rounds < (rev.max_review_rounds or _setup(state).config.max_code_review_rounds):
        return "address"
    return "limit"


def _route_address_review(state: models.WorkflowState) -> str:
    if state.proceed_with_instructions_escalation() is not None:
        return "proceed"
    return "review" if state.head != state.latest_code_review_head() else "stalled"


def _route_review_escalation(state: models.WorkflowState) -> str:
    assert state.review_escalations
    return state.review_escalations[-1].action.value


def _route_human_review_gate(state: models.CodeState) -> str:
    return "review" if state.needs_human_code_review() else "proceed"


def _route_human_code_review(state: models.CodeState) -> str:
    assert state.human_code_reviews
    reply = state.human_code_reviews[-1].reply
    return "address" if (reply.summary is not None or bool(reply.comments)) else "proceed"


def _route_address_human_review(state: models.CodeState) -> str:
    assert state.human_code_reviews
    return "triage" if state.head != state.human_code_reviews[-1].head_sha else "gate"


def _route_human_follow_up_triage(state: models.CodeState) -> str:
    triage = _revision(state).human_triage
    assert triage is not None
    return "review" if triage.needs_code_review else "gate"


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
    return (
        "stop"
        if (state.escalations and state.escalations[-1].action is models.PrEscalationAction.ABORT)
        else "retry"
    )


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


def _on_review_response(
    state: models.WorkflowState, resp: tools.ReviewResponseSubmission
) -> dict[str, Any]:
    head = github.head_sha(state.input.checkout)
    update: dict[str, Any] = {"finding_responses": list(resp.responses)}
    if head != state.head:
        update.update(_replace_latest_revision(state, head_sha=head))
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
            allowed_skills=_setup(s).config.allowed_skills.coder,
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


def _add_review_escalation[S: models.WorkflowState](g: Graph[S], *, after_review: str) -> None:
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
            allowed_skills=_setup(s).config.allowed_skills.orchestrator,
        ),
        then=lambda _s, r: {
            "coordination": models.TaskClassification(
                difficulty=r.difficulty, rationale=r.rationale
            )
        },
    )
    g.step("assign_agents", assign_agents)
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
            allowed_skills=_setup(s).config.allowed_skills.coder,
        ),
        then=lambda s, r: _replace_latest_revision(s, head_sha=r.head_sha),
    )
    _add_code_review_loop(g, after_review=after_review, on_limit=on_review_limit)

    g.entry("resolve_setup")
    g.edge("resolve_setup", "coordinate")
    g.edge("coordinate", "assign_agents")
    g.edge("assign_agents", "record_baseline")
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
        allowed_skills=_setup(state).config.allowed_skills.coder,
    )


def _on_pr_resolution(
    state: models.ShipStateBase, resp: tools.PrResolutionSubmission
) -> dict[str, Any]:
    head = github.head_sha(state.input.checkout)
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
    if head != state.head:
        update["revisions"] = (
            *state.revisions,
            models.CodeRevision(base_sha=_revision(state).head_sha, head_sha=head),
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
            agent=_setup(s).orchestrator,
            workdir=s.input.checkout,
            allowed_skills=_setup(s).config.allowed_skills.orchestrator,
        ),
        then=lambda s, r: _replace_latest_revision(s, triage=r),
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
            allowed_skills=_setup(s).config.allowed_skills.coder,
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
            agent=_setup(s).orchestrator,
            workdir=s.input.checkout,
            allowed_skills=_setup(s).config.allowed_skills.orchestrator,
        ),
        then=lambda s, r: {"pr": _pr(s).update_current(verdict=r)},
    )
    g.wait(
        "ask_pr_approval",
        ask=coding_waits.ask_pr_approval,
        then=coding_waits.on_pr_approval,
    )
    g.agent(
        "resolve_pr_blockers",
        role=CODER,
        expects=tools.PrResolutionSubmission,
        ask=_resolve_pr_blockers_turn,
        then=_on_pr_resolution,
    )
    g.wait(
        "escalate_pr_stuck",
        ask=coding_waits.ask_pr_stuck,
        then=coding_waits.on_pr_stuck,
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
            "approve": "ask_pr_approval",
            "resolve": "resolve_pr_blockers",
            "escalate": "escalate_pr_stuck",
        },
    )
    g.branch("ask_pr_approval", _route_approval, {"merge": "merge_exact_head", "stop": END})
    g.branch(
        "resolve_pr_blockers",
        _route_resolve_pr_blockers,
        {"post_replies": "post_pr_replies", "triage": "triage_repair"},
    )
    g.branch("escalate_pr_stuck", _route_escalation, {"retry": "resolve_pr_blockers", "stop": END})
    g.branch(
        "merge_exact_head",
        _route_merge_result,
        {
            "readiness_changed": "check_readiness",
            "merged": "verify_merge",
            "escalate": "escalate_pr_stuck",
        },
    )
    g.edge("verify_merge", "cleanup")
    g.edge("cleanup", END)


def _on_human_review_response(
    state: models.CodeState, resp: tools.HumanReviewResponse
) -> dict[str, Any]:
    prior_head = _revision(state).head_sha
    head = github.head_sha(state.input.checkout)
    updated_review = models.validated_replace(
        state.human_code_reviews[-1], coder_summary=resp.summary
    )
    update: dict[str, Any] = {
        "human_code_reviews": (*state.human_code_reviews[:-1], updated_review)
    }
    if head != prior_head:
        cfg = _setup(state).config
        update["revisions"] = (
            *state.revisions,
            models.CodeRevision(
                base_sha=prior_head,
                head_sha=head,
                max_review_rounds=min(cfg.max_follow_up_review_rounds, cfg.max_code_review_rounds),
            ),
        )
    return update


def _add_human_code_review_stage[S: models.CodeState](
    g: Graph[S], *, after_human_review: str
) -> None:
    g.step("human_review_gate", _step_human_review_gate)
    g.wait(
        "human_code_review",
        ask=coding_waits.ask_human_code_review,
        then=coding_waits.on_human_code_review,
    )
    g.agent(
        "address_human_review",
        role=CODER,
        expects=tools.HumanReviewResponse,
        ask=lambda s: Turn(
            session="coder",
            prompt=prompts.address_human_review_prompt(s),
            context={"checkout": str(s.input.checkout), "baseline": s.head},
            agent=s.coder_agent(),
            workdir=s.input.checkout,
            allowed_skills=_setup(s).config.allowed_skills.coder,
        ),
        then=_on_human_review_response,
    )
    g.agent(
        "triage_human_follow_up",
        role=ORCHESTRATOR,
        expects=tools.HumanFollowUpTriage,
        ask=lambda s: Turn(
            session=f"orchestrator:human_triage:r{s.revision}",
            prompt=prompts.triage_human_follow_up_prompt(s),
            agent=_setup(s).orchestrator,
            workdir=s.input.checkout,
            allowed_skills=_setup(s).config.allowed_skills.orchestrator,
        ),
        then=lambda s, r: _replace_latest_revision(s, human_triage=r),
    )
    g.branch(
        "human_review_gate",
        _route_human_review_gate,
        {"review": "human_code_review", "proceed": after_human_review},
    )
    g.branch(
        "human_code_review",
        _route_human_code_review,
        {"address": "address_human_review", "proceed": after_human_review},
    )
    g.branch(
        "address_human_review",
        _route_address_human_review,
        {"triage": "triage_human_follow_up", "gate": "human_review_gate"},
    )
    g.branch(
        "triage_human_follow_up",
        _route_human_follow_up_triage,
        {"review": "dispatch_code_review", "gate": "human_review_gate"},
    )


def _build_code_and_ship_graph() -> Graph[models.CodeAndShipState]:
    g: Graph[models.CodeAndShipState] = Graph()
    # Stage 3 PR-repair reviews also exit through human_review_gate and proceed immediately
    # once pre-PR human review is settled (no post-approval human-follow-up triage pending).
    _add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit="escalate_code_review_stuck",
        resolve_setup=_step_resolve_code_and_ship_setup,
        assign_agents=_step_assign_agents,
    )
    _add_review_escalation(g, after_review="human_review_gate")
    _add_human_code_review_stage(g, after_human_review="ship_pr")
    _add_ship_stage(g)
    return g


def _build_code_graph() -> Graph[models.CodeState]:
    g: Graph[models.CodeState] = Graph()
    _add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit="escalate_code_review_stuck",
        resolve_setup=_step_resolve_code_setup,
        assign_agents=_step_assign_agents,
    )
    _add_review_escalation(g, after_review="human_review_gate")
    _add_human_code_review_stage(g, after_human_review=END)
    return g


def _build_single_agent_code_graph[S: models.CodeStateBase](
    *,
    resolve_setup: Callable[[S, JobInfo], dict[str, Any]],
    assign_agents: Callable[[S, JobInfo], dict[str, Any]],
) -> Graph[S]:
    g: Graph[S] = Graph()
    _add_code_stage(
        g,
        after_review=END,
        on_review_limit=END,
        resolve_setup=resolve_setup,
        assign_agents=assign_agents,
    )
    return g


def _build_ship_graph() -> Graph[models.ShipState]:
    g: Graph[models.ShipState] = Graph()
    g.step("resolve_ship_setup", _step_resolve_ship_setup)
    _add_code_review_loop(g, after_review="ship_pr", on_limit="escalate_code_review_stuck")
    _add_review_escalation(g, after_review="ship_pr")
    _add_ship_stage(g)
    g.entry("resolve_ship_setup")
    g.branch(
        "resolve_ship_setup",
        _route_ship_entry,
        {"ship": "ship_pr", "check": "check_readiness"},
    )
    return g


def _repo_group_name(checkout: Path) -> str:
    """Derive repository display group via `git rev-parse --git-common-dir` (handles worktrees)."""
    resolved = checkout.resolve()
    if resolved.is_dir():
        proc = github.run_git(resolved, "rev-parse", "--git-common-dir", check=False)
        if proc.returncode == 0 and (raw := proc.stdout.strip()):
            common_dir = Path(raw)
            if not common_dir.is_absolute():
                common_dir = resolved / common_dir
            common_dir = common_dir.resolve()
            if common_dir.name == ".git" and common_dir.parent.name:
                return common_dir.parent.name
            if common_dir.name:
                return common_dir.name
    return resolved.name or "coding"


def coding_label(job_input: models._CheckoutInput) -> JobLabel:
    """Derive repository group and untruncated first-line title from coding workflow input."""
    group = _repo_group_name(job_input.checkout)
    title: str | None = None
    if isinstance(job_input, models._TaskInput):
        title = next((line.strip() for line in job_input.task.splitlines() if line.strip()), None)
    elif isinstance(job_input, models.ShipInput) and job_input.pr_number is not None:
        title = f"PR #{job_input.pr_number}"
    return JobLabel(group=group, title=title, location=str(job_input.checkout))


CODE_AND_SHIP_WORKFLOW = Workflow(
    name="code-and-ship",
    input=models.CodeInput,
    state=models.CodeAndShipState,
    graph=_build_code_and_ship_graph(),
    label=coding_label,
)
CODE_WORKFLOW = Workflow(
    name="code",
    input=models.CodeInput,
    state=models.CodeState,
    graph=_build_code_graph(),
    label=coding_label,
)
SHIP_WORKFLOW = Workflow(
    name="ship",
    input=models.ShipInput,
    state=models.ShipState,
    graph=_build_ship_graph(),
    label=coding_label,
)
