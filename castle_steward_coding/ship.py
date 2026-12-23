"""PR shipping, readiness polling, merge-gate, repair, and cleanup stage."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from castle_steward_coding import github, models, prompts, retrospective, summaries, tools, worktree
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.roles import (
    CODER,
    ORCHESTRATOR,
    final_diff_update,
    setup_of,
)
from castle_steward_engine import END, Graph, JobInfo, Turn, _retry, atomic_write_text

_READ_ONLY_FILE_MODE = 0o444
PROBE_ARTIFACT_NAME = "probe.md"
_MERGE_CONTEXT_ARTIFACT_TEMPLATE = "merge-context-a{attempt}.md"


def _pr(state: models.ShipStateBase) -> models.PullRequest:
    assert state.pr is not None
    return state.pr


def _readiness(state: models.ShipStateBase) -> github.PrReadiness:
    readiness = _pr(state).current.readiness
    assert readiness is not None
    return readiness


def artifact_mirror_rel_path(mirror_root: Path, job_id: UUID, name: str) -> Path:
    return mirror_root / str(job_id) / name


def require_ignored_artifact_path(checkout: Path, mirror_root: Path, rel_path: Path) -> None:
    if not github.is_ignored(checkout, rel_path):
        raise ValueError(
            f"Artifact cache path {rel_path.as_posix()!r} is not gitignored in {checkout}; "
            f"ensure {mirror_root.as_posix()!r} is ignored by Git."
        )


def _write_artifact(
    checkout: Path, mirror_root: Path, job: JobInfo, name: str, content: str
) -> str:
    atomic_write_text(job.artifacts_dir / name, content)
    rel_path = artifact_mirror_rel_path(mirror_root, job.job_id, name)
    require_ignored_artifact_path(checkout, mirror_root, rel_path)
    atomic_write_text(checkout / rel_path, content, mode=_READ_ONLY_FILE_MODE)
    return rel_path.as_posix()


def _remove_mirror_dir(checkout: Path, mirror_root: Path, job_id: UUID) -> None:
    mirror_dir = checkout / mirror_root / str(job_id)
    if mirror_dir.exists():
        shutil.rmtree(mirror_dir)


def _step_post_pr_replies(state: models.ShipStateBase, _job: JobInfo) -> dict[str, Any]:
    pending = state.unposted_pr_replies()
    if not pending:
        return {}
    pr = _pr(state)
    item = pending[0]
    reply_id = github.post_pr_comment_reply(
        state.workdir,
        pr.number,
        item.comment,
        item.reply_body(pr.current.live_head),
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


def _fetch_pr_comments(state: models.ShipStateBase) -> tuple[github.PrComment, ...]:
    return github.fetch_pr_comments(
        state.workdir, _pr(state).number, excluded_reply_ids=state.excluded_reply_ids()
    )


def _refresh_pr(
    state: models.ShipStateBase,
    job: JobInfo,
    pr: models.PullRequest,
    *,
    deadline: float,
    for_repair: bool = False,
    observed: github.PrReadiness | None = None,
) -> models.PullRequest:
    """Follow verified base updates and record readiness for the resulting commit."""
    cfg = setup_of(state).config
    prior = next((a.readiness for a in reversed(pr.attempts) if a.readiness), None)
    head = pr.current.head_sha
    head_seen_at = pr.current.head_seen_at or pr.head_seen_at_for(head) or github.utc_now()
    updates = pr.updates
    if observed is not None:
        github.require_pr_base(pr.number, observed.base_branch, state.base_branch)
    # Allow the initial read and one verification of a moved head even with no retries.
    for _ in range(cfg.max_readiness_retries + 2):
        if observed and observed.head_sha != head:
            updates += github.sync_base_updates(state.workdir, head, observed)
            head = observed.head_sha
            head_seen_at = pr.head_seen_at_for(head) or github.utc_now()
        if for_repair:
            # Take one snapshot with normal GitHub retries, without polling pending CI.
            with _retry.stop_check.set(job.check_stop):
                observed = github.pr_readiness(
                    state.workdir,
                    head,
                    pr.number,
                    expected_base=state.base_branch,
                )
        else:
            observed = github.wait_for_readiness(
                state.workdir,
                head=head,
                pr_number=pr.number,
                expected_base=state.base_branch,
                poll_seconds=cfg.readiness_poll_seconds,
                timeout_seconds=max(0, deadline - time.monotonic()),
                check_stop=job.check_stop,
                head_seen_at=head_seen_at,
            )
        if prior:
            prior.require_same_pr(observed)
        if observed.head_sha == head:
            if for_repair:
                pr = pr.update_current(repair_readiness=observed)
            else:
                pr = pr.update_current(head_sha=head, head_seen_at=head_seen_at, readiness=observed)
            return models.validated_replace(pr, updates=updates)
        prior = observed
    raise github.GitHubError(f"PR #{pr.number} kept moving while checking readiness")


def _step_check_readiness(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    cfg = setup_of(state).config
    checkout = state.workdir
    pr = _pr(state)
    if pr.current.readiness is not None:
        pr = models.PullRequest.ship(pr, number=pr.number, head_sha=pr.current.live_head)
    deadline = time.monotonic() + cfg.readiness_timeout_seconds
    updated_pr = _refresh_pr(state, job, pr, deadline=deadline)
    comments = _fetch_pr_comments(state)
    context_ref = _write_artifact(
        checkout,
        cfg.artifact_mirror_dir,
        job,
        _MERGE_CONTEXT_ARTIFACT_TEMPLATE.format(attempt=len(updated_pr.attempts)),
        prompts.render_merge_gate_context(state, updated_pr, pr_comments=comments),
    )
    return {
        "pr": updated_pr.update_current(
            context_ref=context_ref,
            comment_keys=github.feedback_keys(comments),
        ),
        "pr_comments": comments,
    }


def _step_confirm_pr_ready(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    """Perform one fresh PR snapshot after `merge_gate` approves, before prompting the human."""
    pr = _pr(state)
    attempt = pr.current
    expected = _readiness(state)
    expected_keys = (
        attempt.comment_keys
        if attempt.comment_keys is not None
        else github.feedback_keys(state.pr_comments)
    )
    with _retry.stop_check.set(job.check_stop):
        live = github.pr_readiness(
            state.workdir,
            expected.head_sha,
            pr.number,
            expected_base=state.base_branch,
            head_seen_at=None if expected.silent_check_suites else attempt.head_seen_at,
            include_check_suites=True,
        )
        expected.require_same_pr(live)
        comments = _fetch_pr_comments(state)
    new_suites = tuple(sorted(set(live.silent_check_suites) - set(expected.silent_check_suites)))
    if new_suites and not live.pending and live.head_sha == attempt.head_sha:
        reason = f"Waiting for check runs from {', '.join(new_suites)}"
        live = live.model_copy(
            update={
                "ready": False,
                "needs_update": False,
                "pending": True,
                "reasons": (*live.reasons, reason),
            }
        )
    readiness_changed = live.head_sha != attempt.head_sha or live.pending or not live.eligible
    comments_changed = not frozenset(expected_keys).issuperset(github.feedback_keys(comments))
    update: dict[str, Any] = {
        "pr": pr.update_current(readiness=live, comment_keys=expected_keys),
        "pr_comments": comments,
    }
    if readiness_changed or comments_changed:
        update["retries"] = models.validated_replace(
            state.retries, readiness_checks=state.retries.readiness_checks + 1
        )
    return update


def _step_refresh_pr_comments(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    comments = _fetch_pr_comments(state)
    pr = _refresh_pr(state, job, _pr(state), deadline=0, for_repair=True)
    return {"pr": pr, "pr_comments": comments}


def _step_merge_exact_head(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    assert job.step_started_at is not None
    cfg = setup_of(state).config
    # A restart must not reset the CI budget. Leave time for individual API calls.
    elapsed = max(0.0, time.time() - job.step_started_at.timestamp())
    deadline = time.monotonic() + cfg.readiness_timeout_seconds - elapsed
    with _retry.deadline.set(max(deadline, time.monotonic()) + 60):
        return _merge_in_turn(state, job, deadline)


def _merge_in_turn(state: models.ShipStateBase, job: JobInfo, deadline: float) -> dict[str, Any]:
    """Keep the turn for routine updates and CI. Return other blockers to the workflow."""
    pr = _pr(state)
    cfg = setup_of(state).config
    readiness = _readiness(state)
    keys = frozenset(github.feedback_keys(state.pr_comments))
    # Zero disables CI polling, but still permits one update and an immediate check.
    remaining = 1 + cfg.max_readiness_retries if cfg.readiness_timeout_seconds else 1
    while True:
        job.check_stop()
        outcome = github.merge_pr_exact_head(
            state.workdir,
            expected=readiness,
            merge_method=cfg.merge_method,
            expected_comment_keys=keys,
            excluded_reply_ids=state.excluded_reply_ids(),
        )
        if isinstance(outcome, github.MergeResult):
            return {"pr": pr.update_current(merge=outcome)}
        if isinstance(outcome, tuple):
            return _merge_blocked(
                state, pr, ("PR feedback changed since readiness check",), comments=outcome
            )

        moved = outcome.head_sha != pr.current.head_sha
        if not (moved or outcome.needs_update or outcome.pending):
            return _merge_blocked(state, pr, outcome.reasons)
        expired = not remaining or (
            cfg.readiness_timeout_seconds > 0 and time.monotonic() >= deadline
        )
        remaining -= 1
        if not expired and outcome.needs_update:
            try:
                outcome = github.request_base_update(
                    state.workdir,
                    outcome,
                    poll_seconds=cfg.readiness_poll_seconds,
                    check_stop=job.check_stop,
                )
            except github.BranchUpdateRejected as exc:
                return _merge_blocked(state, pr, (str(exc),), recheck=True)
        pr = _refresh_pr(state, job, pr, deadline=0 if expired else deadline, observed=outcome)
        assert pr.current.readiness is not None
        readiness = pr.current.readiness
        if not expired and readiness.eligible:
            continue
        # Another actor may have merged the verified head during polling, or a
        # crash after merging an updated head may have left the checkpoint behind.
        result = github.merge_readiness(state.workdir, readiness)
        if isinstance(result, github.MergeResult):
            return {"pr": pr.update_current(merge=result)}
        reasons = (
            ("Merge turn expired or branch kept moving. Recheck the latest head.",)
            if expired
            else readiness.reasons
        )
        return _merge_blocked(state, pr, reasons, recheck=expired or readiness.pending)


def _merge_blocked(
    state: models.ShipStateBase,
    pr: models.PullRequest,
    reasons: tuple[str, ...],
    *,
    comments: tuple[github.PrComment, ...] | None = None,
    recheck: bool = False,
) -> dict[str, Any]:
    result = github.MergeResult(
        status="recheck_required" if recheck else "readiness_changed",
        pr_number=pr.number,
        head_sha=pr.current.head_sha,
        reasons=reasons,
    )
    update: dict[str, Any] = {"pr": pr.update_current(merge=result)}
    if comments is not None:
        update["pr_comments"] = comments
    if not recheck:
        update["retries"] = models.validated_replace(
            state.retries, readiness_checks=state.retries.readiness_checks + 1
        )
    return update


def _step_verify_merge(state: models.ShipStateBase, _job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    readiness = pr.current.readiness
    assert readiness is not None
    verified, diff, commits = github.verify_pr_merged(
        state.workdir, readiness.pr_number, readiness.head_sha
    )
    return {"pr": pr.update_current(merge=verified), "final_diff": diff, "commit_count": commits}


def _step_cleanup(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    readiness = pr.current.readiness
    merge = pr.current.merge
    assert readiness is not None and merge is not None
    checkout = state.workdir
    if checkout.exists():
        _remove_mirror_dir(checkout, setup_of(state).config.artifact_mirror_dir, job.job_id)
    # Only `code-and-ship` creates worktrees; `ship` always reuses the one it was given.
    created = isinstance(state, models.CodeAndShipState) and state.worktree_created
    cleaned = worktree.cleanup_merged_branch(
        checkout, readiness.pr_number, created_from=state.input.checkout if created else None
    )
    updated_merge = models.validated_replace(merge, cleaned_branch=cleaned)
    return {"pr": pr.update_current(merge=updated_merge)}


def _route_post_pr_replies(state: models.ShipStateBase) -> str:
    return "more" if state.unposted_pr_replies() else "done"


def _route_check_readiness(state: models.ShipStateBase) -> str:
    if state.merge_certified_for_current_snapshot():
        return "merge"
    if _readiness(state).pending:
        return "wait_ci"
    return "gate"


def _route_refresh_pr_comments(state: models.ShipStateBase) -> str:
    if state.pending_fix() or state.repair_cause():
        return "resolve"
    return "check"


def _route_resolve_pr_feedback(state: models.ShipStateBase) -> str:
    assert state.head is not None
    return "post_replies" if _pr(state).covers_commit(state.head) else "ship"


def _route_merge_gate(state: models.ShipStateBase) -> str:
    attempt = _pr(state).current
    cfg = setup_of(state).config
    assert attempt.verdict is not None
    ready = bool(attempt.readiness and attempt.readiness.eligible)
    if attempt.verdict.decision == "escalate":
        return "ask"
    if (
        attempt.verdict.decision == "request_changes"
        or not ready
        or state.open_required_pr_comments()
    ):
        return "resolve" if state.retries.auto_resolutions < cfg.max_auto_resolutions else "ask"
    if attempt.verdict.decision == "request_human_approval":
        return "ask"
    return "merge" if cfg.allow_unattended_merge else "confirm"


def _route_confirm_pr_ready(state: models.ShipStateBase) -> str:
    attempt = _pr(state).current
    readiness = _readiness(state)
    cfg = setup_of(state).config
    readiness_changed = (
        readiness.head_sha != attempt.head_sha or readiness.pending or not readiness.eligible
    )
    expected_keys = frozenset(attempt.comment_keys or ())
    comments_changed = not expected_keys.issuperset(github.feedback_keys(state.pr_comments))
    if not readiness_changed and not comments_changed:
        return "ask"
    if state.retries.readiness_checks > cfg.max_readiness_retries:
        return "ask"
    if readiness_changed:
        return "check"
    if (
        state.open_required_pr_comments()
        and state.retries.auto_resolutions < cfg.max_auto_resolutions
    ):
        return "refresh"
    return "check"


def _route_pr_decision(state: models.ShipStateBase) -> str:
    assert state.pr_decisions
    action = state.pr_decisions[-1].action
    if action in (models.PrDecisionAction.MERGE, models.PrDecisionAction.WAIT):
        return "check"
    if action is models.PrDecisionAction.FIX:
        return "fix"
    return "stop"


def _route_merge_result(state: models.ShipStateBase) -> str:
    merge = _pr(state).current.merge
    cfg = setup_of(state).config
    assert merge is not None
    if merge.status == "merged":
        return "merged"
    if merge.status == "recheck_required":
        return "wait_ci" if _readiness(state).pending else "ask"
    if state.retries.readiness_checks <= cfg.max_readiness_retries:
        return "readiness_changed"
    return "ask"


def route_ship_entry(state: models.ShipStateBase) -> str:
    return "check" if state.pr is not None else "ship"


def _ship_pr_turn(state: models.ShipStateBase) -> Turn:
    checkout = state.workdir
    worktree.require_safe_worktree(checkout, state.base_branch)
    return Turn(
        session="coder",
        prompt=prompts.ship_pr_prompt(state),
        context={
            "checkout": str(checkout),
            "base_branch": state.base_branch,
            "expected_head": state.head,
            "expected_pr": state.pr.number if state.pr else state.initial_pr_number,
        },
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=setup_of(state).config.allowed_skills.coder,
    )


def _resolve_pr_feedback_turn(state: models.ShipStateBase) -> Turn:
    checkout = state.workdir
    worktree.require_safe_worktree(checkout, state.base_branch)
    shown = state.open_pr_comments()
    return Turn(
        session="coder",
        prompt=prompts.resolve_pr_feedback_prompt(state),
        context={
            "checkout": str(checkout),
            "base_branch": state.base_branch,
            "baseline": _pr(state).current.live_head,
            "required_comment_ids": [c.id for c in shown if c.required],
            "known_comment_ids": [c.id for c in shown],
        },
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=setup_of(state).config.allowed_skills.coder,
    )


def _on_pr_resolution(
    state: models.ShipStateBase, resp: tools.PrResolutionSubmission
) -> dict[str, Any]:
    head = github.head_sha(state.workdir)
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
        ),
        "pr_fix_rounds": state.pr_fix_rounds + 1,
    }
    if statuses:
        update["pr_comment_responses"] = statuses
    baseline = _pr(state).current.live_head
    if head != baseline:
        update["revisions"] = (
            *state.revisions,
            models.CodeRevision(base_sha=baseline, head_sha=head),
        )
        update.update(final_diff_update(state, head=head))
    return update


def add_ship_stage[S: models.ShipStateBase](g: Graph[S]) -> None:
    g.agent(
        "ship_pr",
        role=CODER,
        expects=github.ExistingPr,
        check="pr",
        ask=_ship_pr_turn,
        then=lambda s, r: {
            "pr": models.PullRequest.ship(s.pr, number=r.number, head_sha=r.head, url=r.url),
            **final_diff_update(s),
        },
        summary=summaries.ship_pr,
    )
    g.step("post_pr_replies", _step_post_pr_replies, summary=summaries.post_pr_replies)
    g.step("check_readiness", _step_check_readiness, summary=summaries.check_readiness)
    g.agent(
        "merge_gate",
        role=ORCHESTRATOR,
        expects=tools.MergeGateDecision,
        ask=lambda s: Turn(
            session=f"orchestrator:merge_gate:a{len(_pr(s).attempts)}",
            prompt=prompts.merge_gate_prompt(s),
            agent=setup_of(s).orchestrator,
            workdir=s.workdir,
            allowed_skills=setup_of(s).config.allowed_skills.orchestrator,
        ),
        then=lambda s, r: {"pr": _pr(s).update_current(verdict=r)},
        summary=summaries.merge_gate,
    )
    g.step("confirm_pr_ready", _step_confirm_pr_ready, summary=summaries.confirm_pr_ready)
    g.agent(
        "resolve_pr_feedback",
        role=CODER,
        expects=tools.PrResolutionSubmission,
        ask=_resolve_pr_feedback_turn,
        then=_on_pr_resolution,
        summary=summaries.resolve_pr_feedback,
    )
    g.step("refresh_pr_comments", _step_refresh_pr_comments, summary=summaries.refresh_pr_comments)
    g.wait(
        "ask_ci_wait",
        ask=coding_waits.ask_ci_wait,
        then=coding_waits.on_pr_decision,
    )
    g.wait(
        "ask_pr_decision",
        ask=coding_waits.ask_pr_decision,
        then=coding_waits.on_pr_decision,
    )
    g.step(
        "merge_exact_head",
        _step_merge_exact_head,
        serialize_by=lambda state: _readiness(state).target,
        summary=summaries.merge_exact_head,
    )
    g.step("verify_merge", _step_verify_merge, summary=summaries.verify_merge)
    g.step("prepare_pr_retrospective", retrospective.prepare)
    g.agent(
        "pr_retrospective",
        role=retrospective.ROLE,
        expects=retrospective.PrRetrospectiveSubmission,
        ask=retrospective.make_turn,
        then=retrospective.on_submission,
        best_effort=True,
        summary=retrospective.summarize,
    )
    g.step("cleanup", _step_cleanup, summary=summaries.cleanup)

    g.edge("ship_pr", "post_pr_replies")
    g.branch(
        "post_pr_replies",
        _route_post_pr_replies,
        {"more": "post_pr_replies", "done": "check_readiness"},
    )
    g.branch(
        "check_readiness",
        _route_check_readiness,
        {"merge": "merge_exact_head", "wait_ci": "ask_ci_wait", "gate": "merge_gate"},
    )
    g.branch(
        "merge_gate",
        _route_merge_gate,
        {
            "merge": "merge_exact_head",
            "confirm": "confirm_pr_ready",
            "resolve": "refresh_pr_comments",
            "ask": "ask_pr_decision",
        },
    )
    g.branch(
        "confirm_pr_ready",
        _route_confirm_pr_ready,
        {
            "ask": "ask_pr_decision",
            "check": "check_readiness",
            "refresh": "refresh_pr_comments",
        },
    )
    g.branch(
        "resolve_pr_feedback",
        _route_resolve_pr_feedback,
        {"post_replies": "post_pr_replies", "ship": "ship_pr"},
    )
    g.branch(
        "ask_ci_wait",
        _route_pr_decision,
        {"check": "check_readiness", "fix": "refresh_pr_comments", "stop": END},
    )
    g.branch(
        "ask_pr_decision",
        _route_pr_decision,
        {"check": "check_readiness", "fix": "refresh_pr_comments", "stop": END},
    )
    g.branch(
        "refresh_pr_comments",
        _route_refresh_pr_comments,
        {"resolve": "resolve_pr_feedback", "check": "check_readiness"},
    )
    g.branch(
        "merge_exact_head",
        _route_merge_result,
        {
            "readiness_changed": "check_readiness",
            "merged": "verify_merge",
            "wait_ci": "ask_ci_wait",
            "ask": "ask_pr_decision",
        },
    )
    g.edge("verify_merge", "prepare_pr_retrospective")
    g.fan_out(
        "prepare_pr_retrospective",
        "pr_retrospective",
        models.PrRetrospectiveItem,
        lambda s: s.pr_retrospective_targets,
        on_empty="cleanup",
    )
    g.edge("pr_retrospective", "cleanup")
    g.edge("cleanup", END)
