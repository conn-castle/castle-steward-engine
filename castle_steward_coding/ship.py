"""PR shipping, readiness polling, merge-gate, repair, and cleanup stage."""

from __future__ import annotations

import logging
import shutil
import time
from contextlib import suppress
from functools import partial
from pathlib import Path
from uuid import UUID

from castle_steward_coding import (
    git_ops,
    github,
    models,
    prompts,
    retrospective,
    summaries,
    tools,
    triage,
    worktree,
)
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.git_ops import head_sha, is_ignored
from castle_steward_coding.history import answered_agent_questions
from castle_steward_coding.roles import CODER, ORCHESTRATOR
from castle_steward_coding.state import (
    CodeAndShipState,
    ShipStateBase,
    ShipStateUpdate,
    final_diff_update,
)
from castle_steward_engine import (
    END,
    EngineError,
    ExecutionControl,
    Graph,
    JobInfo,
    Turn,
    atomic_write_text,
    merge_review_base,
    retry,
    waits,
)

logger = logging.getLogger(__name__)

_READ_ONLY_FILE_MODE = 0o444
PROBE_ARTIFACT_NAME = "probe.md"
_MERGE_CONTEXT_ARTIFACT_TEMPLATE = "merge-context-a{attempt}.md"
_MERGE_IN_PROGRESS_SECONDS = 120.0
_MERGE_IN_PROGRESS_POLL_SECONDS = 10.0


def artifact_mirror_rel_path(mirror_root: Path, job_id: UUID, name: str) -> Path:
    return mirror_root / str(job_id) / name


def require_ignored_artifact_path(checkout: Path, mirror_root: Path, rel_path: Path) -> None:
    if not is_ignored(checkout, rel_path):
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


def _step_post_pr_replies(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    pending = state.unposted_pr_replies()
    if not pending:
        return {}
    pr = state.require_pr()
    item = pending[0]
    reply_id = github.post_pr_comment_reply(
        state.workdir,
        pr.number,
        item.comment,
        item.reply_body(pr.current.live_head),
        job_id=job.job_id,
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


def _fetch_pr_comments(state: ShipStateBase) -> tuple[github.PrComment, ...]:
    return github.fetch_pr_comments(
        state.workdir, state.require_pr().number, excluded_reply_ids=state.excluded_reply_ids()
    )


def _refresh_pr(
    state: ShipStateBase,
    job: ExecutionControl,
    pr: models.PullRequest,
    *,
    deadline: float,
    for_repair: bool = False,
    observed: github.PrReadiness | None = None,
) -> models.PullRequest:
    """Follow verified base updates and record readiness for the resulting commit."""
    cfg = state.require_config()
    snapshots = (a.repair_readiness or a.readiness for a in reversed(pr.attempts))
    prior = next(filter(None, snapshots), None)
    seen_heads = {a.head_sha for a in pr.attempts if a.readiness is not None}
    head = pr.current.head_sha
    updates = pr.updates
    if observed is not None:
        github.require_pr_base(pr.number, observed.base_branch, state.base_branch)
    # Allow the initial read and one verification of a moved head even with no retries.
    for _ in range(cfg.max_readiness_retries + 2):
        if observed and observed.head_sha != head:
            updates += github.sync_base_updates(state.workdir, head, observed)
            head = observed.head_sha
        if for_repair:
            # Take one snapshot with normal GitHub retries, without polling pending CI.
            with retry.scope(stop_check=job.check_stop):
                observed = github.pr_readiness(
                    state.workdir,
                    head,
                    pr.number,
                    expected_base=state.base_branch,
                    registering=head not in seen_heads,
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
                wait_for_registration=head not in seen_heads,
            )
        if (observed.pr_number, observed.url) != (pr.number, pr.url):
            raise github.BranchChangedError(
                f"Expected PR #{pr.number} at {pr.url}, got #{observed.pr_number} at {observed.url}"
            )
        if prior:
            prior.require_same_pr(observed)
            observed = observed.keep_review_requirement(prior)
        if observed.head_sha == head:
            if for_repair:
                pr = pr.update_current(repair_readiness=observed)
            else:
                pr = pr.update_current(head_sha=head, readiness=observed)
            return models.validated_replace(pr, updates=updates)
        prior = observed
    raise github.GitHubError(f"PR #{pr.number} kept moving while checking readiness")


def _step_check_readiness(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    cfg = state.require_config()
    checkout = state.workdir
    pr = state.require_pr()
    if pr.current.readiness is not None:
        pr = models.PullRequest.ship(pr, number=pr.number, head_sha=pr.current.live_head)
    deadline = time.monotonic() + cfg.readiness_timeout_seconds
    updated_pr = _refresh_pr(state, job, pr, deadline=deadline)
    if updated_pr.current.readiness and updated_pr.current.readiness.merged:
        return {"pr": updated_pr}
    comments = _fetch_pr_comments(state)
    context_ref = _write_artifact(
        checkout,
        cfg.artifact_mirror_dir,
        job,
        _MERGE_CONTEXT_ARTIFACT_TEMPLATE.format(attempt=len(updated_pr.attempts)),
        prompts.render_merge_gate_context(
            state,
            updated_pr,
            pr_comments=comments,
            human_questions=answered_agent_questions(job),
        ),
    )
    return {
        "pr": updated_pr.update_current(context_ref=context_ref),
        "pr_comments": comments,
    }


def _step_confirm_pr_ready(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    """Take one fresh PR snapshot after `merge_gate` finishes, before asking the human.

    A blocker the gate already saw goes to the human. Anything new goes back to the gate.
    """
    pr = state.require_pr()
    gated = state.require_readiness()
    with retry.scope(stop_check=job.check_stop):
        live = github.pr_readiness(
            state.workdir, gated.head_sha, pr.number, expected_base=state.base_branch
        )
        gated.require_same_pr(live)
        live = live.keep_review_requirement(gated)
        if live.merged:
            return _merge_blocked(state, pr, live.reasons, recheck=True)
        comments = _fetch_pr_comments(state)
    new_feedback = not frozenset(github.feedback_keys(state.pr_comments)).issuperset(
        github.feedback_keys(comments)
    )
    # Polling clears the pending flag for settled idle statuses. Don't restart
    # that wait when the same checks and reasons are still present.
    live_checks, gated_checks = live.check_results, gated.check_results
    pending_changed = live.pending and (
        live_checks != gated_checks or live.reasons != gated.reasons
    )
    newly_blocked = (
        live.head_sha != gated.head_sha
        or pending_changed
        or not set(live.blockers).issubset(gated.blockers)
        or any(
            check.required and check.status == "failed" and check not in gated_checks
            for check in live_checks
        )
    )
    if live.head_sha == gated.head_sha:
        pr = pr.update_current(readiness=live)
    else:  # The card must not offer to merge a commit that is no longer the head.
        pr = pr.update_current(readiness=gated.model_copy(update={"can_admin_merge": False}))
    if newly_blocked or new_feedback:
        reasons = (
            *(live.reasons if not live.eligible else ()),
            *(("PR feedback changed since merge gate",) if new_feedback else ()),
        )
        return _merge_blocked(state, pr, reasons, comments=comments)
    return {"pr": pr, "pr_comments": comments}


def _step_refresh_pr_comments(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    pr = _refresh_pr(state, job, state.require_pr(), deadline=0, for_repair=True)
    if pr.current.repair_readiness and pr.current.repair_readiness.merged:
        if state.pending_fix():
            job.warn(
                "pr_fix_skipped", f"Requested fix not applied: PR #{pr.number} is already merged"
            )
        return {"pr": pr}
    return {"pr": pr, "pr_comments": _fetch_pr_comments(state)}


def _step_merge_exact_head(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    assert job.step_started_at is not None
    cfg = state.require_config()
    # A restart must not reset the CI budget. Leave time for API calls and a merge lock.
    elapsed = max(0.0, time.time() - job.step_started_at.timestamp())
    deadline = time.monotonic() + cfg.readiness_timeout_seconds - elapsed
    limit = max(deadline, time.monotonic()) + 60 + _MERGE_IN_PROGRESS_SECONDS
    with retry.scope(deadline=limit):
        return _merge_in_turn(state, job, deadline)


def _step_admin_merge(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    """Bypass branch protection after checking that the human confirmed this exact snapshot."""
    pr, readiness, last = state.require_pr(), state.require_readiness(), state.pr_decisions[-1]
    comment_keys = github.feedback_keys(state.pr_comments)
    current = (len(pr.attempts), readiness.head_sha, readiness.target, comment_keys)
    confirmed = (last.attempt, last.head_sha, last.target, last.comment_keys)
    if last.action is not models.PrDecisionAction.ADMIN_MERGE or confirmed != current:
        raise RuntimeError(
            f"No human confirmed an admin merge for the current state of PR #{pr.number}"
        )
    spent = f"Your confirmation for `{git_ops.short_sha(readiness.head_sha)}` won't be reused."
    try:
        with retry.scope(timeout=60 + _MERGE_IN_PROGRESS_SECONDS):
            outcome = _merge_past_lock(state, job, readiness, admin=True)
    except github.MergeRejected as exc:
        return _merge_blocked(state, pr, (str(exc), spent), recheck=True)
    if isinstance(outcome, github.MergeResult):
        return {"pr": pr.update_current(merge=outcome)}
    if outcome is None:
        reason = (
            f"GitHub was processing an earlier merge of PR #{pr.number}. "
            "The Engine could not confirm whether it finished."
        )
        return _merge_blocked(state, pr, (reason, spent))
    if isinstance(outcome, tuple):
        new = {cid for cid, _ in set(github.feedback_keys(outcome)) - set(comment_keys)}
        change = f"New or updated feedback: {', '.join(sorted(new))}"
    elif outcome.head_sha != readiness.head_sha:
        change = f"Its head commit is now `{git_ops.short_sha(outcome.head_sha)}`."
    elif added := [r for r in outcome.reasons if r not in readiness.reasons]:
        change = f"Newly reported: {'; '.join(added)}"
    elif removed := [r for r in readiness.reasons if r not in outcome.reasons]:
        change = f"No longer reported: {'; '.join(removed)}"
    elif checks := {c.name for c in set(outcome.checks) ^ set(readiness.checks)}:
        change = f"Checks changed or reran: {', '.join(sorted(checks))}"
    else:
        change = "Its checks or merge status changed."
    reason = f"PR #{pr.number} no longer matched your admin merge confirmation. {change}"
    return _merge_blocked(state, pr, (reason, spent))


def _merge_past_lock(
    state: ShipStateBase,
    job: ExecutionControl,
    readiness: github.PrReadiness,
    *,
    admin: bool = False,
) -> github.MergeOutcome | None:
    """Merge the exact head. Return None if GitHub's merge lock outlasts the wait."""
    # Every call rechecks the PR and its feedback before merging.
    merge = partial(
        github.merge_pr_exact_head,
        state.workdir,
        expected=readiness,
        merge_method=state.require_config().merge_method,
        expected_comment_keys=frozenset(github.feedback_keys(state.pr_comments)),
        excluded_reply_ids=state.excluded_reply_ids(),
        admin=admin,
    )
    with suppress(github.MergeInProgressError):
        return merge()
    job.warn(
        "merge_in_progress",
        f"GitHub is already processing a merge for PR #{readiness.pr_number}. "
        f"Retrying for up to {_MERGE_IN_PROGRESS_SECONDS:g}s.",
    )
    # The scope also bounds API retries, so an outage cannot extend the wait.
    with retry.scope(timeout=_MERGE_IN_PROGRESS_SECONDS):
        while retry.remaining_seconds() > _MERGE_IN_PROGRESS_POLL_SECONDS:
            retry.interruptible_sleep(_MERGE_IN_PROGRESS_POLL_SECONDS, job.check_stop)
            with suppress(github.MergeInProgressError, retry.TransientExternalError):
                return merge()
    return None


def _merge_in_turn(state: ShipStateBase, job: ExecutionControl, deadline: float) -> ShipStateUpdate:
    """Keep the turn for routine updates and CI. Return other blockers to the workflow."""
    pr = state.require_pr()
    cfg = state.require_config()
    readiness = state.require_readiness()
    # Zero disables CI polling, but still permits one update and an immediate check.
    remaining = 1 + cfg.max_readiness_retries if cfg.readiness_timeout_seconds else 1
    while True:
        job.check_stop()
        outcome = _merge_past_lock(state, job, readiness)
        if outcome is None:
            reason = f"Could not confirm that GitHub finished an earlier merge of PR #{pr.number}."
            return _merge_blocked(state, pr, (reason,), recheck=True)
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
    state: ShipStateBase,
    pr: models.PullRequest,
    reasons: tuple[str, ...],
    *,
    comments: tuple[github.PrComment, ...] | None = None,
    recheck: bool = False,
) -> ShipStateUpdate:
    result = github.MergeResult(
        status="recheck_required" if recheck else "readiness_changed",
        pr_number=pr.number,
        head_sha=pr.current.head_sha,
        reasons=reasons,
    )
    update: ShipStateUpdate = {"pr": pr.update_current(merge=result)}
    if comments is not None:
        update["pr_comments"] = comments
    if not recheck:
        update["retries"] = models.validated_replace(
            state.retries, readiness_checks=state.retries.readiness_checks + 1
        )
    return update


def _step_verify_merge(state: ShipStateBase, _job: JobInfo) -> ShipStateUpdate:
    pr = state.require_pr()
    readiness = state.require_readiness()
    verified, diff, commits = github.verify_pr_merged(
        state.workdir, readiness.pr_number, readiness.head_sha
    )
    return {"pr": pr.update_current(merge=verified), "final_diff": diff, "commit_count": commits}


def _step_cleanup(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    pr = state.require_pr()
    readiness = state.require_readiness()
    merge = pr.current.merge
    assert merge is not None
    checkout = state.workdir
    if checkout.exists():
        _remove_mirror_dir(checkout, state.require_config().artifact_mirror_dir, job.job_id)
    # Only `code-and-ship` creates worktrees; `ship` always reuses the one it was given.
    created = isinstance(state, CodeAndShipState) and state.worktree_created
    cleaned = worktree.cleanup_merged_branch(
        checkout, readiness.pr_number, created_from=state.input.checkout if created else None
    )
    updated_merge = models.validated_replace(merge, cleaned_branch=cleaned)
    return {"pr": pr.update_current(merge=updated_merge)}


def _route_post_pr_replies(state: ShipStateBase) -> str:
    return "more" if state.unposted_pr_replies() else "done"


def _route_check_readiness(state: ShipStateBase) -> str:
    readiness = state.require_readiness()
    if readiness.merged:
        return "merged"
    if state.approval_pending():
        return "ask" if readiness.pending else "gate"
    if state.merge_certified_for_current_snapshot():
        return "merge"
    if state.has_merge_approval_for_current_head():
        return "wait_ci" if readiness.pending else "ask"
    if readiness.pending:
        return "wait_ci"
    return "gate"


def _route_refresh_pr_comments(state: ShipStateBase) -> str:
    live = state.require_pr().current.repair_readiness
    if live and live.merged:
        return "check"
    if state.approval_pending():
        return "resolve" if state.open_required_pr_comments() else "check"
    if state.pending_fix() or state.repair_cause():
        return "resolve"
    return "check"


def _route_resolve_pr_feedback(state: ShipStateBase) -> str:
    assert state.head is not None
    return "post_replies" if state.require_pr().covers_commit(state.head) else "ship"


def _route_merge_gate(state: ShipStateBase) -> str:
    attempt = state.require_pr().current
    cfg = state.require_config()
    verdict = state.effective_verdict()
    assert verdict is not None
    decision = verdict.decision
    ready = bool(attempt.readiness and attempt.readiness.eligible)
    if decision == "escalate":
        return "ask"
    if decision == "request_human_approval":
        # Only unanswered required comments can delay an approval request.
        if state.open_required_pr_comments() and state.can_auto_resolve():
            return "resolve"
        return "confirm"
    if decision == "request_changes" or state.open_required_pr_comments():
        return "resolve" if state.can_auto_resolve() else "ask"
    if decision == "merge" and ready and cfg.allow_unattended_merge:
        return "merge"
    return "confirm"


def _route_confirm_pr_ready(state: ShipStateBase) -> str:
    cfg = state.require_config()
    attempt = state.require_pr().current
    assert attempt.verdict is not None
    if attempt.merge is None:
        # Apply the same approval and comment guards to the refreshed snapshot.
        return "merge" if _route_merge_gate(state) == "merge" else "ask"
    if attempt.merge.status == "recheck_required":
        return "check"
    if state.retries.readiness_checks > cfg.max_readiness_retries:
        return "ask"
    if state.approval_pending():
        return "check"
    if state.open_required_pr_comments():
        return "refresh" if state.can_auto_resolve() else "ask"
    return "check"


def _route_pr_decision(state: ShipStateBase) -> str:
    assert state.pr_decisions
    action = state.pr_decisions[-1].action
    if action in (models.PrDecisionAction.MERGE, models.PrDecisionAction.WAIT):
        return "check"
    if action is models.PrDecisionAction.ADMIN_MERGE:
        return "admin_merge"
    if action is models.PrDecisionAction.FIX:
        return "fix"
    return "stop"


def _route_merge_result(state: ShipStateBase) -> str:
    merge = state.require_pr().current.merge
    cfg = state.require_config()
    assert merge is not None
    if merge.status == "merged":
        return "merged"
    if merge.status == "recheck_required":
        return "wait_ci" if state.require_readiness().pending else "ask"
    if state.retries.readiness_checks <= cfg.max_readiness_retries:
        return "readiness_changed"
    return "ask"


def _route_admin_merge(state: ShipStateBase) -> str:
    merge = state.require_pr().current.merge
    assert merge is not None
    return merge.status


def route_ship_entry(state: ShipStateBase) -> str:
    return "check" if state.pr is not None else "ship"


def _ship_pr_turn(state: ShipStateBase) -> Turn:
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
        allowed_skills=state.require_config().allowed_skills.coder,
    )


def _resolve_pr_feedback_turn(state: ShipStateBase) -> Turn:
    checkout = state.workdir
    worktree.require_safe_worktree(checkout, state.base_branch)
    shown = state.open_pr_comments()
    return Turn(
        session="coder",
        prompt=prompts.resolve_pr_feedback_prompt(state),
        context={
            "checkout": str(checkout),
            "base_branch": state.base_branch,
            "baseline": state.require_pr().current.live_head,
            "required_comment_ids": [c.id for c in shown if c.required],
            "known_comment_ids": [c.id for c in shown],
            "has_gate_feedback": state.can_reply_to_gate(),
        },
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=state.require_config().allowed_skills.coder,
    )


def _on_pr_resolution(state: ShipStateBase, resp: tools.PrResolutionSubmission) -> ShipStateUpdate:
    head = head_sha(state.workdir)
    by_id = {c.id: c for c in state.pr_comments}
    statuses = [
        models.PrCommentStatus(
            comment=by_id[r.comment_id],
            disposition=r.disposition,
            reason=r.reason,
        )
        for r in resp.responses
    ]
    update: ShipStateUpdate = {"pr_fix_rounds": state.pr_fix_rounds + 1}
    if state.pending_fix() is None:
        update["retries"] = models.validated_replace(
            state.retries, auto_resolutions=state.retries.auto_resolutions + 1
        )
    if statuses:
        update["pr_comment_responses"] = statuses
    pr = state.require_pr()
    if resp.gate_response is not None:
        update["pr"] = pr.update_current(gate_response=resp.gate_response)
    baseline = pr.current.live_head
    if head != baseline:
        update["revisions"] = (
            *state.revisions,
            models.CodeRevision(base_sha=baseline, head_sha=head),
        )
        update.update(final_diff_update(state, head=head))
    return update


def _pr_review_delta(
    state: ShipStateBase, pr_base: str | None, head: str
) -> tuple[waits.CommitDiff | None, bool]:
    """Compare against the last human review, or where a standalone `ship` job started."""
    repo = state.workdir
    if isinstance(state, CodeAndShipState):
        if not state.human_code_reviews:
            return None, False
        reviewed = state.human_code_reviews[-1].head_sha
        return _branch_delta(repo, reviewed, pr_base, head, "Since Last Review")
    if not state.revisions:
        return None, False
    start = state.revisions[0].base_sha
    # Verified updates can each merge cleanly yet conflict when `_branch_delta` combines them.
    if state.require_pr().covers_commit(start):
        return None, False
    try:
        if pr_base is None and git_ops.has_merges(repo, start, head):
            logger.warning(
                "Skipping ship delta %s..%s: merges present but no PR base exists locally",
                start[:12],
                head[:12],
            )
            return None, False
        return _branch_delta(repo, start, pr_base, head, "Since Ship Start")
    except EngineError as exc:
        logger.warning("Could not compute ship delta %s..%s: %s", start[:12], head[:12], exc)
        return None, False


def _branch_delta(
    repo: Path, base: str, pr_base: str | None, head: str, label: str
) -> tuple[waits.CommitDiff | None, bool]:
    """Compare against `base` with the same upstream changes as the PR."""
    if base == head:
        return None, False
    parents = None
    conflicts = False
    if pr_base:
        upstream = git_ops.run_git(repo, "merge-base", pr_base, head).stdout.strip()
        if not git_ops.is_ancestor(repo, upstream, base):
            parents = (base, upstream)
            base, conflicts = merge_review_base(repo, *parents)
    before, after = git_ops.run_git(
        repo, "rev-parse", f"{base}^{{tree}}", f"{head}^{{tree}}"
    ).stdout.splitlines()
    if before == after:
        return None, False
    return waits.CommitDiff(
        repo=repo, base=base, head=head, base_parents=parents, label=label
    ), conflicts


def ask_pr_decision(state: ShipStateBase) -> waits.QuestionsWait:
    """Fetch the Git and GitHub data the PR decision wait displays, then build it."""
    pr = state.require_pr()
    readiness = state.require_readiness()
    prior_approval = state.prior_merge_approval(readiness)
    fallback_base = (
        state.revisions[0].base_sha
        if isinstance(state, CodeAndShipState) and state.revisions
        else None
    )
    delta_base = prior_approval.head_sha if prior_approval is not None else fallback_base
    bases = tuple(github.pr_base_commits(state.workdir, readiness, pr.updates))
    pr_base = bases[0] if bases else None
    full_diff = github.diff_stats(state.workdir, pr_base, readiness.head_sha, merge_base=True)
    from_pr_base = prior_approval is None and pr_base is not None
    commit_count, diff, subjects = github.commit_delta(
        state.workdir,
        pr_base if from_pr_base else delta_base,
        readiness.head_sha,
        pr_bases=bases,
        exclude_shas=tuple(u.head for u in pr.updates),
        from_pr_base=from_pr_base,
    )
    behind_base: tuple[int, tuple[tuple[str, str], ...]] = (0, ())
    if readiness.needs_update:
        behind_base = github.newer_base_commits(
            state.workdir, readiness.head_sha, readiness.base_branch
        )
    review_delta, conflicts = _pr_review_delta(state, pr_base, readiness.head_sha)
    return coding_waits.ask_pr_decision(
        state,
        coding_waits.GitSummary(
            commit_count=commit_count,
            diff=full_diff if from_pr_base else diff,
            subjects=subjects,
            full_diff=full_diff,
            behind_base=behind_base,
            pr_base=pr_base,
            review_delta=review_delta,
            review_conflicts=conflicts,
        ),
    )


def add_ship_stage[S: ShipStateBase](g: Graph[S], *, confirm_ci_wait: bool = True) -> None:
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
            session=f"orchestrator:merge_gate:a{len(s.require_pr().attempts)}",
            prompt=prompts.merge_gate_prompt(s),
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=s.require_config().allowed_skills.orchestrator,
        ),
        then=lambda s, r: {"pr": s.require_pr().update_current(verdict=r)},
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
    ci_wait = "ask_ci_wait" if confirm_ci_wait else END
    choices = {"check": "check_readiness", "fix": "refresh_pr_comments", "stop": END}
    if confirm_ci_wait:
        g.wait(ci_wait, ask=coding_waits.ask_ci_wait, then=coding_waits.on_pr_decision)
        g.branch(ci_wait, _route_pr_decision, choices)
    g.wait("ask_pr_decision", ask=ask_pr_decision, then=coding_waits.on_pr_decision)
    g.branch("ask_pr_decision", _route_pr_decision, {**choices, "admin_merge": "admin_merge"})
    g.step(
        "admin_merge",
        _step_admin_merge,
        serialize_by=lambda state: state.require_readiness().target,
        summary=summaries.admin_merge,
    )
    g.branch(
        "admin_merge",
        _route_admin_merge,
        {
            "merged": "verify_merge",
            "readiness_changed": "check_readiness",
            "recheck_required": "ask_pr_decision",
        },
    )
    g.step(
        "merge_exact_head",
        _step_merge_exact_head,
        serialize_by=lambda state: state.require_readiness().target,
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
    g.step("prepare_post_merge_triage", triage.prepare, summary=triage.summarize_prepare)
    g.agent(
        "post_merge_triage",
        role=triage.ROLE,
        expects=triage.PostMergeTriageSubmission,
        ask=triage.make_turn,
        then=triage.on_submission,
        summary=triage.summarize_triage,
    )
    g.spawn("spawn_triage_jobs", ask=triage.ask_follow_up_jobs, summary=triage.summarize_spawned)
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
        {
            "merged": "verify_merge",
            "merge": "merge_exact_head",
            "wait_ci": ci_wait,
            "ask": "ask_pr_decision",
            "gate": "merge_gate",
        },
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
            "merge": "merge_exact_head",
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
            "wait_ci": ci_wait,
            "ask": "ask_pr_decision",
        },
    )
    g.edge("verify_merge", "prepare_pr_retrospective")
    g.fan_out(
        "prepare_pr_retrospective",
        "pr_retrospective",
        models.PrRetrospectiveItem,
        lambda s: s.pr_retrospective_targets,
        on_empty="prepare_post_merge_triage",
    )
    g.edge("pr_retrospective", "prepare_post_merge_triage")
    g.branch(
        "prepare_post_merge_triage",
        triage.route_prepare,
        {"triage": "post_merge_triage", "skip": "cleanup"},
    )
    g.edge("post_merge_triage", "spawn_triage_jobs")
    g.edge("spawn_triage_jobs", "cleanup")
    g.edge("cleanup", END)
