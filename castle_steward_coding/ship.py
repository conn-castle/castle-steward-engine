"""PR shipping, readiness polling, merge-gate, repair, and cleanup stage."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any
from uuid import UUID

from castle_steward_coding import github, models, prompts, retrospective, summaries, tools, worktree
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.roles import (
    CODER,
    ORCHESTRATOR,
    final_diff_update,
    revision_of,
    setup_of,
)
from castle_steward_engine import END, Graph, JobInfo, Turn, atomic_write_text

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


def _fetch_pr_comments(state: models.ShipStateBase) -> tuple[github.PrComment, ...]:
    return github.fetch_pr_comments(
        state.workdir, _pr(state).number, excluded_reply_ids=state.excluded_reply_ids()
    )


def _step_check_readiness(state: models.ShipStateBase, job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    if pr.current.readiness is not None:
        pr = models.PullRequest.ship(pr, number=pr.number, head_sha=pr.current.head_sha)
    cfg = setup_of(state).config
    checkout = state.workdir
    readiness = github.wait_for_readiness(
        checkout,
        head=pr.current.head_sha,
        pr_number=pr.number,
        poll_seconds=cfg.readiness_poll_seconds,
        timeout_seconds=cfg.readiness_timeout_seconds,
        check_stop=job.check_stop,
    )
    comments = _fetch_pr_comments(state)
    updated_pr = pr.update_current(readiness=readiness)
    context_ref = _write_artifact(
        checkout,
        cfg.artifact_mirror_dir,
        job,
        _MERGE_CONTEXT_ARTIFACT_TEMPLATE.format(attempt=len(updated_pr.attempts)),
        prompts.render_merge_gate_context(state, updated_pr, pr_comments=comments),
    )
    return {
        "pr": updated_pr.update_current(context_ref=context_ref),
        "pr_comments": comments,
    }


def _step_refresh_pr_comments(state: models.ShipStateBase, _job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    comments = _fetch_pr_comments(state)
    # Check the live head after fetching, so no fetched comment can target a newer push.
    readiness = github.pr_readiness(state.workdir, pr.current.head_sha, pr_number=pr.number)
    return {"pr": pr.update_current(readiness=readiness), "pr_comments": comments}


def _step_merge_exact_head(state: models.ShipStateBase, _job: JobInfo) -> dict[str, Any]:
    pr = _pr(state)
    readiness = _readiness(state)
    cfg = setup_of(state).config
    result, live_comments = github.merge_pr_exact_head(
        state.workdir,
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
        return "ask"
    return "gate"


def _route_resolve_pr_feedback(state: models.ShipStateBase) -> str:
    return "ship" if state.head != _pr(state).current.head_sha else "post_replies"


def _route_refresh_pr_comments(state: models.ShipStateBase) -> str:
    return "resolve" if _readiness(state).head_sha == _pr(state).current.head_sha else "check"


def _route_merge_gate(state: models.ShipStateBase) -> str:
    attempt = _pr(state).current
    cfg = setup_of(state).config
    assert attempt.verdict is not None
    ready = bool(attempt.readiness and attempt.readiness.ready)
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
    return "merge" if cfg.allow_unattended_merge else "ask"


def _route_pr_decision(state: models.ShipStateBase) -> str:
    assert state.pr_decisions
    action = state.pr_decisions[-1].action
    if action is models.PrDecisionAction.MERGE:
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
    if state.retries.readiness_checks <= cfg.max_readiness_retries:
        return "readiness_changed"
    return "ask"


def route_ship_entry(state: models.ShipStateBase) -> str:
    return "check" if state.pr is not None else "ship"


def _ship_pr_turn(state: models.ShipStateBase) -> Turn:
    checkout = state.workdir
    worktree.require_safe_worktree(checkout)
    return Turn(
        session="coder",
        prompt=prompts.ship_pr_prompt(state),
        context={
            "checkout": str(checkout),
            "expected_head": state.head,
            "expected_pr": state.pr.number if state.pr else state.initial_pr_number,
        },
        agent=state.coder_agent(),
        workdir=checkout,
        allowed_skills=setup_of(state).config.allowed_skills.coder,
    )


def _resolve_pr_feedback_turn(state: models.ShipStateBase) -> Turn:
    checkout = state.workdir
    worktree.require_safe_worktree(checkout)
    shown = state.open_pr_comments()
    return Turn(
        session="coder",
        prompt=prompts.resolve_pr_feedback_prompt(state),
        context={
            "checkout": str(checkout),
            "baseline": state.head,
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
    if head != state.head:
        update["revisions"] = (
            *state.revisions,
            models.CodeRevision(base_sha=revision_of(state).head_sha, head_sha=head),
        )
        update.update(final_diff_update(state, head=head))
    return update


def add_ship_stage[S: models.ShipStateBase](g: Graph[S]) -> None:
    g.agent(
        "ship_pr",
        role=CODER,
        expects=models.VerifiedPr,
        check="pr",
        ask=_ship_pr_turn,
        then=lambda s, r: {
            "pr": models.PullRequest.ship(s.pr, number=r.pr_number, head_sha=r.head_sha),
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
        "ask_pr_decision",
        ask=coding_waits.ask_pr_decision,
        then=coding_waits.on_pr_decision,
    )
    g.step("merge_exact_head", _step_merge_exact_head, summary=summaries.merge_exact_head)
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
        {"merge": "merge_exact_head", "ask": "ask_pr_decision", "gate": "merge_gate"},
    )
    g.branch(
        "merge_gate",
        _route_merge_gate,
        {
            "merge": "merge_exact_head",
            "resolve": "resolve_pr_feedback",
            "ask": "ask_pr_decision",
        },
    )
    g.branch(
        "resolve_pr_feedback",
        _route_resolve_pr_feedback,
        {"post_replies": "post_pr_replies", "ship": "ship_pr"},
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
