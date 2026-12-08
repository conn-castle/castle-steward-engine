"""PR shipping, readiness polling, merge-gate, repair, and cleanup stage."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from castle_steward_coding import github, models, prompts, tools
from castle_steward_coding import waits as coding_waits
from castle_steward_coding.roles import (
    CODER,
    ORCHESTRATOR,
    replace_latest_revision,
    revision_of,
    setup_of,
)
from castle_steward_engine import END, Graph, JobInfo, Turn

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
    rel_path = artifact_mirror_rel_path(mirror_root, job.job_id, name)
    require_ignored_artifact_path(checkout, mirror_root, rel_path)
    _atomic_write_text(checkout / rel_path, content, read_only=True)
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
    cfg = setup_of(state).config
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
    cfg = setup_of(state).config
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
    _remove_mirror_dir(state.input.checkout, setup_of(state).config.artifact_mirror_dir, job.job_id)
    updated_merge = models.validated_replace(merge, cleaned_branch=cleaned)
    return {"pr": pr.update_current(merge=updated_merge)}


def _route_repair_triage(state: models.ShipStateBase) -> str:
    triage = revision_of(state).triage
    assert triage is not None
    return "review" if triage.needs_code_review else "skip"


def _route_post_pr_replies(state: models.ShipStateBase) -> str:
    return "more" if state.unposted_pr_replies() else "done"


def _route_resolve_pr_blockers(state: models.ShipStateBase) -> str:
    return "triage" if state.head != _pr(state).current.head_sha else "post_replies"


def _route_merge_gate(state: models.ShipStateBase) -> str:
    attempt = _pr(state).current
    cfg = setup_of(state).config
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
    action = state.escalations[-1].action if state.escalations else models.PrEscalationAction.RETRY
    if action is models.PrEscalationAction.ABORT:
        return "stop"
    if action is models.PrEscalationAction.RECHECK:
        return "recheck"
    return "retry"


def _route_merge_result(state: models.ShipStateBase) -> str:
    merge = _pr(state).current.merge
    cfg = setup_of(state).config
    assert merge is not None
    if merge.status == "merged":
        return "merged"
    if state.retries.readiness_checks <= cfg.max_readiness_retries:
        return "readiness_changed"
    return "escalate"


def route_ship_entry(state: models.ShipStateBase) -> str:
    return "check" if state.pr is not None else "ship"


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
        allowed_skills=setup_of(state).config.allowed_skills.coder,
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
            models.CodeRevision(base_sha=revision_of(state).head_sha, head_sha=head),
        )
    return update


def add_ship_stage[S: models.ShipStateBase](g: Graph[S]) -> None:
    g.agent(
        "triage_repair",
        role=ORCHESTRATOR,
        expects=tools.RepairTriage,
        ask=lambda s: Turn(
            session=f"orchestrator:triage:r{s.revision}",
            prompt=prompts.triage_repair_prompt(s),
            agent=setup_of(s).orchestrator,
            workdir=s.input.checkout,
            allowed_skills=setup_of(s).config.allowed_skills.orchestrator,
        ),
        then=lambda s, r: replace_latest_revision(s, triage=r),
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
            allowed_skills=setup_of(s).config.allowed_skills.coder,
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
            agent=setup_of(s).orchestrator,
            workdir=s.input.checkout,
            allowed_skills=setup_of(s).config.allowed_skills.orchestrator,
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
    g.branch(
        "escalate_pr_stuck",
        _route_escalation,
        {"retry": "resolve_pr_blockers", "recheck": "check_readiness", "stop": END},
    )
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
