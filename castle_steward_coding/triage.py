"""Post-merge triage stage: config-driven trigger, tool schema, routing, and follow-up launch."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ValidationInfo, model_validator

from castle_steward_coding import markdown as md
from castle_steward_coding import models, prompts, routing, tools, worktree
from castle_steward_coding.state import ShipStateBase, ShipStateUpdate
from castle_steward_engine import (
    ChildJob,
    DetailSection,
    JobInfo,
    NodeSummary,
    NonBlankStr,
    Role,
    Turn,
)


class _TriageContext(BaseModel):
    model_config = tools.STRICT_CONTEXT_CONFIG

    worktree: NonBlankStr
    expected_head: NonBlankStr
    expected_branch: NonBlankStr


class PostMergeTriageSubmission(models.PostMergeTriage):
    """Submit the post-merge triage summary and any follow-up jobs to launch."""

    @model_validator(mode="after")
    def _require_clean_worktree(self, info: ValidationInfo) -> Self:
        ctx = tools._validate_ctx(info, _TriageContext)
        worktree.verify_review_checkout(
            Path(ctx.worktree), ctx.expected_head, ctx.expected_branch, allow_python_caches=False
        )
        return self


ROLE = Role(
    name="post_merge_triage",
    tools={"submit_post_merge_triage": PostMergeTriageSubmission},
)


def triage_triggers(state: ShipStateBase) -> tuple[str, ...]:
    """Return human-readable trigger reasons from config thresholds; empty skips triage."""
    cfg = state.require_config()
    reasons: list[str] = []
    for rating in state.pr_retrospectives:
        low = [
            f"{axis}={rating.scores[axis]}"
            for axis in cfg.triage_score_axes
            if axis in rating.scores and rating.scores[axis] <= cfg.triage_score_threshold
        ]
        if low:
            reasons.append(f"{rating.rater}: {', '.join(low)}")
    if (
        state.final_diff is not None
        and state.final_diff.total >= cfg.triage_mega_diff_lines
        and state.final_diff.files >= cfg.triage_mega_diff_files
    ):
        reasons.append(
            f"mega-diff ({state.final_diff.total:,} lines across {state.final_diff.files} files)"
        )
    return tuple(reasons)


def prepare(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    """Evaluate configured triggers and select a triage agent when triggered."""
    merge = state.require_pr().current.merge
    assert merge is not None and merge.status == "merged"
    if not triage_triggers(state):
        return {}
    cfg = state.require_config()
    if state.is_manual_setup() or state.input.orchestrator or cfg.orchestrator:
        agent = state.require_setup().orchestrator
    else:
        _, agent = routing.select_post_merge_triage(
            coder=state.assignment.coder if state.assignment else None,
            policy=cfg.routing,
            available=job.agent_layer.available_agents(state.workdir),
            quota=job.agent_layer.quota(state.workdir),
            require_skills=cfg.allowed_skills.orchestrator is not None,
        )
    return {"post_merge_triage_agent": agent}


def route_prepare(state: ShipStateBase) -> str:
    return "triage" if state.post_merge_triage_agent is not None else "skip"


def make_turn(state: ShipStateBase) -> Turn:
    """Build the fresh-context post-merge triage turn in the verified merged worktree."""
    agent = state.post_merge_triage_agent
    assert agent is not None
    merge = state.require_pr().current.merge
    assert merge is not None and merge.status == "merged"
    checkout = state.workdir
    worktree.require_clean_head(checkout, merge.head_sha)
    return Turn(
        session="post_merge_triage",
        prompt=prompts.post_merge_triage_prompt(state, triage_triggers(state)),
        context={
            "worktree": str(checkout),
            "expected_head": merge.head_sha,
            "expected_branch": state.require_readiness().head_branch,
        },
        agent=agent,
        workdir=checkout,
        allowed_skills=state.require_config().allowed_skills.orchestrator,
    )


def on_submission(_state: ShipStateBase, submission: PostMergeTriageSubmission) -> ShipStateUpdate:
    return {
        "post_merge_triage": models.PostMergeTriage(
            summary=submission.summary,
            follow_up_jobs=submission.follow_up_jobs,
        )
    }


def ask_follow_up_jobs(state: ShipStateBase) -> list[ChildJob]:
    """Build independent follow-up jobs that run in fresh worktrees."""
    record = state.post_merge_triage
    if record is None or not record.follow_up_jobs:
        return []
    pr = state.require_pr()
    readiness = state.require_readiness()
    checkout = worktree.follow_up_checkout(state.input.checkout)
    pr_ref = f"PR #{pr.number} ({pr.url})" if pr.url else f"PR #{pr.number}"
    base_input: dict[str, Any] = {
        "checkout": checkout,
        "config": state.input.config,
        "orchestrator": state.input.orchestrator,
        "base_branch": readiness.base_branch,
    }
    return [
        ChildJob(
            workflow="code-and-ship",
            input={
                **base_input,
                "title": tools.short_title(item.title),
                "task": f"{item.title}\n\nFollow-up from merged {pr_ref}:\n\n{item.task}",
            },
        )
        for item in record.follow_up_jobs
    ]


def summarize_prepare(state: ShipStateBase, update: dict[str, Any]) -> NodeSummary | None:
    if update.get("post_merge_triage_agent") is None:
        return None
    return NodeSummary(summary=f"**Triggered** ({'; '.join(triage_triggers(state))})")


def summarize_triage(_state: ShipStateBase, result: PostMergeTriageSubmission) -> NodeSummary:
    jobs = result.follow_up_jobs
    headline = f"**{md.plural(len(jobs), 'follow-up job')}**" if jobs else "**No follow-up jobs**"
    return NodeSummary(summary=headline, body=result.summary)


def summarize_spawned(state: ShipStateBase, _job_ids: Sequence[UUID]) -> NodeSummary | None:
    jobs = state.post_merge_triage.follow_up_jobs if state.post_merge_triage else ()
    if not jobs:
        return None
    return NodeSummary(
        summary=f"Spawned {md.plural(len(jobs), 'follow-up job')}",
        details=DetailSection(
            label=f"Spawned jobs ({len(jobs)})",
            body=md.bullets(f"**{item.title}**" for item in jobs),
        ),
    )
