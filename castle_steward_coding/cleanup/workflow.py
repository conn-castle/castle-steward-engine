"""The `cleanup` workflow: three phases of planned waves of `code-and-ship` jobs."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from typing import Any

from castle_steward_coding import code, models, routing, setup, summaries, workflows, worktree
from castle_steward_coding import markdown as md
from castle_steward_coding.cleanup import prompts
from castle_steward_coding.cleanup.state import (
    CleanupInput,
    CleanupOutcome,
    CleanupPhase,
    CleanupState,
    CleanupStateUpdate,
    CleanupWave,
)
from castle_steward_coding.cleanup.tools import AUDITOR, PLANNER, CleanupPlan, InterfaceAudit
from castle_steward_coding.config import CodingConfig, RoleSkills
from castle_steward_coding.stats import CodingWorkflowStats
from castle_steward_engine import (
    END,
    ChildJob,
    ChildResult,
    Graph,
    JobInfo,
    NodeSummary,
    Turn,
    Workflow,
    waits,
)

AUDIT_SKILLS = ("interface-audit",)


def _preflight(state: CleanupState, job: JobInfo) -> CodingConfig:
    checkout, config, _ = setup._resolve_config(state, job)
    # Rejects feature worktrees, which parallel children would share, and detached ones.
    if not worktree.should_create_worktree(checkout, state.base_branch):
        raise ValueError(
            f"Cleanup jobs run in parallel and cannot share feature worktree {checkout}. "
            "Pass the primary checkout instead."
        )
    setup._require_agent_layer_setup(
        checkout, job.agent_layer_inspect(checkout), RoleSkills(orchestrator=AUDIT_SKILLS)
    )
    return config


def _step_start_wave(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    config = state.setup.config if state.setup else _preflight(state, job)
    workdir, base_sha = worktree.refresh_detached_worktree(
        state.input.checkout,
        base_branch=state.base_branch,
        job_id=job.job_id,
        claim_path=job.claim_target_path,
        claimed_path=job.claimed_target_path,
        check_stop=job.check_stop,
    )
    job.sync_worktree_if_unsynced(workdir)
    _, planner = routing.select_orchestrator(
        policy=config.routing,
        available=job.available_agents(workdir),
        quota=job.agent_quota(workdir),
        require_skills=True,
    )
    update: CleanupStateUpdate = {
        "setup": models.RunSetup(config=config, orchestrator=planner),
        "worktree": workdir,
        "base_sha": base_sha,
    }
    if state.phase is CleanupPhase.INTERFACES:
        report = job.artifacts_dir / f"interface-audit-w{len(state.waves) + 1}.md"
        if state.report_path is not None:
            shutil.copyfile(state.report_path, report)
        update["report_path"] = report
    return update


def _turn(state: CleanupState, name: str, prompt: str, **options: Any) -> Turn:
    """Build a turn in a fresh session for the current wave."""
    return Turn(
        session=f"{name}:w{len(state.waves) + 1}",
        prompt=prompt,
        agent=state.require_setup().orchestrator,
        workdir=state.workdir,
        **options,
    )


def _finished_wave(
    state: CleanupState, summary: str, outcomes: tuple[CleanupOutcome, ...] = ()
) -> CleanupStateUpdate:
    assert state.phase is not None and state.base_sha is not None
    wave = CleanupWave(
        phase=state.phase, base_sha=state.base_sha, summary=summary, outcomes=outcomes
    )
    return {"waves": [wave]}


def _on_audit(state: CleanupState, audit: InterfaceAudit) -> CleanupStateUpdate:
    return {} if audit.has_candidates else _finished_wave(state, audit.summary)


def _on_plan(state: CleanupState, plan: CleanupPlan) -> CleanupStateUpdate:
    update: CleanupStateUpdate = {} if plan.items else _finished_wave(state, plan.summary)
    return {**update, "plan": plan}


def _child_jobs(state: CleanupState) -> list[ChildJob]:
    assert state.plan is not None
    return [
        ChildJob(
            workflow=workflows.CODE_AND_SHIP_WORKFLOW.name,
            input=models.CodeInput(
                task=prompts.child_task(item),
                checkout=state.input.checkout,
                base_branch=state.input.base_branch,
                config=state.input.config,
            ),
        )
        for item in state.plan.items
    ]


def _outcomes(state: CleanupState, results: Sequence[ChildResult]) -> tuple[CleanupOutcome, ...]:
    assert state.plan is not None
    outcomes = []
    for item, result in zip(state.plan.items, results, strict=True):
        # A job abandoned before its first checkpoint has no stats. A completed one always should.
        if result.workflow_stats is None and result.phase == "completed":
            raise ValueError(
                f"Job {result.job_id} ({item.title}) completed without workflow stats, so cleanup "
                "cannot tell whether its PR merged. Check that job's PR and the engine log, then "
                "abandon this cleanup and start a new one."
            )
        # The child may have run on an engine version with other stats fields.
        stats = CodingWorkflowStats.model_validate(result.workflow_stats or {}, extra="ignore")
        outcomes.append(
            CleanupOutcome(
                item=item,
                job_id=result.job_id,
                phase=result.phase,
                pr_number=stats.pr_number,
                pr_url=stats.pr_url,
                pr_merged=stats.pr_merged,
                task_check_concern=stats.task_check_concern,
            )
        )
    return tuple(outcomes)


def _on_wave(state: CleanupState, results: Sequence[ChildResult]) -> CleanupStateUpdate:
    assert state.plan is not None
    return _finished_wave(state, state.plan.summary, _outcomes(state, results))


def _step_finish(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    assert state.worktree is not None
    worktree.remove_detached_worktree(
        state.input.checkout, state.worktree, claimed=job.claimed_target_path()
    )
    return {}


def _route_next(state: CleanupState) -> str:
    return "next" if state.phase else "finish"


def _route_plan(state: CleanupState) -> str:
    assert state.plan is not None
    return "run" if state.plan.items else _route_next(state)


# --- Timeline summaries ---


def _summarize_start(state: CleanupState, update: dict[str, Any]) -> NodeSummary:
    return summaries._summary(
        f"Wave {len(state.waves) + 1}",
        f"`{state.phase}`",
        f"base {summaries._sha(update['base_sha'])}",
        f"Planner: {summaries._agent(update['setup'].orchestrator)}",
    )


def _summarize_audit(state: CleanupState, audit: InterfaceAudit) -> NodeSummary:
    assert state.report_path is not None
    return summaries._summary(
        "Candidates found" if audit.has_candidates else "No candidates",
        body=audit.summary,
        links=(waits.Artifact(name=state.report_path.name, label="Interface audit"),),
    )


def _summarize_plan(_state: CleanupState, plan: CleanupPlan) -> NodeSummary:
    items = [f"**{item.title}** — {item.task}" for item in plan.items]
    return summaries._summary(
        md.plural(len(items), "job"),
        body=plan.summary,
        details=summaries._section("Jobs", items),
    )


def _summarize_outcomes(outcomes: Sequence[CleanupOutcome]) -> NodeSummary:
    return summaries._summary(
        f"{md.plural(sum(o.pr_merged for o in outcomes), 'PR')} merged",
        body=md.bullets(map(prompts.outcome_line, outcomes)) or None,
    )


def _build_graph() -> Graph[CleanupState]:
    g: Graph[CleanupState] = Graph()
    g.step("start_wave", _step_start_wave, summary=_summarize_start)
    g.agent(
        "audit_interfaces",
        role=AUDITOR,
        expects=InterfaceAudit,
        ask=lambda s: _turn(
            s,
            "auditor",
            prompts.audit_interfaces_prompt(s),
            context={"report_path": str(s.report_path)},
            allowed_skills=AUDIT_SKILLS,
        ),
        then=_on_audit,
        summary=_summarize_audit,
    )
    g.agent(
        "plan_wave",
        role=PLANNER,
        expects=CleanupPlan,
        ask=lambda s: _turn(
            s,
            "planner",
            prompts.plan_wave_prompt(s),
            context={"max_items": 1 if s.phase is CleanupPhase.DEAD_CODE else None},
            allowed_skills=(),
        ),
        then=_on_plan,
        summary=_summarize_plan,
    )
    g.jobs(
        "run_wave",
        ask=_child_jobs,
        then=_on_wave,
        summary=lambda s, results: _summarize_outcomes(_outcomes(s, results)),
    )
    g.step(
        "finish",
        _step_finish,
        summary=lambda s, _update: _summarize_outcomes([o for w in s.waves for o in w.merged]),
    )
    g.entry("start_wave")
    g.branch(
        "start_wave",
        lambda s: "audit" if s.phase is CleanupPhase.INTERFACES else "plan",
        {"audit": "audit_interfaces", "plan": "plan_wave"},
    )
    g.branch(
        "audit_interfaces",
        lambda s: "plan" if s.phase is CleanupPhase.INTERFACES else "next",
        {"plan": "plan_wave", "next": "start_wave"},
    )
    g.branch(
        "plan_wave", _route_plan, {"run": "run_wave", "next": "start_wave", "finish": "finish"}
    )
    g.branch("run_wave", _route_next, {"next": "start_wave", "finish": "finish"})
    g.edge("finish", END)
    return g


CLEANUP_WORKFLOW = Workflow(
    name="cleanup",
    input=CleanupInput,
    state=CleanupState,
    graph=_build_graph(),
    label=workflows.coding_label,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
)
