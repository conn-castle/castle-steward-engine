"""Three phases of planned waves of parallel code-and-ship jobs."""

from __future__ import annotations

from collections.abc import Sequence

from castle_steward_coding import code, models, setup, workflows, worktree
from castle_steward_coding.cleanup import prompts, summaries
from castle_steward_coding.cleanup.state import (
    CleanupInput,
    CleanupOutcome,
    CleanupPhase,
    CleanupState,
    CleanupStateUpdate,
)
from castle_steward_coding.cleanup.tools import AUDITOR, PLANNER, CleanupPlan, InterfaceAudit
from castle_steward_engine import (
    END,
    ChildJob,
    ChildResult,
    Graph,
    JobInfo,
    Turn,
    Workflow,
)

AUDIT_SKILLS = ("interface-audit",)


def _step_start_wave(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    checkout = state.input.checkout
    if state.setup:
        config = state.setup.config
    else:
        if not worktree.should_create_worktree(checkout, state.base_branch):
            raise ValueError(
                f"Parallel cleanup jobs cannot share feature worktree {checkout}. "
                "Pass the primary checkout instead."
            )
        _, config, _ = setup._resolve_config(state, job)
    workdir, base_sha = worktree.refresh_detached_worktree(checkout, job, state.base_branch)
    job.sync_worktree_if_unsynced(workdir)
    # The fetched base can have different skills than the caller's checkout.
    available = setup.checked_available_agents(
        workdir, job, config, *AUDIT_SKILLS, uses_codex=setup._uses_codex(state, config)
    )
    planner = setup._resolve_orchestrator(
        state, config, available, job.agent_quota(workdir), *AUDIT_SKILLS
    )
    update: CleanupStateUpdate = {
        "setup": models.RunSetup(config=config, orchestrator=planner),
        "worktree": workdir,
        "base_sha": base_sha,
    }
    if state.phase is CleanupPhase.INTERFACES:
        update["previous_report_path"] = state.report_path
        update["report_path"] = job.artifacts_dir / f"interface-audit-w{len(state.waves) + 1}.md"
    return update


def _child_jobs(state: CleanupState) -> list[ChildJob]:
    inputs = state.input.model_dump()
    return [
        ChildJob(
            workflow=workflows.CODE_AND_SHIP_WORKFLOW.name,
            # The dashboard shows the task's first line as the job title.
            input={**inputs, "task": f"{item.title}\n\n{item.task}"},
        )
        for item in state.require_plan().items
    ]


def _outcomes(state: CleanupState, results: Sequence[ChildResult]) -> tuple[CleanupOutcome, ...]:
    return tuple(
        CleanupOutcome.from_result(item, result)
        for item, result in zip(state.require_plan().items, results, strict=True)
    )


def _step_finish(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    assert state.worktree is not None
    worktree.remove_detached_worktree(state.input.checkout, job, state.worktree)
    return {}


def _route_next(state: CleanupState) -> str:
    return "next" if state.phase else "finish"


def _build_graph() -> Graph[CleanupState]:
    g: Graph[CleanupState] = Graph()
    g.step("start_wave", _step_start_wave, summary=summaries.start_wave)
    g.agent(
        "audit_interfaces",
        role=AUDITOR,
        expects=InterfaceAudit,
        ask=lambda s: Turn(
            session=f"auditor:w{len(s.waves) + 1}",
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=AUDIT_SKILLS,
            context={
                "report_path": str(s.report_path),
                "worktree": str(s.workdir),
                "base_sha": s.base_sha,
            },
            prompt=prompts.audit_interfaces_prompt(s),
        ),
        then=lambda s, audit: {} if audit.has_candidates else s.finish_wave(),
        summary=summaries.audit_interfaces,
    )
    g.agent(
        "plan_wave",
        role=PLANNER,
        expects=CleanupPlan,
        ask=lambda s: Turn(
            session=f"planner:w{len(s.waves) + 1}",
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=(),
            context={"max_items": 1 if s.phase is CleanupPhase.DEAD_CODE else None},
            prompt=prompts.plan_wave_prompt(s),
        ),
        then=lambda s, plan: {"plan": plan} if plan.items else s.finish_wave(),
        summary=summaries.plan_wave,
    )
    g.jobs(
        "run_wave",
        ask=_child_jobs,
        then=lambda s, results: s.finish_wave(_outcomes(s, results)),
        summary=lambda s, results: summaries.merged_prs(_outcomes(s, results)),
    )
    g.step(
        "finish",
        _step_finish,
        summary=lambda s, _update: summaries.merged_prs([o for w in s.waves for o in w.merged]),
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
    next_steps = {"next": "start_wave", "finish": "finish"}
    g.branch(
        "plan_wave",
        lambda s: "run" if s.plan else _route_next(s),
        {"run": "run_wave", **next_steps},
    )
    g.branch("run_wave", _route_next, next_steps)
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
