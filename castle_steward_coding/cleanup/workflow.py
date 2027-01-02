"""Planned waves of parallel cleanup tasks."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import replace

from castle_steward_coding import code, git_ops, models, setup, tools, workflows, worktree
from castle_steward_coding.cleanup import prompts, summaries
from castle_steward_coding.cleanup.state import (
    CleanupInput,
    CleanupOutcome,
    CleanupPhase,
    CleanupState,
    CleanupStateUpdate,
)
from castle_steward_coding.cleanup.tools import (
    AUDITOR,
    PLANNER,
    CleanupPlan,
    InterfaceAudit,
    WaveUpdate,
)
from castle_steward_coding.config import CodingConfig
from castle_steward_engine import (
    END,
    ChildJob,
    ChildResult,
    Graph,
    JobInfo,
    JobLabel,
    QuotaSnapshot,
    StartInfo,
    Turn,
    Workflow,
)

CLEANUP_TASK_WORKFLOW = replace(
    workflows.CODE_AND_SHIP_WORKFLOW,
    name="cleanup-task",
    graph=workflows.build_code_and_ship_graph(stop_on_stall=True),
)


def _validate_start(state: CleanupState, job: StartInfo) -> CodingConfig:
    checkout = git_ops.verify_checkout_root(state.input.checkout)
    if not worktree.should_create_worktree(checkout, state.base_branch):
        raise ValueError(
            f"Parallel cleanup jobs cannot share feature worktree {checkout}. "
            "Pass the primary checkout instead."
        )
    config, available = setup._resolve_config(state, job.agent_layer)
    setup._resolve_orchestrator(
        state, config, available, QuotaSnapshot(), configurable_skills=False
    )
    return config


def _step_start_wave(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    checkout = state.input.checkout
    config = state.setup.config if state.setup else _validate_start(state, job)
    workdir, base_sha = worktree.refresh_detached_worktree(
        checkout, state.base_branch, job_id=job.job_id, target=job.target, check_stop=job.check_stop
    )
    job.agent_layer.sync(workdir)
    update: CleanupStateUpdate = {
        "worktree": workdir,
        "previous_base_sha": state.base_sha if state.pending_waves else None,
        "base_sha": base_sha,
    }
    # Keep the pinned orchestrator across `update_waves`; pick fresh when starting a phase.
    if not state.pending_waves:
        available = setup.checked_available_agents(
            workdir, job.agent_layer, config, uses_codex=setup._uses_codex(state, config)
        )
        planner = setup._resolve_orchestrator(
            state, config, available, job.agent_layer.quota(workdir), configurable_skills=False
        )
        update["setup"] = models.RunSetup(config=config, orchestrator=planner)
        if state.phase is CleanupPhase.INTERFACES:
            report = job.artifacts_dir / f"interface-audit-c{state.cycle}.md"
            if state.report_path is not None:
                shutil.copyfile(state.report_path, report)
            update["previous_report_path"] = state.report_path
            update["report_path"] = report
    return update


def _child_jobs(state: CleanupState) -> list[ChildJob]:
    inputs = state.input.model_dump()
    return [
        ChildJob(
            workflow=CLEANUP_TASK_WORKFLOW.name,
            input={
                **inputs,
                "title": tools.short_title(item.title),
                "task": f"{item.title}\n\n{item.task}",
            },
        )
        for item in state.current_wave()
    ]


def _outcomes(state: CleanupState, results: Sequence[ChildResult]) -> tuple[CleanupOutcome, ...]:
    return tuple(
        CleanupOutcome.from_result(item, result)
        for item, result in zip(state.current_wave(), results, strict=True)
    )


def _step_finish(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    assert state.worktree is not None
    worktree.remove_detached_worktree(
        state.input.checkout, state.worktree, job.target, job.check_stop
    )
    return {}


def _route_after_start(state: CleanupState) -> str:
    if state.pending_waves:
        return "update"
    return "audit" if state.phase is CleanupPhase.INTERFACES else "condense"


def _route_next(state: CleanupState) -> str:
    return "next" if state.phase else "finish"


def _route_after_plan(state: CleanupState) -> str:
    return "run" if state.pending_waves else _route_next(state)


def _build_graph() -> Graph[CleanupState]:
    g: Graph[CleanupState] = Graph()
    g.step("start_wave", _step_start_wave, summary=summaries.start_wave)
    g.agent(
        "audit_interfaces",
        role=AUDITOR,
        expects=InterfaceAudit,
        ask=lambda s: Turn(
            session=f"auditor:c{s.cycle}",
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=(),
            context={
                "report_path": str(s.report_path),
                "previous_report_path": str(s.previous_report_path)
                if s.previous_report_path is not None
                else None,
                "worktree": str(s.workdir),
                "base_sha": s.base_sha,
            },
            prompt=prompts.audit_interfaces_prompt(s),
        ),
        then=lambda _s, _audit: {},
        summary=summaries.audit_interfaces,
    )

    def add_planner(name: str, prompt: Callable[[CleanupState], str]) -> None:
        g.agent(
            name,
            role=PLANNER,
            expects=CleanupPlan,
            ask=lambda s: Turn(
                session=f"planner:c{s.cycle}:{s.phase}",
                agent=s.require_setup().orchestrator,
                workdir=s.workdir,
                allowed_skills=(),
                prompt=prompt(s),
            ),
            then=lambda s, plan: s.set_pending_waves(plan.waves),
            summary=summaries.plan_waves,
        )

    add_planner("plan_interfaces", prompts.plan_interfaces_prompt)
    add_planner("plan_condense", prompts.plan_condense_prompt)
    g.agent(
        "update_waves",
        role=PLANNER,
        expects=WaveUpdate,
        ask=lambda s: Turn(
            session=f"planner:c{s.cycle}:{s.phase}",
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=(),
            context={"remaining_ids": list(s.remaining_ids())},
            prompt=prompts.update_waves_prompt(s),
        ),
        then=lambda s, update: s.apply_wave_update(update.waves),
        summary=summaries.plan_waves,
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
        _route_after_start,
        {"audit": "audit_interfaces", "condense": "plan_condense", "update": "update_waves"},
    )
    g.edge("audit_interfaces", "plan_interfaces")
    next_steps = {"next": "start_wave", "finish": "finish"}
    for node in ("plan_interfaces", "plan_condense", "update_waves"):
        g.branch(node, _route_after_plan, {"run": "run_wave", **next_steps})
    g.branch("run_wave", _route_next, next_steps)
    g.edge("finish", END)
    return g


def _cleanup_label(job_input: CleanupInput) -> JobLabel:
    # Cleanup input has no task to name the job after, and the dashboard already shows the repo.
    return workflows.coding_label(job_input).model_copy(
        update={"title": job_input.title or "Codebase cleanup"}
    )


CLEANUP_WORKFLOW = Workflow(
    name="cleanup",
    input=CleanupInput,
    state=CleanupState,
    graph=_build_graph(),
    label=_cleanup_label,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
    validate_start=_validate_start,
)
