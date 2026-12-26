"""Three phases of planned waves of parallel code-and-ship jobs."""

from __future__ import annotations

import shutil
from collections.abc import Sequence

from castle_steward_coding import code, models, routing, setup, summaries, workflows, worktree
from castle_steward_coding import markdown as md
from castle_steward_coding.cleanup import prompts as tpl
from castle_steward_coding.cleanup.state import (
    CleanupInput,
    CleanupOutcome,
    CleanupPhase,
    CleanupState,
    CleanupStateUpdate,
)
from castle_steward_coding.cleanup.tools import AUDITOR, PLANNER, CleanupPlan, InterfaceAudit
from castle_steward_coding.prompts import _render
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


def _start_wave(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    checkout = state.input.checkout
    if state.setup:
        config = state.setup.config
    else:
        _, config, _ = setup._resolve_config(state, job, *AUDIT_SKILLS)
        if not worktree.should_create_worktree(checkout):
            raise ValueError(
                f"Parallel cleanup jobs cannot share feature worktree {checkout}. "
                "Pass the primary checkout instead."
            )
    workdir, base_sha = worktree.refresh_detached_worktree(checkout, job, state.base_branch)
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


def _outcome_line(outcome: CleanupOutcome) -> str:
    return _render(tpl.OUTCOME, outcome=outcome)


def _child_jobs(state: CleanupState) -> list[ChildJob]:
    inputs = state.input.model_dump()
    return [
        ChildJob(
            workflow=workflows.CODE_AND_SHIP_WORKFLOW.name,
            input={**inputs, "task": _render(tpl.CHILD_TASK, item=item)},
        )
        for item in state.require_plan().items
    ]


def _outcomes(state: CleanupState, results: Sequence[ChildResult]) -> tuple[CleanupOutcome, ...]:
    return tuple(
        CleanupOutcome.from_result(item, result)
        for item, result in zip(state.require_plan().items, results, strict=True)
    )


def _summarize_outcomes(outcomes: Sequence[CleanupOutcome]) -> NodeSummary:
    return NodeSummary(
        summary=f"{md.plural(sum(o.pr_merged for o in outcomes), 'PR')} merged",
        body=md.bullets(map(_outcome_line, outcomes)) or None,
    )


def _finish(state: CleanupState, job: JobInfo) -> CleanupStateUpdate:
    assert state.worktree is not None
    worktree.remove_detached_worktree(state.input.checkout, job, state.worktree)
    return {}


def _route_next(state: CleanupState) -> str:
    return "next" if state.phase else "finish"


def _build_graph() -> Graph[CleanupState]:
    g: Graph[CleanupState] = Graph()
    g.step(
        "start_wave",
        _start_wave,
        summary=lambda s, update: summaries._summary(
            f"Wave {len(s.waves) + 1}",
            f"`{s.phase}`",
            f"base {summaries._sha(update['base_sha'])}",
            f"Planner: {summaries._agent(update['setup'].orchestrator)}",
        ),
    )
    g.agent(
        "audit_interfaces",
        role=AUDITOR,
        expects=InterfaceAudit,
        ask=lambda s: Turn(
            session=f"auditor:w{len(s.waves) + 1}",
            agent=s.require_setup().orchestrator,
            workdir=s.workdir,
            allowed_skills=AUDIT_SKILLS,
            context={"report_path": str(s.report_path)},
            prompt=_render(
                tpl.AUDIT_INTERFACES,
                base_sha=s.base_sha,
                report_path=s.report_path,
                update=bool(s.waves),
            ),
        ),
        then=lambda s, audit: {} if audit.has_candidates else s.finish_wave(audit.summary),
        summary=lambda s, audit: NodeSummary(
            summary="Candidates found" if audit.has_candidates else "No candidates",
            body=audit.summary,
            links=(waits.Artifact(name=s.report_path.name, label="Interface audit"),),
        ),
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
            prompt=_render(
                tpl.PLAN_WAVE,
                phase=s.phase,
                base_sha=s.base_sha,
                report_path=s.report_path,
                history=s.waves,
                outcome_line=_outcome_line,
            ),
        ),
        then=lambda s, plan: {"plan": plan} if plan.items else s.finish_wave(plan.summary),
        summary=lambda _s, plan: NodeSummary(
            summary=md.plural(len(plan.items), "job"),
            body=plan.summary,
            details=summaries._section("Jobs", [f"**{i.title}** — {i.task}" for i in plan.items]),
        ),
    )
    g.jobs(
        "run_wave",
        ask=_child_jobs,
        then=lambda s, results: s.finish_wave(s.require_plan().summary, _outcomes(s, results)),
        summary=lambda s, results: _summarize_outcomes(_outcomes(s, results)),
    )
    g.step(
        "finish",
        _finish,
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
