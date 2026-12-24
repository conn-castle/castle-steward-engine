"""Top-level coding workflow definitions assembled from stage modules."""

from __future__ import annotations

from collections.abc import Callable

from castle_steward_coding import (
    code,
    git_ops,
    github,
    models,
    prompts,
    retrospective,
    review,
    routing,
    setup,
    ship,
    stats,
    summaries,
    worktree,
)
from castle_steward_coding.state import (
    CodeAndShipState,
    CodeBaseStateUpdate,
    CodeState,
    CodeStateBase,
    ShipState,
    WorkflowState,
    WorkflowStateUpdate,
)
from castle_steward_engine import (
    END,
    AgentSpec,
    Graph,
    JobInfo,
    JobLabel,
    Turn,
    Wait,
    WaitGatekeeper,
    Workflow,
    waits,
)


def gatekeeper_turn(state: WorkflowState, wait: Wait, caller: AgentSpec, job: JobInfo) -> Turn:
    """Build a fresh-context gatekeeper turn for an agent-authored wait."""
    workdir = state.workdir
    available = job.available_agents(workdir)
    _, spec = routing.select_gatekeeper(
        caller=caller,
        policy=state.require_config().routing,
        available=available,
        quota=job.agent_quota(workdir),
    )
    return Turn(
        session="gatekeeper",
        prompt=prompts.gatekeeper_prompt(state, wait),
        agent=spec,
        workdir=workdir,
        allowed_skills=(),
    )


WAIT_GATEKEEPER = WaitGatekeeper(ask=gatekeeper_turn)


def _build_code_and_ship_graph() -> Graph[CodeAndShipState]:
    g: Graph[CodeAndShipState] = Graph()
    code.add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit=review.STUCK_REVIEW_NODE,
        resolve_setup=setup.step_resolve_code_setup,
        assign_agents=setup.step_assign_agents,
    )
    code.add_human_code_review_stage(g, after_human_review="ship_pr")
    ship.add_ship_stage(g)
    return g


def _build_code_graph() -> Graph[CodeState]:
    g: Graph[CodeState] = Graph()
    code.add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit=review.STUCK_REVIEW_NODE,
        resolve_setup=setup.step_resolve_code_setup,
        assign_agents=setup.step_assign_agents,
    )
    code.add_human_code_review_stage(g, after_human_review=END)
    return g


def build_single_agent_code_graph[S: CodeStateBase](
    *,
    resolve_setup: Callable[[S, JobInfo], CodeBaseStateUpdate],
    assign_agents: Callable[[S, JobInfo], WorkflowStateUpdate],
) -> Graph[S]:
    g: Graph[S] = Graph()
    code.add_code_stage(
        g,
        after_review=END,
        on_review_limit=END,
        resolve_setup=resolve_setup,
        assign_agents=assign_agents,
        single_agent=True,
    )
    return g


def _build_ship_graph() -> Graph[ShipState]:
    g: Graph[ShipState] = Graph()
    g.step("resolve_ship_setup", setup.step_resolve_ship_setup, summary=summaries.resolve_setup)
    ship.add_ship_stage(g)
    g.entry("resolve_ship_setup")
    g.branch(
        "resolve_ship_setup",
        ship.route_ship_entry,
        {"ship": "ship_pr", "check": "check_readiness"},
    )
    return g


def coding_label(job_input: models._CheckoutInput) -> JobLabel:
    """Derive repository group and untruncated first-line title from coding workflow input."""
    checkout = job_input.checkout
    try:
        group = worktree.repository_name(checkout) or "coding"
    except git_ops.GitError:
        group = checkout.name or "coding"
    title: str | None = None
    if isinstance(job_input, models._TaskInput):
        title = next((line.strip() for line in job_input.task.splitlines() if line.strip()), None)
    elif isinstance(job_input, models.ShipInput):
        branch: str | None = None
        if checkout.is_dir():
            try:
                name = git_ops.current_branch(checkout)
                branch = None if name == "HEAD" else name
            except git_ops.GitError:
                branch = None
        pr = f"PR #{job_input.pr_number}" if job_input.pr_number is not None else None
        title = f"{pr} ({branch})" if pr and branch else pr or branch
    lock_path = (
        str(job_input.checkout)
        if (
            isinstance(job_input, models.ShipInput)
            or (isinstance(job_input, models.CodeInput) and job_input.base_branch is None)
        )
        and worktree.is_reusable_feature_worktree(job_input.checkout)
        else None
    )
    return JobLabel(
        group=group,
        title=title,
        target_path=str(job_input.checkout),
        lock_path=lock_path,
    )


def coding_diff(state: CodeStateBase | ShipState) -> waits.CodeDiff | None:
    """Derive a view-only diff target for coding and ship workflow states."""
    if isinstance(state, CodeState) and state.worktree is None:
        return None
    checkout = state.workdir
    worktree_present = checkout.is_dir()
    commit_repo = checkout if worktree_present else state.input.checkout
    if not commit_repo.is_dir():
        return None
    if (
        isinstance(state, (ShipState, CodeAndShipState))
        and state.pr
        and state.pr.current.readiness
        and (isinstance(state, ShipState) or state.pr.updates)
    ):
        readiness = state.pr.current.readiness
        head = state.head
        if not head or state.pr.covers_commit(head):
            head = readiness.head_sha
        base = next(github.pr_base_commits(commit_repo, readiness, state.pr.updates), None)
        if base and head:
            return waits.CommitDiff(
                repo=commit_repo,
                base=base,
                head=head,
                merge_base=True,
                label=f"Diff {git_ops.short_sha(base)}..{git_ops.short_sha(head)}",
            )
    if state.revisions:
        base = state.revisions[0].base_sha
        head = state.revisions[-1].head_sha
        if head != base:
            return waits.CommitDiff(
                repo=commit_repo,
                base=base,
                head=head,
                label=f"Diff {git_ops.short_sha(base)}..{git_ops.short_sha(head)}",
            )
    if not worktree_present:
        return None
    return waits.WorkingTreeDiff(repo=checkout, label="Working tree diff")


CODE_AND_SHIP_WORKFLOW = Workflow(
    name="code-and-ship",
    input=models.CodeInput,
    state=CodeAndShipState,
    graph=_build_code_and_ship_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=stats.coding_stats,
    evaluations=retrospective.coding_evaluations,
    wait_gatekeeper=WAIT_GATEKEEPER,
)
CODE_WORKFLOW = Workflow(
    name="code",
    input=models.CodeInput,
    state=CodeState,
    graph=_build_code_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=stats.coding_stats,
    wait_gatekeeper=WAIT_GATEKEEPER,
)
SHIP_WORKFLOW = Workflow(
    name="ship",
    input=models.ShipInput,
    state=ShipState,
    graph=_build_ship_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=stats.coding_stats,
    evaluations=retrospective.coding_evaluations,
    wait_gatekeeper=WAIT_GATEKEEPER,
)
