"""Top-level coding workflow definitions assembled from stage modules."""

from __future__ import annotations

from collections.abc import Callable

from castle_steward_coding import (
    code,
    git_ops,
    github,
    models,
    retrospective,
    review,
    ship,
    state,
    stats,
    summaries,
    worktree,
)
from castle_steward_engine import END, Graph, JobInfo, JobLabel, Workflow, waits


def _build_code_and_ship_graph() -> Graph[state.CodeAndShipState]:
    g: Graph[state.CodeAndShipState] = Graph()
    code.add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit=review.STUCK_REVIEW_NODE,
        resolve_setup=code.step_resolve_code_and_ship_setup,
        assign_agents=code.step_assign_agents,
        require_mirror=True,
    )
    code.add_human_code_review_stage(g, after_human_review="ship_pr")
    ship.add_ship_stage(g)
    return g


def _build_code_graph() -> Graph[state.CodeState]:
    g: Graph[state.CodeState] = Graph()
    code.add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit=review.STUCK_REVIEW_NODE,
        resolve_setup=code.step_resolve_code_setup,
        assign_agents=code.step_assign_agents,
    )
    code.add_human_code_review_stage(g, after_human_review=END)
    return g


def build_single_agent_code_graph[S: state.CodeStateBase](
    *,
    resolve_setup: Callable[[S, JobInfo], state.CodeBaseStateUpdate],
    assign_agents: Callable[[S, JobInfo], state.WorkflowStateUpdate],
) -> Graph[S]:
    g: Graph[S] = Graph()
    code.add_code_stage(
        g,
        after_review=END,
        on_review_limit=END,
        resolve_setup=resolve_setup,
        assign_agents=assign_agents,
        allow_reviewer_fallback=False,
        enable_simplify=False,
        enable_task_check=False,
        safe_worktree=False,
    )
    return g


def _build_ship_graph() -> Graph[state.ShipState]:
    g: Graph[state.ShipState] = Graph()
    g.step("resolve_ship_setup", code.step_resolve_ship_setup, summary=summaries.resolve_ship_setup)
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


def coding_diff(wf_state: state.CodeStateBase | state.ShipState) -> waits.CodeDiff | None:
    """Derive a view-only diff target for coding and ship workflow states."""
    if isinstance(wf_state, state.CodeState) and wf_state.worktree is None:
        return None
    checkout = wf_state.workdir
    worktree_present = checkout.is_dir()
    commit_repo = checkout if worktree_present else wf_state.input.checkout
    if not commit_repo.is_dir():
        return None
    if (
        isinstance(wf_state, (state.ShipState, state.CodeAndShipState))
        and wf_state.pr
        and wf_state.pr.current.readiness
        and (isinstance(wf_state, state.ShipState) or wf_state.pr.updates)
    ):
        readiness = wf_state.pr.current.readiness
        head = wf_state.head
        if not head or wf_state.pr.covers_commit(head):
            head = readiness.head_sha
        base = next(github.pr_base_commits(commit_repo, readiness, wf_state.pr.updates), None)
        if base and head:
            return waits.CommitDiff(
                repo=commit_repo,
                base=base,
                head=head,
                merge_base=True,
                label=f"Diff {git_ops.short_sha(base)}..{git_ops.short_sha(head)}",
            )
    if wf_state.revisions:
        base = wf_state.revisions[0].base_sha
        head = wf_state.revisions[-1].head_sha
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
    state=state.CodeAndShipState,
    graph=_build_code_and_ship_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=stats.coding_stats,
    evaluations=retrospective.coding_evaluations,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
)
CODE_WORKFLOW = Workflow(
    name="code",
    input=models.CodeInput,
    state=state.CodeState,
    graph=_build_code_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=stats.coding_stats,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
)
SHIP_WORKFLOW = Workflow(
    name="ship",
    input=models.ShipInput,
    state=state.ShipState,
    graph=_build_ship_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=stats.coding_stats,
    evaluations=retrospective.coding_evaluations,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
)
