"""Top-level coding workflow definitions assembled from stage modules."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from castle_steward_coding import code, github, models, review, ship
from castle_steward_engine import END, Graph, JobInfo, JobLabel, Workflow, waits


def _build_code_and_ship_graph() -> Graph[models.CodeAndShipState]:
    g: Graph[models.CodeAndShipState] = Graph()
    # Stage 3 PR-repair reviews also exit through human_review_gate and proceed immediately
    # once pre-PR human review is settled (no post-approval human-follow-up triage pending).
    code.add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit="escalate_code_review_stuck",
        resolve_setup=code.step_resolve_code_and_ship_setup,
        assign_agents=code.step_assign_agents,
    )
    review.add_review_escalation(g, after_review="human_review_gate")
    code.add_human_code_review_stage(g, after_human_review="ship_pr")
    ship.add_ship_stage(g)
    return g


def _build_code_graph() -> Graph[models.CodeState]:
    g: Graph[models.CodeState] = Graph()
    code.add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit="escalate_code_review_stuck",
        resolve_setup=code.step_resolve_code_setup,
        assign_agents=code.step_assign_agents,
    )
    review.add_review_escalation(g, after_review="human_review_gate")
    code.add_human_code_review_stage(g, after_human_review=END)
    return g


def build_single_agent_code_graph[S: models.CodeStateBase](
    *,
    resolve_setup: Callable[[S, JobInfo], dict[str, Any]],
    assign_agents: Callable[[S, JobInfo], dict[str, Any]],
) -> Graph[S]:
    g: Graph[S] = Graph()
    code.add_code_stage(
        g,
        after_review=END,
        on_review_limit=END,
        resolve_setup=resolve_setup,
        assign_agents=assign_agents,
        allow_reviewer_fallback=False,
    )
    return g


def _build_ship_graph() -> Graph[models.ShipState]:
    g: Graph[models.ShipState] = Graph()
    g.step("resolve_ship_setup", code.step_resolve_ship_setup)
    review.add_code_review_loop(g, after_review="ship_pr", on_limit="escalate_code_review_stuck")
    review.add_review_escalation(g, after_review="ship_pr")
    ship.add_ship_stage(g)
    g.entry("resolve_ship_setup")
    g.branch(
        "resolve_ship_setup",
        ship.route_ship_entry,
        {"ship": "ship_pr", "check": "check_readiness"},
    )
    return g


def _repo_group_name(checkout: Path) -> str:
    """Derive repository display group via `git rev-parse --git-common-dir` (handles worktrees)."""
    resolved = checkout.resolve()
    if resolved.is_dir():
        proc = github.run_git(resolved, "rev-parse", "--git-common-dir", check=False)
        if proc.returncode == 0 and (raw := proc.stdout.strip()):
            common_dir = Path(raw)
            if not common_dir.is_absolute():
                common_dir = resolved / common_dir
            common_dir = common_dir.resolve()
            if common_dir.name == ".git" and common_dir.parent.name:
                return common_dir.parent.name
            if common_dir.name:
                return common_dir.name
    return resolved.name or "coding"


def coding_label(job_input: models._CheckoutInput) -> JobLabel:
    """Derive repository group and untruncated first-line title from coding workflow input."""
    group = _repo_group_name(job_input.checkout)
    title: str | None = None
    if isinstance(job_input, models._TaskInput):
        title = next((line.strip() for line in job_input.task.splitlines() if line.strip()), None)
    elif isinstance(job_input, models.ShipInput):
        branch: str | None = None
        if job_input.checkout.is_dir():
            proc = github.run_git(
                job_input.checkout, "rev-parse", "--abbrev-ref", "HEAD", check=False
            )
            if proc.returncode == 0 and (name := proc.stdout.strip()) and name != "HEAD":
                branch = name
        pr = f"PR #{job_input.pr_number}" if job_input.pr_number is not None else None
        title = f"{pr} ({branch})" if pr and branch else pr or branch
    return JobLabel(group=group, title=title, target_path=str(job_input.checkout))


def coding_diff(state: models.CodeStateBase | models.ShipState) -> waits.CodeDiff | None:
    """Derive a view-only diff target for coding and ship workflow states."""
    checkout = state.input.checkout
    if not checkout.is_dir():
        return None
    if isinstance(state, models.ShipState) and state.pr and state.pr.current.readiness:
        readiness = state.pr.current.readiness
        head = state.revisions[-1].head_sha if state.revisions else readiness.head_sha
        if readiness.base_branch and head:
            return waits.CommitDiff(
                repo=checkout,
                base=readiness.base_branch,
                head=head,
                merge_base=True,
                label=f"Diff {readiness.base_branch}..{github.short_sha(head)}",
            )
    if state.revisions:
        base = state.revisions[0].base_sha
        head = state.revisions[-1].head_sha
        if head != base:
            return waits.CommitDiff(
                repo=checkout,
                base=base,
                head=head,
                label=f"Diff {github.short_sha(base)}..{github.short_sha(head)}",
            )
    return waits.WorkingTreeDiff(repo=checkout, label="Working tree diff")


CODE_AND_SHIP_WORKFLOW = Workflow(
    name="code-and-ship",
    input=models.CodeInput,
    state=models.CodeAndShipState,
    graph=_build_code_and_ship_graph(),
    label=coding_label,
    diff=coding_diff,
)
CODE_WORKFLOW = Workflow(
    name="code",
    input=models.CodeInput,
    state=models.CodeState,
    graph=_build_code_graph(),
    label=coding_label,
    diff=coding_diff,
)
SHIP_WORKFLOW = Workflow(
    name="ship",
    input=models.ShipInput,
    state=models.ShipState,
    graph=_build_ship_graph(),
    label=coding_label,
    diff=coding_diff,
)
