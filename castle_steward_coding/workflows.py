"""Top-level coding workflow definitions assembled from stage modules."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from castle_steward_coding import (
    code,
    github,
    models,
    retrospective,
    review,
    ship,
    summaries,
    worktree,
)
from castle_steward_engine import END, Graph, JobInfo, JobLabel, Workflow, waits


def _build_code_and_ship_graph() -> Graph[models.CodeAndShipState]:
    g: Graph[models.CodeAndShipState] = Graph()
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


def _build_code_graph() -> Graph[models.CodeState]:
    g: Graph[models.CodeState] = Graph()
    code.add_code_stage(
        g,
        after_review="human_review_gate",
        on_review_limit=review.STUCK_REVIEW_NODE,
        resolve_setup=code.step_resolve_code_setup,
        assign_agents=code.step_assign_agents,
    )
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
        enable_simplify=False,
        enable_task_check=False,
        safe_worktree=False,
    )
    return g


def _build_ship_graph() -> Graph[models.ShipState]:
    g: Graph[models.ShipState] = Graph()
    g.step("resolve_ship_setup", code.step_resolve_ship_setup, summary=summaries.resolve_setup)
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
                job_input.checkout, "symbolic-ref", "--quiet", "HEAD", check=False
            )
            if proc.returncode == 0 and (ref := proc.stdout.strip()):
                branch = ref.removeprefix("refs/heads/")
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


def coding_diff(state: models.CodeStateBase | models.ShipState) -> waits.CodeDiff | None:
    """Derive a view-only diff target for coding and ship workflow states."""
    if isinstance(state, models.CodeState) and state.worktree is None:
        return None
    checkout = state.workdir
    worktree_present = checkout.is_dir()
    commit_repo = checkout if worktree_present else state.input.checkout
    if not commit_repo.is_dir():
        return None
    if (
        isinstance(state, (models.ShipState, models.CodeAndShipState))
        and state.pr
        and state.pr.current.readiness
        and (isinstance(state, models.ShipState) or state.pr.updates)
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
                label=f"Diff {github.short_sha(base)}..{github.short_sha(head)}",
            )
    if state.revisions:
        base = state.revisions[0].base_sha
        head = state.revisions[-1].head_sha
        if head != base:
            return waits.CommitDiff(
                repo=commit_repo,
                base=base,
                head=head,
                label=f"Diff {github.short_sha(base)}..{github.short_sha(head)}",
            )
    if not worktree_present:
        return None
    return waits.WorkingTreeDiff(repo=checkout, label="Working tree diff")


def _finding_counts(state: models.WorkflowState) -> models.FindingCounts:
    blocking = {f.id for review in state.valid_code_reviews for f in review.blocking_findings}
    dispositions = Counter(
        response.disposition
        for finding_id, response in state.latest_finding_responses().items()
        if finding_id in blocking
    )
    return models.FindingCounts(
        blocking=len(blocking),
        non_blocking=sum(len(review.non_blocking_findings) for review in state.valid_code_reviews),
        fixed=dispositions["fixed"],
        deferred=dispositions["deferred"],
        disagreed=dispositions["disagreed"],
    )


def _pr_comment_counts(state: models.ShipStateBase) -> models.PrCommentCounts:
    latest = {r.comment.id: r.disposition for r in state.pr_comment_responses}
    # An answered comment that was edited afterward is open again, not resolved.
    open_ids = {c.id for c in state.open_pr_comments()}
    dispositions = Counter(d for comment_id, d in latest.items() if comment_id not in open_ids)
    return models.PrCommentCounts(
        total=len({c.id for c in state.pr_comments} | latest.keys()),
        fixed=dispositions["fixed"],
        deferred=dispositions["deferred"],
        disagreed=dispositions["disagreed"],
        open=len(open_ids),
    )


def coding_stats(state: models.WorkflowState) -> models.CodingWorkflowStats:
    """Project dashboard metrics from a coding workflow state."""
    difficulty = None
    if isinstance(state, models.CodeStateBase) and state.coordination is not None:
        difficulty = state.coordination.difficulty
    elif isinstance(state, models.ShipState):
        difficulty = state.input.difficulty
    simplifier = state.assignment.simplifier if state.assignment else None
    stage1 = state.revisions[0] if state.revisions else None
    ship_state = state if isinstance(state, models.ShipStateBase) else None
    pr = ship_state.pr if ship_state is not None else None
    return models.CodingWorkflowStats(
        difficulty=difficulty,
        coder_model=state.assignment.coder.model if state.assignment else None,
        simplifier_model=simplifier.model if simplifier else None,
        stage1_review_rounds=len({(r.revision, r.head_sha) for r in state.valid_code_reviews}),
        stage1_findings=_finding_counts(state),
        stage3_fix_rounds=ship_state.pr_fix_rounds if ship_state is not None else 0,
        pr_number=pr.number if pr is not None else None,
        pr_url=pr.url if pr else None,
        pr_merged=bool(pr and pr.current.merge and pr.current.merge.status == "merged"),
        pr_comments=_pr_comment_counts(ship_state)
        if ship_state is not None
        else models.PrCommentCounts(),
        commit_count=state.commit_count,
        pre_simplify_diff=stage1.pre_simplify_diff if stage1 else None,
        post_simplify_diff=stage1.post_simplify_diff if stage1 else None,
        final_diff=state.final_diff,
    )


CODE_AND_SHIP_WORKFLOW = Workflow(
    name="code-and-ship",
    input=models.CodeInput,
    state=models.CodeAndShipState,
    graph=_build_code_and_ship_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=coding_stats,
    evaluations=retrospective.coding_evaluations,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
)
CODE_WORKFLOW = Workflow(
    name="code",
    input=models.CodeInput,
    state=models.CodeState,
    graph=_build_code_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=coding_stats,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
)
SHIP_WORKFLOW = Workflow(
    name="ship",
    input=models.ShipInput,
    state=models.ShipState,
    graph=_build_ship_graph(),
    label=coding_label,
    diff=coding_diff,
    stats=coding_stats,
    evaluations=retrospective.coding_evaluations,
    wait_gatekeeper=code.WAIT_GATEKEEPER,
)
