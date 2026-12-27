"""Timeline summaries for the cleanup nodes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from castle_steward_coding import markdown as md
from castle_steward_coding.cleanup.state import CleanupOutcome, CleanupState
from castle_steward_coding.cleanup.tools import CleanupPlan, InterfaceAudit
from castle_steward_coding.summaries import _agent, _section, _sha, _summary
from castle_steward_engine import NodeSummary, waits


def start_wave(state: CleanupState, update: dict[str, Any]) -> NodeSummary:
    return _summary(
        f"Wave {len(state.waves) + 1}",
        f"`{state.phase}`",
        f"base {_sha(update['base_sha'])}",
        f"Planner: {_agent(update['setup'].orchestrator)}",
    )


def audit_interfaces(state: CleanupState, audit: InterfaceAudit) -> NodeSummary:
    assert state.report_path is not None
    return _summary(
        "Findings to fix" if audit.has_findings_to_fix else "No findings to fix",
        body=audit.summary,
        links=(waits.Artifact(name=state.report_path.name, label="Interface audit"),),
    )


def plan_wave(_state: CleanupState, plan: CleanupPlan) -> NodeSummary:
    parts = [md.plural(len(plan.items), "job")]
    if plan.items and plan.final_wave:
        parts.append("final wave")
    return _summary(
        *parts,
        body=plan.summary,
        details=_section("Jobs", [f"**{item.title}** — {item.task}" for item in plan.items]),
    )


def _outcome(outcome: CleanupOutcome) -> str:
    pr = f"PR #{outcome.pr_number} " if outcome.pr_number else ""
    result = "merged" if outcome.pr_merged else "not merged"
    summary = outcome.stop_reason or f"{pr}{result}"
    return f"**{outcome.item.title}** — {summary}"


def merged_prs(outcomes: Sequence[CleanupOutcome]) -> NodeSummary:
    links = (md.http_link(o.pr_url, f"PR #{o.pr_number}") for o in outcomes)
    return _summary(
        f"{md.plural(sum(o.pr_merged for o in outcomes), 'PR')} merged",
        body=md.bullets(map(_outcome, outcomes)) or None,
        links=tuple(filter(None, links)),
    )
