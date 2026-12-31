"""Timeline summaries for the cleanup nodes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from castle_steward_coding import markdown as md
from castle_steward_coding.cleanup.state import CleanupOutcome, CleanupState
from castle_steward_coding.cleanup.tools import CleanupItem, CleanupPlan, InterfaceAudit, WaveUpdate
from castle_steward_coding.summaries import _agent, _sha, _summary
from castle_steward_engine import NodeSummary, SummaryGroup, SummaryItem, waits


def start_wave(state: CleanupState, update: dict[str, Any]) -> NodeSummary:
    if state.pending_waves:
        return _summary(
            f"Cycle {state.cycle} · Wave {len(state.waves) + 1}",
            f"`{state.phase}`",
            f"base {_sha(update['base_sha'])}",
        )
    return _summary(
        f"Cycle {state.cycle} · `{state.phase}`",
        f"base {_sha(update['base_sha'])}",
        f"Planner: {_agent(update['setup'].orchestrator)}",
    )


def audit_interfaces(state: CleanupState, audit: InterfaceAudit) -> NodeSummary:
    assert state.report_path is not None
    return _summary(
        "Audit updated" if state.previous_report_path else "Audit complete",
        body=audit.summary,
        links=(waits.Artifact(name=state.report_path.name, label="Interface audit"),),
    )


def _waves(
    state: CleanupState, waves: Sequence[Sequence[CleanupItem]], *, noun: str, body: str
) -> NodeSummary:
    total = md.plural(sum(map(len, waves)), noun)
    return _summary(
        f"{total} in {md.plural(len(waves), 'wave')}" if waves else total,
        body=body,
        groups=tuple(
            SummaryGroup(
                label=f"Wave {index} · {md.plural(len(wave), 'job')}",
                items=tuple(SummaryItem(id=i.id, title=i.title, body=i.task) for i in wave),
            )
            for index, wave in enumerate(waves, len(state.waves) + 1)
        ),
    )


def plan_waves(state: CleanupState, plan: CleanupPlan) -> NodeSummary:
    return _waves(state, plan.waves, noun="job", body=plan.summary)


def update_waves(state: CleanupState, update: WaveUpdate) -> NodeSummary:
    waves = state.resolve_wave_update(update.waves)
    return _waves(state, waves, noun="remaining job", body=update.summary)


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
