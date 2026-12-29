"""Timeline summaries for the cleanup nodes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from castle_steward_coding import markdown as md
from castle_steward_coding.cleanup.state import CleanupOutcome, CleanupState
from castle_steward_coding.cleanup.tools import CleanupPlan, InterfaceAudit, WaveUpdate
from castle_steward_coding.summaries import _agent, _section, _sha, _summary
from castle_steward_engine import NodeSummary, waits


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


def _waves_headline(waves: Sequence[Sequence[Any]], *, noun: str) -> str:
    total = sum(len(wave) for wave in waves)
    if not total:
        return md.plural(0, noun)
    return f"{md.plural(total, noun)} in {md.plural(len(waves), 'wave')}"


def plan_phase(state: CleanupState, plan: CleanupPlan) -> NodeSummary:
    first_wave = len(state.waves) + 1
    details = [
        f"Wave {index} · [{item.id}] **{item.title}** — {item.task}"
        for index, wave in enumerate(plan.waves, first_wave)
        for item in wave
    ]
    return _summary(
        _waves_headline(plan.waves, noun="job"),
        body=plan.summary,
        details=_section("Jobs", details),
    )


def update_waves(state: CleanupState, update: WaveUpdate) -> NodeSummary:
    by_id = {item.id: item for wave in state.pending_waves for item in wave}
    first_wave = len(state.waves) + 1
    details = [
        f"Wave {index} · [{entry.id}] **{entry.title or by_id[entry.id].title}**"
        + (f" — {entry.task}" if entry.task else "")
        for index, wave in enumerate(update.waves, first_wave)
        for entry in wave
    ]
    return _summary(
        _waves_headline(update.waves, noun="remaining job"),
        body=update.summary,
        details=_section("Remaining jobs", details),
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
