"""Prompt functions rendering the cleanup templates in `prompt_templates.py`."""

from __future__ import annotations

from castle_steward_coding.cleanup import prompt_templates as tpl
from castle_steward_coding.cleanup.state import CleanupOutcome, CleanupState
from castle_steward_coding.cleanup.tools import CleanupItem
from castle_steward_coding.prompts import _render


def audit_interfaces_prompt(state: CleanupState) -> str:
    return _render(
        tpl.AUDIT_INTERFACES,
        base_sha=state.base_sha,
        report_path=state.report_path,
        update=bool(state.waves),
    )


def format_outcome(outcome: CleanupOutcome) -> str:
    return _render(tpl.OUTCOME, outcome=outcome)


def plan_wave_prompt(state: CleanupState) -> str:
    return _render(
        tpl.PLAN_WAVE,
        phase=state.phase,
        base_sha=state.base_sha,
        report_path=state.report_path,
        history=state.waves,
        outcome_line=format_outcome,
    )


def child_task(item: CleanupItem) -> str:
    return _render(tpl.CHILD_TASK, item=item)
