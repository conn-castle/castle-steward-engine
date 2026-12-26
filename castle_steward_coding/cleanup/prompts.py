"""Prompt functions rendering the cleanup templates in `prompt_templates.py`."""

from __future__ import annotations

from castle_steward_coding.cleanup import prompt_templates as tpl
from castle_steward_coding.cleanup.state import CleanupState
from castle_steward_coding.prompts import _render


def audit_interfaces_prompt(state: CleanupState) -> str:
    return _render(
        tpl.AUDIT_INTERFACES,
        report_path=state.report_path,
        previous_report_path=state.previous_report_path,
    )


def plan_wave_prompt(state: CleanupState) -> str:
    return _render(
        tpl.PLAN_WAVE,
        phase=state.phase,
        report_path=state.report_path,
        merged=state.merged_for(state.active_report),
        unmerged=[o for wave in state.waves for o in wave.outcomes if not o.pr_merged],
    )
