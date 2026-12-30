"""Prompt functions rendering the cleanup templates in `prompt_templates.py`."""

from __future__ import annotations

from castle_steward_coding import bundled_skills
from castle_steward_coding.cleanup import prompt_templates as tpl
from castle_steward_coding.cleanup.state import CleanupState
from castle_steward_coding.prompts import _render


def audit_interfaces_prompt(state: CleanupState) -> str:
    update = state.previous_report_path is not None
    directory = bundled_skills.skill_directory("interface-audit")
    sections = [bundled_skills.load_skill(directory)[1]]
    for name in ["report-structure.md", *(["update-workflow.md"] if update else [])]:
        path = directory / "references" / name
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Bundled reference {path} is empty")
        sections.append(f"references/{name}\n\n{text}")
    return _render(
        tpl.AUDIT_INTERFACES,
        instructions="\n\n".join(sections),
        report_path=state.report_path,
        update=update,
    )


def _render_plan_waves(state: CleanupState) -> str:
    return _render(tpl.PLAN_WAVES, unmerged=state.unmerged_outcomes())


def plan_interfaces_prompt(state: CleanupState) -> str:
    return _render(
        tpl.PLAN_INTERFACES,
        report_path=state.report_path,
        instructions=_render_plan_waves(state),
    )


def plan_condense_prompt(state: CleanupState) -> str:
    return _render(tpl.PLAN_CONDENSE, instructions=_render_plan_waves(state))


def update_waves_prompt(state: CleanupState) -> str:
    return _render(
        tpl.UPDATE_WAVES,
        outcomes=state.last_outcomes(),
        previous_base_sha=state.previous_base_sha,
        base_sha=state.base_sha,
        remaining_waves=state.pending_waves,
    )
