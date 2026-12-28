"""Prompt functions rendering the cleanup templates in `prompt_templates.py`."""

from __future__ import annotations

from castle_steward_coding import bundled_skills
from castle_steward_coding.cleanup import prompt_templates as tpl
from castle_steward_coding.cleanup.state import CleanupState
from castle_steward_coding.prompts import _render


def audit_interfaces_prompt(state: CleanupState) -> str:
    update = state.previous_report_path is not None
    directory = bundled_skills.skill_directory("interface-audit")
    _, body = bundled_skills.load_skill(directory)
    references = ["report-structure.md"]
    if update:
        references.append("update-workflow.md")
    sections = [body]
    for name in references:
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


def plan_wave_prompt(state: CleanupState) -> str:
    return _render(
        tpl.PLAN_WAVE,
        phase=state.phase,
        report_path=state.report_path,
        merged=state.merged_for(state.active_report),
        unmerged=[o for wave in state.waves for o in wave.outcomes if not o.pr_merged],
    )
