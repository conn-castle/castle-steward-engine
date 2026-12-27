"""Agent-facing submission schemas and roles for the `cleanup` workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationInfo,
    model_validator,
)

from castle_steward_coding.tools import STRICT_CONTEXT_CONFIG, _validate_ctx
from castle_steward_coding.worktree import require_clean_head
from castle_steward_engine import NonBlankStr, Role


class _AuditContext(BaseModel):
    model_config = STRICT_CONTEXT_CONFIG

    report_path: NonBlankStr
    previous_report_path: NonBlankStr | None = None
    worktree: NonBlankStr
    base_sha: NonBlankStr


class InterfaceAudit(BaseModel):
    """Submit the result of the interface audit after writing its report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    has_findings_to_fix: StrictBool = Field(
        description="True if the report has material interface improvements worth fixing."
    )
    summary: NonBlankStr = Field(description="Short summary of the audit (1-2 sentences).")

    @model_validator(mode="after")
    def _require_report_only(self, info: ValidationInfo) -> Self:
        ctx = _validate_ctx(info, _AuditContext)
        report = Path(ctx.report_path)
        if not report.is_file() or not report.stat().st_size:
            raise ValueError(f"Write the audit report to {report} before submitting")
        if ctx.previous_report_path is not None:
            prev = Path(ctx.previous_report_path)
            if prev.is_file() and report.read_bytes() == prev.read_bytes():
                raise ValueError(f"Update the audit report at {report} before submitting")
        # The planner reads this checkout next, so it must still match the base.
        require_clean_head(Path(ctx.worktree), ctx.base_sha, allow_python_caches=True)
        return self


class CleanupItem(BaseModel):
    """One cleanup task for a coding agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: NonBlankStr = Field(description="Short name for the change.")
    task: NonBlankStr = Field(description="What is wrong and what the result should be.")
    audit_rows: tuple[NonBlankStr, ...] = Field(
        default=(),
        description="Row IDs from the interface audit that this task addresses, when applicable.",
    )


class CleanupPlan(BaseModel):
    """Submit cleanup tasks for coding agents, or no items if nothing is worth doing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(description="Short summary of the plan (1-2 sentences).")
    items: tuple[CleanupItem, ...] = Field(
        description="Tasks to run at the same time (may be empty)."
    )
    final_wave: StrictBool = Field(
        description="True if this is the final wave for the current audit or phase."
    )


AUDITOR = Role("interface_auditor", {"submit_interface_audit": InterfaceAudit}, can_ask_human=False)
PLANNER = Role("cleanup_planner", {"submit_cleanup_plan": CleanupPlan})
