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
    worktree: NonBlankStr
    base_sha: NonBlankStr


class _PlanContext(BaseModel):
    model_config = STRICT_CONTEXT_CONFIG

    max_items: int | None = None


class InterfaceAudit(BaseModel):
    """Submit the result of the interface audit after writing its report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    has_candidates: StrictBool = Field(
        description="True if the report has improvements or bugs worth fixing."
    )
    summary: NonBlankStr = Field(description="Short summary of the audit (1-2 sentences).")

    @model_validator(mode="after")
    def _require_report_only(self, info: ValidationInfo) -> Self:
        ctx = _validate_ctx(info, _AuditContext)
        report = Path(ctx.report_path)
        if not report.is_file() or not report.stat().st_size:
            raise ValueError(f"Write the audit report to {report} before submitting")
        # The planner reads this checkout next, so it must still match the base.
        require_clean_head(Path(ctx.worktree), ctx.base_sha, allow_python_caches=True)
        return self


class CleanupItem(BaseModel):
    """One cleanup task for a coding agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: NonBlankStr = Field(description="Short name for the change.")
    task: NonBlankStr = Field(description="What is wrong and what the result should be.")


class CleanupPlan(BaseModel):
    """Submit cleanup tasks for coding agents, or no items if nothing is worth doing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(description="Short summary of the plan (1-2 sentences).")
    items: tuple[CleanupItem, ...] = Field(
        description="Tasks to run at the same time (may be empty)."
    )

    @model_validator(mode="after")
    def _limit_items(self, info: ValidationInfo) -> Self:
        limit = _validate_ctx(info, _PlanContext).max_items
        if limit is not None and len(self.items) > limit:
            raise ValueError(f"This phase allows at most {limit} item, got {len(self.items)}")
        return self


AUDITOR = Role("interface_auditor", {"submit_interface_audit": InterfaceAudit}, can_ask_human=False)
PLANNER = Role("cleanup_planner", {"submit_cleanup_plan": CleanupPlan})
