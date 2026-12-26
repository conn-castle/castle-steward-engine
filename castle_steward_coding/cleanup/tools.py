"""Agent-facing submission schemas and roles for the `cleanup` workflow."""

from __future__ import annotations

from itertools import combinations, product
from pathlib import Path, PurePosixPath
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationInfo,
    field_validator,
    model_validator,
)

from castle_steward_coding.tools import STRICT_CONTEXT_CONFIG, _validate_ctx
from castle_steward_engine import NonBlankStr, Role


class _AuditContext(BaseModel):
    model_config = STRICT_CONTEXT_CONFIG

    report_path: NonBlankStr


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
    def _require_report(self, info: ValidationInfo) -> Self:
        report = Path(_validate_ctx(info, _AuditContext).report_path)
        if not report.is_file() or not report.stat().st_size:
            raise ValueError(f"Write the audit report to {report} before submitting")
        return self


class CleanupItem(BaseModel):
    """One cleanup task for a coding agent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: NonBlankStr = Field(description="Short title.")
    task: NonBlankStr = Field(description="What the task should achieve, in a few sentences.")
    paths: tuple[NonBlankStr, ...] = Field(
        min_length=1,
        description="Files or directories the task may change, relative to the root (no globs).",
    )

    @field_validator("paths")
    @classmethod
    def _require_repo_relative(cls, paths: tuple[str, ...]) -> tuple[str, ...]:
        for path in map(PurePosixPath, paths):
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"paths must be repository-relative without '..', got '{path}'")
        return paths


class CleanupPlan(BaseModel):
    """Submit cleanup tasks for coding agents, or no items if nothing is worth doing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(description="Short summary of the plan (1-2 sentences).")
    items: tuple[CleanupItem, ...] = Field(
        description="Tasks to run at the same time (may be empty)."
    )

    @model_validator(mode="after")
    def _check_items(self, info: ValidationInfo) -> Self:
        limit = _validate_ctx(info, _PlanContext).max_items
        if limit is not None and len(self.items) > limit:
            raise ValueError(f"This phase allows at most {limit} item, got {len(self.items)}")
        for first, second in combinations(self.items, 2):
            for a, b in product(map(PurePosixPath, first.paths), map(PurePosixPath, second.paths)):
                if a.is_relative_to(b) or b.is_relative_to(a):
                    raise ValueError(
                        f"Items {first.title!r} and {second.title!r} have overlapping paths: "
                        f"'{a}' and '{b}'"
                    )
        return self


AUDITOR = Role("interface_auditor", {"submit_interface_audit": InterfaceAudit}, can_ask_human=False)
PLANNER = Role("cleanup_planner", {"submit_cleanup_plan": CleanupPlan})
