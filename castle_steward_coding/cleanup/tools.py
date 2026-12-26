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
    StrictInt,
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

    max_items: StrictInt | None = None


class InterfaceAudit(BaseModel):
    """Submit the result of the interface audit after writing its report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    has_candidates: StrictBool = Field(
        description=(
            "True if the report has credible improvement candidates or bugs worth fixing; false "
            "if it concludes no-material-improvement and no bugs remain."
        )
    )
    summary: NonBlankStr = Field(description="Short summary of the audit (1-2 sentences).")

    @model_validator(mode="after")
    def _require_report(self, info: ValidationInfo) -> Self:
        report = Path(_validate_ctx(info, _AuditContext).report_path)
        if not report.is_file() or not report.stat().st_size:
            raise ValueError(f"Write the audit report to {report} before submitting")
        return self


class CleanupItem(BaseModel):
    """One `code-and-ship` job to run in the next wave."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: NonBlankStr = Field(description="Short title shown on the job.")
    task: NonBlankStr = Field(description="Short, outcome-first task for the coder.")
    paths: tuple[NonBlankStr, ...] = Field(
        min_length=1,
        description=(
            "Every file or directory the job may touch, relative to the repository root (no globs)."
        ),
    )

    @field_validator("paths")
    @classmethod
    def _require_repo_relative(cls, paths: tuple[str, ...]) -> tuple[str, ...]:
        for path in map(PurePosixPath, paths):
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"paths must be repository-relative without '..', got '{path}'")
        return paths


class CleanupPlan(BaseModel):
    """Submit the next wave of parallel cleanup jobs, or no items if none are worth their cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(description="Short summary of the plan (1-2 sentences).")
    items: tuple[CleanupItem, ...] = Field(description="Jobs to run in parallel (may be empty).")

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


AUDITOR = Role(
    name="interface_auditor",
    tools={"submit_interface_audit": InterfaceAudit},
    can_ask_human=False,
)
PLANNER = Role(
    name="cleanup_planner",
    tools={"submit_cleanup_plan": CleanupPlan},
    can_ask_human=True,
)
