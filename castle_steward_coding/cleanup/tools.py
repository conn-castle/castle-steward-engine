"""Agent-facing submission schemas and roles for the `cleanup` workflow."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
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

    id: NonBlankStr = Field(description="Short unique ID for this task within this plan.")
    title: NonBlankStr = Field(description="Short name for the change.")
    task: NonBlankStr = Field(description="What is wrong and what the result should be.")


class WaveItemUpdate(BaseModel):
    """Reference a remaining task, optionally updating its title or description."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: NonBlankStr = Field(description="ID of a remaining planned task.")
    title: NonBlankStr | None = Field(
        default=None,
        description="Updated short name, or omit to keep the existing title.",
    )
    task: NonBlankStr | None = Field(
        default=None,
        description="Updated task description, or omit to keep the existing task.",
    )


def _validate_wave_ids(
    wave_ids: Iterable[tuple[str, ...]],
    *,
    allowed_ids: frozenset[str] | None = None,
) -> None:
    seen: set[str] = set()
    for index, ids in enumerate(wave_ids, 1):
        if not ids:
            raise ValueError(f"Wave {index} must contain at least one task")
        for task_id in ids:
            if task_id in seen:
                raise ValueError(f"Duplicate task id {task_id!r}")
            if allowed_ids is not None and task_id not in allowed_ids:
                raise ValueError(
                    f"Unknown task id {task_id!r}: only remaining planned task IDs may be used "
                    f"({sorted(allowed_ids)})"
                )
            seen.add(task_id)


class CleanupPlan(BaseModel):
    """Submit ordered waves of parallel cleanup tasks, or no waves if nothing is worth doing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(description="Short summary of the plan (1-2 sentences).")
    waves: tuple[tuple[CleanupItem, ...], ...] = Field(
        description="Ordered waves of parallel tasks (may be empty)."
    )

    @model_validator(mode="after")
    def _validate_plan(self) -> Self:
        _validate_wave_ids(tuple(item.id for item in wave) for wave in self.waves)
        return self


class _UpdateWavesContext(BaseModel):
    model_config = STRICT_CONTEXT_CONFIG

    remaining_ids: list[NonBlankStr]


class WaveUpdate(BaseModel):
    """Keep, reorder, edit, or drop remaining planned waves without adding new tasks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(description="Short summary of what changed (1-2 sentences).")
    waves: tuple[tuple[WaveItemUpdate, ...], ...] = Field(
        description=(
            "Remaining waves referencing only IDs already in the remaining plan (may be empty)."
        )
    )

    @model_validator(mode="after")
    def _validate_subset(self, info: ValidationInfo) -> Self:
        ctx = _validate_ctx(info, _UpdateWavesContext)
        _validate_wave_ids(
            (tuple(item.id for item in wave) for wave in self.waves),
            allowed_ids=frozenset(ctx.remaining_ids),
        )
        return self


AUDITOR = Role("interface_auditor", {"submit_interface_audit": InterfaceAudit}, can_ask_human=False)
PLANNER = Role(
    "cleanup_planner",
    {"submit_cleanup_plan": CleanupPlan, "submit_wave_update": WaveUpdate},
)
