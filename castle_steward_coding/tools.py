"""Agent-facing MCP submission tool schemas and validators for coding workflows.

Every class docstring and field `description` in this module is surfaced directly to agents
as the MCP tool specification (`description` and JSON Schema `properties`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

from castle_steward_coding.github import verify_commit_lineage
from castle_steward_coding.routing import Difficulty

Disposition = Literal["fixed", "deferred", "disagreed"]
MergeGateOutcome = Literal["merge", "request_human_approval", "request_changes", "escalate"]
_NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _require_ctx(info: ValidationInfo, key: str) -> Any:
    if not isinstance(info.context, dict) or key not in info.context or info.context[key] is None:
        raise ValueError(f"Validation context missing required key {key!r}")
    return info.context[key]


def _require_str_list_ctx(info: ValidationInfo, key: str) -> list[str]:
    raw = _require_ctx(info, key)
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError(f"Validation context {key!r} must be a list of strings")
    return raw


class TaskAssessment(BaseModel):
    """Submit the task's difficulty and whether it needs a written plan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    difficulty: Difficulty = Field(description="How hard the task is to get right.")
    needs_plan: bool = Field(description="Whether to write and review a plan before writing code.")
    rationale: _NonBlankStr = Field(
        description="Short explanation for your difficulty and needs_plan choices (1-2 sentences)."
    )


class WrittenPlan(BaseModel):
    """Submit the implementation plan as Markdown text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan: _NonBlankStr = Field(
        description="The full Markdown text of the plan (pass the text itself, not a file path)."
    )


class PlanReviewFindings(BaseModel):
    """Submit your plan review verdict with blocking and optional non-blocking findings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approved: bool = Field(
        description=(
            "Set to true when no blocking findings remain (non-blocking findings are still "
            "allowed), or false if blocking findings must be revised before coding."
        )
    )
    summary: _NonBlankStr = Field(description="Short summary of your review (1-2 sentences).")
    blocking_findings: tuple[_NonBlankStr, ...] = Field(
        default=(),
        description=(
            "Concrete in-scope problems that must be revised before coding, one per item. "
            "Leave empty when approved is true."
        ),
    )
    non_blocking_findings: tuple[_NonBlankStr, ...] = Field(
        default=(),
        description=(
            "Optional polish, simplifications, or low-risk edge cases that do not block approval. "
            "Allowed whether approved is true or false."
        ),
    )

    @model_validator(mode="after")
    def _validate_approved_matches_findings(self) -> PlanReviewFindings:
        if self.approved and self.blocking_findings:
            raise ValueError("approved=True requires empty blocking_findings")
        if not self.approved and not self.blocking_findings:
            raise ValueError("approved=False requires at least one item in blocking_findings")
        return self


class CodeReviewFindings(BaseModel):
    """Submit your code review verdict with blocking and optional non-blocking findings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approved: bool = Field(
        description=(
            "Set to true when ready to ship with no blocking findings (non-blocking findings are "
            "still allowed), or false if blocking findings must be fixed before shipping."
        )
    )
    summary: _NonBlankStr = Field(description="Short summary of your review (1-2 sentences).")
    still_blocking: tuple[_NonBlankStr, ...] = Field(
        default=(),
        description=(
            "Prior blocking finding IDs from your previous review that remain unresolved "
            "(do not duplicate them in blocking_findings). Leave empty on round 1 or when approved."
        ),
    )
    blocking_findings: tuple[_NonBlankStr, ...] = Field(
        default=(),
        description=(
            "New concrete in-scope defects that must be fixed before shipping, one per item. "
            "Leave empty when approved is true."
        ),
    )
    non_blocking_findings: tuple[_NonBlankStr, ...] = Field(
        default=(),
        description=(
            "Optional polish, style preferences, simplifications, or low-risk edge cases that do "
            "not block shipping. Allowed whether approved is true or false."
        ),
    )

    @model_validator(mode="after")
    def _validate_code_review(self, info: ValidationInfo) -> CodeReviewFindings:
        has_blockers = bool(self.still_blocking or self.blocking_findings)
        if self.approved and has_blockers:
            raise ValueError("approved=True requires empty still_blocking and blocking_findings")
        if not self.approved and not has_blockers:
            raise ValueError(
                "approved=False requires at least one item in still_blocking or blocking_findings"
            )
        if self.still_blocking:
            counts = Counter(self.still_blocking)
            if dupes := sorted(fid for fid, count in counts.items() if count > 1):
                raise ValueError(f"Duplicate finding ID(s) in still_blocking: {', '.join(dupes)}")
            open_ids = _require_str_list_ctx(info, "open_finding_ids")
            if unknown := sorted(set(self.still_blocking) - set(open_ids)):
                raise ValueError(f"Unknown finding ID(s) in still_blocking: {', '.join(unknown)}")
        return self


def _validate_id_cover(
    provided: Sequence[str], *, required: Sequence[str], known: Sequence[str], label: str
) -> None:
    counts = Counter(provided)
    if dupes := sorted(item_id for item_id, count in counts.items() if count > 1):
        raise ValueError(f"Duplicate {label} ID(s): {', '.join(dupes)}")
    provided_set = set(provided)
    if unknown := sorted(provided_set - set(known)):
        raise ValueError(f"Unknown {label} ID(s): {', '.join(unknown)}")
    if missing := sorted(set(required) - provided_set):
        raise ValueError(f"Missing disposition for {label} ID(s): {', '.join(missing)}")


class _DispositionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    disposition: Disposition = Field(
        description=(
            "'fixed' if resolved in a new commit, 'deferred' if worthwhile out-of-scope or "
            "pre-existing work left for later, or 'disagreed' if unsupported/harmful."
        )
    )
    reason: _NonBlankStr | None = Field(
        default=None,
        description=(
            "Concrete justification (required for 'deferred' and 'disagreed'; "
            "optional for 'fixed')."
        ),
    )

    @model_validator(mode="after")
    def _require_reason_unless_fixed(self) -> Self:
        if self.disposition != "fixed" and self.reason is None:
            raise ValueError(f"disposition={self.disposition!r} requires a non-empty reason")
        return self


class FindingResponse(_DispositionResponse):
    """Disposition for one blocking code review finding."""

    finding_id: _NonBlankStr = Field(description="Finding ID from the review prompt.")


class ReviewResponseSubmission(BaseModel):
    """Submit per-finding dispositions and the verified HEAD commit after addressing code review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    head_sha: _NonBlankStr = Field(
        description="Full 40-character Git commit SHA of HEAD after addressing the review findings."
    )
    responses: tuple[FindingResponse, ...] = Field(
        description="Exactly one response per blocking finding ID listed in the review prompt."
    )

    @model_validator(mode="after")
    def _check_response(self, info: ValidationInfo) -> ReviewResponseSubmission:
        raw_ids = _require_str_list_ctx(info, "finding_ids")
        _validate_id_cover(
            [r.finding_id for r in self.responses],
            required=raw_ids,
            known=raw_ids,
            label="finding",
        )
        checkout = Path(str(_require_ctx(info, "checkout")))
        baseline = str(_require_ctx(info, "baseline"))
        verify_commit_lineage(
            checkout,
            baseline_sha=baseline,
            expected_head=self.head_sha,
            require_new_commit=any(r.disposition == "fixed" for r in self.responses),
        )
        return self


class PrCommentResponse(_DispositionResponse):
    """Disposition for one GitHub PR comment, review, or review thread."""

    comment_id: _NonBlankStr = Field(
        description="PR comment ID from the prompt (without brackets)."
    )


class PrResolutionSubmission(BaseModel):
    """Submit the verified HEAD commit and responses to PR comments after resolving PR blockers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    head_sha: _NonBlankStr = Field(
        description="Full 40-character Git commit SHA of HEAD after resolving PR blockers."
    )
    responses: tuple[PrCommentResponse, ...] = Field(
        default=(),
        description=(
            "Responses for PR comments listed in the prompt (required comments must be "
            "answered; optional comments may be answered or omitted)."
        ),
    )

    @model_validator(mode="after")
    def _check_resolution(self, info: ValidationInfo) -> PrResolutionSubmission:
        _validate_id_cover(
            [r.comment_id for r in self.responses],
            required=_require_str_list_ctx(info, "required_comment_ids"),
            known=_require_str_list_ctx(info, "known_comment_ids"),
            label="PR comment",
        )
        checkout = Path(str(_require_ctx(info, "checkout")))
        baseline = str(_require_ctx(info, "baseline"))
        require_new_commit = bool(_require_ctx(info, "require_new_commit")) or any(
            r.disposition == "fixed" for r in self.responses
        )
        verify_commit_lineage(
            checkout,
            baseline_sha=baseline,
            expected_head=self.head_sha,
            require_new_commit=require_new_commit,
        )
        return self


class MergeGateDecision(BaseModel):
    """Submit the merge gate decision for the pull request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: MergeGateOutcome = Field(description="Next action for the pull request.")
    head_sha: _NonBlankStr = Field(
        description="Full 40-character Git commit SHA of the pull request head you evaluated."
    )
    reason: _NonBlankStr = Field(
        description=(
            "Clear explanation of what needs to be fixed, what risk needs human sign-off, "
            "or why human input is needed."
        )
    )

    @model_validator(mode="after")
    def _check_decision(self, info: ValidationInfo) -> MergeGateDecision:
        expected_head = str(_require_ctx(info, "expected_head"))
        if self.head_sha != expected_head:
            raise ValueError(
                f"head_sha {self.head_sha!r} must be the pull request head {expected_head!r}"
            )
        return self


class RepairTriage(BaseModel):
    """Submit whether the repair commit needs another code review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    needs_code_review: bool = Field(
        description=(
            "Set to true if the repair could change behavior or weaken tests "
            "(such as logic, interface, dependency, config, or merge-conflict changes). "
            "Set to false for safe mechanical fixes like formatting, lint, types, or docs."
        )
    )
    head_sha: _NonBlankStr = Field(
        description="Full 40-character Git commit SHA of the repair commit you evaluated."
    )
    reason: _NonBlankStr = Field(
        description="Short explanation for your needs_code_review choice (1-2 sentences)."
    )

    @model_validator(mode="after")
    def _check_triage(self, info: ValidationInfo) -> RepairTriage:
        expected_head = str(_require_ctx(info, "expected_head"))
        if self.head_sha != expected_head:
            raise ValueError(
                f"head_sha {self.head_sha!r} must be the repair commit {expected_head!r}"
            )
        return self
