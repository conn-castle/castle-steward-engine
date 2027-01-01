"""Agent-facing MCP submission tool schemas and validators for coding workflows.

Every class docstring and field `description` in this module is surfaced directly to agents
as the MCP tool specification (`description` and JSON Schema `properties`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

from castle_steward_coding.git_ops import verify_commit_lineage
from castle_steward_coding.routing import Difficulty
from castle_steward_coding.worktree import (
    require_distinct_branch,
    require_safe_worktree,
    validate_base_branch,
)
from castle_steward_engine import NonBlankStr

Disposition = Literal["fixed", "deferred", "disagreed"]
MergeGateOutcome = Literal["merge", "request_human_approval", "request_changes", "escalate"]
_BRANCH_NAME_PATTERN = r"^[a-z][a-z0-9]*/[a-z0-9]+(?:-[a-z0-9]+)*$"
TITLE_LIMIT = 80
JobTitle = Annotated[NonBlankStr, StringConstraints(max_length=TITLE_LIMIT, pattern=r"^[^\r\n]+$")]
BranchName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        max_length=60,
        pattern=_BRANCH_NAME_PATTERN,
    ),
]

BaseBranch = Annotated[
    NonBlankStr,
    StringConstraints(strip_whitespace=False, strict=True),
    AfterValidator(validate_base_branch),
]


STRICT_CONTEXT_CONFIG = ConfigDict(extra="forbid", frozen=True, strict=True)


def short_title(text: str) -> str | None:
    """Take the first line of a validated task or planned change title."""
    title = next((line.strip() for line in text.splitlines() if line.strip()), None)
    if title is None:
        return None
    if len(title) > TITLE_LIMIT:
        return title[: TITLE_LIMIT - 1].rstrip() + "…"
    return title


class _OpenFindingIdsContext(BaseModel):
    model_config = STRICT_CONTEXT_CONFIG

    open_finding_ids: list[StrictStr]


class _BaseBranchContext(BaseModel):
    model_config = STRICT_CONTEXT_CONFIG

    base_branch: BaseBranch | None = None


class WorktreeContext(_BaseBranchContext):
    checkout: NonBlankStr

    def checked_worktree(self) -> Path:
        checkout = Path(self.checkout)
        require_safe_worktree(checkout, self.base_branch)
        return checkout


class LineageContext(WorktreeContext):
    baseline: NonBlankStr

    def verify_commit(self, *, require_new_commit: bool, safe_worktree: bool = True) -> str:
        checkout = self.checked_worktree() if safe_worktree else Path(self.checkout)
        return verify_commit_lineage(
            checkout, baseline_sha=self.baseline, require_new_commit=require_new_commit
        )


class _ReviewResponseContext(LineageContext):
    finding_ids: list[StrictStr]
    safe_worktree: StrictBool


class _PrResolutionContext(LineageContext):
    required_comment_ids: list[StrictStr]
    known_comment_ids: list[StrictStr]
    has_gate_feedback: StrictBool = False


def _validate_ctx[M: BaseModel](info: ValidationInfo, model_cls: type[M]) -> M:
    return model_cls.model_validate(info.context or {})


class TaskAssessment(BaseModel):
    """Submit the task's difficulty classification and branch name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    difficulty: Difficulty = Field(description="How hard the task is to get right.")
    rationale: NonBlankStr = Field(
        description="Short explanation for your difficulty choice (1-2 sentences)."
    )
    branch_name: BranchName = Field(
        description=(
            "Concise, self-documenting Git branch name in <type>/<kebab-slug> format "
            "(e.g., feat/engine-owned-worktrees, fix/worktree-gitignore-coverage, "
            "chore/upgrade-cli-pins); lowercase ASCII letters, digits, hyphens, max 60 chars."
        )
    )

    @model_validator(mode="after")
    def _check_branch(self, info: ValidationInfo) -> Self:
        # Stored manual assessments get their base branch check from CodeInput.
        if info.context == {"stored": True}:
            return self
        require_distinct_branch(
            self.branch_name, _validate_ctx(info, _BaseBranchContext).base_branch
        )
        return self


class CoordinateAssessment(TaskAssessment):
    """Submit the task's difficulty classification, branch name and job title."""

    title: JobTitle = Field(description="Short, human-readable task summary in about 5-10 words.")


class TaskCheck(BaseModel):
    """Submit whether a high-difficulty task should proceed or pause for human confirmation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proceed: StrictBool = Field(
        description=(
            "True to proceed with implementation; false to pause and escalate concerns to the user."
        )
    )
    summary: NonBlankStr | None = Field(
        default=None,
        description=(
            "Concise, plain-English explanation of what is wrong and how to re-scope "
            "(required when proceed is false; omit when proceed is true)."
        ),
    )

    @model_validator(mode="after")
    def _require_summary_when_blocked(self) -> Self:
        if not self.proceed and self.summary is None:
            raise ValueError("summary is required when proceed is false")
        return self


class CodeReviewFindings(BaseModel):
    """Submit your code review verdict with blocking and optional non-blocking findings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(description="Short summary of your review (1-2 sentences).")
    still_blocking: tuple[NonBlankStr, ...] = Field(
        default=(),
        description="Unresolved prior finding IDs from your previous review.",
    )
    blocking_findings: tuple[NonBlankStr, ...] = Field(
        default=(),
        description="New blocking defects, one per item.",
    )
    non_blocking_findings: tuple[NonBlankStr, ...] = Field(
        default=(),
        description="Optional non-blocking notes, one per item.",
    )

    @model_validator(mode="after")
    def _validate_code_review(self, info: ValidationInfo) -> CodeReviewFindings:
        if self.still_blocking:
            counts = Counter(self.still_blocking)
            if dupes := sorted(fid for fid, count in counts.items() if count > 1):
                raise ValueError(f"Duplicate finding ID(s) in still_blocking: {', '.join(dupes)}")
            ctx = _validate_ctx(info, _OpenFindingIdsContext)
            if unknown := sorted(set(self.still_blocking) - set(ctx.open_finding_ids)):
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
        description="How you handled this item ('fixed' requires a new commit)."
    )
    reason: NonBlankStr | None = Field(
        default=None,
        description="Justification (required for 'deferred'/'disagreed'; optional for 'fixed').",
    )

    @model_validator(mode="after")
    def _require_reason_unless_fixed(self) -> Self:
        if self.disposition != "fixed" and self.reason is None:
            raise ValueError(f"disposition={self.disposition!r} requires a non-empty reason")
        return self


class FindingResponse(_DispositionResponse):
    """Disposition for one blocking code review finding."""

    finding_id: NonBlankStr = Field(description="Finding ID from the review prompt.")


class ReviewResponseSubmission(BaseModel):
    """Submit per-finding dispositions after addressing code review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    responses: tuple[FindingResponse, ...] = Field(
        description="Exactly one response per blocking finding ID listed in the review prompt."
    )

    @model_validator(mode="after")
    def _check_response(self, info: ValidationInfo) -> ReviewResponseSubmission:
        ctx = _validate_ctx(info, _ReviewResponseContext)
        _validate_id_cover(
            [r.finding_id for r in self.responses],
            required=ctx.finding_ids,
            known=ctx.finding_ids,
            label="finding",
        )
        ctx.verify_commit(
            safe_worktree=ctx.safe_worktree,
            require_new_commit=any(r.disposition == "fixed" for r in self.responses),
        )
        return self


class PrCommentResponse(_DispositionResponse):
    """Disposition for one GitHub PR comment, review, or review thread."""

    comment_id: NonBlankStr = Field(description="PR comment ID from the prompt (without brackets).")
    disposition: Disposition = Field(
        description="Use 'fixed' if HEAD includes the fix. No new commit is required."
    )


class PrResolutionSubmission(BaseModel):
    """Submit responses to PR comments after resolving PR feedback."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    responses: tuple[PrCommentResponse, ...] = Field(
        default=(),
        description="Responses for listed PR comments (required IDs must be answered).",
    )
    gate_response: NonBlankStr | None = Field(
        default=None,
        max_length=500,
        description=(
            "Short reply if you disagreed with or deferred the merge-check feedback "
            "(max 500 chars; omit if fixed or no feedback was given)."
        ),
    )

    @model_validator(mode="after")
    def _check_resolution(self, info: ValidationInfo) -> PrResolutionSubmission:
        ctx = _validate_ctx(info, _PrResolutionContext)
        _validate_id_cover(
            [r.comment_id for r in self.responses],
            required=ctx.required_comment_ids,
            known=ctx.known_comment_ids,
            label="PR comment",
        )
        if self.gate_response is not None and not ctx.has_gate_feedback:
            raise ValueError("gate_response is only allowed when merge-check feedback was given")
        ctx.verify_commit(require_new_commit=False)
        return self


class MergeGateDecision(BaseModel):
    """Submit the merge gate decision for the pull request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: MergeGateOutcome = Field(description="Next action for the pull request.")
    reason: NonBlankStr = Field(description="Concise rationale for the decision.")


class HumanReviewResponse(BaseModel):
    """Submit your summary after addressing human code review feedback."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: NonBlankStr = Field(
        description="Concise summary of changes made or why no code changes were needed."
    )

    @model_validator(mode="after")
    def _check_lineage(self, info: ValidationInfo) -> HumanReviewResponse:
        ctx = _validate_ctx(info, LineageContext)
        ctx.verify_commit(require_new_commit=False)
        return self


class HumanFollowUpTriage(BaseModel):
    """Submit automated-review and human-review triage decisions for a follow-up commit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    needs_code_review: bool = Field(
        description="True if the delta commit needs automated code review."
    )
    needs_human_review: bool = Field(
        description="True if the delta commit warrants another human look."
    )
    reason: NonBlankStr = Field(
        description="Concise rationale for the triage choices (1-2 sentences)."
    )
