"""Input schemas and durable checkpoint domain records for coding workflows.

Classes persisted directly in LangGraph checkpoint channels, fan-out payloads, or enums
remain in this module so pre-upgrade checkpoints preserve their strict-msgpack module path.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from castle_steward_coding.config import AllowedSkills, CodingConfig, CodingConfigOverrides
from castle_steward_coding.git_ops import short_sha
from castle_steward_coding.github import (
    BaseUpdate,
    DiffStats,
    MergeResult,
    PrComment,
    PrCommentKind,
    PrReadiness,
)
from castle_steward_coding.routing import Difficulty
from castle_steward_coding.tools import (
    BaseBranch,
    CodeReviewFindings,
    Disposition,
    FindingResponse,
    HumanFollowUpTriage,
    JobTitle,
    MergeGateDecision,
    TaskAssessment,
)
from castle_steward_coding.worktree import require_distinct_branch
from castle_steward_engine import AgentSpec, NonBlankStr, waits

_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]
_STATE_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ReviewEscalationAction(StrEnum):
    """Human decision when local code review is stuck."""

    RETRY = "retry"
    PROCEED = "proceed"
    PROCEED_WITH_INSTRUCTIONS = "proceed_with_instructions"
    ABORT = "abort"


class PrDecisionAction(StrEnum):
    """Unified human decision for a pull request (merge, wait, fix once, or stop)."""

    MERGE = "merge"
    ADMIN_MERGE = "admin_merge"
    WAIT = "wait"
    FIX = "fix"
    STOP = "stop"


def validated_replace[M: BaseModel](model: M, **changes: Any) -> M:
    """Return a revalidated copy of a frozen Pydantic model with updated fields."""
    return type(model).model_validate({**dict(model), **changes})


# --- Workflow inputs ---


class _CheckoutInput(BaseModel):
    model_config = _STATE_MODEL_CONFIG

    checkout: Path
    title: JobTitle | None = None

    @field_validator("checkout")
    @classmethod
    def _require_absolute_checkout(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError(f"checkout must be an absolute path, got {str(value)!r}")
        return value.resolve()


class _TaskInput(_CheckoutInput):
    task: NonBlankStr


class _ConfigInput(_CheckoutInput):
    config: CodingConfigOverrides | None = None


class _WorkflowInput(_ConfigInput):
    orchestrator: AgentSpec | None = None


def _require_model(spec: AgentSpec) -> AgentSpec:
    if spec.model is None:
        raise ValueError("manual setup requires an explicit model")
    return spec


_ManualAgent = Annotated[AgentSpec, AfterValidator(_require_model)]


class ManualSetup(BaseModel):
    """Complete caller-supplied assessment and team, replacing coordination and auto-routing."""

    model_config = _STATE_MODEL_CONFIG

    assessment: TaskAssessment
    orchestrator: _ManualAgent
    coder: _ManualAgent
    reviewers: tuple[_ManualAgent, ...] = Field(min_length=2)
    simplifier: _ManualAgent | None  # Required: an explicit agent or an explicit null

    @model_validator(mode="after")
    def _require_independent_reviewers(self) -> ManualSetup:
        providers = [r.agent for r in self.reviewers]
        if len(set(providers)) != len(providers) or self.coder.agent in providers:
            raise ValueError(
                "reviewers must use distinct providers, none matching the coder's provider"
            )
        return self


class CodeInput(_WorkflowInput, _TaskInput):
    """Validated input accepted when starting a `code` or `code-and-ship` job."""

    manual_setup: ManualSetup | None = None
    base_branch: BaseBranch | None = None

    @model_validator(mode="after")
    def _reject_manual_setup_conflicts(self) -> CodeInput:
        if self.manual_setup:
            require_distinct_branch(self.manual_setup.assessment.branch_name, self.base_branch)
        config = self.config.specified_fields() if self.config else {}
        overrides = {
            "orchestrator": self.orchestrator,
            "config.orchestrator": config.get("orchestrator"),
            "config.routing": config.get("routing"),
        }
        conflicts = [name for name, value in overrides.items() if value is not None]
        if self.manual_setup is not None and conflicts:
            raise ValueError(f"manual_setup cannot be combined with: {', '.join(conflicts)}")
        return self


class ShipInput(_WorkflowInput):
    """Validated input accepted when starting a `ship` job."""

    difficulty: Difficulty
    pr_number: StrictInt | None = Field(default=None, gt=0)


# --- Durable domain records ---


class RunSetup(BaseModel):
    """Resolved runtime configuration and orchestrator agent captured once at job start."""

    model_config = _STATE_MODEL_CONFIG

    # Resolved runtime config snapshot (settings + policy + input.config overrides)
    config: CodingConfig
    orchestrator: AgentSpec  # Resolved agent for coordinate, human follow-up triage, and merge_gate

    @field_validator("config", mode="before")
    @classmethod
    def _load_config(cls, value: object) -> CodingConfig:
        return CodingConfig.model_validate(value, context={"stored": True})


class Finding(BaseModel):
    """Code review finding with a stable, deterministic identifier."""

    model_config = _STATE_MODEL_CONFIG

    id: NonBlankStr  # Stable finding ID ({reviewer}-{short_sha(head)}-{i})
    text: NonBlankStr  # Concrete problem description reported by the reviewer


class CodeReview(BaseModel):
    """Single reviewer verdict for a code commit."""

    model_config = _STATE_MODEL_CONFIG

    revision: int = Field(ge=0)  # Code revision index active during review
    head_sha: NonBlankStr  # Reviewed commit SHA
    reviewer: NonBlankStr  # Assigned reviewer profile name (e.g., opus_high, muse)
    session: NonBlankStr | None = None  # Session name that produced this review (for continuation)
    approved: bool  # Whether the reviewer approved without blocking concerns
    summary: NonBlankStr  # Concise code review summary
    blocking_findings: tuple[Finding, ...] = ()  # Carried still-blocking and newly minted findings
    non_blocking_findings: tuple[NonBlankStr, ...] = ()  # Optional non-blocking findings

    @model_validator(mode="after")
    def _validate_approved_matches_blockers(self) -> CodeReview:
        if self.approved == bool(self.blocking_findings):
            raise ValueError("approved must match whether blocking_findings is empty")
        return self


class ReviewInvalidation(BaseModel):
    """Discard verdicts for this target through a position in the append-only review history."""

    model_config = _STATE_MODEL_CONFIG

    revision: int = Field(ge=0)
    head_sha: NonBlankStr
    review_count: int = Field(ge=1)
    reason: NonBlankStr


class ReviewerFailure(BaseModel):
    """Recorded runtime failure for one reviewer turn (excluded until an explicit resume)."""

    model_config = _STATE_MODEL_CONFIG

    revision: int = Field(ge=0)
    head_sha: NonBlankStr
    reviewer: NonBlankStr
    agent: AgentSpec
    error: NonBlankStr


class FindingStatus(BaseModel):
    """Derived view pairing a code review finding with its latest coder disposition."""

    model_config = _STATE_MODEL_CONFIG

    id: NonBlankStr  # Stable finding identifier
    reviewer: NonBlankStr  # Reviewer profile that raised the finding
    text: NonBlankStr  # Original finding description
    disposition: Disposition | None = None  # Latest coder disposition, if answered
    reason: NonBlankStr | None = None  # Coder's justification, if provided

    @classmethod
    def from_finding(
        cls,
        reviewer: str,
        finding: Finding,
        response: FindingResponse | None = None,
    ) -> FindingStatus:
        return cls(
            id=finding.id,
            reviewer=reviewer,
            text=finding.text,
            disposition=response.disposition if response else None,
            reason=response.reason if response else None,
        )


class HumanCodeReview(BaseModel):
    """Recorded human code review reply and optional coder response summary."""

    model_config = _STATE_MODEL_CONFIG

    head_sha: NonBlankStr  # Commit SHA reviewed by the human
    reply: waits.CodeReviewReply  # Validated human CodeReviewReply payload
    coder_summary: NonBlankStr | None = None  # Coder summary after address_human_review


class CodeRevision(BaseModel):
    """Git revision lineage (base..head) and optional post-repair or human-follow-up triage."""

    model_config = _STATE_MODEL_CONFIG

    base_sha: NonBlankStr  # Pre-revision commit SHA (lineage & diff base for verify/review/triage)
    head_sha: NonBlankStr  # Latest verified SHA (== base_sha at baseline before implement)
    review_branch: NonBlankStr | None = None  # Branch recorded before reviewer fan-out
    pre_simplify_sha: NonBlankStr | None = None  # head_sha when simplify_gate measured Stage 1
    pre_simplify_diff: DiffStats | None = None  # base_sha..head when simplify_gate measured Stage 1
    post_simplify_diff: DiffStats | None = None  # base_sha..head after simplify_pass, if it ran
    review_rounds: int = Field(default=0, ge=0)  # Completed review rounds since start or retry
    max_review_rounds: int | None = Field(default=None, ge=1)  # Optional per-revision round cap
    human_triage: HumanFollowUpTriage | None = None  # Post-human-review delta triage


class PrCommentStatus(BaseModel):
    """Coder's recorded disposition for a specific GitHub PR comment snapshot."""

    model_config = _STATE_MODEL_CONFIG

    comment: PrComment  # Exact PR comment snapshot (id + version) that was answered
    disposition: Disposition  # Coder disposition ('fixed', 'deferred', or 'disagreed')
    reason: NonBlankStr | None = None  # Justification (required for deferred/disagreed)

    @model_validator(mode="after")
    def _require_reason_unless_fixed(self) -> PrCommentStatus:
        if self.disposition != "fixed" and self.reason is None:
            raise ValueError(f"disposition={self.disposition!r} requires a non-empty reason")
        return self

    def reply_body(self, head_sha: str) -> str:
        """Render the deterministic GitHub reply text citing `head_sha` for fixes."""
        if self.disposition == "fixed":
            text = f"Fixed in {head_sha}." + (f" {self.reason}" if self.reason else "")
        elif self.disposition == "deferred":
            text = f"Deferred. {self.reason}"
        else:
            text = f"Disagreed. {self.reason}"
        if self.comment.kind != "thread" and self.comment.url:
            return f"In response to {self.comment.url}:\n\n{text}"
        return text


class PostedPrReply(BaseModel):
    """Durable record of one GitHub PR reply posted by the workflow."""

    model_config = _STATE_MODEL_CONFIG

    comment_id: NonBlankStr  # Target PrComment.id (e.g., 'thread-123')
    target_version: NonBlankStr  # Target PrComment.version answered by this reply
    kind: PrCommentKind  # Target comment kind (determines GitHub REST namespace)
    reply_id: StrictInt = Field(gt=0)  # GitHub integer ID of the posted reply comment

    @property
    def target_key(self) -> tuple[str, str]:
        return (self.comment_id, self.target_version)


class PrAttempt(BaseModel):
    """Chronological record of one PR shipment through readiness, gate, and merge."""

    model_config = _STATE_MODEL_CONFIG

    head_sha: NonBlankStr  # Verified PR head, including any clean base updates
    url: NonBlankStr | None = None
    readiness: PrReadiness | None = None  # GitHub check/mergeability snapshot for this shipment
    repair_readiness: PrReadiness | None = None  # Live snapshot after the gate or human decision
    context_ref: _NonEmptyStr | None = None  # Workspace-relative mirror path for merge-gate context
    verdict: MergeGateDecision | None = None  # merge_gate decision for this shipment
    gate_response: NonBlankStr | None = None  # Author reply to merge_gate feedback
    merge: MergeResult | None = None  # merge_exact_head / verify_merge / cleanup outcome

    @property
    def live_head(self) -> str:
        return self.repair_readiness.head_sha if self.repair_readiness else self.head_sha


class PullRequest(BaseModel):
    """PR number and chronological shipment attempts (append-only, never overwritten)."""

    model_config = _STATE_MODEL_CONFIG

    number: StrictInt = Field(gt=0)  # GitHub PR number opened or updated by ship_pr
    updates: tuple[BaseUpdate, ...] = ()
    attempts: tuple[PrAttempt, ...] = Field(min_length=1)  # Chronological PR shipment attempts

    @property
    def current(self) -> PrAttempt:
        return self.attempts[-1]

    @property
    def url(self) -> str | None:
        for attempt in reversed(self.attempts):
            if attempt.readiness:
                return attempt.readiness.url
            if attempt.url:
                return attempt.url
        return None

    @classmethod
    def ship(
        cls, existing: PullRequest | None, *, number: int, head_sha: str, url: str | None = None
    ) -> PullRequest:
        if existing is not None and existing.number != number:
            raise ValueError(f"Cannot change PR number from #{existing.number} to #{number}")
        attempt = PrAttempt(head_sha=head_sha, url=url)
        attempts = (attempt,) if existing is None else (*existing.attempts, attempt)
        return cls(number=number, attempts=attempts, updates=existing.updates if existing else ())

    def update_current(self, **changes: Any) -> PullRequest:
        updated = validated_replace(self.current, **changes)
        return validated_replace(self, attempts=(*self.attempts[:-1], updated))

    def covers_commit(self, commit: str) -> bool:
        """Does the current PR differ from this commit only by verified base merges?"""
        head = self.current.live_head
        for update in reversed(self.updates):
            if head == commit:
                return True
            if update.head != head:
                break  # A coder pushed a new revision.
            head = update.previous
        return head == commit


class RepairCause(BaseModel):
    """Structured cause explaining why the latest PR attempt requires resolution or escalation."""

    model_config = _STATE_MODEL_CONFIG

    kind: Literal["readiness_changed", "gate_verdict", "pr_not_ready", "pr_comments"]
    details: tuple[str, ...] = ()


class PrDecisionRecord(BaseModel):
    """Recorded human PR decision and the exact snapshot it certified."""

    model_config = _STATE_MODEL_CONFIG

    attempt: int = Field(default=0, ge=0)  # Number of PR attempts seen when deciding
    revision: int = Field(ge=0)  # Revision index active when the human decided
    fix_round: int = Field(ge=0)
    target: NonBlankStr
    head_sha: NonBlankStr  # PR head SHA shown when the human decided
    comment_keys: tuple[tuple[NonBlankStr, NonBlankStr], ...] = ()  # PR comment keys shown
    cause: RepairCause | None = None  # Stuck cause if escalated; None for planned approval
    action: PrDecisionAction  # Human PR decision
    instructions: NonBlankStr | None = None  # Optional instructions when action is 'fix'

    @model_validator(mode="after")
    def _validate_instructions(self) -> PrDecisionRecord:
        if self.action is not PrDecisionAction.FIX and self.instructions is not None:
            raise ValueError("instructions are only allowed when action is 'fix'")
        if self.action is PrDecisionAction.FIX and self.cause is None and self.instructions is None:
            raise ValueError(
                "instructions are required when action is 'fix' without a repair cause"
            )
        return self


class ReviewEscalationRecord(BaseModel):
    """Recorded human escalation pause and reply for the code-review loop."""

    model_config = _STATE_MODEL_CONFIG

    revision: int = Field(ge=0)
    head_sha: NonBlankStr
    action: ReviewEscalationAction
    instructions: NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_instructions(self) -> ReviewEscalationRecord:
        if (
            self.action is ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS
            and self.instructions is None
        ):
            raise ValueError("instructions are required when action is 'proceed_with_instructions'")
        if self.instructions is not None and self.action not in (
            ReviewEscalationAction.RETRY,
            ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS,
        ):
            raise ValueError(
                "instructions are only allowed when action is 'retry' or "
                "'proceed_with_instructions'"
            )
        return self


class RetryCounters(BaseModel):
    """Retry budgets for PR resolution and readiness bounces."""

    model_config = _STATE_MODEL_CONFIG

    # Automatic PR resolutions counted against max_auto_resolutions
    auto_resolutions: int = Field(default=0, ge=0)
    readiness_checks: int = Field(default=0, ge=0)  # Merge readiness bounces since start or Merge


class VerifiedCommit(BaseModel):
    """Verified clean Git commit SHA captured by the `commit` completion check."""

    model_config = _STATE_MODEL_CONFIG

    head_sha: NonBlankStr


class PrRetrospectiveRating(BaseModel):
    """One completed PR retrospective rating emitted by a fixed rater."""

    model_config = _STATE_MODEL_CONFIG

    rater: NonBlankStr
    agent: AgentSpec
    rubric_version: StrictInt = Field(ge=1)
    scores: dict[NonBlankStr, Annotated[StrictInt, Field(ge=1, le=10)]] = Field(min_length=1)
    summary: NonBlankStr


class PrRetrospectiveItem(BaseModel):
    """Per-rater fan-out item passed into `pr_retrospective`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rater: NonBlankStr
    agent: AgentSpec
    checkout: Path
    pr_number: StrictInt = Field(gt=0)
    pr_url: NonBlankStr | None = None
    head_sha: NonBlankStr
    merge_commit_sha: NonBlankStr | None = None
    allowed_skills: AllowedSkills = None


class TriageFollowUpJob(BaseModel):
    """One follow-up `code-and-ship` job proposed by post-merge triage."""

    model_config = _STATE_MODEL_CONFIG

    title: NonBlankStr = Field(description="Short title for the follow-up coding job.")
    task: NonBlankStr = Field(
        description="Self-contained description of the defect, relevant files, and expected fix."
    )


class PostMergeTriage(BaseModel):
    """Completed post-merge triage summary and any follow-up jobs to launch."""

    model_config = _STATE_MODEL_CONFIG

    summary: NonBlankStr = Field(description="Concise summary of findings and actions taken.")
    follow_up_jobs: tuple[TriageFollowUpJob, ...] = Field(
        default=(),
        description="Follow-up code-and-ship jobs to launch (empty when none are needed).",
    )


class CodeReviewItem(BaseModel):
    """Per-reviewer fan-out item passed into `review_code`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reviewer: NonBlankStr  # Assigned reviewer profile name
    session: NonBlankStr | None = None  # Reviewer session name (None defaults to reviewer:{name})
    agent: AgentSpec  # Reviewer agent configuration
    checkout: Path  # Repository checkout root
    task: NonBlankStr  # Task summary for the reviewer
    revision: int = Field(ge=0)  # Active code revision index
    baseline: NonBlankStr  # Revision baseline commit SHA (diff start)
    reviewed_head: NonBlankStr  # Commit SHA being reviewed (diff end)
    human_decisions: NonBlankStr | None = None  # Prior answered waits & human code reviews
    human_instructions: NonBlankStr | None = None  # Optional human retry instructions
    prior_findings: tuple[FindingStatus, ...] = ()  # Prior fixed/open blockers (Round 2+)
    declined_findings: tuple[
        FindingStatus, ...
    ] = ()  # Prior deferred/disagreed blockers (read-only)
    allowed_skills: AllowedSkills = None  # Optional reviewer skill allowlist pass-through
    allow_fallback: bool = True  # False for manual setup (never substitute or drop reviewers)

    @property
    def session_name(self) -> str:
        return self.session or f"reviewer:{self.reviewer}"

    def to_review(self, findings: CodeReviewFindings) -> CodeReview:
        prior_by_id = {f.id: f for f in self.prior_findings}
        carried = tuple(
            Finding(id=fid, text=prior_by_id[fid].text) for fid in findings.still_blocking
        )
        prefix = f"{self.reviewer}-{short_sha(self.reviewed_head)}"
        new_findings = tuple(
            Finding(id=f"{prefix}-{i}", text=text)
            for i, text in enumerate(findings.blocking_findings, start=1)
        )
        blocking_findings = carried + new_findings
        return CodeReview(
            revision=self.revision,
            head_sha=self.reviewed_head,
            reviewer=self.reviewer,
            session=self.session_name,
            approved=not blocking_findings,
            summary=findings.summary,
            blocking_findings=blocking_findings,
            non_blocking_findings=findings.non_blocking_findings,
        )
