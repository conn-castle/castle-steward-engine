"""Internal config, input, durable state, and human wait-reply models for coding workflows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from castle_steward_coding.github import (
    MergeMethod,
    MergeResult,
    PrComment,
    PrCommentKind,
    PrReadiness,
    short_sha,
)
from castle_steward_coding.routing import (
    AgentProfiles,
    Assignment,
    Difficulty,
    RoutingPolicy,
    _AssignmentBase,
)
from castle_steward_coding.tools import (
    CodeReviewFindings,
    Disposition,
    FindingResponse,
    MergeGateOutcome,
    PlanReviewFindings,
)
from castle_steward_engine import AgentSpec, AppendList

WORKFLOW_VERSION = "0.0.6"
ReviewEscalationCause = Literal["stalled", "round_limit"]
ReviewEscalationAction = Literal["retry", "proceed", "proceed_with_instructions", "abort"]
_NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]
_STATE_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


def _validate_review_escalation_instructions(
    action: ReviewEscalationAction, instructions: str | None
) -> None:
    if action == "proceed_with_instructions" and instructions is None:
        raise ValueError("instructions are required when action is 'proceed_with_instructions'")
    if instructions is not None and action not in ("retry", "proceed_with_instructions"):
        raise ValueError(
            "instructions are only allowed when action is 'retry' or 'proceed_with_instructions'"
        )


def validated_replace[M: BaseModel](model: M, **changes: Any) -> M:
    """Return a revalidated copy of a frozen Pydantic model with updated fields."""
    return type(model).model_validate({**dict(model), **changes})


# --- Configuration & Input ---


class CodingConfig(BaseModel):
    """Plain frozen runtime configuration persisted inside workflow checkpoints."""

    model_config = _STATE_MODEL_CONFIG

    orchestrator: AgentSpec = Field(default_factory=lambda: AgentProfiles().neon_high)
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)
    artifact_mirror_dir: Path = Path(".agent-layer/cache/steward-engine")
    allow_unattended_merge: bool = False
    max_code_review_rounds: int = Field(default=3, ge=1)
    max_auto_resolutions: int = Field(default=1, ge=0)
    max_readiness_retries: int = Field(default=3, ge=0)
    merge_method: MergeMethod = "squash"
    readiness_poll_seconds: float = Field(default=5.0, ge=0.0)
    readiness_timeout_seconds: float = Field(default=1800.0, ge=0.0)

    @field_validator("artifact_mirror_dir")
    @classmethod
    def _validate_artifact_mirror_dir(cls, value: Path) -> Path:
        if value.is_absolute():
            raise ValueError(f"artifact_mirror_dir must be a relative path, got {str(value)!r}")
        if not value.parts:
            raise ValueError(f"artifact_mirror_dir must not be empty or '.', got {str(value)!r}")
        if ".." in value.parts:
            raise ValueError(
                f"artifact_mirror_dir must not contain '..' segments, got {str(value)!r}"
            )
        return value


class CodingSettings(BaseSettings, CodingConfig):
    """Environment-backed loader (`STEW_ENGINE_CODING_*`) for default `CodingConfig`.

    Never stored in workflow input or state; call `to_config()` once in
    setup so resumed jobs keep their checkpointed configuration.
    """

    model_config = SettingsConfigDict(env_prefix="STEW_ENGINE_CODING_", extra="forbid", frozen=True)

    def to_config(self) -> CodingConfig:
        """Convert loaded settings into a plain frozen `CodingConfig` model."""
        return CodingConfig.model_validate(self.model_dump())


class _CheckoutInput(BaseModel):
    model_config = _STATE_MODEL_CONFIG

    checkout: Path

    @field_validator("checkout")
    @classmethod
    def _require_absolute_checkout(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError(f"checkout must be an absolute path, got {str(value)!r}")
        return value.resolve()


class _TaskInput(_CheckoutInput):
    task: _NonBlankStr


class _WorkflowInput(_CheckoutInput):
    orchestrator: AgentSpec | None = None
    config: CodingConfig | None = None


class CodeInput(_WorkflowInput, _TaskInput):
    """Validated input accepted when starting a `code` or `code-and-ship` job."""


class ShipInput(_WorkflowInput):
    """Validated input accepted when starting a `ship` job."""

    difficulty: Difficulty
    pr_number: StrictInt | None = Field(default=None, gt=0)


# --- State & domain records ---


class RunSetup(BaseModel):
    """Resolved runtime configuration and orchestrator agent captured once at job start."""

    model_config = _STATE_MODEL_CONFIG

    config: CodingConfig  # Resolved runtime config snapshot (input.config or STEW_ENGINE_CODING_*)
    orchestrator: AgentSpec  # Resolved agent for coordinate, triage_repair, and merge_gate


class TaskClassification(BaseModel):
    """Orchestrator classification: difficulty level, plan requirement, and rationale."""

    model_config = _STATE_MODEL_CONFIG

    difficulty: Difficulty  # Classified task difficulty (low, medium, or high)
    needs_plan: bool  # Whether to run the written plan phase before implementing
    rationale: _NonBlankStr  # Concise justification for difficulty and planning choices


class PlanVersion(BaseModel):
    """Submitted implementation plan version and its saved artifact path."""

    model_config = _STATE_MODEL_CONFIG

    text: _NonBlankStr  # Markdown plan text submitted by the coder
    ref: _NonEmptyStr | None = None  # Mirror path set by save_plan/save_revised_plan


class PlanReview(BaseModel):
    """Single reviewer verdict for an implementation plan."""

    model_config = _STATE_MODEL_CONFIG

    reviewer: _NonBlankStr  # Assigned reviewer profile name (e.g., opus_high, grok)
    approved: bool  # Whether the reviewer approved the plan without blocking concerns
    summary: _NonBlankStr  # Concise plan review summary
    blocking_findings: tuple[_NonBlankStr, ...] = ()  # Concrete plan problems to revise
    non_blocking_findings: tuple[_NonBlankStr, ...] = ()  # Optional non-blocking findings

    @model_validator(mode="after")
    def _validate_approved_matches_blockers(self) -> PlanReview:
        if self.approved == bool(self.blocking_findings):
            raise ValueError("approved must match whether blocking_findings is empty")
        return self


class Finding(BaseModel):
    """Code review finding with a stable, deterministic identifier."""

    model_config = _STATE_MODEL_CONFIG

    id: _NonBlankStr  # Stable finding ID ({reviewer}-{short_sha(head)}-{i})
    text: _NonBlankStr  # Concrete problem description reported by the reviewer


class CodeReview(BaseModel):
    """Single reviewer verdict for a code commit."""

    model_config = _STATE_MODEL_CONFIG

    revision: int = Field(ge=0)  # Code revision index active during review
    head_sha: _NonBlankStr  # Reviewed commit SHA
    reviewer: _NonBlankStr  # Assigned reviewer profile name (e.g., opus_high, grok)
    approved: bool  # Whether the reviewer approved without blocking concerns
    summary: _NonBlankStr  # Concise code review summary
    blocking_findings: tuple[Finding, ...] = ()  # Carried still-blocking and newly minted findings
    non_blocking_findings: tuple[_NonBlankStr, ...] = ()  # Optional non-blocking findings

    @model_validator(mode="after")
    def _validate_approved_matches_blockers(self) -> CodeReview:
        if self.approved == bool(self.blocking_findings):
            raise ValueError("approved must match whether blocking_findings is empty")
        return self


class FindingStatus(BaseModel):
    """Derived view pairing a code review finding with its latest coder disposition."""

    model_config = _STATE_MODEL_CONFIG

    id: _NonBlankStr  # Stable finding identifier
    reviewer: _NonBlankStr  # Reviewer profile that raised the finding
    text: _NonBlankStr  # Original finding description
    disposition: Disposition | None = None  # Latest coder disposition, if answered
    reason: _NonBlankStr | None = None  # Coder's justification, if provided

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


class RepairTriageVerdict(BaseModel):
    """Post-repair triage verdict for a repair commit."""

    model_config = _STATE_MODEL_CONFIG

    head_sha: _NonBlankStr  # Exact repair commit SHA that was triaged
    needs_code_review: bool  # Whether the repair commit requires another code review pass
    reason: _NonBlankStr  # Repair triage rationale


class CodeRevision(BaseModel):
    """Git revision lineage (base..head) and optional post-repair triage verdict."""

    model_config = _STATE_MODEL_CONFIG

    base_sha: _NonBlankStr  # Pre-revision commit SHA (lineage & diff base for verify/review/triage)
    head_sha: _NonBlankStr  # Latest verified SHA (== base_sha at baseline before implement)
    review_rounds: int = Field(default=0, ge=0)  # Completed review rounds since start or retry
    triage: RepairTriageVerdict | None = None  # Post-repair triage (populated on revisions >= 1)


class MergeGateVerdict(BaseModel):
    """Merge-gate decision recorded for a PR shipment attempt."""

    model_config = _STATE_MODEL_CONFIG

    decision: MergeGateOutcome  # Gate decision for this shipment
    head_sha: _NonBlankStr  # Exact PR head commit SHA evaluated by merge_gate
    reason: _NonBlankStr  # Rationale for the merge-gate decision


class MergeApprovalReply(BaseModel):
    """Human reply to an `ask_approval` wait, persisted on the PR shipment attempt."""

    model_config = _STATE_MODEL_CONFIG

    approved: bool  # Whether the human approved merging this shipment


class PrCommentStatus(BaseModel):
    """Coder's recorded disposition for a specific GitHub PR comment snapshot."""

    model_config = _STATE_MODEL_CONFIG

    comment: PrComment  # Exact PR comment snapshot (id + version) that was answered
    disposition: Disposition  # Coder disposition ('fixed', 'deferred', or 'disagreed')
    reason: _NonBlankStr | None = None  # Justification (required for deferred/disagreed)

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

    comment_id: _NonBlankStr  # Target PrComment.id (e.g., 'thread-123')
    target_version: _NonBlankStr  # Target PrComment.version answered by this reply
    kind: PrCommentKind  # Target comment kind (determines GitHub REST namespace)
    reply_id: StrictInt = Field(gt=0)  # GitHub integer ID of the posted reply comment

    @property
    def target_key(self) -> tuple[str, str]:
        return (self.comment_id, self.target_version)


class PrAttempt(BaseModel):
    """Chronological record of one PR shipment through readiness, gate, approval, and merge."""

    model_config = _STATE_MODEL_CONFIG

    head_sha: _NonBlankStr  # Exact commit SHA pushed by this ship_pr attempt
    readiness: PrReadiness | None = None  # GitHub check/mergeability snapshot for this shipment
    context_ref: _NonEmptyStr | None = None  # Workspace-relative mirror path for merge-gate context
    verdict: MergeGateVerdict | None = None  # merge_gate decision for this shipment
    approval: MergeApprovalReply | None = None  # Human ask_approval reply for this shipment
    merge: MergeResult | None = None  # merge_exact_head / verify_merge / cleanup outcome


class PullRequest(BaseModel):
    """PR number and chronological shipment attempts (append-only, never overwritten)."""

    model_config = _STATE_MODEL_CONFIG

    number: StrictInt = Field(gt=0)  # GitHub PR number opened or updated by ship_pr
    attempts: tuple[PrAttempt, ...] = Field(min_length=1)  # Chronological PR shipment attempts

    @property
    def current(self) -> PrAttempt:
        return self.attempts[-1]

    @classmethod
    def ship(cls, existing: PullRequest | None, *, number: int, head_sha: str) -> PullRequest:
        if existing is not None and existing.number != number:
            raise ValueError(f"Cannot change PR number from #{existing.number} to #{number}")
        attempt = PrAttempt(head_sha=head_sha)
        attempts = (attempt,) if existing is None else (*existing.attempts, attempt)
        return cls(number=number, attempts=attempts)

    def update_current(self, **changes: Any) -> PullRequest:
        updated = validated_replace(self.current, **changes)
        return PullRequest(number=self.number, attempts=(*self.attempts[:-1], updated))


class EscalationRecord(BaseModel):
    """Recorded human escalation pause and reply."""

    model_config = _STATE_MODEL_CONFIG

    revision: int = Field(ge=0)  # Revision index active when escalation paused
    attempt: int = Field(ge=0)  # PR attempt count active when escalation paused
    reason: _NonBlankStr  # Failure reason presented to the human
    action: Literal["retry", "abort"]  # Human escalation decision
    instructions: _NonBlankStr | None = None  # Optional live human retry instructions


class ReviewEscalationRecord(BaseModel):
    """Recorded human escalation pause and reply for the code-review loop."""

    model_config = _STATE_MODEL_CONFIG

    revision: int = Field(ge=0)
    head_sha: _NonBlankStr
    reason: _NonBlankStr
    action: ReviewEscalationAction
    instructions: _NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_instructions(self) -> ReviewEscalationRecord:
        _validate_review_escalation_instructions(self.action, self.instructions)
        return self


class RetryCounters(BaseModel):
    """Retry budgets reset to zero on human escalation retry."""

    model_config = _STATE_MODEL_CONFIG

    # Auto PR resolutions since start or last human retry (includes the retry resolution itself)
    auto_resolutions: int = Field(default=0, ge=0)
    readiness_checks: int = Field(default=0, ge=0)  # Merge readiness bounces since start or retry


class RepairCause(BaseModel):
    """Structured cause explaining why the latest PR attempt requires resolution or escalation."""

    model_config = _STATE_MODEL_CONFIG

    kind: Literal["readiness_changed", "gate_verdict", "pr_not_ready", "pr_comments"]
    details: tuple[str, ...] = ()


class VerifiedCommit(BaseModel):
    """Verified clean Git commit SHA captured by the `commit` completion check."""

    model_config = _STATE_MODEL_CONFIG

    head_sha: _NonBlankStr


class VerifiedPr(BaseModel):
    """Verified open non-draft GitHub PR captured by the `pr` completion check."""

    model_config = _STATE_MODEL_CONFIG

    pr_number: StrictInt = Field(gt=0)
    head_sha: _NonBlankStr


class WorkflowState(BaseModel, ABC):
    """Shared durable checkpoint core for `code`, `ship`, and `code-and-ship` workflows."""

    model_config = _STATE_MODEL_CONFIG

    # --- Setup & assignment (each written once) ---
    input: _CheckoutInput  # Validated job request (engine-required)
    setup: RunSetup | None = None  # Resolved config and orchestrator agent
    assignment: _AssignmentBase | None = None  # Coder and reviewer assignments

    # --- Append-only revision & review records ---
    revisions: tuple[CodeRevision, ...] = ()  # Git revisions (base..head + optional triage)
    code_reviews: AppendList[CodeReview] = Field(default_factory=list)  # Parallel code reviews
    finding_responses: AppendList[FindingResponse] = Field(
        default_factory=list
    )  # Coder responses to blocking findings

    @property
    @abstractmethod
    def task_text(self) -> str | None: ...

    @property
    def latest_plan(self) -> PlanVersion | None:
        return None

    @property
    def head(self) -> str | None:
        return self.revisions[-1].head_sha if self.revisions else None

    @property
    def diff_base(self) -> str | None:
        return self.revisions[-1].base_sha if self.revisions else None

    @property
    def current_revision(self) -> CodeRevision | None:
        return self.revisions[-1] if self.revisions else None

    @property
    def revision(self) -> int:
        return max(0, len(self.revisions) - 1)

    def coder_agent(self) -> AgentSpec:
        assert self.assignment is not None
        return self.assignment.coder

    def code_reviews_clean(self, *, head_sha: str | None) -> bool:
        assert self.assignment is not None
        reviewers = {r.profile for r in self.assignment.reviewers}
        if not reviewers or head_sha is None:
            return False
        latest = {
            r.reviewer: r
            for r in self.code_reviews
            if r.revision == self.revision and r.head_sha == head_sha
        }
        return reviewers.issubset(latest) and all(latest[name].approved for name in reviewers)

    def code_reviews_for(self, revision: int, head_sha: str) -> list[CodeReview]:
        return [r for r in self.code_reviews if r.revision == revision and r.head_sha == head_sha]

    def latest_code_review_head(self) -> str | None:
        for r in reversed(self.code_reviews):
            if r.revision == self.revision:
                return r.head_sha
        return None

    def blocking_code_reviews(self) -> list[CodeReview]:
        head = self.latest_code_review_head()
        return (
            [r for r in self.code_reviews_for(self.revision, head) if not r.approved]
            if head
            else []
        )

    def latest_finding_responses(self) -> dict[str, FindingResponse]:
        return {resp.finding_id: resp for resp in self.finding_responses}

    def blocking_findings(self) -> tuple[FindingStatus, ...]:
        responses = self.latest_finding_responses()
        return tuple(
            FindingStatus.from_finding(r.reviewer, f, responses.get(f.id))
            for r in self.blocking_code_reviews()
            for f in r.blocking_findings
        )

    def deferred_findings(self) -> tuple[FindingStatus, ...]:
        """Return reviewer-accepted code review findings whose latest disposition is `deferred`."""
        responses = self.latest_finding_responses()
        latest_by_key = {(r.revision, r.reviewer): r for r in self.code_reviews}
        open_by_key = {
            key: {f.id for f in rec.blocking_findings} for key, rec in latest_by_key.items()
        }
        seen: set[str] = set()
        deferred: list[FindingStatus] = []
        for rec in self.code_reviews:
            still_open = open_by_key[(rec.revision, rec.reviewer)]
            for finding in rec.blocking_findings:
                if finding.id in seen or finding.id in still_open:
                    continue
                resp = responses.get(finding.id)
                if resp is not None and resp.disposition == "deferred":
                    seen.add(finding.id)
                    deferred.append(FindingStatus.from_finding(rec.reviewer, finding, resp))
        return tuple(deferred)


class ReviewEscalationState(WorkflowState):
    """Shared code-review escalation channel for interactive coding workflows."""

    review_escalations: AppendList[ReviewEscalationRecord] = Field(default_factory=list)

    def address_review_instructions(self) -> str | None:
        last = self.review_escalations[-1] if self.review_escalations else None
        if (
            last
            and last.action in ("retry", "proceed_with_instructions")
            and last.revision == self.revision
            and last.head_sha == self.head
        ):
            return last.instructions
        return None

    def proceed_with_instructions_escalation(self) -> ReviewEscalationRecord | None:
        # Compare to latest_code_review_head() because address_review may advance self.head.
        last = self.review_escalations[-1] if self.review_escalations else None
        if (
            last
            and last.action == "proceed_with_instructions"
            and last.revision == self.revision
            and last.head_sha == self.latest_code_review_head()
        ):
            return last
        return None

    def review_code_instructions(self) -> str | None:
        head = self.latest_code_review_head()
        notes = [
            e.instructions
            for e in self.review_escalations
            if e.action == "retry"
            and e.revision == self.revision
            and e.head_sha == head
            and e.instructions
        ]
        return "\n".join(notes) if head and notes else None

    def unresolved_findings(self) -> tuple[FindingStatus, ...]:
        """Return findings from blocking reviews that the human chose to proceed past."""
        responses = self.latest_finding_responses()
        seen: set[str] = set()
        unresolved: list[FindingStatus] = []
        for esc in self.review_escalations:
            if esc.action not in ("proceed", "proceed_with_instructions"):
                continue
            for rec in self.code_reviews_for(esc.revision, esc.head_sha):
                if rec.approved:
                    continue
                for finding in rec.blocking_findings:
                    if finding.id not in seen:
                        seen.add(finding.id)
                        unresolved.append(
                            FindingStatus.from_finding(
                                rec.reviewer, finding, responses.get(finding.id)
                            )
                        )
        return tuple(unresolved)


class CodeStateBase(WorkflowState):
    """Shared coordination and plan channels for code-stage workflows."""

    input: _TaskInput
    coordination: TaskClassification | None = None  # Task difficulty, needs_plan, and rationale
    plans: tuple[PlanVersion, ...] = ()  # Plan versions (v1, v2); len(plans) is current version
    plan_reviews: AppendList[PlanReview] = Field(default_factory=list)  # Parallel plan reviews

    @property
    def task_text(self) -> str:
        return self.input.task

    @property
    def latest_plan(self) -> PlanVersion | None:
        return self.plans[-1] if self.plans else None

    def plan_reviews_clean(self) -> bool:
        assert self.assignment is not None
        reviewers = {r.profile for r in self.assignment.reviewers}
        if not reviewers:
            return False
        latest = {r.reviewer: r for r in self.plan_reviews}
        return reviewers.issubset(latest) and all(latest[name].approved for name in reviewers)


class CodeState(CodeStateBase, ReviewEscalationState):
    """Durable checkpoint state for `code`."""

    input: CodeInput
    assignment: Assignment | None = None


class ShipStateBase(ReviewEscalationState):
    """Shared PR, feedback, escalation, and retry channels for `ship` and `code-and-ship`."""

    input: _WorkflowInput
    assignment: Assignment | None = None
    pr: PullRequest | None = None  # PR number + chronological shipment attempts
    pr_comments: tuple[PrComment, ...] = ()  # Latest fetched PR feedback snapshot
    pr_comment_responses: AppendList[PrCommentStatus] = Field(
        default_factory=list
    )  # Coder PR comment dispositions
    posted_pr_replies: AppendList[PostedPrReply] = Field(
        default_factory=list
    )  # Workflow-posted PR replies
    escalations: AppendList[EscalationRecord] = Field(default_factory=list)  # Human escalations
    retries: RetryCounters = Field(default_factory=RetryCounters)  # Resolution & readiness counts

    @property
    def initial_pr_number(self) -> int | None:
        return None

    def excluded_reply_ids(self) -> dict[PrCommentKind, set[int]]:
        """Map workflow-posted reply IDs into GitHub's REST comment namespaces."""
        excluded: dict[PrCommentKind, set[int]] = {"thread": set(), "comment": set()}
        for posted in self.posted_pr_replies:
            bucket: PrCommentKind = "thread" if posted.kind == "thread" else "comment"
            excluded[bucket].add(posted.reply_id)
        return excluded

    def open_pr_comments(self) -> tuple[PrComment, ...]:
        answered = {r.comment.key for r in self.pr_comment_responses}
        return tuple(c for c in self.pr_comments if c.key not in answered)

    def open_required_pr_comments(self) -> tuple[PrComment, ...]:
        return tuple(c for c in self.open_pr_comments() if c.required)

    def unposted_pr_replies(self) -> tuple[PrCommentStatus, ...]:
        posted = {p.target_key for p in self.posted_pr_replies}
        latest_by_id = {r.comment.id: r for r in self.pr_comment_responses}
        return tuple(r for r in latest_by_id.values() if r.comment.key not in posted)

    def _pr_comments_by_disposition(self, disposition: Disposition) -> tuple[PrCommentStatus, ...]:
        latest_by_id = {r.comment.id: r for r in self.pr_comment_responses}
        return tuple(r for r in latest_by_id.values() if r.disposition == disposition)

    def deferred_pr_comments(self) -> tuple[PrCommentStatus, ...]:
        return self._pr_comments_by_disposition("deferred")

    def disagreed_pr_comments(self) -> tuple[PrCommentStatus, ...]:
        return self._pr_comments_by_disposition("disagreed")

    def requires_pr_repair_commit(self) -> bool:
        readiness = self.pr.current.readiness if self.pr is not None else None
        return (readiness is None or not readiness.ready) or not self.open_required_pr_comments()

    def repair_cause(self) -> RepairCause | None:
        if self.pr is None:
            return None
        attempt = self.pr.current
        if attempt.merge and attempt.merge.status == "readiness_changed":
            return RepairCause(kind="readiness_changed", details=attempt.merge.reasons)
        if attempt.verdict and attempt.verdict.decision in ("request_changes", "escalate"):
            return RepairCause(kind="gate_verdict", details=(attempt.verdict.reason,))
        if attempt.readiness and not attempt.readiness.ready:
            return RepairCause(kind="pr_not_ready", details=attempt.readiness.reasons)
        if open_req := self.open_required_pr_comments():
            return RepairCause(
                kind="pr_comments",
                details=tuple(f"{c.id} ({c.author})" for c in open_req),
            )
        return None

    def _retry_instructions(self, *, for_revision: int) -> str | None:
        if (
            self.escalations
            and (last := self.escalations[-1]).action == "retry"
            and last.revision == for_revision
            and (self.pr is None or last.attempt == len(self.pr.attempts))
        ):
            return last.instructions
        return None

    # `resolve_pr_blockers` runs before appending a new revision; `triage_repair` runs after.
    def repair_instructions(self) -> str | None:
        return self._retry_instructions(for_revision=self.revision)

    def triage_instructions(self) -> str | None:
        return self._retry_instructions(for_revision=self.revision - 1)


class ShipState(ShipStateBase):
    """Durable checkpoint state for `ship`."""

    input: ShipInput

    @property
    def task_text(self) -> None:
        return None

    @property
    def initial_pr_number(self) -> int | None:
        return self.input.pr_number


class CodeAndShipState(CodeState, ShipStateBase):
    """Durable checkpoint state for `code-and-ship`."""

    # Pin `input` explicitly so base-class MRO order never alters the input schema.
    input: CodeInput


class PlanReviewItem(BaseModel):
    """Per-reviewer fan-out item passed into `review_plan`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reviewer: _NonBlankStr  # Assigned reviewer profile name
    agent: AgentSpec  # Reviewer agent configuration
    checkout: Path  # Repository checkout root
    task: _NonBlankStr  # Task summary for the reviewer
    plan_ref: _NonEmptyStr  # Workspace-relative mirror path to the plan file

    def to_review(self, findings: PlanReviewFindings) -> PlanReview:
        return PlanReview(
            reviewer=self.reviewer,
            approved=findings.approved,
            summary=findings.summary,
            blocking_findings=findings.blocking_findings,
            non_blocking_findings=findings.non_blocking_findings,
        )


class CodeReviewItem(BaseModel):
    """Per-reviewer fan-out item passed into `review_code`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reviewer: _NonBlankStr  # Assigned reviewer profile name
    agent: AgentSpec  # Reviewer agent configuration
    checkout: Path  # Repository checkout root
    task: _NonBlankStr  # Task summary for the reviewer
    revision: int = Field(ge=0)  # Active code revision index
    baseline: _NonBlankStr  # Revision baseline commit SHA (diff start)
    reviewed_head: _NonBlankStr  # Commit SHA being reviewed (diff end)
    plan_ref: _NonEmptyStr | None = None  # Optional workspace-relative mirror path to the plan
    human_instructions: _NonBlankStr | None = None  # Optional human retry instructions
    prior_findings: tuple[FindingStatus, ...] = ()  # Prior blockers + coder responses (Round 2+)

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
        return CodeReview(
            revision=self.revision,
            head_sha=self.reviewed_head,
            reviewer=self.reviewer,
            approved=findings.approved,
            summary=findings.summary,
            blocking_findings=(*carried, *new_findings),
            non_blocking_findings=findings.non_blocking_findings,
        )


# --- Human wait payload & reply models ---


class PrRef(BaseModel):
    """Pull request identity and branch metadata surfaced in PR-stage wait payloads."""

    model_config = _STATE_MODEL_CONFIG

    number: StrictInt = Field(gt=0)  # GitHub PR number
    url: str  # Pull request URL from GitHub
    head_sha: _NonBlankStr  # Exact PR head commit SHA
    base_branch: str  # Target base branch name
    head_branch: str  # Source head branch name


class ReviewEscalationPayload(BaseModel):
    """Structured wait payload for `review_escalation` pauses."""

    model_config = _STATE_MODEL_CONFIG

    cause: ReviewEscalationCause  # Why review escalated ('stalled' or 'round_limit')
    base_sha: _NonBlankStr  # Revision baseline commit SHA (diff start)
    head_sha: _NonBlankStr  # Latest verified commit SHA (diff end)
    review_rounds: int = Field(ge=0)  # Completed review rounds since start or last retry
    max_review_rounds: int = Field(ge=1)  # Configured per-cycle code review round cap
    blocking_findings: tuple[FindingStatus, ...] = ()  # Unresolved blocking findings + responses


class MergeApprovalPayload(BaseModel):
    """Structured wait payload for `merge_approval` pauses."""

    model_config = _STATE_MODEL_CONFIG

    pr: PrRef  # Target pull request identity and head commit
    gate: MergeGateVerdict  # Merge-gate decision and rationale for this shipment
    unresolved_findings: tuple[FindingStatus, ...] = ()  # Human-proceeded unresolved findings
    deferred_findings: tuple[FindingStatus, ...] = ()  # Reviewer-accepted deferred findings
    deferred_pr_comments: tuple[PrCommentStatus, ...] = ()  # Coder-deferred PR feedback items
    disagreed_pr_comments: tuple[PrCommentStatus, ...] = ()  # Coder-disagreed PR feedback items
    context_ref: _NonEmptyStr | None = None  # Workspace-relative path to merge-gate context


class PrEscalationPayload(BaseModel):
    """Structured wait payload for PR-stage `escalation` pauses."""

    model_config = _STATE_MODEL_CONFIG

    pr: PrRef  # Target pull request identity and head commit
    cause: RepairCause  # Structured failure cause triggering escalation
    gate: MergeGateVerdict | None = None  # Latest merge-gate verdict for this attempt, if any
    context_ref: _NonEmptyStr | None = None  # Workspace-relative path to merge-gate context


class EscalationReply(BaseModel):
    """Human reply to an `escalate` wait pause."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["retry", "abort"]  # Human escalation decision
    instructions: _NonBlankStr | None = None  # Optional retry instructions for repair and triage


class ReviewEscalationReply(BaseModel):
    """Human reply to an `escalate_review` wait pause."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ReviewEscalationAction  # Human code-review escalation decision
    instructions: _NonBlankStr | None = (
        None  # Optional for 'retry'; required for 'proceed_with_instructions'
    )

    @model_validator(mode="after")
    def _validate_instructions(self) -> ReviewEscalationReply:
        _validate_review_escalation_instructions(self.action, self.instructions)
        return self
