"""Internal config, input, and durable state models for coding workflows."""

from __future__ import annotations

import os
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from castle_steward_coding import github as _github
from castle_steward_coding.github import (
    BaseUpdate,
    DiffStats,
    MergeMethodPreference,
    MergeResult,
    PrComment,
    PrCommentKind,
    PrReadiness,
    feedback_keys,
    short_sha,
)
from castle_steward_coding.routing import (
    AssignedReviewer,
    Assignment,
    Difficulty,
    RoutingPolicy,
    _AssignmentBase,
)
from castle_steward_coding.tools import (
    BaseBranch,
    CodeReviewFindings,
    Disposition,
    FindingResponse,
    HumanFollowUpTriage,
    MergeGateDecision,
    TaskAssessment,
    TaskCheck,
)
from castle_steward_coding.worktree import (
    github_origin,
    is_github_repo,
    repository_name,
    require_distinct_branch,
)
from castle_steward_engine import (
    AgentSpec,
    AppendList,
    NonBlankStr,
    validate_allowed_skills,
    waits,
)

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
    WAIT = "wait"
    FIX = "fix"
    STOP = "stop"


def validated_replace[M: BaseModel](model: M, **changes: Any) -> M:
    """Return a revalidated copy of a frozen Pydantic model with updated fields."""
    return type(model).model_validate({**dict(model), **changes})


AllowedSkills = Annotated[tuple[StrictStr, ...] | None, AfterValidator(validate_allowed_skills)]


# --- Configuration & Input ---


RoleName = Literal["orchestrator", "coder", "reviewer"]


class RoleSkills(BaseModel):
    """Per-role repository skill allowlists passed through to Agent Layer.

    Each role defaults to `()` (default-deny: `--no-skills`); a non-empty tuple whitelists
    skills via `--allow-skill`, and explicit `None` loads all repository skills.
    """

    model_config = _STATE_MODEL_CONFIG

    orchestrator: AllowedSkills = ()
    coder: AllowedSkills = ()
    reviewer: AllowedSkills = ()

    def items(self) -> tuple[tuple[str, tuple[str, ...] | None], ...]:
        """Return `(role_name, allowed_skills)` pairs for every configured role."""
        return tuple((name, getattr(self, name)) for name in type(self).model_fields)


def _validate_relative_mirror_dir(value: Path) -> Path:
    if value.is_absolute():
        raise ValueError(f"artifact_mirror_dir must be a relative path, got {str(value)!r}")
    if not value.parts:
        raise ValueError(f"artifact_mirror_dir must not be empty or '.', got {str(value)!r}")
    if ".." in value.parts:
        raise ValueError(f"artifact_mirror_dir must not contain '..' segments, got {str(value)!r}")
    return value


class CodingConfig(BaseModel):
    """Plain frozen runtime configuration persisted inside workflow checkpoints."""

    model_config = _STATE_MODEL_CONFIG

    orchestrator: AgentSpec | None = None
    simplify_min_lines: int = Field(default=50, ge=0)
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)
    allowed_skills: RoleSkills = Field(default_factory=RoleSkills)
    artifact_mirror_dir: Path = Path(".agent-layer/cache/steward-engine")
    allow_unattended_merge: bool = False
    require_human_code_review: bool = False
    max_code_review_rounds: int = Field(default=3, ge=1)
    max_follow_up_review_rounds: int = Field(default=2, ge=1)
    max_auto_resolutions: int = Field(default=3, ge=0)
    max_readiness_retries: int = Field(default=3, ge=0)
    merge_method: MergeMethodPreference = "auto"
    readiness_poll_seconds: float = Field(default=5.0, ge=0.0)
    readiness_timeout_seconds: float = Field(default=3600.0, ge=0.0)

    @field_validator("artifact_mirror_dir")
    @classmethod
    def _validate_artifact_mirror_dir(cls, value: Path) -> Path:
        return _validate_relative_mirror_dir(value)


class CodingConfigOverrides(BaseModel):
    """Partial policy or per-job overrides applied during setup."""

    model_config = _STATE_MODEL_CONFIG

    orchestrator: AgentSpec | None = None
    simplify_min_lines: int | None = Field(default=None, ge=0)
    routing: RoutingPolicy | None = None
    allowed_skills: dict[RoleName, AllowedSkills] | None = None
    artifact_mirror_dir: Path | None = None
    allow_unattended_merge: bool | None = None
    require_human_code_review: bool | None = None
    max_code_review_rounds: int | None = Field(default=None, ge=1)
    max_follow_up_review_rounds: int | None = Field(default=None, ge=1)
    max_auto_resolutions: int | None = Field(default=None, ge=0)
    max_readiness_retries: int | None = Field(default=None, ge=0)
    merge_method: MergeMethodPreference | None = None
    readiness_poll_seconds: float | None = Field(default=None, ge=0.0)
    readiness_timeout_seconds: float | None = Field(default=None, ge=0.0)

    @field_validator("artifact_mirror_dir")
    @classmethod
    def _validate_artifact_mirror_dir(cls, value: Path | None) -> Path | None:
        return None if value is None else _validate_relative_mirror_dir(value)

    def apply_to(self, base: CodingConfig) -> CodingConfig:
        """Overlay non-None fields onto `base` and return a validated `CodingConfig`.

        `allowed_skills` merges per role so scoping one role preserves other roles'
        allowlists from `base` (explicit `None` for a role loads all repository skills for it).
        """
        updates: dict[str, Any] = {}
        for name in type(self).model_fields:
            val = getattr(self, name)
            if val is None:
                continue
            if name == "allowed_skills":
                updates[name] = base.allowed_skills.model_copy(update=val)
            else:
                updates[name] = val
        if not updates:
            return base
        merged = {name: getattr(base, name) for name in CodingConfig.model_fields} | updates
        return CodingConfig.model_validate(merged)


def _validate_repo_key(key: str) -> str:
    if "/" in key:
        if not is_github_repo(key):
            raise ValueError("Use a GitHub owner/repo without the .git suffix")
    elif not key or key != key.strip():
        raise ValueError("Use a nonempty directory name without surrounding whitespace")
    return key


_RepoKey = Annotated[str, AfterValidator(_validate_repo_key)]


class _CodingPolicies(BaseModel):
    model_config = _STATE_MODEL_CONFIG

    defaults: CodingConfigOverrides = Field(default_factory=CodingConfigOverrides)
    repos: dict[_RepoKey, CodingConfigOverrides] = Field(default_factory=dict)

    @field_validator("repos")
    @classmethod
    def _unique_github_keys(
        cls, repos: dict[str, CodingConfigOverrides]
    ) -> dict[str, CodingConfigOverrides]:
        seen = set()
        for key in repos:
            if "/" in key:
                if key.casefold() in seen:
                    raise ValueError(f"Duplicate GitHub repository {key!r} (case-insensitive)")
                seen.add(key.casefold())
        return repos

    def apply_to(self, checkout: Path, base: CodingConfig) -> CodingConfig:
        config = self.defaults.apply_to(base)
        if not self.repos:
            return config
        name = repository_name(checkout)
        origin = github_origin(checkout)
        matches = [key for key in self.repos if key == name or key.casefold() == origin]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous repository policies for {checkout}: {matches}")
        return self.repos[matches[0]].apply_to(config) if matches else config


class CodingSettings(BaseSettings, CodingConfig):
    """Environment-backed loader (`STEW_ENGINE_CODING_*`) for default `CodingConfig`.

    Never stored in workflow input or state; call `to_config()` once in
    setup so resumed jobs keep their checkpointed configuration.
    """

    model_config = SettingsConfigDict(env_prefix="STEW_ENGINE_CODING_", extra="forbid", frozen=True)

    policy_file: Path | None = Field(default=None, exclude=True)

    @field_validator("policy_file", mode="before")
    @classmethod
    def _empty_policy_file(cls, value: object) -> object:
        return None if value == "" else value

    def to_config(self, checkout: Path | None = None) -> CodingConfig:
        """Resolve settings and, for repository jobs, user policy defaults."""
        base = CodingConfig.model_validate(self.model_dump())
        if checkout is None:
            return base
        path = self.policy_file
        if path is None:
            root = Path(os.environ.get("XDG_CONFIG_HOME", ""))
            if not root.is_absolute():
                root = Path.home() / ".config"
            path = root / "castle-steward-engine" / "coding-policies.toml"
        try:
            with path.expanduser().open("rb") as source:
                policies = _CodingPolicies.model_validate(tomllib.load(source))
            return policies.apply_to(checkout, base)
        except FileNotFoundError:
            if self.policy_file is None:
                return base
            raise
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid coding policy {path}: {exc}") from exc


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
    task: NonBlankStr


class _WorkflowInput(_CheckoutInput):
    orchestrator: AgentSpec | None = None
    config: CodingConfigOverrides | None = None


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
        overrides = {
            "orchestrator": self.orchestrator,
            "config.orchestrator": self.config.orchestrator if self.config else None,
            "config.routing": self.config.routing if self.config else None,
        }
        conflicts = [name for name, value in overrides.items() if value is not None]
        if self.manual_setup is not None and conflicts:
            raise ValueError(f"manual_setup cannot be combined with: {', '.join(conflicts)}")
        return self


class ShipInput(_WorkflowInput):
    """Validated input accepted when starting a `ship` job."""

    difficulty: Difficulty
    pr_number: StrictInt | None = Field(default=None, gt=0)


# --- State & domain records ---


class RunSetup(BaseModel):
    """Resolved runtime configuration and orchestrator agent captured once at job start."""

    model_config = _STATE_MODEL_CONFIG

    # Resolved runtime config snapshot (settings + policy + input.config overrides)
    config: CodingConfig
    orchestrator: AgentSpec  # Resolved agent for coordinate, human follow-up triage, and merge_gate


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
    head_seen_at: AwareDatetime | None = None  # Registration start time for `head_sha`
    readiness: PrReadiness | None = None  # GitHub check/mergeability snapshot for this shipment
    comment_keys: tuple[tuple[NonBlankStr, NonBlankStr], ...] | None = None  # Gate feedback keys
    repair_readiness: PrReadiness | None = None  # Live snapshot after the gate or human decision
    context_ref: _NonEmptyStr | None = None  # Workspace-relative mirror path for merge-gate context
    verdict: MergeGateDecision | None = None  # merge_gate decision for this shipment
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

    def head_seen_at_for(self, head_sha: str) -> datetime | None:
        """Return the earliest persisted registration start timestamp for `head_sha`."""
        for attempt in self.attempts:
            if attempt.head_sha == head_sha and attempt.head_seen_at is not None:
                return attempt.head_seen_at
        return None

    @classmethod
    def ship(
        cls,
        existing: PullRequest | None,
        *,
        number: int,
        head_sha: str,
        url: str | None = None,
        head_seen_at: datetime | None = None,
    ) -> PullRequest:
        if existing is not None and existing.number != number:
            raise ValueError(f"Cannot change PR number from #{existing.number} to #{number}")
        seen_at = (
            head_seen_at
            if head_seen_at is not None
            else (existing.head_seen_at_for(head_sha) if existing is not None else None)
            or _github.utc_now()
        )
        attempt = PrAttempt(head_sha=head_sha, url=url, head_seen_at=seen_at)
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

    # Auto PR resolutions counted against max_auto_resolutions (human 'fix' grants 1 bounded turn)
    auto_resolutions: int = Field(default=0, ge=0)
    readiness_checks: int = Field(default=0, ge=0)  # Merge readiness bounces since start or Merge


class VerifiedCommit(BaseModel):
    """Verified clean Git commit SHA captured by the `commit` completion check."""

    model_config = _STATE_MODEL_CONFIG

    head_sha: NonBlankStr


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
    review_invalidations: AppendList[ReviewInvalidation] = Field(default_factory=list)
    review_failures: AppendList[ReviewerFailure] = Field(
        default_factory=list
    )  # Append-only runtime reviewer turn failure history
    finding_responses: AppendList[FindingResponse] = Field(
        default_factory=list
    )  # Coder responses to blocking findings
    review_escalations: AppendList[ReviewEscalationRecord] = Field(
        default_factory=list
    )  # Human escalations in the code-review loop

    # --- Whole-job diff (first base_sha..head), replaced with PR stats after verified merge
    final_diff: DiffStats | None = None
    commit_count: StrictInt | None = Field(default=None, ge=0)

    @property
    @abstractmethod
    def task_text(self) -> str | None: ...

    @property
    def workdir(self) -> Path:
        """Checkout where this job's agents and Git commands run."""
        return self.input.checkout

    @property
    def base_branch(self) -> str | None:
        return self.input.base_branch if isinstance(self.input, CodeInput) else None

    def is_manual_setup(self) -> bool:
        """True iff this job was started with an all-or-nothing `manual_setup` plan."""
        return isinstance(self.input, CodeInput) and self.input.manual_setup is not None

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

    def simplifier_agent(self) -> AgentSpec | None:
        assert self.assignment is not None
        return self.assignment.simplifier

    @property
    def valid_code_reviews(self) -> list[CodeReview]:
        cutoffs = {(r.revision, r.head_sha): r.review_count for r in self.review_invalidations}
        return [
            r
            for i, r in enumerate(self.code_reviews)
            if i >= cutoffs.get((r.revision, r.head_sha), 0)
        ]

    def code_reviews_clean(self, *, head_sha: str | None) -> bool:
        assert self.assignment is not None
        reviewers = {r.profile for r in self.assignment.reviewers}
        if not reviewers or head_sha is None:
            return False
        latest = {r.reviewer: r for r in self.code_reviews_for(self.revision, head_sha)}
        return reviewers.issubset(latest) and all(latest[name].approved for name in reviewers)

    def code_reviews_for(self, revision: int, head_sha: str) -> list[CodeReview]:
        return [
            r for r in self.valid_code_reviews if r.revision == revision and r.head_sha == head_sha
        ]

    def reviewer_session(self, reviewer: str) -> str:
        """Return the session name for `reviewer`, rotating only before its first review."""
        for review in self.code_reviews:
            if review.reviewer == reviewer:
                return review.session or f"reviewer:{reviewer}"
        prior_failures = sum(1 for f in self.review_failures if f.reviewer == reviewer)
        if prior_failures:
            return f"reviewer:{reviewer}:retry-{prior_failures}"
        return f"reviewer:{reviewer}"

    def completed_reviewer_profiles(self, revision: int, head_sha: str) -> frozenset[str]:
        return frozenset(r.reviewer for r in self.code_reviews_for(revision, head_sha))

    def missing_reviewers_for(self, revision: int, head_sha: str) -> tuple[AssignedReviewer, ...]:
        assert self.assignment is not None
        completed = self.completed_reviewer_profiles(revision, head_sha)
        return tuple(r for r in self.assignment.reviewers if r.profile not in completed)

    def latest_code_review_head(self, *, exclude_head: str | None = None) -> str | None:
        for r in reversed(self.valid_code_reviews):
            if r.revision == self.revision and r.head_sha != exclude_head:
                return r.head_sha
        return None

    def blocking_code_reviews(self, *, exclude_head: str | None = None) -> list[CodeReview]:
        head = self.latest_code_review_head(exclude_head=exclude_head)
        return (
            [r for r in self.code_reviews_for(self.revision, head) if not r.approved]
            if head
            else []
        )

    def latest_finding_responses(self) -> dict[str, FindingResponse]:
        return {resp.finding_id: resp for resp in self.finding_responses}

    def blocking_findings(self, *, exclude_head: str | None = None) -> tuple[FindingStatus, ...]:
        responses = self.latest_finding_responses()
        return tuple(
            FindingStatus.from_finding(r.reviewer, f, responses.get(f.id))
            for r in self.blocking_code_reviews(exclude_head=exclude_head)
            for f in r.blocking_findings
        )

    def _findings_by_dispositions(
        self, dispositions: tuple[Disposition, ...], *, revision: int | None = None
    ) -> tuple[FindingStatus, ...]:
        responses = self.latest_finding_responses()
        seen: set[str] = set()
        matched: list[FindingStatus] = []
        for rec in self.valid_code_reviews:
            if revision is not None and rec.revision != revision:
                continue
            for finding in rec.blocking_findings:
                if finding.id in seen:
                    continue
                resp = responses.get(finding.id)
                if resp is not None and resp.disposition in dispositions:
                    seen.add(finding.id)
                    matched.append(FindingStatus.from_finding(rec.reviewer, finding, resp))
        return tuple(matched)

    def deferred_findings(self) -> tuple[FindingStatus, ...]:
        """Return code review findings whose latest coder disposition is `deferred`."""
        return self._findings_by_dispositions(("deferred",))

    def disagreed_findings(self) -> tuple[FindingStatus, ...]:
        """Return code review findings whose latest coder disposition is `disagreed`."""
        return self._findings_by_dispositions(("disagreed",))

    def declined_findings(self, *, revision: int | None = None) -> tuple[FindingStatus, ...]:
        """Return findings whose latest coder disposition is `deferred` or `disagreed`."""
        return self._findings_by_dispositions(("deferred", "disagreed"), revision=revision)

    def address_review_instructions(self) -> str | None:
        last = self.review_escalations[-1] if self.review_escalations else None
        if (
            last
            and last.action
            in (ReviewEscalationAction.RETRY, ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS)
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
            and last.action is ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS
            and last.revision == self.revision
            and last.head_sha == self.latest_code_review_head()
        ):
            return last
        return None

    def review_code_instructions(self) -> str | None:
        head = self.latest_code_review_head(exclude_head=self.head)
        notes = [
            e.instructions
            for e in self.review_escalations
            if e.action is ReviewEscalationAction.RETRY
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
            if esc.action not in (
                ReviewEscalationAction.PROCEED,
                ReviewEscalationAction.PROCEED_WITH_INSTRUCTIONS,
            ):
                continue
            for rec in self.code_reviews_for(esc.revision, esc.head_sha):
                if rec.approved:
                    continue
                for finding in rec.blocking_findings:
                    if finding.id in seen:
                        continue
                    resp = responses.get(finding.id)
                    if resp is not None and resp.disposition in ("deferred", "disagreed"):
                        continue
                    seen.add(finding.id)
                    unresolved.append(FindingStatus.from_finding(rec.reviewer, finding, resp))
        return tuple(unresolved)


class CodeStateBase(WorkflowState):
    """Shared coordination channel for code-stage workflows."""

    input: _TaskInput
    coordination: TaskAssessment | None = None  # Difficulty, rationale, and branch name
    task_check: TaskCheck | None = None  # Pre-implementation check (high difficulty only)

    def simplify_retry_notes(self) -> list[str]:
        return [
            e.instructions
            for e in self.review_escalations
            if e.revision == self.revision
            and e.action is ReviewEscalationAction.RETRY
            and e.instructions is not None
        ]

    @property
    def task_text(self) -> str:
        return self.input.task


class CodeState(CodeStateBase):
    """Durable checkpoint state for `code`."""

    input: CodeInput
    worktree: Path | None = None  # Linked worktree the job works in (set by prepare_worktree)
    worktree_created: bool = False  # True iff prepare_worktree created `worktree`; else reused
    assignment: Assignment | None = None
    human_code_reviews: tuple[HumanCodeReview, ...] = ()  # Chronological human code reviews

    @property
    def workdir(self) -> Path:
        return self.worktree or self.input.checkout

    def needs_human_code_review(self) -> bool:
        assert self.setup is not None
        if not self.setup.config.require_human_code_review:
            return False
        if not self.human_code_reviews or not self.human_code_reviews[-1].reply.approved:
            return True
        rev = self.current_revision
        return (
            rev is not None
            and rev.human_triage is not None
            and rev.human_triage.needs_human_review
            and self.human_code_reviews[-1].head_sha != rev.head_sha
        )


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


class ShipStateBase(WorkflowState):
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
    pr_decisions: AppendList[PrDecisionRecord] = Field(default_factory=list)  # Human PR decisions
    retries: RetryCounters = Field(default_factory=RetryCounters)  # Resolution & readiness counts
    pr_fix_rounds: StrictInt = Field(default=0, ge=0)  # Completed resolve_pr_feedback turns
    pr_retrospective_targets: tuple[PrRetrospectiveItem, ...] = ()
    pr_retrospectives: AppendList[PrRetrospectiveRating] = Field(default_factory=list)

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

    def open_pr_comments(
        self, comments: Sequence[PrComment] | None = None
    ) -> tuple[PrComment, ...]:
        answered = {r.comment.key for r in self.pr_comment_responses}
        source = self.pr_comments if comments is None else comments
        return tuple(c for c in source if c.key not in answered)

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

    def repair_cause(self) -> RepairCause | None:
        if self.pr is None:
            return None
        attempt = self.pr.current
        if attempt.merge and attempt.merge.status != "merged":
            return RepairCause(kind="readiness_changed", details=attempt.merge.reasons)
        if attempt.verdict and attempt.verdict.decision in ("request_changes", "escalate"):
            return RepairCause(kind="gate_verdict", details=(attempt.verdict.reason,))
        readiness = attempt.repair_readiness or attempt.readiness
        if readiness and not readiness.eligible:
            return RepairCause(kind="pr_not_ready", details=readiness.reasons)
        if open_req := self.open_required_pr_comments():
            return RepairCause(
                kind="pr_comments",
                details=tuple(f"{c.id} ({c.author})" for c in open_req),
            )
        return None

    def has_merge_approval_for_current_head(self) -> bool:
        """True when a prior MERGE decision certifies the gated current head & comments."""
        if self.pr is None:
            return False
        last = next(
            (d for d in reversed(self.pr_decisions) if d.action is not PrDecisionAction.WAIT),
            None,
        )
        readiness = self.pr.current.readiness
        if (
            last is None
            or last.action is not PrDecisionAction.MERGE
            or readiness is None
            or last.target != readiness.target
            or last.revision != self.revision
            or readiness.head_sha != self.pr.current.head_sha
            or not self.pr.covers_commit(last.head_sha)
            or not any(
                a.verdict is not None and self.pr.covers_commit(a.head_sha)
                for a in self.pr.attempts
            )
        ):
            return False
        return set(last.comment_keys).issuperset(feedback_keys(self.pr_comments))

    def merge_certified_for_current_snapshot(self) -> bool:
        """True when the current eligible snapshot is certified by a prior MERGE decision."""
        return (
            self.pr is not None
            and self.pr.current.readiness is not None
            and self.pr.current.readiness.eligible
            and self.has_merge_approval_for_current_head()
        )

    def pending_fix(self) -> PrDecisionRecord | None:
        if (
            self.pr_decisions
            and (last := self.pr_decisions[-1]).action is PrDecisionAction.FIX
            and last.revision == self.revision
            and last.fix_round == self.pr_fix_rounds
        ):
            return last
        return None

    def repair_instructions(self) -> str | None:
        fix = self.pending_fix()
        return fix.instructions if fix else None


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


_STATS_MODEL_CONFIG = ConfigDict(
    extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
)


class FindingCounts(BaseModel):
    """Local code-review findings and the coder's latest disposition of the blocking ones."""

    model_config = _STATS_MODEL_CONFIG

    blocking: int = Field(default=0, ge=0)
    non_blocking: int = Field(default=0, ge=0)
    fixed: int = Field(default=0, ge=0)
    deferred: int = Field(default=0, ge=0)
    disagreed: int = Field(default=0, ge=0)


class PrCommentCounts(BaseModel):
    """PR comments split into unanswered (`open`) and the coder's latest disposition."""

    model_config = _STATS_MODEL_CONFIG

    total: int = Field(default=0, ge=0)
    fixed: int = Field(default=0, ge=0)
    deferred: int = Field(default=0, ge=0)
    disagreed: int = Field(default=0, ge=0)
    open: int = Field(default=0, ge=0)


class CodingWorkflowStats(BaseModel):
    """Statistics projected from a coding workflow's durable state."""

    model_config = _STATS_MODEL_CONFIG

    difficulty: Difficulty | None = None
    coder_model: NonBlankStr | None = None
    simplifier_model: NonBlankStr | None = None
    stage1_review_rounds: int = Field(default=0, ge=0)
    stage1_findings: FindingCounts = Field(default_factory=FindingCounts)
    stage3_fix_rounds: int = Field(default=0, ge=0)
    pr_number: int | None = None
    pr_url: NonBlankStr | None = None
    pr_merged: bool = False
    pr_comments: PrCommentCounts = Field(default_factory=PrCommentCounts)
    commit_count: int | None = None
    pre_simplify_diff: DiffStats | None = None
    post_simplify_diff: DiffStats | None = None
    final_diff: DiffStats | None = None
