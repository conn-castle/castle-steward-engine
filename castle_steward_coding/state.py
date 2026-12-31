"""Durable workflow state models, derived state queries, and typed state updates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict, cast

from pydantic import BaseModel, Field, StrictInt, field_validator

from castle_steward_coding import git_ops
from castle_steward_coding.config import CodingConfig
from castle_steward_coding.github import (
    DiffStats,
    PrComment,
    PrCommentKind,
    PrReadiness,
    feedback_keys,
)
from castle_steward_coding.models import (
    _STATE_MODEL_CONFIG,
    CodeInput,
    CodeReview,
    CodeRevision,
    FindingStatus,
    HumanCodeReview,
    PostedPrReply,
    PostMergeTriage,
    PrCommentStatus,
    PrDecisionAction,
    PrDecisionRecord,
    PrRetrospectiveItem,
    PrRetrospectiveRating,
    PullRequest,
    RepairCause,
    RetryCounters,
    ReviewerFailure,
    ReviewEscalationAction,
    ReviewEscalationRecord,
    ReviewInvalidation,
    RunSetup,
    ShipInput,
    _CheckoutInput,
    _TaskInput,
    _WorkflowInput,
    validated_replace,
)
from castle_steward_coding.routing import AssignedReviewer, Assignment, _AssignmentBase
from castle_steward_coding.tools import (
    Disposition,
    FindingResponse,
    MergeGateDecision,
    TaskAssessment,
    TaskCheck,
)
from castle_steward_engine import AgentSpec, AppendList, NonBlankStr

# --- Typed state update dictionaries ---


class WorkflowStateUpdate(TypedDict, total=False):
    """Typed partial patch for shared coding/ship workflow state fields."""

    setup: RunSetup
    assignment: _AssignmentBase
    revisions: tuple[CodeRevision, ...]
    final_diff: DiffStats
    commit_count: int


class CodeBaseStateUpdate(WorkflowStateUpdate, total=False):
    """Typed partial patch for code-stage workflows (including `single-agent-code`)."""

    coordination: TaskAssessment
    task_check: TaskCheck
    code_reviews: list[CodeReview]
    review_invalidations: list[ReviewInvalidation]
    review_failures: list[ReviewerFailure]
    finding_responses: list[FindingResponse]
    review_escalations: list[ReviewEscalationRecord]
    human_waits: NonBlankStr | None


class CodeStateUpdate(CodeBaseStateUpdate, total=False):
    """Typed partial patch for multi-agent `code` workflow state."""

    worktree: Path
    worktree_created: bool
    human_code_reviews: tuple[HumanCodeReview, ...]


class ShipStateUpdate(WorkflowStateUpdate, total=False):
    """Typed partial patch for PR shipping workflow state."""

    pr: PullRequest
    pr_comments: tuple[PrComment, ...]
    pr_comment_responses: list[PrCommentStatus]
    posted_pr_replies: list[PostedPrReply]
    pr_decisions: list[PrDecisionRecord]
    retries: RetryCounters
    pr_fix_rounds: int
    pr_retrospective_targets: tuple[PrRetrospectiveItem, ...]
    pr_retrospectives: list[PrRetrospectiveRating]
    post_merge_triage_agent: AgentSpec | None
    post_merge_triage: PostMergeTriage | None


# --- Durable workflow state models & queries ---


class _CodeReviewChannels(BaseModel):
    """Append-only local code-review channels.

    Inherited by `CodeStateBase` for code-review workflows and also by `ShipState`
    solely to preserve pre-refactor active-job checkpoint compatibility.
    """

    model_config = _STATE_MODEL_CONFIG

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


class WorkflowState(BaseModel, ABC):
    """Shared durable checkpoint core for `code`, `ship`, and `code-and-ship` workflows."""

    model_config = _STATE_MODEL_CONFIG

    # --- Setup & assignment (each written once) ---
    input: _CheckoutInput  # Validated job request (engine-required)
    setup: RunSetup | None = None  # Resolved config and orchestrator agent
    assignment: _AssignmentBase | None = None  # Coder and reviewer assignments

    # --- Revision lineage & whole-job diff ---
    revisions: tuple[CodeRevision, ...] = ()  # Git revisions (base..head + optional triage)
    # Whole-job diff (first base_sha..head), replaced with PR stats after verified merge
    final_diff: DiffStats | None = None
    commit_count: StrictInt | None = Field(default=None, ge=0)

    @field_validator("input", mode="before")
    @classmethod
    def _load_input(cls, value: object) -> _CheckoutInput:
        # Checkpoints also contain the original request, including any routing overrides.
        input_type = cast(type[_CheckoutInput], cls.model_fields["input"].annotation)
        return input_type.model_validate(value, context={"stored": True})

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

    def require_setup(self) -> RunSetup:
        if self.setup is None:
            raise RuntimeError("Workflow setup has not been resolved")
        return self.setup

    def require_config(self) -> CodingConfig:
        return self.require_setup().config

    def require_revision(self) -> CodeRevision:
        rev = self.current_revision
        if rev is None:
            raise RuntimeError("Workflow has no recorded revision")
        return rev

    def require_assignment(self) -> _AssignmentBase:
        if self.assignment is None:
            raise RuntimeError("Workflow agent assignment has not been resolved")
        return self.assignment

    def coder_agent(self) -> AgentSpec:
        return self.require_assignment().coder

    def simplifier_agent(self) -> AgentSpec | None:
        return self.require_assignment().simplifier


class CodeStateBase(WorkflowState, _CodeReviewChannels):
    """Shared coordination and local code-review channels for code-stage workflows."""

    input: _TaskInput
    coordination: TaskAssessment | None = None  # Difficulty, rationale, and branch name
    task_check: TaskCheck | None = None  # Pre-implementation check (high difficulty only)
    human_waits: NonBlankStr | None = None  # Rendered answered agent waits snapshot

    @property
    def task_text(self) -> str:
        return self.input.task

    @property
    def valid_code_reviews(self) -> list[CodeReview]:
        cutoffs = {(r.revision, r.head_sha): r.review_count for r in self.review_invalidations}
        return [
            r
            for i, r in enumerate(self.code_reviews)
            if i >= cutoffs.get((r.revision, r.head_sha), 0)
        ]

    def code_reviews_for(self, revision: int, head_sha: str) -> list[CodeReview]:
        return [
            r for r in self.valid_code_reviews if r.revision == revision and r.head_sha == head_sha
        ]

    def review_round_limit(self) -> int:
        return (
            self.require_revision().max_review_rounds
            or self.require_config().max_code_review_rounds
        )

    def code_reviews_clean(self, *, head_sha: str | None) -> bool:
        reviewers = {r.profile for r in self.require_assignment().reviewers}
        if not reviewers or head_sha is None:
            return False
        latest = {r.reviewer: r for r in self.code_reviews_for(self.revision, head_sha)}
        return reviewers.issubset(latest) and all(latest[name].approved for name in reviewers)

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
        completed = self.completed_reviewer_profiles(revision, head_sha)
        return tuple(r for r in self.require_assignment().reviewers if r.profile not in completed)

    def latest_code_review_head(self, *, exclude_head: str | None = None) -> str | None:
        for r in reversed(self.valid_code_reviews):
            if r.revision == self.revision and r.head_sha != exclude_head:
                return r.head_sha
        return None

    def latest_code_review_target(self) -> tuple[int, str] | None:
        if (head := self.latest_code_review_head()) is not None:
            return self.revision, head
        if self.code_reviews:
            last = self.code_reviews[-1]
            return last.revision, last.head_sha
        return None

    def review_round_blocking_counts(self) -> tuple[int, ...]:
        """Return blocking finding counts per reviewed commit in the current revision."""
        counts: dict[str, int] = {}
        for review in self.valid_code_reviews:
            if review.revision == self.revision:
                counts[review.head_sha] = counts.get(review.head_sha, 0) + len(
                    review.blocking_findings
                )
        return tuple(counts.values())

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

    def fixed_findings(self) -> tuple[FindingStatus, ...]:
        """Return code review findings whose latest coder disposition is `fixed`."""
        excluded = {f.id for f in self.unresolved_findings()}
        if self.head == self.latest_code_review_head():
            excluded.update(f.id for r in self.blocking_code_reviews() for f in r.blocking_findings)
        return tuple(f for f in self._findings_by_dispositions(("fixed",)) if f.id not in excluded)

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

    def simplify_retry_notes(self) -> list[str]:
        return [
            e.instructions
            for e in self.review_escalations
            if e.revision == self.revision
            and e.action is ReviewEscalationAction.RETRY
            and e.instructions is not None
        ]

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
        if not self.require_config().require_human_code_review:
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
    post_merge_triage_agent: AgentSpec | None = None
    post_merge_triage: PostMergeTriage | None = None

    @property
    def initial_pr_number(self) -> int | None:
        return None

    def require_pr(self) -> PullRequest:
        if self.pr is None:
            raise RuntimeError("Workflow pull request has not been recorded")
        return self.pr

    def require_readiness(self) -> PrReadiness:
        readiness = self.require_pr().current.readiness
        if readiness is None:
            raise RuntimeError("Pull request readiness has not been recorded")
        return readiness

    def excluded_reply_ids(self) -> dict[PrCommentKind, set[int]]:
        """Map workflow-posted reply IDs into GitHub's REST comment namespaces."""
        excluded: dict[PrCommentKind, set[int]] = {"thread": set(), "comment": set()}
        for posted in self.posted_pr_replies:
            bucket: PrCommentKind = "thread" if posted.kind == "thread" else "comment"
            excluded[bucket].add(posted.reply_id)
        return excluded

    def latest_pr_comment_responses(self) -> dict[str, PrCommentStatus]:
        return {r.comment.id: r for r in self.pr_comment_responses}

    def open_pr_comments(
        self, comments: Sequence[PrComment] | None = None
    ) -> tuple[PrComment, ...]:
        answered = {r.comment.key for r in self.pr_comment_responses}
        source = self.pr_comments if comments is None else comments
        return tuple(c for c in source if c.key not in answered)

    def open_required_pr_comments(self) -> tuple[PrComment, ...]:
        return tuple(c for c in self.open_pr_comments() if c.required)

    def effective_verdict(self) -> MergeGateDecision | None:
        """A later merge verdict cannot dismiss a request for human approval."""
        pr = self.require_pr()
        current = pr.current.verdict
        if current and current.decision != "merge":
            return current
        # A Fix on this attempt still needs the reason shown to the human.
        start = 0
        unsettled = (PrDecisionAction.WAIT, PrDecisionAction.ADMIN_MERGE)
        for decision in reversed(self.pr_decisions):
            if decision.attempt < len(pr.attempts) and decision.action not in unsettled:
                start = decision.attempt
                break
        for attempt in reversed(pr.attempts[start:]):
            if attempt.verdict and attempt.verdict.decision == "request_human_approval":
                return attempt.verdict
        return current

    def approval_pending(self) -> bool:
        verdict = self.effective_verdict()
        return bool(
            verdict and verdict.decision == "request_human_approval" and not self.pending_fix()
        )

    def can_reply_to_gate(self) -> bool:
        if self.pr is None or self.approval_pending():
            return False
        verdict = self.pr.current.verdict
        return bool(verdict and verdict.decision != "merge")

    def unposted_pr_replies(self) -> tuple[PrCommentStatus, ...]:
        posted = {p.target_key for p in self.posted_pr_replies}
        return tuple(
            r for r in self.latest_pr_comment_responses().values() if r.comment.key not in posted
        )

    def pr_comments_by_disposition(self, disposition: Disposition) -> tuple[PrCommentStatus, ...]:
        reopened = {comment.id for comment in self.open_pr_comments()}
        return tuple(
            r
            for key, r in self.latest_pr_comment_responses().items()
            if key not in reopened and r.disposition == disposition
        )

    def deferred_pr_comments(self) -> tuple[PrCommentStatus, ...]:
        return self.pr_comments_by_disposition("deferred")

    def disagreed_pr_comments(self) -> tuple[PrCommentStatus, ...]:
        return self.pr_comments_by_disposition("disagreed")

    def latest_non_wait_pr_decision(self) -> PrDecisionRecord | None:
        return next(
            (d for d in reversed(self.pr_decisions) if d.action is not PrDecisionAction.WAIT),
            None,
        )

    def failed_admin_merge(self) -> tuple[str, ...]:
        """Why the latest admin merge failed, until a newer human choice replaces it."""
        last = self.latest_non_wait_pr_decision()
        if last is None or last.action is not PrDecisionAction.ADMIN_MERGE:
            return ()
        merge = self.require_pr().attempts[last.attempt - 1].merge
        return merge.reasons if merge else ()

    def blocked_since_failed_admin_merge(self) -> bool:
        """Whether the commit of the failed admin confirmation is still current and blocked."""
        last = self.latest_non_wait_pr_decision()
        readiness = self.require_readiness()
        return bool(
            last
            and self.failed_admin_merge()
            and readiness.head_sha == last.head_sha
            and not readiness.eligible
        )

    def gate_reason(self, verdict: MergeGateDecision | None) -> str:
        """The gate's reason, which must not appear to renew a failed admin confirmation."""
        if verdict is None or not self.failed_admin_merge():
            return verdict.reason if verdict else ""
        if verdict.decision == "merge" and self.blocked_since_failed_admin_merge():
            return ""
        return f"**Merge gate assessment:** {verdict.reason}"

    def prior_merge_approval(self, readiness: PrReadiness) -> PrDecisionRecord | None:
        """Return the latest MERGE approval on this target only if newer coder commits landed."""
        pr = self.require_pr()
        last = self.latest_non_wait_pr_decision()
        if (
            last is None
            or last.action is not PrDecisionAction.MERGE
            or last.revision != self.revision
            or last.target != readiness.target
            or pr.covers_commit(last.head_sha)
        ):
            return None
        return last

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
        last = self.latest_non_wait_pr_decision()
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

    def can_auto_resolve(self) -> bool:
        """True while automatic PR resolution still has budget."""
        return self.retries.auto_resolutions < self.require_config().max_auto_resolutions

    def repair_instructions(self) -> str | None:
        fix = self.pending_fix()
        return fix.instructions if fix else None


class ShipState(ShipStateBase, _CodeReviewChannels):
    """Durable checkpoint state for `ship`.

    Inherits `_CodeReviewChannels` solely to keep pre-refactor active `ship`
    checkpoints compatible with `Engine.check_active_jobs` and `workflow_shapes.json`.
    """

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


# --- Typed state update helpers ---


def final_diff_update(state: WorkflowState, *, head: str | None = None) -> WorkflowStateUpdate:
    """Measure the whole job so far, from its first baseline to `head` (or latest revision head)."""
    checkout = state.workdir
    base = state.revisions[0].base_sha
    if isinstance(state, ShipStateBase) and state.pr and state.pr.updates:
        base = state.pr.updates[-1].base
    target = head or state.require_revision().head_sha
    return {
        "final_diff": DiffStats.from_counts(git_ops.diff_counts(checkout, base, target)),
        "commit_count": git_ops.commit_count(checkout, base, target),
    }


def replace_latest_revision(state: WorkflowState, **changes: Any) -> WorkflowStateUpdate:
    """Return a state patch updating the latest revision (and the whole-job diff on a new head)."""
    updated = validated_replace(state.require_revision(), **changes)
    update: WorkflowStateUpdate = {"revisions": (*state.revisions[:-1], updated)}
    if "head_sha" in changes:
        update.update(final_diff_update(state, head=updated.head_sha))
    return update
