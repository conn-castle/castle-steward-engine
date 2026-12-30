"""PR domain models and readiness, comment/reply, base-update, and merge orchestration.

GitHub CLI/API failures raise `GitHubError`; local Git operations raise `git_ops.GitError`.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StringConstraints

from castle_steward_coding import git_ops, github_client
from castle_steward_coding._git_cli import (
    COMMAND_TIMEOUT_SECONDS,
    GitHubError,
    TransientGitHubError,
)
from castle_steward_engine import NonBlankStr, retry

logger = logging.getLogger(__name__)

MergeMethod = Literal["squash", "merge", "rebase"]
MergeMethodPreference = Literal["auto", "squash", "merge", "rebase"]
PrCommentKind = Literal["thread", "review", "comment"]
_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]

# GitHub GraphQL CheckStatusState (REQUESTED/QUEUED/IN_PROGRESS/WAITING/PENDING vs COMPLETED)
# and MergeStateStatus (BLOCKED/UNSTABLE/UNKNOWN remain transient while checks are still pending).
_PENDING_STATUSES = frozenset({"IN_PROGRESS", "QUEUED", "PENDING", "WAITING", "REQUESTED"})
_PENDING_MERGE_STATES = frozenset({"BLOCKED", "UNSTABLE", "UNKNOWN"})
_CHECK_DETAIL_OVERRIDES = {"SUCCESS": "passed", "FAILURE": "failed"}
_CHECK_REGISTRATION_SECONDS = 30.0
_IDLE_PENDING_STATUS_SECONDS = 60.0
# Approved exception to the no-text-matching convention: GitHub reports its merge lock only in
# this message, with no HTTP status or distinct error code.
_MERGE_IN_PROGRESS_MESSAGE = "Merge already in progress"


class BranchUpdateRejected(GitHubError):
    """GitHub refused an update and the branch still needs it."""


class MergeRejected(GitHubError):
    """GitHub refused to merge a PR that still met the requested conditions."""

    def __init__(self, message: str, *, detail: str) -> None:
        super().__init__(message)
        self.detail = detail  # GitHub's reason, without the local command or checkout path


class MergeInProgressError(GitHubError):
    """GitHub refused a merge because it is still processing an earlier one."""


class BranchChangedError(GitHubError):
    """Unverified branch changes require a new handoff rather than a blind resume."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            f"{detail}. Review the new branch and target. Resume only if the expected "
            "state is restored. Otherwise abandon this job and start a fresh ship "
            "from a clean checkout at the reviewed PR head."
        )


# Kept in `github` so pre-upgrade checkpoints preserve its strict-msgpack module path.
class DiffStats(BaseModel):
    """Size of a Git diff."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    files: StrictInt = Field(ge=0)
    added: StrictInt = Field(ge=0)
    deleted: StrictInt = Field(ge=0)

    @classmethod
    def from_counts(cls, counts: tuple[int, int, int]) -> DiffStats:
        files, added, deleted = counts
        return cls(files=files, added=added, deleted=deleted)

    # A plain property: checkpoints round-trip `model_dump()` through `extra="forbid"`.
    @property
    def total(self) -> int:
        return self.added + self.deleted


_CheckStatus = Literal["passed", "pending", "failed"]


class PrCheck(BaseModel):
    """Normalized status of one GitHub PR check or status context."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    name: NonBlankStr
    status: _CheckStatus
    detail: str = ""
    required: StrictBool = True
    url: str = ""  # GitHub check run or commit status page
    started_at: str = ""  # Tells reruns apart, since some apps reuse the URL


class PrReadiness(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    pr_number: StrictInt = Field(gt=0)
    title: str = ""
    url: NonBlankStr
    head_sha: str
    head_branch: str
    base_branch: NonBlankStr
    base_sha: str = ""
    needs_update: bool = False
    ready: bool
    merged: bool = False  # GitHub reports MERGED; callers must still verify `head_sha`
    pending: bool = False
    reasons: tuple[str, ...] = ()
    checks: tuple[PrCheck, ...] = ()
    blockers: tuple[str, ...] = ()
    merge_state: str = ""
    can_admin_merge: bool = False  # Blocked, but the viewer may override it as an admin

    @property
    def eligible(self) -> bool:
        return self.ready or self.needs_update

    def allows_merge(self, live: PrReadiness, *, admin: bool) -> bool:
        """An admin merge may bypass only the blockers and check runs this snapshot shows."""
        unchanged = (live.merge_state, live.reasons, live.checks) == (
            self.merge_state,
            self.reasons,
            self.checks,
        )
        return live.ready or (admin and live.can_admin_merge and unchanged)

    def changes_in(self, live: PrReadiness) -> tuple[str, ...]:
        """Describe for a human how `live` differs from this snapshot."""
        if live.head_sha != self.head_sha:
            event = (
                "It was merged at a different commit" if live.merged else "Its head commit is now"
            )
            return (
                f"{event} `{git_ops.short_sha(live.head_sha)}` "
                f"(you confirmed `{git_ops.short_sha(self.head_sha)}`).",
            )
        # A pending snapshot omits its merge state from `blockers`, so compare that field directly.
        states = {_merge_state_reason(r.pr_number, r.merge_state) for r in (self, live)}
        old, new = (dict.fromkeys(b for b in r.blockers if b not in states) for r in (self, live))
        changes = [f"GitHub now also reports: {b}" for b in new if b not in old]
        changes += [f"GitHub no longer reports: {b}" for b in old if b not in new]
        if _mergeability_pending_reason(live.pr_number) in live.reasons:
            changes.append("GitHub is still working out whether the PR can merge.")
        if live.merge_state != self.merge_state:
            before, after = (r.merge_state or "MISSING" for r in (self, live))
            changes.append(f"GitHub's merge state went from {before} to {after}.")
        if checks := _check_changes(self.checks, live.checks):
            changes.append(f"Checks changed: {', '.join(checks)}")
        return tuple(changes) or (
            "GitHub's status differed, but not in a way the Engine can name.",
        )

    @property
    def check_results(self) -> tuple[PrCheck, ...]:
        """Checks without run details, for comparing snapshots: a rerun is not a new result."""
        return tuple(c.model_copy(update={"url": "", "started_at": ""}) for c in self.checks)

    @property
    def target(self) -> str:
        return f"{self.url.rsplit('/', 2)[0].lower()}#{self.base_branch}"

    def require_same_pr(self, other: PrReadiness) -> None:
        if (self.url, self.pr_number, self.base_branch, self.head_branch) != (
            other.url,
            other.pr_number,
            other.base_branch,
            other.head_branch,
        ):
            raise BranchChangedError(
                f"PR #{self.pr_number} repository or branches changed; review the new target"
            )


def _merge_state_reason(pr_number: int, merge_state: str) -> str:
    return f"PR #{pr_number} mergeStateStatus is {merge_state or 'MISSING'}"


def _mergeability_pending_reason(pr_number: int) -> str:
    return f"PR #{pr_number} mergeability pending"


def _check_changes(before: Sequence[PrCheck], after: Sequence[PrCheck]) -> list[str]:
    """Describe each check whose result or run differs. Several checks can share a name."""
    changes = []
    for name in dict.fromkeys(c.name for c in (*before, *after)):
        old, new = ([c for c in checks if c.name == name] for checks in (before, after))
        was, now = (
            ", ".join((c.detail or c.status) + ("" if c.required else " (optional)") for c in group)
            for group in (old, new)
        )
        if was != now:
            changes.append(f"`{name}` ({was or 'not reported'} → {now or 'not reported'})")
        elif old != new:
            changes.append(f"`{name}` (new run, still {now})")
    return changes


class BaseUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    previous: NonBlankStr
    base: NonBlankStr
    head: NonBlankStr


class MergeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    status: Literal["merged", "readiness_changed", "recheck_required"]
    pr_number: StrictInt = Field(gt=0)
    head_sha: NonBlankStr
    merge_commit_sha: NonBlankStr | None = None
    cleaned_branch: _NonEmptyStr | None = None
    reasons: tuple[str, ...] = ()


class PrComment(BaseModel):
    """Normalized GitHub PR feedback item (inline thread, submitted review, or issue comment)."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    kind: PrCommentKind  # Feedback source: 'thread', 'review', or 'comment'
    github_id: StrictInt = Field(gt=0)  # Thread root ID, review ID, or issue comment ID
    updated_at: NonBlankStr  # Latest non-excluded update/submission timestamp
    author: NonBlankStr  # GitHub login of the comment or thread-root author
    url: str  # GitHub HTML URL for the comment or review
    body: str  # Comment text (threads append non-excluded follow-ups)
    required: bool  # True for unresolved threads and CHANGES_REQUESTED reviews
    location: str | None = None  # File path and line for inline threads; None otherwise
    outdated: bool = False  # True when GitHub marks an inline thread outdated

    @property
    def id(self) -> str:
        return f"{self.kind}-{self.github_id}"

    @property
    def version(self) -> str:
        digest = hashlib.sha256(self.body.encode("utf-8")).hexdigest()[:12]
        return f"{self.updated_at}:{digest}"

    @property
    def key(self) -> tuple[str, str]:
        return (self.id, self.version)


def feedback_keys(comments: Sequence[PrComment]) -> tuple[tuple[str, str], ...]:
    """A cleared requirement removes a key. New content or a renewed objection adds one."""
    return tuple(c.key for c in comments) + tuple(
        (c.id, "required") for c in comments if c.required
    )


def pr_base_commits(
    checkout: Path, readiness: PrReadiness, updates: Sequence[BaseUpdate]
) -> Iterator[str]:
    """Yield locally available PR bases in preference order, newest updates first."""
    branch = readiness.base_branch
    refs = (
        readiness.base_sha,
        *(update.base for update in reversed(updates)),
        f"refs/remotes/origin/{branch}",
        f"refs/heads/{branch}",
    )
    seen: set[str] = set()
    try:
        for ref in refs:
            if not ref or ref in seen:
                continue
            sha = git_ops.local_commit(checkout, ref)
            if sha and sha not in seen:
                seen.add(sha)
                yield sha
    except git_ops.GitError as exc:
        logger.warning("Could not resolve base for PR #%s: %s", readiness.pr_number, exc)


def newer_base_commits(
    checkout: Path, head_sha: str, base_branch: str, *, limit: int = 5
) -> tuple[int, tuple[tuple[str, str], ...]]:
    """Return `(total_ahead, recent_commits)` on `base_branch` ahead of `head_sha`."""
    if not head_sha or not base_branch:
        return 0, ()
    payload = github_client.compare_commits(checkout, head_sha, base_branch)
    if payload is None:
        return 0, ()
    entries: list[tuple[str, str]] = []
    for item in payload.commits:
        sha = git_ops.short_sha(item.sha or "")
        lines = (item.commit.message or "").splitlines() if item.commit else []
        msg = lines[0].strip() if lines else "(no commit message)"
        if sha:
            entries.append((sha, msg or "(no commit message)"))
    ahead = payload.ahead_by
    total = ahead if ahead is not None and ahead > 0 else len(entries)
    # GitHub compare caps `commits` at 250 (oldest first); only list them when complete.
    recent = tuple(reversed(entries[-limit:])) if total <= len(entries) else ()
    return total, recent


def diff_stats(
    checkout: Path, base: str | None, head: str, *, merge_base: bool = False
) -> DiffStats | None:
    if not base or not head:
        return None
    counts = git_ops.merge_base_diff_counts if merge_base else git_ops.diff_counts
    try:
        return DiffStats.from_counts(counts(checkout, base, head))
    except git_ops.GitError as exc:
        logger.warning("Could not compute diff %s..%s: %s", base[:12], head[:12], exc)
        return None


def commit_delta(
    checkout: Path,
    base: str | None,
    head: str,
    *,
    pr_bases: Sequence[str] | None = None,
    exclude_shas: Sequence[str] = (),
    from_pr_base: bool = False,
) -> tuple[int, DiffStats | None, tuple[tuple[str, str], ...]]:
    """Return `(count, diff, recent_subjects)` for the commits in `base..head`."""
    if not head or not base or base == head:
        return 0, None, ()
    try:
        bases = pr_bases or ()
        has_merges = (
            pr_bases is not None and not from_pr_base and git_ops.has_merges(checkout, base, head)
        )
        if has_merges and not bases:
            logger.warning(
                "Skipping commit delta %s..%s: merges present but no base ref exists locally",
                base[:12],
                head[:12],
            )
            return 0, None, ()
        count, subjects = git_ops.list_commits(
            checkout,
            base,
            head,
            exclude_refs=set(bases) - {base},
            exclude_shas=exclude_shas,
        )
        if count <= 0:
            return 0, None, ()
        diff = None if has_merges or from_pr_base else diff_stats(checkout, base, head)
        return count, diff, subjects
    except git_ops.GitError as exc:
        logger.warning("Could not compute commit delta %s..%s: %s", base[:12], head[:12], exc)
        return 0, None, ()


def _pr_state_blocker(pr: github_client.PrView, merged_head: str | None = None) -> str | None:
    if pr.state == "OPEN":
        return None
    if pr.state == "MERGED":
        if merged_head and pr.headRefOid == merged_head:
            return None
        return f"PR #{pr.number} is already merged at {pr.headRefOid or 'an unknown head'}"
    return f"PR #{pr.number} state is {pr.state or 'UNKNOWN'}, expected OPEN"


def _validate_branch_pr(
    pr: github_client.PrView,
    *,
    branch: str,
    expected_pr: int | None = None,
    merged_head: str | None = None,
) -> int:
    """Require an open PR for `branch`, or one already merged at exactly `merged_head`."""
    if expected_pr is not None and pr.number != expected_pr:
        raise ValueError(f"PR #{pr.number} does not match expected PR #{expected_pr}")
    if reason := _pr_state_blocker(pr, merged_head):
        raise ValueError(reason)
    head_branch = pr.headRefName or ""
    if head_branch != branch:
        raise ValueError(
            f"PR #{pr.number} branch {head_branch!r} does not match checked-out branch {branch!r}"
        )
    return pr.number


def require_pr_base(number: int, actual: str, expected: str | None) -> None:
    if expected is not None and actual != expected:
        raise ValueError(f"PR #{number} targets {actual!r}, expected base_branch {expected!r}")


def verify_shipped_pr(
    checkout: Path,
    *,
    expected_head: str,
    expected_pr: int | None = None,
    expected_base: str | None = None,
) -> ExistingPr:
    """Verify a clean checkout and an open non-draft (or merged) PR, both at `expected_head`."""
    try:
        git_ops.require_clean_checkout(checkout)
        head = git_ops.head_sha(checkout)
        if head != expected_head:
            raise ValueError(f"Expected HEAD {expected_head!r}, but checkout HEAD is {head!r}.")
        branch = git_ops.require_branch(checkout)
    except git_ops.GitError as exc:
        raise ValueError(str(exc)) from exc
    try:
        pr = github_client.view_pr(checkout, expected_pr, attempts=2)
    except GitHubError as exc:
        raise ValueError(f"Could not read pull request via gh: {exc}") from exc

    pr_number = _validate_branch_pr(
        pr, branch=branch, expected_pr=expected_pr, merged_head=expected_head
    )
    require_pr_base(pr_number, pr.baseRefName, expected_base)
    if pr.isDraft:
        raise ValueError(f"PR #{pr_number} is still a draft; mark it ready for review")

    remote_head = pr.headRefOid or ""
    if remote_head != expected_head:
        raise ValueError(
            f"PR #{pr_number} head {remote_head!r} does not match expected commit "
            f"{expected_head!r}; push {expected_head} to the PR branch"
        )
    return ExistingPr(number=pr_number, head=remote_head, url=pr.url, updates=())


def sync_base_updates(checkout: Path, previous: str, live: PrReadiness) -> tuple[BaseUpdate, ...]:
    """Prove a bounded chain against the GitHub target snapshot before touching HEAD."""
    head, base = live.head_sha, live.base_sha
    if previous == head:
        return ()
    if (
        not base
        or not head
        or not live.head_branch
        or git_ops.current_branch(checkout) != live.head_branch
    ):
        raise BranchChangedError(
            f"Cannot verify PR #{live.pr_number} branch update from {previous} to {head}"
        )
    git_ops.fetch_objects(checkout, base, head)
    chain: list[BaseUpdate] = []
    child = head
    while child != previous:
        parents = git_ops.run_git(checkout, "show", "-s", "--format=%T %P", child).stdout.split()
        if len(parents) != 3 or len(chain) >= 32:
            raise BranchChangedError(
                f"Unexpected PR history {previous}..{head}; review the new commits"
            )
        tree, first, second = parents
        if not git_ops.is_ancestor(checkout, second, base) or git_ops.is_ancestor(
            checkout, second, first
        ):
            raise BranchChangedError(
                f"Commit {child} does not merge new history from {live.base_branch}"
            )
        merged = git_ops.run_git(
            checkout, "merge-tree", "--write-tree", "--no-messages", first, second, check=False
        )
        if merged.returncode or merged.stdout.strip() != tree:
            raise BranchChangedError(
                f"Commit {child} is not an exact conflict-free merge; review required"
            )
        chain.append(BaseUpdate(previous=first, base=second, head=child))
        child = first
    git_ops.require_clean_checkout(checkout)
    local = git_ops.head_sha(checkout)
    if local != head:
        if (
            not any(hop.previous == local for hop in chain)
            or git_ops.current_branch(checkout) != live.head_branch
        ):
            raise BranchChangedError(
                f"Local checkout diverged from PR #{live.pr_number} at {local}"
            )
        git_ops.run_git(checkout, "merge", "--ff-only", "--no-overwrite-ignore", head)
    if git_ops.head_sha(checkout) != head:
        raise BranchChangedError(f"Checkout did not fast-forward to {head}")
    return tuple(reversed(chain))


def request_base_update(
    checkout: Path, expected: PrReadiness, *, poll_seconds: float, check_stop: Callable[[], None]
) -> PrReadiness:
    """The update is asynchronous. Reconcile even a lost response before any further write."""
    _require_local_head(checkout, expected)
    number = expected.pr_number
    failure: GitHubError | None = None
    check_stop()
    live = pr_readiness(checkout, expected.head_sha, number)
    expected.require_same_pr(live)
    if not live.needs_update:
        return live
    try:
        github_client.update_pr_branch_once(checkout, number, expected_head_sha=expected.head_sha)
    except GitHubError as exc:
        failure = exc
    # Reserve one command timeout for reconciliation after the last poll.
    limit = min(retry.current_deadline() - COMMAND_TIMEOUT_SECONDS, time.monotonic() + 60)
    while True:
        view = github_client.view_pr(checkout, number)
        live = _eval_pr_readiness(checkout, view, expected.head_sha)
        expected.require_same_pr(live)
        if (
            live.head_sha != expected.head_sha
            or view.state != "OPEN"
            or live.ready
            or view.mergeable == "CONFLICTING"
        ):
            return live
        remaining = limit - time.monotonic()
        if (
            failure is not None
            and not isinstance(failure, TransientGitHubError)
            and (view.mergeable != "UNKNOWN" or remaining <= 0)
        ):
            raise BranchUpdateRejected(
                f"PR #{number} update failed at {live.head_sha}: {failure}"
            ) from failure
        if remaining <= 0:
            # The merge loop rechecks the head and feedback before a bounded retry.
            return live
        retry.interruptible_sleep(min(remaining, max(0.2, poll_seconds)), check_stop)


class ExistingPr(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    number: StrictInt = Field(gt=0)
    url: NonBlankStr
    head: NonBlankStr
    updates: tuple[BaseUpdate, ...]


def probe_ship_pr(
    checkout: Path,
    *,
    expected_head: str,
    expected_pr: int | None = None,
) -> ExistingPr | None:
    """Validate branch cleanliness and probe GitHub for an existing ready PR at `expected_head`."""
    git_ops.require_clean_checkout(checkout)
    branch = git_ops.require_branch(checkout)
    if expected_pr is not None:
        pr = github_client.view_pr(checkout, expected_pr)
    else:
        items = github_client.list_open_prs(checkout, branch)
        if not items:
            return None
        if len(items) > 1:
            raise GitHubError(
                f"Expected at most one open PR for branch {branch!r}, found {len(items)}"
            )
        pr = items[0]

    pr_number = _validate_branch_pr(pr, branch=branch, expected_pr=expected_pr)
    remote_head = pr.headRefOid or ""
    if pr.isDraft:
        return None
    updates: tuple[BaseUpdate, ...] = ()
    if remote_head != expected_head:
        if git_ops.is_ancestor(checkout, remote_head, expected_head):
            return None  # The local branch has unpublished commits.
        updates = sync_base_updates(checkout, expected_head, _eval_readiness(pr, expected_head))
    return ExistingPr(number=pr_number, head=remote_head, url=pr.url, updates=updates)


def _human_check_detail(raw: str) -> str:
    key = raw.strip().upper()
    return _CHECK_DETAIL_OVERRIDES.get(key, key.lower().replace("_", " "))


def pending_check_reason(name: str, state: str) -> str:
    return f"check {name!r} is {state}"


def _check_name(workflow: str | None, name: str | None) -> str:
    """Include the workflow, as GitHub does, because workflows can reuse a check name."""
    name = (name or "").strip() or "check"
    return f"{workflow} / {name}" if workflow else name


def _classify_check(item: github_client.RollupItem) -> tuple[PrCheck, str]:
    """Normalize a CheckRun or StatusContext and explain any non-passing result."""
    name = _check_name(item.workflowName, item.name or item.context)
    status = (item.status or "").upper()
    state = (item.state or "").upper()
    url = item.detailsUrl or item.targetUrl or ""

    def result(kind: _CheckStatus, raw: str, reason: str = "") -> tuple[PrCheck, str]:
        detail, started_at = _human_check_detail(raw), item.startedAt or ""
        return PrCheck(
            name=name, status=kind, detail=detail, url=url, started_at=started_at
        ), reason

    if status in _PENDING_STATUSES or state in ("PENDING", "EXPECTED"):
        raw = status or state
        return result("pending", raw, pending_check_reason(name, raw))
    if status == "COMPLETED":
        raw = (item.conclusion or "MISSING").upper()
        if raw in ("SUCCESS", "NEUTRAL", "SKIPPED"):
            return result("passed", raw)
        return result("failed", raw, f"check {name!r} concluded {raw}")
    if status:
        return result("failed", status, f"check {name!r} is {status}")
    if state == "SUCCESS":
        return result("passed", state)
    if state:
        return result("failed", state, f"status {name!r} is {state}")
    return result("failed", "missing status", f"check {name!r} is missing status/state")


def _collect_required_check_reasons(
    pr: github_client.PrView,
    required_checks: Sequence[github_client.RequiredCheck],
    failures: list[str],
    pending_reasons: list[str],
    checks: list[PrCheck],
) -> None:
    seen_names: set[str] = set()
    for check in required_checks:
        bucket = check.bucket.strip().lower()
        name = _check_name(check.workflow, check.name)
        seen_names.add(name)
        status: _CheckStatus
        if bucket in ("pass", "skipping"):
            status = "passed"
            detail = "skipped" if bucket == "skipping" else "passed"
        elif bucket == "pending":
            raw = check.state or "PENDING"
            status, detail = "pending", _human_check_detail(raw)
            msg = pending_check_reason(name, raw)
            if msg not in pending_reasons:
                pending_reasons.append(msg)
        else:
            raw = check.state or bucket.upper()
            status, detail = "failed", _human_check_detail(raw)
            failures.append(f"check {name!r} concluded {raw}")
        checks.append(
            PrCheck(
                name=name,
                status=status,
                detail=detail,
                url=check.link,
                started_at=check.startedAt,
            )
        )
    for item in pr.statusCheckRollup or ():
        parsed, reason = _classify_check(item)
        if parsed.status == "pending" and reason not in pending_reasons:
            pending_reasons.append(reason)
        if parsed.name not in seen_names:
            checks.append(parsed.model_copy(update={"required": False}))
            seen_names.add(parsed.name)


def _collect_check_and_merge_blockers(
    pr: github_client.PrView,
    merge_state: str,
    failures: list[str],
    pending_reasons: list[str],
    checks: list[PrCheck],
    blockers: list[str],
    *,
    registering: bool,
    silent_apps: Sequence[str],
) -> None:
    failed_check_found = False
    for item in pr.statusCheckRollup or ():
        check, reason = _classify_check(item)
        checks.append(check)
        if check.status == "pending":
            pending_reasons.append(reason)
        elif check.status == "failed":
            failures.append(reason)
            failed_check_found = True

    pending_reasons.extend(f"Waiting for check runs from {app}" for app in silent_apps)
    if registering and merge_state == "BLOCKED" and not (failures or pending_reasons):
        pending_reasons.append("Waiting for checks to register")
    elif pending_reasons and merge_state in _PENDING_MERGE_STATES:
        # Pending or registering checks already explain UNSTABLE/BLOCKED/UNKNOWN.
        return
    elif merge_state == "UNKNOWN":
        pending_reasons.append(_merge_state_reason(pr.number, merge_state))
    elif merge_state not in ("CLEAN", "HAS_HOOKS", "BEHIND"):
        msg = _merge_state_reason(pr.number, merge_state)
        failures.append(msg)
        # Keep real branch-protection/merge blockers (like BLOCKED or DIRTY) visible,
        # while omitting redundant UNSTABLE when a failed check already explains it.
        if not (merge_state == "UNSTABLE" and failed_check_found):
            blockers.append(msg)


def _eval_readiness(
    pr: github_client.PrView,
    head: str,
    *,
    required_checks: Sequence[github_client.RequiredCheck] | None = None,
    registering: bool = False,
    silent_apps: Sequence[str] = (),
) -> PrReadiness:
    pr_head = pr.headRefOid or ""
    merge_state = (pr.mergeStateStatus or "").strip().upper()

    pending_reasons: list[str] = []
    checks: list[PrCheck] = []
    blockers: list[str] = []
    if reason := _pr_state_blocker(pr):
        blockers.append(reason)
    if pr.isDraft:
        blockers.append(f"PR #{pr.number} is still a draft")
    if pr_head != head:
        blockers.append(f"PR #{pr.number} head {pr_head!r} does not match expected {head!r}")
    terminal_pr_issue = bool(blockers)

    if pr.reviewDecision == "CHANGES_REQUESTED":
        blockers.append("Changes requested by reviewers")
    elif pr.reviewDecision == "REVIEW_REQUIRED":
        blockers.append("Review approval required")
    if pr.mergeable == "CONFLICTING":
        blockers.append("Merge conflicts must be resolved")
    elif pr.mergeable == "UNKNOWN":
        pending_reasons.append(_mergeability_pending_reason(pr.number))

    failures = blockers.copy()
    if required_checks is not None:
        _collect_required_check_reasons(pr, required_checks, failures, pending_reasons, checks)
    else:
        _collect_check_and_merge_blockers(
            pr,
            merge_state,
            failures,
            pending_reasons,
            checks,
            blockers,
            registering=registering,
            silent_apps=silent_apps,
        )
    behind = merge_state == "BEHIND" and not failures and not pending_reasons
    reasons = tuple(failures + pending_reasons)
    return PrReadiness(
        pr_number=pr.number,
        title=(pr.title or "").strip(),
        url=pr.url,
        head_sha=pr_head,
        head_branch=pr.headRefName or "",
        base_branch=pr.baseRefName,
        ready=not reasons and not behind,
        merged=pr.state == "MERGED",
        needs_update=behind,
        base_sha=pr.baseRefOid or "",
        pending=bool(pending_reasons) and not terminal_pr_issue,
        reasons=reasons,
        checks=tuple(checks),
        blockers=tuple(blockers),
        merge_state=merge_state,
    )


def _silent_apps(suites: Sequence[github_client.CheckSuite]) -> tuple[str, ...]:
    """Return sorted app names for incomplete check suites with zero check runs."""
    return tuple(
        sorted(
            {
                ((suite.app.name or "").strip() if suite.app else "") or "unknown app"
                for suite in suites
                if (suite.status or "").lower() != "completed"
                and suite.latest_check_runs_count == 0
            }
        )
    )


def _suites_ahead_of_rollup(
    suites: Sequence[github_client.CheckSuite], view: github_client.PrView
) -> bool:
    """Return True when check suites report runs that the earlier PR rollup may miss."""
    return any(
        (s.status or "").lower() != "completed" and s.latest_check_runs_count > 0 for s in suites
    ) or sum(max(0, s.latest_check_runs_count) for s in suites) > len(view.statusCheckRollup or ())


def _eval_pr_readiness(
    checkout: Path,
    pr: github_client.PrView,
    head: str,
    *,
    registering: bool = False,
    silent_apps: Sequence[str] = (),
) -> PrReadiness:
    """Evaluate PR readiness, allowing `UNSTABLE` when every required check passes."""
    readiness = _eval_readiness(pr, head, registering=registering, silent_apps=silent_apps)
    if pr.state == "OPEN" and readiness.base_sha:
        try:
            if not git_ops.local_commit(checkout, readiness.base_sha):
                with retry.scope(max_attempts=1):
                    git_ops.fetch_objects(checkout, readiness.base_sha)
        except git_ops.GitError as exc:
            logger.warning("Could not prefetch diff base for PR #%s: %s", pr.number, exc)
    merge_state = (pr.mergeStateStatus or "").strip().upper()
    if (
        not readiness.ready
        and not readiness.pending
        and merge_state in ("UNSTABLE", "BEHIND")
        and not readiness.needs_update
        and pr.state == "OPEN"
        and not pr.isDraft
        and (pr.headRefOid or "") == head
    ):
        required_checks = github_client.fetch_required_checks(checkout, pr.number)
        if required_checks is not None:
            readiness = _eval_readiness(pr, head, required_checks=required_checks)
    overridable = (
        not readiness.eligible
        and (pr.state, pr.isDraft, pr.headRefOid) == ("OPEN", False, head)
        and pr.mergeable == "MERGEABLE"
        and merge_state in ("BLOCKED", "BEHIND", "CLEAN", "HAS_HOOKS", "UNSTABLE")
    )
    return readiness.model_copy(update={"can_admin_merge": overridable})


def _require_admin(checkout: Path, readiness: PrReadiness) -> PrReadiness:
    """Clear `can_admin_merge` unless the viewer is an admin. Call once, after polling."""
    if not readiness.can_admin_merge:
        return readiness
    try:
        permission = github_client.view_repo_merge_methods(checkout).viewerPermission
    except GitHubError as exc:
        logger.warning("Could not check admin permission for %s: %s", readiness.url, exc)
        permission = None
    return readiness.model_copy(update={"can_admin_merge": permission == "ADMIN"})


def _is_idle_pending_status(pr: github_client.PrView, readiness: PrReadiness) -> bool:
    """Return True when only StatusContext entry(s) remain pending and no CheckRun is active."""
    if not readiness.pending:
        return False
    if (pr.mergeable or "").strip().upper() == "UNKNOWN":
        return False
    if (pr.mergeStateStatus or "").strip().upper() == "UNKNOWN":
        return False
    has_pending_status = False
    for item in pr.statusCheckRollup or ():
        status = (item.status or "").upper()
        if status in _PENDING_STATUSES:
            return False
        state = (item.state or "").upper()
        if state == "EXPECTED":
            return False
        if not status and state == "PENDING":
            has_pending_status = True
    return has_pending_status


def _next_idle_window(
    readiness: PrReadiness,
    *,
    idle_pending: bool,
    prev_sig: tuple[str, tuple[str, ...], tuple[PrCheck, ...]] | None,
    prev_end: float | None,
    now: float,
) -> tuple[tuple[str, tuple[str, ...], tuple[PrCheck, ...]] | None, float | None, bool]:
    if not idle_pending:
        return None, None, False
    sig = (readiness.head_sha, readiness.reasons, readiness.check_results)
    if sig != prev_sig or prev_end is None:
        return sig, now + _IDLE_PENDING_STATUS_SECONDS, False
    return sig, prev_end, now >= prev_end


def _poll_readiness(
    checkout: Path,
    head: str,
    pr_number: int | None = None,
    *,
    expected_base: str | None = None,
    registering: bool = False,
    log_silent_on_close: bool = False,
) -> tuple[PrReadiness, bool, bool]:
    view = github_client.view_pr(checkout, pr_number)
    require_pr_base(view.number, view.baseRefName, expected_base)
    live = view.state == "OPEN" and not view.isDraft and (view.headRefOid or "") == head
    suites: tuple[github_client.CheckSuite, ...] = ()
    if live and (registering or log_silent_on_close):
        try:
            suites = github_client.fetch_check_suites(checkout, head)
        except GitHubError as exc:
            if registering:
                raise
            logger.warning("Could not query check suites for PR #%s: %s", view.number, exc)
    silent_apps = _silent_apps(suites)
    if not registering and silent_apps:
        logger.warning(
            "PR #%s check registration timed out without check runs from %s",
            view.number,
            ", ".join(silent_apps),
        )
        silent_apps = ()
    readiness = _eval_pr_readiness(
        checkout, view, head, registering=registering, silent_apps=silent_apps
    )
    if registering and live and not readiness.pending and _suites_ahead_of_rollup(suites, view):
        view = github_client.view_pr(checkout, pr_number)
        require_pr_base(view.number, view.baseRefName, expected_base)
        readiness = _eval_pr_readiness(
            checkout, view, head, registering=registering, silent_apps=silent_apps
        )
    return (
        readiness,
        _is_idle_pending_status(view, readiness) and not silent_apps,
        bool(silent_apps),
    )


def pr_readiness(
    checkout: Path,
    head: str,
    pr_number: int | None = None,
    *,
    expected_base: str | None = None,
    registering: bool = False,
) -> PrReadiness:
    """Inspect PR state, head SHA, mergeability, and checks via GitHub."""
    readiness, _, _ = _poll_readiness(
        checkout, head, pr_number=pr_number, expected_base=expected_base, registering=registering
    )
    return _require_admin(checkout, readiness)


def wait_for_readiness(
    checkout: Path,
    *,
    head: str,
    pr_number: int | None = None,
    poll_seconds: float,
    timeout_seconds: float,
    check_stop: Callable[[], None] | None = None,
    expected_base: str | None = None,
    wait_for_registration: bool = False,
) -> PrReadiness:
    """Poll PR readiness while checks or mergeability are pending, up to timeout."""
    if timeout_seconds <= 0:
        with retry.scope(stop_check=check_stop, max_attempts=1):
            return pr_readiness(
                checkout,
                head,
                pr_number=pr_number,
                expected_base=expected_base,
                registering=wait_for_registration,
            )
    now = time.monotonic()
    deadline = min(retry.current_deadline(), now + timeout_seconds)
    registration_end = now + _CHECK_REGISTRATION_SECONDS if wait_for_registration else now
    with retry.scope(stop_check=check_stop, deadline=deadline):
        readiness, idle_pending, had_silent = _poll_readiness(
            checkout,
            head,
            pr_number=pr_number,
            expected_base=expected_base,
            registering=now < registration_end,
        )
        idle_sig, idle_end, _ = _next_idle_window(
            readiness,
            idle_pending=idle_pending,
            prev_sig=None,
            prev_end=None,
            now=time.monotonic(),
        )
        while readiness.pending:
            now = time.monotonic()
            if now >= deadline:
                break
            # Re-evaluate once check registration closes, or parked status contexts
            # once no CheckRuns are active and the pending status stops changing.
            candidates = [deadline]
            if now < registration_end:
                candidates.append(registration_end)
            if idle_end is not None:
                candidates.append(idle_end)
            wake = min(candidates)
            retry.interruptible_sleep(min(max(0.0, poll_seconds), max(0.0, wake - now)), check_stop)
            now = time.monotonic()
            if now >= deadline:
                break
            try:
                readiness, idle_pending, had_silent = _poll_readiness(
                    checkout,
                    head,
                    pr_number=pr_number,
                    expected_base=expected_base,
                    registering=now < registration_end,
                    log_silent_on_close=had_silent,
                )
            except TransientGitHubError:
                if time.monotonic() < deadline:
                    raise
                break
            idle_sig, idle_end, settled = _next_idle_window(
                readiness,
                idle_pending=idle_pending,
                prev_sig=idle_sig,
                prev_end=idle_end,
                now=time.monotonic(),
            )
            if settled:
                readiness = readiness.model_copy(update={"pending": False})
                break
    return _require_admin(checkout, readiness)


def _actor_login(actor: github_client.Actor | None) -> str:
    """Extract a GitHub login from a user/author object, defaulting to 'unknown'."""
    login = (actor.login or "").strip() if actor else ""
    return login or "unknown"


def _parse_review_thread(
    node: github_client.ReviewThread, excluded_ids: set[int]
) -> PrComment | None:
    """Convert one GraphQL reviewThread node into a PrComment, or None if resolved or excluded."""
    if node.isResolved:
        return None
    if node.comments.pageInfo.hasNextPage:
        raise GitHubError("PR review thread exceeds 100 comments and cannot be fetched completely")
    comments = node.comments.nodes
    if not comments:
        return None
    root_id = comments[0].fullDatabaseId
    visible = [item for item in comments if item.fullDatabaseId not in excluded_ids]
    if not visible:
        return None
    first = visible[0]
    parts = [(first.body or "").strip()] + [
        f"Follow-up ({_actor_login(item.author)}):\n{(item.body or '').strip()}"
        for item in visible[1:]
    ]
    path, line = node.path, node.line or node.originalLine
    return PrComment(
        kind="thread",
        github_id=root_id,
        updated_at=max((c.updatedAt or "").strip() or c.createdAt for c in visible),
        author=_actor_login(first.author),
        url=first.url or "",
        body="\n\n".join(parts),
        required=True,
        location=(f"{path}:{line}" if line else path) if path else None,
        outdated=node.isOutdated,
    )


def _parse_review_threads(
    pages: Sequence[github_client.GraphQlPage], excluded_ids: set[int]
) -> list[PrComment]:
    """Extract open inline review threads from paginated GraphQL `reviewThreads` responses."""
    out: list[PrComment] = []
    for page in pages:
        if page.errors:
            raise GitHubError(f"GraphQL errors from gh api graphql: {page.errors!r}")
        pr = page.data.repository.pullRequest if page.data and page.data.repository else None
        if pr is None or pr.reviewThreads is None:
            raise GitHubError(
                "GraphQL pullRequest reviewThreads payload missing from gh api graphql"
            )
        for node in pr.reviewThreads.nodes:
            if comment := _parse_review_thread(node, excluded_ids):
                out.append(comment)
    return out


def _parse_reviews(raw: Sequence[github_client.RestReview]) -> list[PrComment]:
    """Normalize submitted non-empty PR reviews from REST payloads into PrComment items."""
    entries: list[tuple[int, str, str, str, str, str]] = []
    latest_decisive: dict[str, tuple[str, int]] = {}
    for rev in raw:
        state = (rev.state or "").upper()
        submitted_at = (rev.submitted_at or "").strip()
        if state in ("PENDING", "DISMISSED") or not submitted_at:
            continue
        author = _actor_login(rev.user)
        if state in ("APPROVED", "CHANGES_REQUESTED"):
            order = (submitted_at, rev.id)
            if author not in latest_decisive or order > latest_decisive[author]:
                latest_decisive[author] = order
        if body := (rev.body or "").strip():
            entries.append((rev.id, state, submitted_at, author, rev.html_url or "", body))
    return [
        PrComment(
            kind="review",
            github_id=rid,
            updated_at=submitted_at,
            author=author,
            url=url,
            body=body,
            required=(
                state == "CHANGES_REQUESTED" and latest_decisive.get(author) == (submitted_at, rid)
            ),
        )
        for rid, state, submitted_at, author, url, body in entries
    ]


def _parse_issue_comments(
    raw: Sequence[github_client.RestIssueComment], excluded_ids: set[int]
) -> list[PrComment]:
    """Normalize non-excluded PR issue comments from REST payloads into PrComment items."""
    out: list[PrComment] = []
    for item in raw:
        body = (item.body or "").strip()
        if item.id in excluded_ids or not body:
            continue
        out.append(
            PrComment(
                kind="comment",
                github_id=item.id,
                updated_at=(item.updated_at or "").strip() or item.created_at,
                author=_actor_login(item.user),
                url=item.html_url or "",
                body=body,
                required=False,
            )
        )
    return out


def fetch_pr_comments(
    checkout: Path,
    pr_number: int,
    *,
    excluded_reply_ids: Mapping[PrCommentKind, Collection[int]],
) -> tuple[PrComment, ...]:
    """Fetch open PR review threads, reviews, and human issue comments sorted by (kind, id)."""
    threads = _parse_review_threads(
        github_client.fetch_review_thread_pages(checkout, pr_number),
        set(excluded_reply_ids.get("thread", ())),
    )
    reviews = _parse_reviews(github_client.fetch_pr_reviews(checkout, pr_number))
    issue_comments = _parse_issue_comments(
        github_client.fetch_issue_comments(checkout, pr_number),
        set(excluded_reply_ids.get("comment", ())),
    )
    return tuple(sorted([*threads, *reviews, *issue_comments], key=lambda c: (c.kind, c.github_id)))


def post_pr_comment_reply(
    checkout: Path,
    pr_number: int,
    comment: PrComment,
    body: str,
    *,
    job_id: UUID | None = None,
) -> int:
    """Post a reply or recover its ID after an uncertain write or interrupted step."""
    is_thread = comment.kind == "thread"
    parent_id = comment.github_id if is_thread else None
    # Identify this exact job and feedback version even after a pause before the checkpoint.
    key = f"{job_id if job_id is not None else uuid4()}:{comment.id}:{comment.version}"
    marker = f"<!-- castle-steward-reply:{hashlib.sha256(key.encode()).hexdigest()} -->"

    def find_reply() -> int | None:
        login = None
        for reply in github_client.fetch_comment_replies(checkout, pr_number, is_thread=is_thread):
            author = reply.user.login if reply.user is not None else None
            if (
                author
                and reply.in_reply_to_id == parent_id
                and (reply.body or "").rstrip().endswith(marker)
            ):
                if login is None:
                    login = github_client.fetch_viewer_login(checkout).casefold()
                if author.casefold() == login:
                    return reply.id
        return None

    def post_reply() -> int:
        return github_client.post_comment_once(
            checkout, pr_number, body=f"{body}\n\n{marker}", thread_root_id=parent_id
        )

    if (reply_id := find_reply()) is not None:
        return reply_id
    return retry.retry_external(f"post PR #{pr_number} reply", post_reply, reconcile=find_reply)


type MergeOutcome = MergeResult | PrReadiness | tuple[PrComment, ...]


def merge_readiness(checkout: Path, expected: PrReadiness) -> MergeResult | PrReadiness:
    """Recognize a merge that already succeeded, including after a lost response."""
    pr, head = expected.pr_number, expected.head_sha
    view = github_client.view_pr(checkout, pr)
    live = _eval_pr_readiness(checkout, view, head)
    expected.require_same_pr(live)
    if live.merged and live.head_sha == head:
        return MergeResult(
            status="merged", pr_number=pr, head_sha=head, merge_commit_sha=view.merge_commit_sha
        )
    return live


def _resolve_merge_method(checkout: Path, preferred: MergeMethodPreference) -> MergeMethod:
    """Resolve `"auto"` to the first repository-allowed merge method, or return an explicit one."""
    if preferred != "auto":
        return preferred
    methods = github_client.view_repo_merge_methods(checkout)
    candidates: tuple[tuple[MergeMethod, bool], ...] = (
        ("squash", methods.squashMergeAllowed),
        ("merge", methods.mergeCommitAllowed),
        ("rebase", methods.rebaseMergeAllowed),
    )
    for method, allowed in candidates:
        if allowed:
            return method
    raise GitHubError(f"Repository in {checkout} does not allow squash, merge, or rebase merges")


def _require_local_head(checkout: Path, expected: PrReadiness) -> None:
    git_ops.require_clean_checkout(checkout)
    head = expected.head_sha
    if (
        git_ops.head_sha(checkout) != head
        or git_ops.current_branch(checkout) != expected.head_branch
    ):
        raise GitHubError(f"Local branch no longer matches PR #{expected.pr_number} at {head}")


def merge_pr_exact_head(
    checkout: Path,
    *,
    expected: PrReadiness,
    merge_method: MergeMethodPreference = "auto",
    expected_comment_keys: frozenset[tuple[str, str]],
    excluded_reply_ids: Mapping[PrCommentKind, Collection[int]],
    admin: bool = False,
) -> MergeOutcome:
    """Return the merge, the blocking readiness snapshot, or changed feedback."""
    pr, head = expected.pr_number, expected.head_sha

    def check_inputs() -> MergeOutcome | None:
        live = merge_readiness(checkout, expected)
        if isinstance(live, MergeResult):
            return live
        # A merge and an automatic branch update both require unchanged feedback.
        if live.eligible or expected.allows_merge(live, admin=admin):
            comments = fetch_pr_comments(checkout, pr, excluded_reply_ids=excluded_reply_ids)
            if not expected_comment_keys.issuperset(feedback_keys(comments)):
                return comments
        return None if expected.allows_merge(live, admin=admin) else live

    # Look this up first, so new feedback cannot arrive unseen during the lookup.
    resolved_method = _resolve_merge_method(checkout, merge_method)
    if (result := check_inputs()) is not None:
        return result

    def merge() -> MergeOutcome:
        _require_local_head(checkout, expected)
        # The head guard alone cannot detect a retarget during the feedback lookup.
        live = merge_readiness(checkout, expected)
        if isinstance(live, MergeResult) or not expected.allows_merge(live, admin=admin):
            return live
        detail = github_client.merge_pr_once(
            checkout,
            pr,
            method=resolved_method,
            head_sha=head,
            admin=admin and not live.ready,  # A ready PR has nothing to bypass.
        )
        if detail is not None:
            message = f"gh pr merge #{pr} failed in {checkout}: {detail}"
            rejection = (
                MergeInProgressError(message)
                if _MERGE_IN_PROGRESS_MESSAGE in detail
                else MergeRejected(message, detail=detail)
            )
            # A concurrent change can explain the rejection. An unsuccessful lookup
            # leaves the rejection in effect, even if the lookup failed transiently.
            try:
                with retry.scope(max_attempts=1):
                    result = check_inputs()
            except GitHubError as exc:
                raise rejection from exc
            if result is not None:
                return result
            raise rejection
        return MergeResult(status="merged", pr_number=pr, head_sha=head)

    return retry.retry_external(f"merge PR #{pr}", merge, reconcile=check_inputs)


def verify_pr_merged(checkout: Path, pr: int, head: str) -> tuple[MergeResult, DiffStats, int]:
    """Verify the merged PR's exact head and return GitHub's PR diff and commit count."""
    pr_details = github_client.fetch_pr_merge_details(checkout, pr)
    if not pr_details.is_merged:
        raise GitHubError(f"PR #{pr} is not merged")
    if pr_details.head_sha != head:
        raise GitHubError(f"PR #{pr} merged head {pr_details.head_sha!r} does not match {head!r}")
    merge = MergeResult(
        status="merged", pr_number=pr, head_sha=head, merge_commit_sha=pr_details.merge_commit_sha
    )
    diff = DiffStats(
        files=pr_details.files_changed,
        added=pr_details.lines_added,
        deleted=pr_details.lines_deleted,
    )
    return merge, diff, pr_details.commit_count


def merged_pr_head(checkout: Path, pr: int) -> tuple[str, str] | None:
    """Return MERGED `pr`'s `(head_branch, head_sha)`, or None without a separate head branch."""
    pr_view = github_client.view_pr(checkout, pr)
    if pr_view.state != "MERGED":
        raise GitHubError(f"Refusing to clean branch: PR #{pr} is not MERGED")
    head_branch = pr_view.headRefName or ""
    if not head_branch or head_branch == pr_view.baseRefName:
        return None
    merged_head_sha = (pr_view.headRefOid or "").strip()
    if not merged_head_sha:
        raise GitHubError(
            f"Refusing to delete local branch {head_branch!r}: "
            f"merged PR #{pr} is missing headRefOid"
        )
    return head_branch, merged_head_sha
