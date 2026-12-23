"""Git lineage verification (`git -C`) and `gh` CLI PR readiness/merge."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote
from uuid import uuid4

from pydantic import (
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from castle_steward_engine import NonBlankStr, _retry

logger = logging.getLogger(__name__)

MergeMethod = Literal["squash", "merge", "rebase"]
MergeMethodPreference = Literal["auto", "squash", "merge", "rebase"]
PrCommentKind = Literal["thread", "review", "comment"]
_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]
SHORT_SHA_LENGTH = 12
_REPO_LOCAL_GIT_ENV = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_PREFIX",
        "GIT_SUPER_PREFIX",
        "GIT_QUARANTINE_PATH",
    }
)
# GitHub GraphQL CheckStatusState (REQUESTED/QUEUED/IN_PROGRESS/WAITING/PENDING vs COMPLETED)
# and MergeStateStatus (BLOCKED/UNSTABLE/UNKNOWN remain transient while checks are still pending).
_PENDING_STATUSES = frozenset({"IN_PROGRESS", "QUEUED", "PENDING", "WAITING", "REQUESTED"})
_PENDING_MERGE_STATES = frozenset({"BLOCKED", "UNSTABLE", "UNKNOWN"})
# Bound individual subprocess attempts.
_COMMAND_TIMEOUT_SECONDS = 60.0
_CHECK_REGISTRATION_SECONDS = 30.0
_IDLE_PENDING_STATUS_SECONDS = 60.0
_GITHUB_ACTIONS_APP_SLUG = "github-actions"
_HTTP_STATUS = re.compile(
    r"(?:\bHTTP(?:/[\d.]+)?[ :]+|\breturned error: |\bstatus code: )([45]\d\d)\b",
    re.IGNORECASE,
)
_NETWORK_ERROR = re.compile(
    r"\b(?:could not resolve (?:host(?:name)?|proxy)|no such host|"
    r"temporary failure in name resolution|"
    r"failed to connect|couldn't connect to server|connection (?:reset|refused|timed out|closed)|"
    r"connection to [^\n]* timed out|network is unreachable|no route to host|"
    r"i/o timeout|operation timed out|context deadline exceeded|tls handshake timeout|"
    r"tls connection was non-properly terminated|tls: bad record mac|"
    r"unexpected disconnect|remote end hung up unexpectedly|early EOF|unexpected EOF|"
    r"broken pipe|curl (?:5|6|7|18|28|52|55|56|92)\b|"
    r"http/2 stream .* was not closed cleanly)\b",
    re.IGNORECASE,
)
# GitHub's REST API and gh pr view do not expose thread resolution or outdated status.
_PR_THREADS_QUERY = """query($owner: String!, $repo: String!, $pr: Int!, $endCursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $pr) {
      reviewThreads(first: 100, after: $endCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          isResolved
          isOutdated
          path
          line
          originalLine
          comments(first: 100) {
            pageInfo { hasNextPage }
            nodes {
              fullDatabaseId
              author { login }
              body
              url
              createdAt
              updatedAt
            }
          }
        }
      }
    }
  }
}"""


def short_sha(sha: str) -> str:
    """Return a shortened Git commit SHA prefix for human-facing display."""
    return sha[:SHORT_SHA_LENGTH]


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(UTC)


class GitHubError(RuntimeError):
    """Raised when a git or `gh` CLI operation fails unexpectedly."""


class BranchUpdateRejected(GitHubError):
    """GitHub refused an update and the branch still needs it."""


class BranchChangedError(GitHubError):
    """Unverified branch changes require a new handoff rather than a blind resume."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            f"{detail}. Review the new branch and target. Resume only if the expected "
            "state is restored. Otherwise abandon this job and start a fresh ship "
            "from a clean checkout at the reviewed PR head."
        )


class _TransientGitHubError(GitHubError, _retry.TransientExternalError):
    """A temporary failure contacting a Git remote or GitHub."""


def _coerce_positive_int(raw: Any) -> int:
    """Validate a positive int or ASCII-digit BigInt string (e.g. GraphQL fullDatabaseId)."""
    if type(raw) is int and raw > 0:
        return raw
    if type(raw) is str and raw.isascii() and raw.isdigit() and (val := int(raw)) > 0:
        return val
    raise ValueError(f"Expected positive integer, got {raw!r}")


_PositiveId = Annotated[StrictInt, BeforeValidator(_coerce_positive_int)]


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _Actor(_WireModel):
    login: str | None = None


class _CommitRef(_WireModel):
    oid: str | None = None


class _RollupItem(_WireModel):
    name: str | None = None
    context: str | None = None
    status: str | None = None
    conclusion: str | None = None
    state: str | None = None


class _RequiredCheck(_WireModel):
    name: str
    state: str
    bucket: str


class _PrView(_WireModel):
    number: StrictInt = Field(gt=0)
    title: str | None = None
    url: NonBlankStr
    state: str | None = None
    isDraft: StrictBool
    mergeStateStatus: str | None = None
    headRefOid: str | None = None
    headRefName: str | None = None
    baseRefName: NonBlankStr
    baseRefOid: str | None = None
    reviewDecision: str | None = None
    mergeable: str | None = None
    statusCheckRollup: tuple[_RollupItem, ...] | None = None
    mergeCommit: _CommitRef | None = None

    @field_validator("baseRefOid")
    @classmethod
    def normalize_base_oid(cls, oid: str | None) -> str | None:
        if not oid:
            return None
        if len(oid) not in (40, 64) or not re.fullmatch(r"[0-9a-fA-F]+", oid):
            logger.warning("Ignoring invalid PR base object ID")
            return None
        return oid.lower()

    @property
    def merge_commit_sha(self) -> str | None:
        oid = (self.mergeCommit.oid or "").strip() if self.mergeCommit else ""
        return oid or None


class _PullRequestMergeDetails(_WireModel):
    """Validate the GitHub response fields used to verify a merge and report PR stats."""

    is_merged: StrictBool = Field(validation_alias="merged")
    head_sha: NonBlankStr = Field(validation_alias=AliasPath("head", "sha"))
    merge_commit_sha: NonBlankStr | None = None
    files_changed: StrictInt = Field(ge=0, validation_alias="changed_files")
    lines_added: StrictInt = Field(ge=0, validation_alias="additions")
    lines_deleted: StrictInt = Field(ge=0, validation_alias="deletions")
    commit_count: StrictInt = Field(ge=0, validation_alias="commits")


class _PageInfo(_WireModel):
    hasNextPage: StrictBool


class _ThreadComment(_WireModel):
    fullDatabaseId: _PositiveId
    author: _Actor | None = None
    body: str | None = None
    url: str | None = None
    createdAt: NonBlankStr
    updatedAt: str | None = None


class _ThreadComments(_WireModel):
    pageInfo: _PageInfo
    nodes: tuple[_ThreadComment, ...]


class _ReviewThread(_WireModel):
    isResolved: StrictBool
    isOutdated: StrictBool
    path: str | None = None
    line: StrictInt | None = None
    originalLine: StrictInt | None = None
    comments: _ThreadComments


class _ReviewThreadConnection(_WireModel):
    nodes: tuple[_ReviewThread, ...]


class _GraphQlPullRequest(_WireModel):
    reviewThreads: _ReviewThreadConnection | None = None


class _GraphQlRepository(_WireModel):
    pullRequest: _GraphQlPullRequest | None = None


class _GraphQlData(_WireModel):
    repository: _GraphQlRepository | None = None


class _GraphQlPage(_WireModel):
    data: _GraphQlData | None = None
    errors: list[Any] | None = None


class _RestReview(_WireModel):
    id: _PositiveId
    state: str | None = None
    submitted_at: str | None = None
    body: str | None = None
    html_url: str | None = None
    user: _Actor | None = None


class _RestIssueComment(_WireModel):
    id: _PositiveId
    body: str | None = None
    updated_at: str | None = None
    created_at: NonBlankStr
    html_url: str | None = None
    user: _Actor | None = None


class _ReplyPayload(_WireModel):
    id: _PositiveId


class _RestReply(_ReplyPayload):
    body: str | None = None
    in_reply_to_id: _PositiveId | None = None
    user: _Actor | None = None


class _RepoMergeMethods(_WireModel):
    squashMergeAllowed: StrictBool
    mergeCommitAllowed: StrictBool
    rebaseMergeAllowed: StrictBool


class _CompareCommitInner(_WireModel):
    message: str | None = None


class _CompareCommit(_WireModel):
    sha: str | None = None
    commit: _CompareCommitInner | None = None


class _ComparePayload(_WireModel):
    ahead_by: StrictInt | None = None
    commits: tuple[_CompareCommit, ...] = ()


class _CheckSuiteApp(_WireModel):
    slug: str | None = None
    name: str | None = None


class _CheckSuite(_WireModel):
    status: str | None = None
    conclusion: str | None = None
    latest_check_runs_count: StrictInt = Field(default=0, ge=0)
    app: _CheckSuiteApp | None = None


class _CheckSuitesPage(_WireModel):
    check_suites: tuple[_CheckSuite, ...] = ()


class _ActionsWorkflow(_WireModel):
    state: str | None = None


class _ActionsWorkflowsPage(_WireModel):
    workflows: tuple[_ActionsWorkflow, ...] = ()


_PR_VIEW_FIELDS = ",".join(_PrView.model_fields)
_REQUIRED_CHECK_FIELDS = ",".join(_RequiredCheck.model_fields)
_REPO_MERGE_FIELDS = ",".join(_RepoMergeMethods.model_fields)
_PR_LIST_ADAPTER = TypeAdapter(tuple[_PrView, ...])
_REQUIRED_CHECKS_ADAPTER = TypeAdapter(tuple[_RequiredCheck, ...])
_GRAPHQL_PAGES_ADAPTER = TypeAdapter(tuple[_GraphQlPage, ...])
_REST_REVIEW_PAGES_ADAPTER = TypeAdapter(tuple[tuple[_RestReview, ...], ...])
_REST_COMMENT_PAGES_ADAPTER = TypeAdapter(tuple[tuple[_RestIssueComment, ...], ...])
_REST_REPLY_PAGES_ADAPTER = TypeAdapter(tuple[tuple[_RestReply, ...], ...])
_CHECK_SUITES_PAGES_ADAPTER = TypeAdapter(tuple[_CheckSuitesPage, ...])
_WORKFLOWS_PAGES_ADAPTER = TypeAdapter(tuple[_ActionsWorkflowsPage, ...])


class PrCheck(BaseModel):
    """Normalized status of one GitHub PR check or status context."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    name: NonBlankStr
    status: Literal["passed", "pending", "failed"]
    detail: str = ""
    required: StrictBool = True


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
    pending: bool = False
    reasons: tuple[str, ...] = ()
    checks: tuple[PrCheck, ...] = ()
    blockers: tuple[str, ...] = ()
    silent_check_suites: tuple[NonBlankStr, ...] = ()

    @property
    def eligible(self) -> bool:
        return self.ready or self.needs_update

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


def _scrubbed_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _REPO_LOCAL_GIT_ENV}


def _is_transient_cli_failure(detail: str) -> bool:
    # Git and gh report transport failures in their diagnostics, including HTTP status codes.
    if match := _HTTP_STATUS.search(detail):
        return _retry.is_transient_http(int(match[1]), rate_limited=_retry.is_rate_limit(detail))
    return (
        _retry.is_rate_limit(detail)
        or detail.lower().endswith((": eof", "\neof"))
        or detail.lower() == "eof"
        or _NETWORK_ERROR.search(detail) is not None
    )


def _run_command(
    checkout: Path,
    program: Literal["git", "gh"],
    args: tuple[str, ...],
    *,
    check: bool = True,
    external: bool,
) -> subprocess.CompletedProcess[str]:
    command = [program, "-C", str(checkout), *args] if program == "git" else [program, *args]
    # Use the operation name in errors without including request bodies or remote arguments.
    label = " ".join((program, *args[: 2 if program == "gh" and args[0] != "api" else 1]))
    timeout = _COMMAND_TIMEOUT_SECONDS
    if external:
        timeout = min(timeout, max(0.0, _retry.deadline.get() - time.monotonic()))
    env = _scrubbed_env()
    if program == "git" and args[:1] == ("rev-parse",):
        # Older Git ignores GIT_NO_LAZY_FETCH. Block transport there too.
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    try:
        proc = subprocess.run(
            command,
            cwd=str(checkout) if program == "gh" else None,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise GitHubError(f"{program} executable or working directory missing for {label}") from exc
    except subprocess.TimeoutExpired as exc:
        error = _TransientGitHubError if external else GitHubError
        raise error(f"{label} timed out in {checkout} after {timeout:g}s") from exc
    if proc.returncode:
        # A failed check can return JSON on stdout. Only stderr carries transport diagnostics.
        transient = external and _is_transient_cli_failure(proc.stderr.strip())
        if check or transient:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            error = _TransientGitHubError if transient else GitHubError
            raise error(f"{label} failed in {checkout}: {detail}")
    return proc


def run_git(checkout: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    if args and args[0] in ("fetch", "ls-remote"):
        return _retry.retry_external(
            f"git {args[0]}",
            lambda: _run_command(checkout, "git", args, check=check, external=True),
        )
    return _run_command(checkout, "git", args, check=check, external=False)


def _run_gh(
    checkout: Path,
    *args: str,
    check: bool = True,
    attempts: int = _retry.DEFAULT_ATTEMPTS,
) -> subprocess.CompletedProcess[str]:
    return _retry.retry_external(
        "gh api" if args[0] == "api" else f"gh {args[0]} {args[1]}",
        lambda: _run_command(checkout, "gh", args, check=check, external=True),
        attempts=attempts,
    )


def verify_checkout_root(checkout: Path) -> Path:
    """Verify `checkout` exists and is the top-level directory of a Git working tree."""
    resolved = checkout.resolve()
    if not resolved.is_dir():
        raise ValueError(f"Checkout directory does not exist: {resolved}")
    proc = run_git(resolved, "rev-parse", "--show-toplevel", check=False)
    if proc.returncode != 0:
        raise ValueError(f"Checkout is not a Git repository: {resolved}")
    toplevel = Path(proc.stdout.strip()).resolve()
    if toplevel != resolved:
        raise ValueError(f"Checkout {resolved} must be the Git repository root (found {toplevel})")
    return resolved


def head_sha(checkout: Path) -> str:
    return run_git(checkout, "rev-parse", "HEAD").stdout.strip()


def current_branch(checkout: Path) -> str:
    """Return the checked-out branch name from `HEAD` (`'HEAD'` when detached)."""
    proc = run_git(checkout, "symbolic-ref", "--quiet", "HEAD", check=False)
    if proc.returncode == 0:
        return proc.stdout.strip().removeprefix("refs/heads/")
    if proc.returncode == 1 and not proc.stderr.strip():
        run_git(checkout, "rev-parse", "--verify", "HEAD")
        return "HEAD"
    detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
    raise GitHubError(f"git symbolic-ref HEAD failed in {checkout}: {detail}")


def dirty_status(checkout: Path, *, strict: bool = False) -> list[str]:
    flags = ("--untracked-files=normal", "--ignore-submodules=none") if strict else ()
    return [
        line
        for line in run_git(checkout, "status", "--porcelain", *flags).stdout.splitlines()
        if line.strip()
    ]


def is_ignored(checkout: Path, rel_path: str | Path) -> bool:
    """Check Git ignore status, using the first symlink entry along `rel_path`."""
    pathspec = str(rel_path)
    path = Path(os.path.normpath(pathspec))
    if not path.anchor and path.parts[:1] != ("..",):
        prefix = Path()
        for part in path.parts:
            prefix /= part
            if (checkout / prefix).is_symlink():
                pathspec = str(prefix)
                break

    proc = run_git(checkout, "check-ignore", "-q", "--", pathspec, check=False)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
    raise GitHubError(f"git check-ignore failed for {pathspec} in {checkout}: {detail}")


def is_ancestor(checkout: Path, ancestor: str, descendant: str) -> bool:
    return (
        run_git(
            checkout, "merge-base", "--is-ancestor", ancestor, descendant, check=False
        ).returncode
        == 0
    )


class DiffStats(BaseModel):
    """Size of a Git diff."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    files: StrictInt = Field(ge=0)
    added: StrictInt = Field(ge=0)
    deleted: StrictInt = Field(ge=0)

    # A plain property: checkpoints round-trip `model_dump()` through `extra="forbid"`.
    @property
    def total(self) -> int:
        return self.added + self.deleted


def diff_stats(checkout: Path, base_sha: str, head_sha: str) -> DiffStats:
    """Return files changed and lines added/deleted in `base_sha..head_sha`."""
    out = run_git(
        checkout, "diff", "--no-renames", "--numstat", "-z", f"{base_sha}..{head_sha}"
    ).stdout
    files = added = deleted = 0
    for entry in out.split("\x00"):
        if not entry:
            continue
        files += 1
        file_added, file_deleted, _path = entry.split("\t", 2)
        # Binary files report "-" for both counts.
        if file_added != "-" and file_deleted != "-":
            added += int(file_added)
            deleted += int(file_deleted)
    return DiffStats(files=files, added=added, deleted=deleted)


def _local_commit(checkout: Path, ref: str) -> str | None:
    proc = run_git(
        checkout,
        "rev-parse",
        "--verify",
        "--end-of-options",
        f"{ref}^{{commit}}",
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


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
            sha = _local_commit(checkout, ref)
            if sha and sha not in seen:
                seen.add(sha)
                yield sha
    except GitHubError as exc:
        logger.warning("Could not resolve base for PR #%s: %s", readiness.pr_number, exc)


def has_merges(checkout: Path, base_sha: str, head_sha: str) -> bool:
    """Return whether `base_sha..head_sha` contains any merge commits."""
    return bool(
        run_git(checkout, "rev-list", "--merges", "-n1", f"{base_sha}..{head_sha}").stdout.strip()
    )


def commit_count(checkout: Path, base_sha: str, head_sha: str) -> int:
    """Return the number of commits in `base_sha..head_sha`."""
    return int(run_git(checkout, "rev-list", "--count", f"{base_sha}..{head_sha}").stdout)


def merge_base_diff_stats(checkout: Path, base_sha: str, head_sha: str) -> DiffStats:
    """Return diff stats from merge-base(`base_sha`, `head_sha`) to `head_sha`."""
    mb = run_git(checkout, "merge-base", base_sha, head_sha).stdout.strip()
    return diff_stats(checkout, mb, head_sha)


def list_commits(
    checkout: Path,
    base_sha: str,
    head_sha: str,
    *,
    exclude_refs: Collection[str] = (),
    exclude_shas: Collection[str] = (),
    limit: int = 10,
) -> tuple[int, tuple[tuple[str, str], ...]]:
    """Return `(total_count, recent_subjects)` for `base_sha..head_sha` (newest first)."""
    if not base_sha or not head_sha or base_sha == head_sha:
        return 0, ()
    rev_args = [head_sha, f"^{base_sha}", *(f"^{ref}" for ref in exclude_refs if ref)]
    proc = run_git(
        checkout,
        "log",
        "--format=%H%x00%h%x00%s",
        *rev_args,
        check=False,
    )
    if proc.returncode != 0:
        logger.warning("git log failed for %s..%s in %s", base_sha[:12], head_sha[:12], checkout)
        return 0, ()
    excluded = set(exclude_shas)
    total = 0
    recent: list[tuple[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\x00", 2)
        if len(parts) != 3:
            continue
        full_sha, short, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not full_sha or full_sha in excluded:
            continue
        total += 1
        if len(recent) < limit:
            recent.append((short or short_sha(full_sha), subject or "(no commit message)"))
    return total, tuple(recent)


_COMPARE_TIMEOUT_SECONDS = 8.0


def newer_base_commits(
    checkout: Path, head_sha: str, base_branch: str, *, limit: int = 5
) -> tuple[int, tuple[tuple[str, str], ...]]:
    """Return `(total_ahead, recent_commits)` on `base_branch` ahead of `head_sha`."""
    if not head_sha or not base_branch:
        return 0, ()
    encoded_base = quote(base_branch, safe="")
    try:
        with _retry.deadline.set(
            min(_retry.deadline.get(), time.monotonic() + _COMPARE_TIMEOUT_SECONDS)
        ):
            proc = _run_gh(
                checkout,
                "api",
                f"repos/{{owner}}/{{repo}}/compare/{head_sha}...{encoded_base}",
                check=False,
                attempts=1,
            )
    except GitHubError as exc:
        logger.warning("gh compare failed for %s...%s: %s", head_sha[:12], base_branch, exc)
        return 0, ()
    if proc.returncode != 0 or not proc.stdout.strip():
        logger.warning(
            "gh compare returned %d for %s...%s", proc.returncode, head_sha[:12], base_branch
        )
        return 0, ()
    try:
        payload = _ComparePayload.model_validate_json(proc.stdout)
    except ValidationError as exc:
        logger.warning(
            "Invalid gh compare payload for %s...%s: %s", head_sha[:12], base_branch, exc
        )
        return 0, ()
    entries: list[tuple[str, str]] = []
    for item in payload.commits:
        sha = short_sha(item.sha or "")
        lines = (item.commit.message or "").splitlines() if item.commit else []
        msg = lines[0].strip() if lines else "(no commit message)"
        if sha:
            entries.append((sha, msg or "(no commit message)"))
    ahead = payload.ahead_by
    total = ahead if ahead is not None and ahead > 0 else len(entries)
    # GitHub compare caps `commits` at 250 (oldest first); only list them when complete.
    recent = tuple(reversed(entries[-limit:])) if total <= len(entries) else ()
    return total, recent


def _require_clean_checkout(checkout: Path) -> None:
    dirty = dirty_status(checkout)
    if dirty:
        preview = ", ".join(dirty[:5])
        raise ValueError(
            f"Checkout has uncommitted changes ({len(dirty)} file(s): {preview}). "
            "Commit your changes first (never discard pre-existing changes you did not make)."
        )


def verify_commit_lineage(
    checkout: Path,
    *,
    baseline_sha: str,
    require_new_commit: bool = True,
) -> str:
    """Validate clean checkout and descendant Git lineage from `baseline_sha`."""
    try:
        _require_clean_checkout(checkout)
        head = head_sha(checkout)
        if not is_ancestor(checkout, baseline_sha, head):
            raise ValueError(
                f"Checkout HEAD {head} is not a descendant of baseline {baseline_sha}."
            )
        if require_new_commit and head == baseline_sha:
            raise ValueError(
                f"Checkout HEAD {head} equals baseline {baseline_sha}; create a commit first."
            )
        return head
    except GitHubError as exc:
        raise ValueError(str(exc)) from exc


def _require_branch(checkout: Path) -> str:
    branch = current_branch(checkout)
    if branch == "HEAD":
        raise ValueError("Checkout is in detached HEAD state; check out a branch first.")
    return branch


def _parse_model[M: BaseModel](stdout: str, model: type[M], context: str) -> M:
    try:
        return model.model_validate_json(stdout)
    except ValidationError as exc:
        raise GitHubError(f"Invalid JSON from {context}: {exc}") from exc


def _parse_json[T](stdout: str, adapter: TypeAdapter[T], context: str) -> T:
    try:
        return adapter.validate_json(stdout)
    except ValidationError as exc:
        raise GitHubError(f"Invalid JSON from {context}: {exc}") from exc


def _validate_open_branch_pr(pr: _PrView, *, branch: str, expected_pr: int | None = None) -> int:
    if expected_pr is not None and pr.number != expected_pr:
        raise ValueError(f"PR #{pr.number} does not match expected PR #{expected_pr}")
    state = pr.state or ""
    if state != "OPEN":
        raise ValueError(f"PR #{pr.number} state is {state or 'UNKNOWN'}, expected OPEN")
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
    """Verify clean checkout at `expected_head` and an open non-draft PR on GitHub at that SHA."""
    try:
        _require_clean_checkout(checkout)
        head = head_sha(checkout)
        if head != expected_head:
            raise ValueError(f"Expected HEAD {expected_head!r}, but checkout HEAD is {head!r}.")
        branch = _require_branch(checkout)
    except GitHubError as exc:
        raise ValueError(str(exc)) from exc
    try:
        pr = _view_pr(checkout, expected_pr, attempts=2)
    except GitHubError as exc:
        raise ValueError(f"Could not read pull request via gh: {exc}") from exc

    pr_number = _validate_open_branch_pr(pr, branch=branch, expected_pr=expected_pr)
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


def _fetch_objects(checkout: Path, *shas: str) -> None:
    # Fetch objects only. Linked worktrees need not contend on remote-tracking refs.
    run_git(checkout, "fetch", "--no-tags", "--no-write-fetch-head", "--refmap=", "origin", *shas)


def sync_base_updates(checkout: Path, previous: str, live: PrReadiness) -> tuple[BaseUpdate, ...]:
    """Prove a bounded chain against the GitHub target snapshot before touching HEAD."""
    head, base = live.head_sha, live.base_sha
    if previous == head:
        return ()
    if not base or not head or not live.head_branch or current_branch(checkout) != live.head_branch:
        raise BranchChangedError(
            f"Cannot verify PR #{live.pr_number} branch update from {previous} to {head}"
        )
    _fetch_objects(checkout, base, head)
    chain: list[BaseUpdate] = []
    child = head
    while child != previous:
        parents = run_git(checkout, "show", "-s", "--format=%T %P", child).stdout.split()
        if len(parents) != 3 or len(chain) >= 32:
            raise BranchChangedError(
                f"Unexpected PR history {previous}..{head}; review the new commits"
            )
        tree, first, second = parents
        if not is_ancestor(checkout, second, base) or is_ancestor(checkout, second, first):
            raise BranchChangedError(
                f"Commit {child} does not merge new history from {live.base_branch}"
            )
        merged = run_git(
            checkout, "merge-tree", "--write-tree", "--no-messages", first, second, check=False
        )
        if merged.returncode or merged.stdout.strip() != tree:
            raise BranchChangedError(
                f"Commit {child} is not an exact conflict-free merge; review required"
            )
        chain.append(BaseUpdate(previous=first, base=second, head=child))
        child = first
    _require_clean_checkout(checkout)
    local = head_sha(checkout)
    if local != head:
        if (
            not any(hop.previous == local for hop in chain)
            or current_branch(checkout) != live.head_branch
        ):
            raise BranchChangedError(
                f"Local checkout diverged from PR #{live.pr_number} at {local}"
            )
        run_git(checkout, "merge", "--ff-only", "--no-overwrite-ignore", head)
    if head_sha(checkout) != head:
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
        _run_command(
            checkout,
            "gh",
            (
                "api",
                f"repos/{{owner}}/{{repo}}/pulls/{number}/update-branch",
                "--method",
                "PUT",
                "-f",
                f"expected_head_sha={expected.head_sha}",
            ),
            external=True,
        )
    except GitHubError as exc:
        failure = exc
    # Reserve one command timeout for reconciliation after the last poll.
    limit = min(_retry.deadline.get() - _COMMAND_TIMEOUT_SECONDS, time.monotonic() + 60)
    while True:
        view = _view_pr(checkout, number)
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
            and not isinstance(failure, _TransientGitHubError)
            and (view.mergeable != "UNKNOWN" or remaining <= 0)
        ):
            raise BranchUpdateRejected(
                f"PR #{number} update failed at {live.head_sha}: {failure}"
            ) from failure
        if remaining <= 0:
            # The merge loop rechecks the head and feedback before a bounded retry.
            return live
        _retry.interruptible_sleep(min(remaining, max(0.2, poll_seconds)), check_stop)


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
    _require_clean_checkout(checkout)
    branch = _require_branch(checkout)
    if expected_pr is not None:
        pr = _view_pr(checkout, expected_pr)
    else:
        args = (
            "pr",
            "list",
            "--head",
            branch,
            "--state",
            "open",
            "--limit",
            "2",
            "--json",
            _PR_VIEW_FIELDS,
        )
        items = _parse_json(
            _run_gh(checkout, *args).stdout,
            _PR_LIST_ADAPTER,
            f"gh {' '.join(args)} in {checkout}",
        )
        if not items:
            return None
        if len(items) > 1:
            raise GitHubError(
                f"Expected at most one open PR for branch {branch!r}, found {len(items)}"
            )
        pr = items[0]

    pr_number = _validate_open_branch_pr(pr, branch=branch, expected_pr=expected_pr)
    remote_head = pr.headRefOid or ""
    if pr.isDraft:
        return None
    updates: tuple[BaseUpdate, ...] = ()
    if remote_head != expected_head:
        if is_ancestor(checkout, remote_head, expected_head):
            return None  # The local branch has unpublished commits.
        updates = sync_base_updates(checkout, expected_head, _eval_readiness(pr, expected_head))
    return ExistingPr(number=pr_number, head=remote_head, url=pr.url, updates=updates)


def _view_pr(
    checkout: Path, pr_number: int | None = None, *, attempts: int = _retry.DEFAULT_ATTEMPTS
) -> _PrView:
    args = ["pr", "view"]
    if pr_number is not None:
        args.append(str(pr_number))
    args.extend(["--json", _PR_VIEW_FIELDS])
    return _parse_model(
        _run_gh(checkout, *args, attempts=attempts).stdout,
        _PrView,
        f"gh {' '.join(args)} in {checkout}",
    )


_CHECK_DETAIL_LABELS: dict[str, str] = {
    "IN_PROGRESS": "in progress",
    "QUEUED": "queued",
    "PENDING": "pending",
    "WAITING": "waiting",
    "REQUESTED": "requested",
    "EXPECTED": "expected",
    "SUCCESS": "passed",
    "NEUTRAL": "neutral",
    "SKIPPED": "skipped",
    "FAILURE": "failed",
    "TIMED_OUT": "timed out",
    "CANCELLED": "cancelled",
    "ACTION_REQUIRED": "action required",
    "STALE": "stale",
    "ERROR": "error",
}


def _human_check_detail(raw: str) -> str:
    key = raw.strip().upper()
    return _CHECK_DETAIL_LABELS.get(key, key.lower().replace("_", " ") if key else "")


def pending_check_reason(name: str, state: str) -> str:
    return f"check {name!r} is {state}"


def _classify_check(item: _RollupItem) -> tuple[Literal["ok", "pending", "failed"], str, PrCheck]:
    """Normalize a GitHub CheckRun or StatusContext rollup entry into `(kind, reason, check)`."""
    name = (item.name or item.context or "check").strip() or "check"
    status = (item.status or "").upper()
    conclusion = (item.conclusion or "").upper()
    check_state = (item.state or "").upper()
    if status in _PENDING_STATUSES or check_state in ("PENDING", "EXPECTED"):
        raw = status or check_state
        return (
            "pending",
            pending_check_reason(name, raw),
            PrCheck(name=name, status="pending", detail=_human_check_detail(raw)),
        )
    if status:
        if status != "COMPLETED":
            return (
                "failed",
                f"check {name!r} is {status}",
                PrCheck(name=name, status="failed", detail=_human_check_detail(status)),
            )
        if conclusion not in ("SUCCESS", "NEUTRAL", "SKIPPED"):
            raw = conclusion or "MISSING"
            return (
                "failed",
                f"check {name!r} concluded {raw}",
                PrCheck(name=name, status="failed", detail=_human_check_detail(raw)),
            )
        return (
            "ok",
            "",
            PrCheck(name=name, status="passed", detail=_human_check_detail(conclusion)),
        )
    if check_state:
        if check_state != "SUCCESS":
            return (
                "failed",
                f"status {name!r} is {check_state}",
                PrCheck(name=name, status="failed", detail=_human_check_detail(check_state)),
            )
        return (
            "ok",
            "",
            PrCheck(name=name, status="passed", detail="passed"),
        )
    return (
        "failed",
        f"check {name!r} is missing status/state",
        PrCheck(name=name, status="failed", detail="missing status"),
    )


def _fetch_required_checks(checkout: Path, pr_number: int) -> tuple[_RequiredCheck, ...] | None:
    """Fetch required PR checks via `gh pr checks --required`, or None if unavailable."""
    proc = _run_gh(
        checkout,
        "pr",
        "checks",
        str(pr_number),
        "--required",
        "--json",
        _REQUIRED_CHECK_FIELDS,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return _parse_json(proc.stdout, _REQUIRED_CHECKS_ADAPTER, "gh pr checks --required") or None


def _collect_required_check_reasons(
    pr: _PrView,
    required_checks: Sequence[_RequiredCheck],
    failures: list[str],
    pending_reasons: list[str],
    checks: list[PrCheck],
) -> None:
    seen_names: set[str] = set()
    for check in required_checks:
        bucket = check.bucket.strip().lower()
        name = check.name.strip() or "check"
        seen_names.add(name)
        if bucket in ("pass", "skipping"):
            checks.append(
                PrCheck(
                    name=name,
                    status="passed",
                    detail="skipped" if bucket == "skipping" else "passed",
                )
            )
            continue
        if bucket == "pending":
            raw = check.state or "PENDING"
            checks.append(PrCheck(name=name, status="pending", detail=_human_check_detail(raw)))
            msg = pending_check_reason(name, raw)
            if msg not in pending_reasons:
                pending_reasons.append(msg)
        else:
            raw = check.state or bucket.upper()
            checks.append(PrCheck(name=name, status="failed", detail=_human_check_detail(raw)))
            failures.append(f"check {check.name!r} concluded {raw}")
    for item in pr.statusCheckRollup or ():
        kind, reason, parsed = _classify_check(item)
        if kind == "pending" and reason not in pending_reasons:
            pending_reasons.append(reason)
        if parsed.name not in seen_names:
            checks.append(parsed.model_copy(update={"required": False}))
            seen_names.add(parsed.name)


def _fetch_check_suites(checkout: Path, head: str) -> tuple[_CheckSuite, ...]:
    """Fetch commit CheckSuites via GitHub's structured REST API."""
    encoded_head = quote(head, safe="")
    endpoint = f"repos/{{owner}}/{{repo}}/commits/{encoded_head}/check-suites"
    proc = _run_gh(checkout, "api", "--paginate", "--slurp", endpoint)
    pages = _parse_json(proc.stdout, _CHECK_SUITES_PAGES_ADAPTER, f"gh api {endpoint}")
    return tuple(suite for page in pages for suite in page.check_suites)


def _has_active_workflows(checkout: Path) -> bool:
    """Return whether the repository has any active GitHub Actions workflows."""
    endpoint = "repos/{owner}/{repo}/actions/workflows"
    proc = _run_gh(checkout, "api", "--paginate", "--slurp", endpoint)
    pages = _parse_json(proc.stdout, _WORKFLOWS_PAGES_ADAPTER, f"gh api {endpoint}")
    return any(
        (wf.state or "").strip().lower() == "active" for page in pages for wf in page.workflows
    )


def _check_suite_app_name(suite: _CheckSuite) -> str:
    if suite.app is not None:
        for raw in (suite.app.name, suite.app.slug):
            if raw and (cleaned := raw.strip()):
                return cleaned
    return "unknown app"


def _open_zero_run_apps(check_suites: Sequence[_CheckSuite]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                _check_suite_app_name(suite)
                for suite in check_suites
                if (suite.status or "").strip().lower() != "completed"
                and suite.latest_check_runs_count == 0
            }
        )
    )


def _has_actions_check_suite(check_suites: Sequence[_CheckSuite]) -> bool:
    return any(
        suite.app is not None and (suite.app.slug or "").strip().lower() == _GITHUB_ACTIONS_APP_SLUG
        for suite in check_suites
    )


def _has_pending_rollup_checks(pr: _PrView) -> bool:
    if (pr.mergeable or "").strip().upper() == "UNKNOWN":
        return True
    if (pr.mergeStateStatus or "").strip().upper() == "UNKNOWN":
        return True
    for item in pr.statusCheckRollup or ():
        if (item.status or "").upper() in _PENDING_STATUSES:
            return True
        if (item.state or "").upper() in ("PENDING", "EXPECTED"):
            return True
    return False


def _collect_registration_reasons(
    *,
    merge_state: str,
    failures: Sequence[str],
    pending_reasons: list[str],
    check_suites: Sequence[_CheckSuite],
    has_active_workflows: bool,
    registration_open: bool,
) -> tuple[bool, tuple[str, ...]]:
    """Apply unified check-registration rules; return `(registering, silent_apps)`."""
    open_zero_run = _open_zero_run_apps(check_suites)
    if not registration_open:
        return False, open_zero_run
    registering = False
    if open_zero_run:
        pending_reasons.append(f"Waiting for check runs from {', '.join(open_zero_run)}")
        registering = True
    if has_active_workflows and not _has_actions_check_suite(check_suites):
        pending_reasons.append("Waiting for GitHub Actions check suite to register")
        registering = True
    if merge_state == "BLOCKED" and not failures and not pending_reasons:
        pending_reasons.append("Waiting for checks to register")
        registering = True
    return registering, ()


def _collect_check_and_merge_blockers(
    pr: _PrView,
    merge_state: str,
    failures: list[str],
    pending_reasons: list[str],
    checks: list[PrCheck],
    non_check_blockers: list[str],
    *,
    terminal_pr_issue: bool,
    check_suites: Sequence[_CheckSuite],
    has_active_workflows: bool,
    registration_open: bool,
) -> tuple[bool, tuple[str, ...]]:
    buckets: dict[Literal["pending", "failed"], list[str]] = {
        "pending": pending_reasons,
        "failed": failures,
    }
    failed_check_found = False
    for item in pr.statusCheckRollup or ():
        kind, reason, parsed = _classify_check(item)
        checks.append(parsed)
        if kind != "ok":
            buckets[kind].append(reason)
            if kind == "failed":
                failed_check_found = True

    registering, silent_apps = (
        (False, ())
        if terminal_pr_issue
        else _collect_registration_reasons(
            merge_state=merge_state,
            failures=failures,
            pending_reasons=pending_reasons,
            check_suites=check_suites,
            has_active_workflows=has_active_workflows,
            registration_open=registration_open,
        )
    )
    has_pending_checks = bool(pending_reasons)
    if has_pending_checks and merge_state in _PENDING_MERGE_STATES:
        # Pending checks or active registration already explain UNSTABLE/BLOCKED/UNKNOWN.
        return registering, silent_apps
    if merge_state == "UNKNOWN":
        pending_reasons.append(f"PR #{pr.number} mergeStateStatus is {merge_state}")
    elif merge_state not in ("CLEAN", "HAS_HOOKS", "BEHIND"):
        msg = f"PR #{pr.number} mergeStateStatus is {merge_state or 'MISSING'}"
        failures.append(msg)
        # Keep real branch-protection/merge blockers (like BLOCKED or DIRTY) visible,
        # while omitting redundant UNSTABLE when a failed check already explains it.
        if not (merge_state == "UNSTABLE" and failed_check_found):
            non_check_blockers.append(msg)
    return registering, silent_apps


def _eval_readiness_detail(
    pr: _PrView,
    head: str,
    *,
    required_checks: Sequence[_RequiredCheck] | None = None,
    check_suites: Sequence[_CheckSuite] = (),
    has_active_workflows: bool = False,
    registration_open: bool = False,
) -> tuple[PrReadiness, bool]:
    pr_head = pr.headRefOid or ""
    state = pr.state or ""
    merge_state = (pr.mergeStateStatus or "").strip().upper()

    failures: list[str] = []
    pending_reasons: list[str] = []
    checks: list[PrCheck] = []
    non_check_blockers: list[str] = []
    terminal_pr_issue = state != "OPEN" or bool(pr.isDraft) or pr_head != head
    if state != "OPEN":
        msg = f"PR #{pr.number} state is {state or 'UNKNOWN'}, expected OPEN"
        failures.append(msg)
        non_check_blockers.append(msg)
    if pr.isDraft:
        msg = f"PR #{pr.number} is still a draft"
        failures.append(msg)
        non_check_blockers.append(msg)
    if pr_head != head:
        msg = f"PR #{pr.number} head {pr_head!r} does not match expected {head!r}"
        failures.append(msg)
        non_check_blockers.append(msg)

    if pr.reviewDecision == "CHANGES_REQUESTED":
        msg = "Changes requested by reviewers"
        failures.append(msg)
        non_check_blockers.append(msg)
    elif pr.reviewDecision == "REVIEW_REQUIRED":
        msg = "Review approval required"
        failures.append(msg)
        non_check_blockers.append(msg)
    if pr.mergeable == "CONFLICTING":
        msg = "Merge conflicts must be resolved"
        failures.append(msg)
        non_check_blockers.append(msg)
    elif pr.mergeable == "UNKNOWN":
        pending_reasons.append(f"PR #{pr.number} mergeability pending")
    if required_checks is not None:
        _collect_required_check_reasons(pr, required_checks, failures, pending_reasons, checks)
        registering = False
        silent_apps = () if terminal_pr_issue else _open_zero_run_apps(check_suites)
    else:
        registering, silent_apps = _collect_check_and_merge_blockers(
            pr,
            merge_state,
            failures,
            pending_reasons,
            checks,
            non_check_blockers,
            terminal_pr_issue=terminal_pr_issue,
            check_suites=check_suites,
            has_active_workflows=has_active_workflows,
            registration_open=registration_open,
        )
    behind = merge_state == "BEHIND" and not failures and not pending_reasons
    reasons = tuple(failures + pending_reasons)
    return (
        PrReadiness(
            pr_number=pr.number,
            title=(pr.title or "").strip(),
            url=pr.url,
            head_sha=pr_head,
            head_branch=pr.headRefName or "",
            base_branch=pr.baseRefName,
            ready=not reasons and not behind,
            needs_update=behind,
            base_sha=pr.baseRefOid or "",
            pending=bool(pending_reasons) and not terminal_pr_issue,
            reasons=reasons,
            checks=tuple(checks),
            blockers=tuple(non_check_blockers),
            silent_check_suites=silent_apps,
        ),
        registering,
    )


def _eval_readiness(
    pr: _PrView,
    head: str,
    *,
    required_checks: Sequence[_RequiredCheck] | None = None,
) -> PrReadiness:
    return _eval_readiness_detail(pr, head, required_checks=required_checks)[0]


def _eval_pr_readiness_detail(
    checkout: Path,
    pr: _PrView,
    head: str,
    *,
    registration_open: bool = False,
    include_check_suites: bool = False,
    active_workflows: Callable[[], bool] | None = None,
) -> tuple[PrReadiness, bool]:
    """Evaluate PR readiness, allowing `UNSTABLE` when every required check passes."""
    pr_head = pr.headRefOid or ""
    terminal_pr_issue = (pr.state or "") != "OPEN" or bool(pr.isDraft) or pr_head != head
    check_suites: tuple[_CheckSuite, ...] = ()
    if not terminal_pr_issue and (
        registration_open or (include_check_suites and not _has_pending_rollup_checks(pr))
    ):
        check_suites = _fetch_check_suites(checkout, head)
    has_active_workflows = False
    if not terminal_pr_issue and registration_open and not _has_actions_check_suite(check_suites):
        has_active_workflows = (
            active_workflows() if active_workflows is not None else _has_active_workflows(checkout)
        )
    readiness, registering = _eval_readiness_detail(
        pr,
        head,
        check_suites=check_suites,
        has_active_workflows=has_active_workflows,
        registration_open=registration_open,
    )
    if pr.state == "OPEN" and readiness.base_sha:
        try:
            if not _local_commit(checkout, readiness.base_sha):
                with _retry.attempt_limit.set(1):
                    _fetch_objects(checkout, readiness.base_sha)
        except GitHubError as exc:
            logger.warning("Could not prefetch diff base for PR #%s: %s", pr.number, exc)
    merge_state = (pr.mergeStateStatus or "").strip().upper()
    if (
        not readiness.ready
        and not readiness.pending
        and merge_state in ("UNSTABLE", "BEHIND")
        and not readiness.needs_update
        and not terminal_pr_issue
    ):
        required_checks = _fetch_required_checks(checkout, pr.number)
        if required_checks is not None:
            return _eval_readiness_detail(
                pr, head, required_checks=required_checks, check_suites=check_suites
            )
    return readiness, registering


def _eval_pr_readiness(checkout: Path, pr: _PrView, head: str) -> PrReadiness:
    return _eval_pr_readiness_detail(checkout, pr, head)[0]


def _is_idle_pending_status(pr: _PrView, readiness: PrReadiness, *, registering: bool) -> bool:
    """Return True when only StatusContext entry(s) remain pending and no CheckRun is active."""
    if registering or not readiness.pending:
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
    sig = (readiness.head_sha, readiness.reasons, readiness.checks)
    if sig != prev_sig or prev_end is None:
        return sig, now + _IDLE_PENDING_STATUS_SECONDS, False
    return sig, prev_end, now >= prev_end


def _registration_remaining(
    head_seen_at: datetime | None, registration_timeout_seconds: float
) -> float:
    if registration_timeout_seconds <= 0:
        return 0.0
    if head_seen_at is None:
        return registration_timeout_seconds
    age = max(0.0, utc_now().timestamp() - head_seen_at.timestamp())
    return max(0.0, registration_timeout_seconds - age)


def _log_silent_check_suites(readiness: PrReadiness) -> None:
    if not readiness.pending and readiness.silent_check_suites:
        logger.warning(
            "PR #%s check registration timed out for %s; check suite(s) reported no runs: %s",
            readiness.pr_number,
            short_sha(readiness.head_sha),
            ", ".join(readiness.silent_check_suites),
        )


def _poll_readiness(
    checkout: Path,
    head: str,
    pr_number: int | None = None,
    *,
    expected_base: str | None = None,
    registration_open: bool = False,
    include_check_suites: bool = False,
    active_workflows: Callable[[], bool] | None = None,
) -> tuple[PrReadiness, bool, bool]:
    view = _view_pr(checkout, pr_number)
    require_pr_base(view.number, view.baseRefName, expected_base)
    readiness, registering = _eval_pr_readiness_detail(
        checkout,
        view,
        head,
        registration_open=registration_open,
        include_check_suites=include_check_suites,
        active_workflows=active_workflows,
    )
    idle_pending = _is_idle_pending_status(view, readiness, registering=registering)
    return readiness, idle_pending, registering


def pr_readiness(
    checkout: Path,
    head: str,
    pr_number: int | None = None,
    *,
    expected_base: str | None = None,
    head_seen_at: datetime | None = None,
    include_check_suites: bool = False,
    registration_timeout_seconds: float = _CHECK_REGISTRATION_SECONDS,
) -> PrReadiness:
    """Inspect PR state, head SHA, mergeability, and checks via `gh pr view`."""
    registration_open = (
        head_seen_at is not None
        and _registration_remaining(head_seen_at, registration_timeout_seconds) > 0
    )
    return _poll_readiness(
        checkout,
        head,
        pr_number=pr_number,
        expected_base=expected_base,
        registration_open=registration_open,
        include_check_suites=include_check_suites or registration_open,
    )[0]


def _next_poll_delay(
    *,
    now: float,
    poll_seconds: float,
    deadline: float,
    registration_end: float,
    registering: bool,
    idle_end: float | None,
) -> float:
    candidates = [deadline]
    if registering and now < registration_end:
        candidates.append(registration_end)
    if idle_end is not None:
        candidates.append(idle_end)
    return min(max(0.0, poll_seconds), max(0.0, min(candidates) - now))


def wait_for_readiness(
    checkout: Path,
    *,
    head: str,
    pr_number: int | None = None,
    poll_seconds: float,
    timeout_seconds: float,
    check_stop: Callable[[], None] | None = None,
    expected_base: str | None = None,
    head_seen_at: datetime | None = None,
    registration_timeout_seconds: float = _CHECK_REGISTRATION_SECONDS,
) -> PrReadiness:
    """Poll PR readiness while checks or mergeability are pending, up to timeout."""
    active_workflows_cache: bool | None = None

    def _cached_active_workflows() -> bool:
        nonlocal active_workflows_cache
        if active_workflows_cache is None:
            active_workflows_cache = _has_active_workflows(checkout)
        return active_workflows_cache

    remaining_reg = _registration_remaining(head_seen_at, registration_timeout_seconds)
    if timeout_seconds <= 0:
        with _retry.stop_check.set(check_stop), _retry.attempt_limit.set(1):
            readiness, _idle, _reg = _poll_readiness(
                checkout,
                head,
                pr_number=pr_number,
                expected_base=expected_base,
                registration_open=remaining_reg > 0,
                include_check_suites=True,
                active_workflows=_cached_active_workflows,
            )
            _log_silent_check_suites(readiness)
            return readiness
    now = time.monotonic()
    deadline = min(_retry.deadline.get(), now + timeout_seconds)
    registration_end = now + remaining_reg
    with _retry.stop_check.set(check_stop), _retry.deadline.set(deadline):
        readiness, idle_pending, registering = _poll_readiness(
            checkout,
            head,
            pr_number=pr_number,
            expected_base=expected_base,
            registration_open=now < registration_end,
            include_check_suites=True,
            active_workflows=_cached_active_workflows,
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
            delay = _next_poll_delay(
                now=now,
                poll_seconds=poll_seconds,
                deadline=deadline,
                registration_end=registration_end,
                registering=registering,
                idle_end=idle_end,
            )
            _retry.interruptible_sleep(delay, check_stop)
            now = time.monotonic()
            if now >= deadline:
                break
            try:
                readiness, idle_pending, registering = _poll_readiness(
                    checkout,
                    head,
                    pr_number=pr_number,
                    expected_base=expected_base,
                    registration_open=now < registration_end,
                    include_check_suites=True,
                    active_workflows=_cached_active_workflows,
                )
            except _TransientGitHubError:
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
        _log_silent_check_suites(readiness)
        return readiness


def _fetch_rest_pages[T](
    checkout: Path, endpoint: str, adapter: TypeAdapter[tuple[tuple[T, ...], ...]]
) -> list[T]:
    """Fetch and flatten paginated GitHub REST JSON array pages."""
    proc = _run_gh(checkout, "api", "--paginate", "--slurp", endpoint)
    pages = _parse_json(proc.stdout, adapter, f"gh api {endpoint}")
    return [item for page in pages for item in page]


def _actor_login(actor: _Actor | None) -> str:
    """Extract a GitHub login from a user/author object, defaulting to 'unknown'."""
    login = (actor.login or "").strip() if actor else ""
    return login or "unknown"


def _parse_review_thread(node: _ReviewThread, excluded_ids: set[int]) -> PrComment | None:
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


def _parse_review_threads(pages: Sequence[_GraphQlPage], excluded_ids: set[int]) -> list[PrComment]:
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


def _parse_reviews(raw: Sequence[_RestReview]) -> list[PrComment]:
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
    raw: Sequence[_RestIssueComment], excluded_ids: set[int]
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
    graphql_proc = _run_gh(
        checkout,
        "api",
        "--paginate",
        "--slurp",
        "graphql",
        "-F",
        "owner={owner}",
        "-F",
        "repo={repo}",
        "-F",
        f"pr={pr_number}",
        "-f",
        f"query={_PR_THREADS_QUERY}",
    )
    graphql_pages = _parse_json(graphql_proc.stdout, _GRAPHQL_PAGES_ADAPTER, "gh api graphql")
    threads = _parse_review_threads(graphql_pages, set(excluded_reply_ids.get("thread", ())))
    reviews = _parse_reviews(
        _fetch_rest_pages(
            checkout,
            f"repos/{{owner}}/{{repo}}/pulls/{pr_number}/reviews",
            _REST_REVIEW_PAGES_ADAPTER,
        )
    )
    issue_comments = _parse_issue_comments(
        _fetch_rest_pages(
            checkout,
            f"repos/{{owner}}/{{repo}}/issues/{pr_number}/comments",
            _REST_COMMENT_PAGES_ADAPTER,
        ),
        set(excluded_reply_ids.get("comment", ())),
    )
    return tuple(sorted([*threads, *reviews, *issue_comments], key=lambda c: (c.kind, c.github_id)))


def post_pr_comment_reply(checkout: Path, pr_number: int, comment: PrComment, body: str) -> int:
    """Post a reply or recover its ID after an uncertain write or interrupted step."""
    is_thread = comment.kind == "thread"
    parent_id = comment.github_id if is_thread else None
    stream = "pulls" if is_thread else "issues"
    comments_endpoint = f"repos/{{owner}}/{{repo}}/{stream}/{pr_number}/comments"
    endpoint = f"{comments_endpoint}/{parent_id}/replies" if is_thread else comments_endpoint
    # Identify this exact job and feedback version even after a pause before the checkpoint.
    job = _retry.current_job.get()
    key = f"{job.job_id if job is not None else uuid4()}:{comment.id}:{comment.version}"
    marker = f"<!-- castle-steward-reply:{hashlib.sha256(key.encode()).hexdigest()} -->"

    def find_reply() -> int | None:
        login = None
        for reply in _fetch_rest_pages(checkout, comments_endpoint, _REST_REPLY_PAGES_ADAPTER):
            author = reply.user.login if reply.user is not None else None
            if (
                author
                and reply.in_reply_to_id == parent_id
                and (reply.body or "").rstrip().endswith(marker)
            ):
                if login is None:
                    viewer = _parse_model(
                        _run_gh(checkout, "api", "user").stdout, _Actor, "gh api user"
                    )
                    if not viewer.login:
                        raise GitHubError("Could not identify the authenticated GitHub user")
                    login = viewer.login.casefold()
                if author.casefold() == login:
                    return reply.id
        return None

    def post_reply() -> int:
        args = ("api", endpoint, "-f", f"body={body}\n\n{marker}")
        proc = _run_command(checkout, "gh", args, external=True)
        return _parse_model(proc.stdout, _ReplyPayload, f"gh api {endpoint} in {checkout}").id

    if (reply_id := find_reply()) is not None:
        return reply_id
    return _retry.retry_external(f"post PR #{pr_number} reply", post_reply, reconcile=find_reply)


type MergeOutcome = MergeResult | PrReadiness | tuple[PrComment, ...]


def merge_readiness(checkout: Path, expected: PrReadiness) -> MergeResult | PrReadiness:
    """Recognize a merge that already succeeded, including after a lost response."""
    pr, head = expected.pr_number, expected.head_sha
    view = _view_pr(checkout, pr)
    live = _eval_pr_readiness(checkout, view, head)
    expected.require_same_pr(live)
    if view.state == "MERGED" and live.head_sha == head:
        return MergeResult(
            status="merged", pr_number=pr, head_sha=head, merge_commit_sha=view.merge_commit_sha
        )
    return live


def _resolve_merge_method(checkout: Path, preferred: MergeMethodPreference) -> MergeMethod:
    """Resolve `"auto"` to the first repository-allowed merge method, or return an explicit one."""
    if preferred != "auto":
        return preferred
    args = ("repo", "view", "--json", _REPO_MERGE_FIELDS)
    methods = _parse_model(
        _run_gh(checkout, *args).stdout,
        _RepoMergeMethods,
        f"gh {' '.join(args)} in {checkout}",
    )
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
    _require_clean_checkout(checkout)
    head = expected.head_sha
    if head_sha(checkout) != head or current_branch(checkout) != expected.head_branch:
        raise GitHubError(f"Local branch no longer matches PR #{expected.pr_number} at {head}")


def merge_pr_exact_head(
    checkout: Path,
    *,
    expected: PrReadiness,
    merge_method: MergeMethodPreference = "auto",
    expected_comment_keys: frozenset[tuple[str, str]],
    excluded_reply_ids: Mapping[PrCommentKind, Collection[int]],
) -> MergeOutcome:
    """Return the merge, the blocking readiness snapshot, or changed feedback."""

    pr, head = expected.pr_number, expected.head_sha

    def check_inputs() -> MergeOutcome | None:
        live = merge_readiness(checkout, expected)
        if isinstance(live, MergeResult):
            return live
        # A merge and an automatic branch update both require unchanged feedback.
        if live.eligible:
            comments = fetch_pr_comments(checkout, pr, excluded_reply_ids=excluded_reply_ids)
            if not expected_comment_keys.issuperset(feedback_keys(comments)):
                return comments
        return None if live.ready else live

    if (result := check_inputs()) is not None:
        return result
    resolved_method = _resolve_merge_method(checkout, merge_method)
    args = ("pr", "merge", str(pr), f"--{resolved_method}", "--match-head-commit", head)

    def merge() -> MergeOutcome:
        _require_local_head(checkout, expected)
        # The head guard alone cannot detect a retarget during feedback or method lookup.
        live = merge_readiness(checkout, expected)
        if isinstance(live, MergeResult) or not live.ready:
            return live
        proc = _run_command(checkout, "gh", args, check=False, external=True)
        if proc.returncode:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            rejection = GitHubError(f"gh pr merge #{pr} failed in {checkout}: {detail}")
            # A concurrent change can explain the rejection. An unsuccessful lookup
            # leaves the rejection in effect, even if the lookup failed transiently.
            try:
                with _retry.attempt_limit.set(1):
                    result = check_inputs()
            except GitHubError as exc:
                raise rejection from exc
            if result is not None:
                return result
            raise rejection
        return MergeResult(status="merged", pr_number=pr, head_sha=head)

    return _retry.retry_external(f"merge PR #{pr}", merge, reconcile=check_inputs)


def verify_pr_merged(checkout: Path, pr: int, head: str) -> tuple[MergeResult, DiffStats, int]:
    """Verify the merged PR's exact head and return GitHub's PR diff and commit count."""
    endpoint = f"repos/{{owner}}/{{repo}}/pulls/{pr}"
    pr_details = _parse_model(
        _run_gh(checkout, "api", endpoint).stdout,
        _PullRequestMergeDetails,
        f"gh api {endpoint} in {checkout}",
    )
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
    pr_view = _view_pr(checkout, pr)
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
