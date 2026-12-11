"""Git lineage verification (`git -C`) and `gh` CLI PR readiness/merge/cleanup."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import subprocess
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

from castle_steward_engine import JobStateError, NonBlankStr

MergeMethod = Literal["squash", "merge", "rebase"]
MergeMethodPreference = Literal["auto", "squash", "merge", "rebase"]
PrCommentKind = Literal["thread", "review", "comment"]
_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]
SHORT_SHA_LENGTH = 12
WORKTREES_REL_DIR = Path(".agent-layer/worktrees")
_DEFAULT_BRANCH_FALLBACKS = ("main", "master")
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
_STOP_CHECK_INTERVAL = 0.2
# Bounded timeouts so hung git/gh calls fail loudly instead of pinning daemon workers.
_GIT_COMMAND_TIMEOUT_SECONDS = 60.0
_GH_COMMAND_TIMEOUT_SECONDS = 60.0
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


class GitHubError(RuntimeError):
    """Raised when a git or `gh` CLI operation fails unexpectedly."""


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
    url: str | None = None
    state: str | None = None
    isDraft: StrictBool
    mergeStateStatus: str | None = None
    headRefOid: str | None = None
    headRefName: str | None = None
    baseRefName: str | None = None
    statusCheckRollup: tuple[_RollupItem, ...] | None = None
    mergeCommit: _CommitRef | None = None

    @property
    def merge_commit_sha(self) -> str | None:
        oid = (self.mergeCommit.oid or "").strip() if self.mergeCommit else ""
        return oid or None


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


class _RepoMergeMethods(_WireModel):
    squashMergeAllowed: StrictBool
    mergeCommitAllowed: StrictBool
    rebaseMergeAllowed: StrictBool


_PR_VIEW_FIELDS = ",".join(_PrView.model_fields)
_REQUIRED_CHECK_FIELDS = ",".join(_RequiredCheck.model_fields)
_REPO_MERGE_FIELDS = ",".join(_RepoMergeMethods.model_fields)
_PR_LIST_ADAPTER = TypeAdapter(tuple[_PrView, ...])
_REQUIRED_CHECKS_ADAPTER = TypeAdapter(tuple[_RequiredCheck, ...])
_GRAPHQL_PAGES_ADAPTER = TypeAdapter(tuple[_GraphQlPage, ...])
_REST_REVIEW_PAGES_ADAPTER = TypeAdapter(tuple[tuple[_RestReview, ...], ...])
_REST_COMMENT_PAGES_ADAPTER = TypeAdapter(tuple[tuple[_RestIssueComment, ...], ...])


class PrReadiness(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    pr_number: StrictInt = Field(gt=0)
    title: str = ""
    url: str
    head_sha: str
    head_branch: str
    base_branch: str
    ready: bool
    pending: bool = False
    reasons: tuple[str, ...] = ()


class MergeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    status: Literal["merged", "readiness_changed"]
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


def _scrubbed_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _REPO_LOCAL_GIT_ENV}


def run_git(checkout: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(checkout), *args],
            env=_scrubbed_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_COMMAND_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise GitHubError(f"git executable not found while running `git {' '.join(args)}`") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitHubError(
            f"git {' '.join(args)} timed out in {checkout} after "
            f"{_GIT_COMMAND_TIMEOUT_SECONDS:.0f}s"
        ) from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise GitHubError(f"git {' '.join(args)} failed in {checkout}: {detail}")
    return proc


def _run_gh(checkout: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            ["gh", *args],
            cwd=str(checkout),
            env=_scrubbed_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=_GH_COMMAND_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise GitHubError(f"gh executable not found while running `gh {' '.join(args)}`") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitHubError(
            f"gh {' '.join(args)} timed out in {checkout} after {_GH_COMMAND_TIMEOUT_SECONDS:.0f}s"
        ) from exc
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise GitHubError(f"gh {' '.join(args)} failed in {checkout}: {detail}")
    return proc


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


def dirty_status(checkout: Path) -> list[str]:
    return [
        line
        for line in run_git(checkout, "status", "--porcelain").stdout.splitlines()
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


def commit_count(checkout: Path, base_sha: str, head_sha: str) -> int:
    """Return the number of commits in `base_sha..head_sha`."""
    return int(run_git(checkout, "rev-list", "--count", f"{base_sha}..{head_sha}").stdout)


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
    enforce_safe_worktree: bool = False,
) -> str:
    """Validate clean checkout and descendant Git lineage from `baseline_sha`."""
    try:
        if enforce_safe_worktree:
            require_safe_worktree(checkout)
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


def _git_dirs(checkout: Path) -> tuple[Path, Path]:
    git_dir, common_dir = run_git(
        checkout, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"
    ).stdout.splitlines()
    return Path(git_dir).resolve(), Path(common_dir).resolve()


def is_linked_worktree(checkout: Path) -> bool:
    """Return True iff `checkout` is a linked Git worktree (not the primary checkout)."""
    git_dir, common_dir = _git_dirs(checkout)
    return git_dir != common_dir


def primary_repo_root(checkout: Path) -> Path:
    """Return the primary (main) repository root for `checkout` or a linked worktree."""
    git_dir, common_dir = _git_dirs(checkout)
    if git_dir == common_dir:
        return checkout.resolve()
    stanzas = run_git(checkout, "worktree", "list", "--porcelain").stdout.split("\n\n")
    for stanza in stanzas:
        lines = [line for line in stanza.splitlines() if line]
        if lines and lines[0].startswith("worktree ") and "bare" not in lines:
            return Path(lines[0].removeprefix("worktree ")).resolve()
    if common_dir.name == ".git":
        return common_dir.parent.resolve()
    raise GitHubError(f"Could not locate primary repository root for linked worktree {checkout}")


def _remote_origin_head_branch(checkout: Path, *, check: bool = True) -> str | None:
    if run_git(checkout, "remote", "get-url", "origin", check=False).returncode != 0:
        return None
    proc = run_git(checkout, "ls-remote", "--symref", "origin", "HEAD", check=check)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
            return line.removeprefix("ref: refs/heads/").removesuffix("\tHEAD")
    return None


def origin_head_branch(
    checkout: Path, *, allow_remote: bool = True, check_remote: bool = True
) -> str | None:
    """Return `origin/HEAD`'s target branch from local ref or remote `HEAD` when absent."""
    proc = run_git(checkout, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD", check=False)
    if proc.returncode == 0 and (ref := proc.stdout.strip()).startswith("refs/remotes/origin/"):
        return ref.removeprefix("refs/remotes/origin/")
    if not allow_remote:
        return None
    return _remote_origin_head_branch(checkout, check=check_remote)


def default_branch_names(
    checkout: Path, *, allow_remote: bool = True, check_remote: bool = True
) -> frozenset[str]:
    """Return protected default branch names (`main`, `master`, and `origin/HEAD`'s target)."""
    origin_head = origin_head_branch(checkout, allow_remote=allow_remote, check_remote=check_remote)
    return frozenset((*_DEFAULT_BRANCH_FALLBACKS, *((origin_head,) if origin_head else ())))


def is_default_branch(
    checkout: Path,
    branch: str | None = None,
    *,
    allow_remote: bool = True,
    check_remote: bool = True,
) -> bool:
    """Return True iff `branch` (or current HEAD branch) is a protected default branch."""
    name = current_branch(checkout) if branch is None else branch
    if name in _DEFAULT_BRANCH_FALLBACKS:
        return True
    origin_head = origin_head_branch(checkout, allow_remote=allow_remote, check_remote=check_remote)
    return origin_head is not None and name == origin_head


def is_reusable_feature_worktree(checkout: Path) -> bool:
    """Return True iff `checkout` is an existing linked Git worktree on a non-default branch."""
    resolved = checkout.resolve()
    if not resolved.is_dir():
        return False
    top = run_git(resolved, "rev-parse", "--show-toplevel", check=False)
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != resolved:
        return False
    if not is_linked_worktree(resolved):
        return False
    branch = current_branch(resolved)
    return branch != "HEAD" and not is_default_branch(resolved, branch, check_remote=False)


def should_create_worktree(checkout: Path) -> bool:
    """Return True if `checkout` needs a fresh linked worktree, False if reusable as-is."""
    if not is_linked_worktree(checkout):
        return True
    branch = current_branch(checkout)
    if branch == "HEAD":
        raise ValueError(
            f"Linked worktree {checkout} is in detached HEAD state; "
            "check out a feature branch or pass the repository root to create a new worktree."
        )
    return is_default_branch(checkout, branch)


def require_safe_worktree(checkout: Path) -> str:
    """Refuse mutating work on the primary checkout, detached HEAD, or a default branch."""
    verified = verify_checkout_root(checkout)
    if not is_linked_worktree(verified):
        raise ValueError(
            f"Refusing to run mutating work in primary repository checkout {verified}; "
            "use a linked Git worktree on a non-default branch."
        )
    branch = _require_branch(verified)
    if is_default_branch(verified, branch):
        raise ValueError(
            f"Refusing to run mutating work on default branch {branch!r} in {verified}; "
            "use a linked Git worktree on a non-default branch."
        )
    return branch


def require_safe_cleanup_worktree(
    checkout: Path, *, merged_head_sha: str, allow_detached: bool
) -> None:
    """Validate linked checkout for cleanup, permitting detached HEAD at `merged_head_sha`."""
    verified = verify_checkout_root(checkout)
    if not is_linked_worktree(verified):
        raise ValueError(
            f"Refusing to run cleanup in primary repository checkout {verified}; "
            "use a linked Git worktree on a non-default branch."
        )
    branch = current_branch(verified)
    if branch == "HEAD":
        if allow_detached and head_sha(verified) == merged_head_sha:
            return
        raise ValueError("Checkout is in detached HEAD state; check out a branch first.")
    if is_default_branch(verified, branch):
        raise ValueError(
            f"Refusing to run cleanup on default branch {branch!r} in {verified}; "
            "use a linked Git worktree on a non-default branch."
        )


def worktree_dir_name(branch_name: str) -> str:
    """Deterministically derive the linked worktree directory name from `branch_name`."""
    return branch_name.replace("/", "-")


def _ref_exists(repo: Path, ref: str) -> bool:
    return run_git(repo, "show-ref", "--verify", "--quiet", ref, check=False).returncode == 0


def _origin_branch_exists(repo: Path, branch: str) -> bool:
    proc = run_git(
        repo, "ls-remote", "--exit-code", "--heads", "origin", f"refs/heads/{branch}", check=False
    )
    if proc.returncode == 0:
        return True
    if proc.returncode == 2:
        return False
    detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
    raise GitHubError(f"git ls-remote origin failed in {repo}: {detail}")


def _resolve_origin_default_branch(repo: Path) -> str:
    if run_git(repo, "remote", "get-url", "origin", check=False).returncode != 0:
        raise GitHubError(
            f"Repository {repo} has no 'origin' remote; "
            "cannot fetch default branch to create a linked worktree."
        )
    if (head := origin_head_branch(repo)) is not None:
        return head
    for candidate in _DEFAULT_BRANCH_FALLBACKS:
        if _ref_exists(repo, f"refs/remotes/origin/{candidate}") or _ref_exists(
            repo, f"refs/heads/{candidate}"
        ):
            return candidate
    raise GitHubError(f"Could not determine default branch for origin in {repo}")


@contextlib.contextmanager
def _repo_worktree_lock(
    common_dir: Path, *, check_stop: Callable[[], None] | None = None
) -> Iterator[None]:
    """Serialize per-repository fetch and worktree creation via advisory flock on `common_dir`."""
    fd = os.open(str(common_dir), os.O_RDONLY)
    try:
        while True:
            if check_stop is not None:
                check_stop()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _candidate_collides(repo_root: Path, branch: str, path: Path) -> bool:
    return (
        path.exists()
        or path.is_symlink()
        or _ref_exists(repo_root, f"refs/heads/{branch}")
        or _ref_exists(repo_root, f"refs/remotes/origin/{branch}")
        or _origin_branch_exists(repo_root, branch)
    )


def create_linked_worktree(
    checkout: Path,
    *,
    branch_name: str,
    job_id: UUID,
    claim_path: Callable[[Path], None] | None = None,
    check_stop: Callable[[], None] | None = None,
) -> Path:
    """Fetch `origin/<default-branch>` and create a clean linked worktree with collision guard."""
    repo_root = primary_repo_root(checkout)
    _, common_dir = _git_dirs(repo_root)
    with _repo_worktree_lock(common_dir, check_stop=check_stop):
        default_branch = _resolve_origin_default_branch(repo_root)
        remote_ref = f"refs/remotes/origin/{default_branch}"
        run_git(repo_root, "fetch", "origin", f"+refs/heads/{default_branch}:{remote_ref}")

        job8 = job_id.hex[:8]
        base_dir = worktree_dir_name(branch_name)
        worktrees_root = repo_root / WORKTREES_REL_DIR
        candidates = (
            (branch_name, worktrees_root / base_dir),
            (f"{branch_name}-{job8}", worktrees_root / f"{base_dir}-{job8}"),
        )
        for idx, (cand_branch, cand_path) in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            if _candidate_collides(repo_root, cand_branch, cand_path):
                if has_next:
                    continue
                raise GitHubError(
                    f"Cannot create worktree: branch {cand_branch!r} or directory {cand_path} "
                    "already exists"
                )
            if claim_path is not None:
                try:
                    claim_path(cand_path)
                except JobStateError:
                    if has_next:
                        continue
                    raise
            worktrees_root.mkdir(parents=True, exist_ok=True)
            proc = run_git(
                repo_root,
                "worktree",
                "add",
                "--no-track",
                "-b",
                cand_branch,
                str(cand_path),
                remote_ref,
                check=False,
            )
            if proc.returncode == 0:
                return cand_path.resolve()
            if has_next and (
                cand_path.exists()
                or cand_path.is_symlink()
                or _ref_exists(repo_root, f"refs/heads/{cand_branch}")
            ):
                continue
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise GitHubError(f"git worktree add failed in {repo_root}: {detail}")
        raise AssertionError("unreachable")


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


def verify_shipped_pr(
    checkout: Path,
    *,
    expected_head: str,
    expected_pr: int | None = None,
) -> tuple[int, str]:
    """Verify clean checkout at `expected_head` and an open non-draft PR on GitHub at that SHA."""
    try:
        branch = require_safe_worktree(checkout)
        _require_clean_checkout(checkout)
        head = head_sha(checkout)
        if head != expected_head:
            raise ValueError(f"Expected HEAD {expected_head!r}, but checkout HEAD is {head!r}.")
    except GitHubError as exc:
        raise ValueError(str(exc)) from exc
    try:
        pr = _view_pr(checkout, expected_pr)
    except GitHubError as exc:
        raise ValueError(f"Could not read pull request via gh: {exc}") from exc

    pr_number = _validate_open_branch_pr(pr, branch=branch, expected_pr=expected_pr)
    if pr.isDraft:
        raise ValueError(f"PR #{pr_number} is still a draft; mark it ready for review")

    remote_head = pr.headRefOid or ""
    if remote_head != expected_head:
        raise ValueError(
            f"PR #{pr_number} head {remote_head!r} does not match expected commit "
            f"{expected_head!r}; push {expected_head} to the PR branch"
        )
    return pr_number, remote_head


def probe_ship_pr(
    checkout: Path,
    *,
    expected_head: str,
    expected_pr: int | None = None,
) -> tuple[int, str] | None:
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
    if pr.isDraft or remote_head != expected_head:
        return None
    return pr_number, remote_head


def _view_pr(checkout: Path, pr_number: int | None = None) -> _PrView:
    args = ["pr", "view"]
    if pr_number is not None:
        args.append(str(pr_number))
    args.extend(["--json", _PR_VIEW_FIELDS])
    return _parse_model(
        _run_gh(checkout, *args).stdout,
        _PrView,
        f"gh {' '.join(args)} in {checkout}",
    )


def _classify_rollup_item(item: _RollupItem) -> tuple[Literal["ok", "pending", "failed"], str]:
    """Normalize a GitHub CheckRun or StatusContext rollup entry into `(kind, reason)`."""
    name = item.name or item.context or "check"
    status = (item.status or "").upper()
    conclusion = (item.conclusion or "").upper()
    check_state = (item.state or "").upper()
    if status in _PENDING_STATUSES or check_state in ("PENDING", "EXPECTED"):
        return ("pending", f"check {name!r} is {status or check_state}")
    if status:
        if status != "COMPLETED":
            return ("failed", f"check {name!r} is {status}")
        if conclusion not in ("SUCCESS", "NEUTRAL", "SKIPPED"):
            return ("failed", f"check {name!r} concluded {conclusion or 'MISSING'}")
        return ("ok", "")
    if check_state:
        if check_state != "SUCCESS":
            return ("failed", f"status {name!r} is {check_state}")
        return ("ok", "")
    return ("failed", f"check {name!r} is missing status/state")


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
) -> None:
    for item in pr.statusCheckRollup or ():
        kind, reason = _classify_rollup_item(item)
        if kind == "pending":
            pending_reasons.append(reason)
    for check in required_checks:
        bucket = check.bucket.strip().lower()
        if bucket in ("pass", "skipping"):
            continue
        if bucket == "pending":
            msg = f"check {check.name!r} is {check.state or 'PENDING'}"
            if msg not in pending_reasons:
                pending_reasons.append(msg)
        else:
            failures.append(f"check {check.name!r} concluded {check.state or bucket.upper()}")


def _eval_readiness(
    pr: _PrView,
    head: str,
    *,
    required_checks: Sequence[_RequiredCheck] | None = None,
) -> PrReadiness:
    pr_head = pr.headRefOid or ""
    state = pr.state or ""
    merge_state = (pr.mergeStateStatus or "").strip().upper()

    failures: list[str] = []
    pending_reasons: list[str] = []
    if state != "OPEN":
        failures.append(f"PR #{pr.number} state is {state or 'UNKNOWN'}, expected OPEN")
    if pr.isDraft:
        failures.append(f"PR #{pr.number} is still a draft")
    if pr_head != head:
        failures.append(f"PR #{pr.number} head {pr_head!r} does not match expected {head!r}")

    if required_checks is not None:
        _collect_required_check_reasons(pr, required_checks, failures, pending_reasons)
    else:
        buckets: dict[Literal["pending", "failed"], list[str]] = {
            "pending": pending_reasons,
            "failed": failures,
        }
        for item in pr.statusCheckRollup or ():
            kind, reason = _classify_rollup_item(item)
            if kind != "ok":
                buckets[kind].append(reason)

        has_pending_checks = bool(pending_reasons)
        if merge_state == "UNKNOWN" or (
            has_pending_checks and merge_state in _PENDING_MERGE_STATES
        ):
            pending_reasons.append(f"PR #{pr.number} mergeStateStatus is {merge_state}")
        elif merge_state not in ("CLEAN", "HAS_HOOKS"):
            failures.append(f"PR #{pr.number} mergeStateStatus is {merge_state or 'MISSING'}")

    reasons = tuple(failures + pending_reasons)
    return PrReadiness(
        pr_number=pr.number,
        title=(pr.title or "").strip(),
        url=pr.url or "",
        head_sha=pr_head,
        head_branch=pr.headRefName or "",
        base_branch=pr.baseRefName or "",
        ready=not reasons,
        pending=bool(pending_reasons) and not failures,
        reasons=reasons,
    )


def _eval_pr_readiness(checkout: Path, pr: _PrView, head: str) -> PrReadiness:
    """Evaluate PR readiness, allowing `UNSTABLE` when every required check passes."""
    readiness = _eval_readiness(pr, head)
    merge_state = (pr.mergeStateStatus or "").strip().upper()
    if (
        not readiness.ready
        and not readiness.pending
        and merge_state == "UNSTABLE"
        and pr.state == "OPEN"
        and not pr.isDraft
        and (pr.headRefOid or "") == head
    ):
        required_checks = _fetch_required_checks(checkout, pr.number)
        if required_checks is not None:
            return _eval_readiness(pr, head, required_checks=required_checks)
    return readiness


def pr_readiness(checkout: Path, head: str, pr_number: int | None = None) -> PrReadiness:
    """Inspect PR state, head SHA, mergeability, and checks via `gh pr view`."""
    return _eval_pr_readiness(checkout, _view_pr(checkout, pr_number), head)


def wait_for_readiness(
    checkout: Path,
    *,
    head: str,
    pr_number: int | None = None,
    poll_seconds: float,
    timeout_seconds: float,
    check_stop: Callable[[], None] | None = None,
) -> PrReadiness:
    """Poll PR readiness while checks or mergeability are pending, up to timeout."""
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    if check_stop is not None:
        check_stop()
    readiness = pr_readiness(checkout, head, pr_number=pr_number)
    while readiness.pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sleep_until = time.monotonic() + min(max(0.0, poll_seconds), remaining)
        while True:
            if check_stop is not None:
                check_stop()
            nap = sleep_until - time.monotonic()
            if nap <= 0:
                break
            time.sleep(min(nap, _STOP_CHECK_INTERVAL))
        readiness = pr_readiness(checkout, head, pr_number=pr_number)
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
    """Post a reply to a PR thread or issue comment stream via `gh api` and return its ID."""
    endpoint = (
        f"repos/{{owner}}/{{repo}}/pulls/{pr_number}/comments/{comment.github_id}/replies"
        if comment.kind == "thread"
        else f"repos/{{owner}}/{{repo}}/issues/{pr_number}/comments"
    )
    reply = _parse_model(
        _run_gh(checkout, "api", endpoint, "-f", f"body={body}").stdout,
        _ReplyPayload,
        f"gh api {endpoint} in {checkout}",
    )
    return reply.id


def _reconcile_pr_view(checkout: Path, pr_view: _PrView, pr: int, head: str) -> MergeResult | None:
    """Return a merged/readiness_changed MergeResult from `gh pr view`, or None if ready."""
    if pr_view.state == "MERGED" and pr_view.headRefOid == head:
        return MergeResult(
            status="merged",
            pr_number=pr,
            head_sha=head,
            merge_commit_sha=pr_view.merge_commit_sha,
        )
    readiness = _eval_pr_readiness(checkout, pr_view, head)
    if not readiness.ready:
        return MergeResult(
            status="readiness_changed",
            pr_number=pr,
            head_sha=head,
            reasons=readiness.reasons,
        )
    return None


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


def merge_pr_exact_head(
    checkout: Path,
    pr: int,
    head: str,
    *,
    merge_method: MergeMethodPreference = "auto",
    expected_comment_keys: frozenset[tuple[str, str]],
    excluded_reply_ids: Mapping[PrCommentKind, Collection[int]],
) -> tuple[MergeResult, tuple[PrComment, ...] | None]:
    """Idempotently verify readiness and merge exact head via `gh pr merge`."""
    if result := _reconcile_pr_view(checkout, _view_pr(checkout, pr), pr, head):
        return result, None
    comments = fetch_pr_comments(checkout, pr, excluded_reply_ids=excluded_reply_ids)
    if frozenset(c.key for c in comments) - expected_comment_keys:
        return (
            MergeResult(
                status="readiness_changed",
                pr_number=pr,
                head_sha=head,
                reasons=("PR feedback changed since readiness check",),
            ),
            comments,
        )

    resolved_method = _resolve_merge_method(checkout, merge_method)
    try:
        proc = _run_gh(
            checkout,
            "pr",
            "merge",
            str(pr),
            f"--{resolved_method}",
            "--match-head-commit",
            head,
            check=False,
        )
    except GitHubError:
        if result := _reconcile_pr_view(checkout, _view_pr(checkout, pr), pr, head):
            return result, None
        raise
    if proc.returncode != 0:
        if result := _reconcile_pr_view(checkout, _view_pr(checkout, pr), pr, head):
            return result, None
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise GitHubError(f"gh pr merge #{pr} failed: {detail}")
    return MergeResult(status="merged", pr_number=pr, head_sha=head), None


def verify_pr_merged(checkout: Path, pr: int, head: str) -> MergeResult:
    """Confirm via `gh pr view` that `pr` is MERGED at exact `head`."""
    pr_view = _view_pr(checkout, pr)
    state = pr_view.state or ""
    pr_head = pr_view.headRefOid or ""
    if state != "MERGED":
        raise GitHubError(f"PR #{pr} expected state MERGED, got {state!r}")
    if pr_head != head:
        raise GitHubError(f"PR #{pr} merged head {pr_head!r} does not match expected {head!r}")
    return MergeResult(
        status="merged", pr_number=pr, head_sha=head, merge_commit_sha=pr_view.merge_commit_sha
    )


def _delete_local_branch(repo: Path, branch: str) -> None:
    if run_git(repo, "branch", "-d", branch, check=False).returncode != 0:
        # Safe for squash-merged branches: PR is verified MERGED and local tip matches.
        run_git(repo, "branch", "-D", branch)


def _detach_or_switch_off_branch(checkout: Path, head_branch: str, base_branch: str) -> None:
    if current_branch(checkout) != head_branch:
        return
    git_dir, common_dir = _git_dirs(checkout)
    base_ref = f"refs/heads/{base_branch}"
    try_base = git_dir == common_dir and bool(base_branch) and _ref_exists(checkout, base_ref)
    if not try_base or run_git(checkout, "checkout", base_branch, check=False).returncode != 0:
        run_git(checkout, "checkout", "--detach", "HEAD")


def _verify_merged_branch_tip(
    git_target: Path, pr: int, head_branch: str, merged_head_sha: str
) -> bool:
    ref = f"refs/heads/{head_branch}"
    if not _ref_exists(git_target, ref):
        return False
    if not merged_head_sha:
        raise GitHubError(
            f"Refusing to delete local branch {head_branch!r}: "
            f"merged PR #{pr} is missing headRefOid"
        )
    local_tip = run_git(git_target, "rev-parse", ref).stdout.strip()
    if local_tip != merged_head_sha:
        raise GitHubError(
            f"Refusing to delete local branch {head_branch!r}: "
            f"tip {local_tip} != merged PR head {merged_head_sha}"
        )
    return True


def _verify_worktree_matches_pr(checkout: Path, *, head_branch: str, merged_head_sha: str) -> None:
    checked_out = current_branch(checkout)
    tip = head_sha(checkout)
    if checked_out != head_branch or tip != merged_head_sha:
        raise GitHubError(
            f"Refusing to remove worktree {checkout}: expected branch {head_branch!r} at "
            f"{merged_head_sha}, found {checked_out!r} at {tip}"
        )


def cleanup_merged_branch(
    checkout: Path,
    pr: int,
    *,
    remove_worktree: bool = False,
    fallback_repo: Path | None = None,
) -> str | None:
    """Safely delete the local PR branch (and engine-created linked worktree when requested)."""
    worktree_exists = checkout.exists()
    if worktree_exists:
        git_target = checkout
    elif remove_worktree and fallback_repo is not None and fallback_repo.is_dir():
        git_target = fallback_repo
    else:
        raise GitHubError(f"Refusing to clean branch: checkout {checkout} does not exist")

    pr_view = _view_pr(git_target, pr)
    if pr_view.state != "MERGED":
        raise GitHubError(f"Refusing to clean branch: PR #{pr} is not MERGED")
    if worktree_exists:
        if dirty_status(checkout):
            raise GitHubError(f"Refusing to clean branch: checkout {checkout} is dirty")
        if is_default_branch(checkout):
            raise GitHubError(
                f"Refusing to clean branch: checkout {checkout} is on default branch "
                f"{current_branch(checkout)!r}"
            )

    head_branch = pr_view.headRefName or ""
    base_branch = pr_view.baseRefName or ""
    merged_head_sha = (pr_view.headRefOid or "").strip()
    if not head_branch or head_branch == base_branch:
        return None
    if not _verify_merged_branch_tip(git_target, pr, head_branch, merged_head_sha):
        return None

    if worktree_exists and remove_worktree and is_linked_worktree(checkout):
        _verify_worktree_matches_pr(
            checkout, head_branch=head_branch, merged_head_sha=merged_head_sha
        )
        repo_root = primary_repo_root(checkout)
        run_git(repo_root, "worktree", "remove", str(checkout))
        git_target = repo_root
    elif worktree_exists:
        _detach_or_switch_off_branch(checkout, head_branch, base_branch)

    _delete_local_branch(git_target, head_branch)
    return head_branch
