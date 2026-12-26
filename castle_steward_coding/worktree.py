"""Linked Git worktree safety guards, creation, and merged-branch cleanup."""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import time
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from castle_steward_coding.git_ops import (
    GitError,
    current_branch,
    dirty_status,
    head_sha,
    run_git,
    verify_checkout_root,
)
from castle_steward_coding.github import merged_pr_head
from castle_steward_engine import JobStateError, retry

_WORKTREES_REL_DIR = Path(".agent-layer/worktrees")
_DEFAULT_BRANCH_FALLBACKS = ("main", "master")
_LOCK_POLL_SECONDS = 0.05
_PYTHON_CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache"})
_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})


@lru_cache
def validate_base_branch(branch: str) -> str:
    """Cache syntax checks across repeated checkpoint validation."""
    # A full ref prevents Git from expanding checkout shorthand like @{-1}.
    if (
        branch == "HEAD"
        or branch.startswith("-")
        or any(c.isspace() or not c.isprintable() for c in branch)
    ):
        raise ValueError(f"Invalid Git base_branch: {branch!r}")
    try:
        result = run_git(Path("/"), "check-ref-format", f"refs/heads/{branch}", check=False)
    except (GitError, OSError) as exc:
        raise ValueError(f"Cannot validate base_branch {branch!r}: {exc}") from exc
    if result.returncode:
        raise ValueError(f"Invalid Git base_branch: {branch!r}")
    return branch


def require_distinct_branch(branch_name: str, base_branch: str | None) -> None:
    if branch_name == base_branch:
        raise ValueError(f"branch_name must differ from base_branch {base_branch!r}")


def repository_name(checkout: Path) -> str | None:
    """Return the main checkout name when Git can identify it."""
    if not _is_linked_worktree(checkout):
        return checkout.name
    primary = _primary_repo_root(checkout)
    # With --separate-git-dir Git lists the metadata directory, not the checkout.
    return primary.name if (primary / ".git").exists() else None


def is_github_repo(key: str) -> bool:
    """Match an owner/repo identifier without the clone URL suffix."""
    return (
        not key.lower().endswith(".git")
        and re.fullmatch(r"[a-zA-Z0-9-]+/[a-zA-Z0-9_.-]+", key) is not None
    )


def github_origin(checkout: Path) -> str | None:
    """Read the GitHub owner/repo locally, without exposing credentials in URLs."""
    origin = run_git(checkout, "remote", "get-url", "origin", check=False)
    if origin.returncode == 2:  # No such remote.
        return None
    if origin.returncode:
        raise GitError(f"Cannot read origin for {checkout} (git exit {origin.returncode})")
    match = re.fullmatch(
        r"(?:git@github\.com:|(?:https?|ssh|git)://(?:[^/@]+@)?github\.com(?::[0-9]+)?/"
        r"|ssh://(?:[^/@]+@)?ssh\.github\.com:443/)(.+?)/?",
        origin.stdout.strip().casefold(),
    )
    if not match:
        return None
    key = match[1].removesuffix(".git")
    return key if is_github_repo(key) else None


def _is_linked_worktree(checkout: Path) -> bool:
    git_dir, common_dir = run_git(
        checkout, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"
    ).stdout.splitlines()
    return git_dir != common_dir


def _origin_head_branch(repo: Path) -> str | None:
    """Return the branch local `origin/HEAD` points at, without contacting the remote."""
    proc = run_git(repo, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD", check=False)
    ref = proc.stdout.strip()
    if proc.returncode == 0 and ref.startswith("refs/remotes/origin/"):
        return ref.removeprefix("refs/remotes/origin/")
    return None


def _is_default_branch(repo: Path, branch: str) -> bool:
    return branch in _DEFAULT_BRANCH_FALLBACKS or branch == _origin_head_branch(repo)


def _linked_feature_checkout(checkout: Path) -> tuple[Path, str]:
    """Return `(root, branch)`, refusing the primary checkout and default branches.

    `branch` is `'HEAD'` when detached; callers decide whether that is acceptable.
    """
    root = verify_checkout_root(checkout)
    if not _is_linked_worktree(root):
        raise ValueError(
            f"Refusing to run mutating work in primary repository checkout {root}; "
            "use a linked Git worktree on a non-default branch."
        )
    branch = current_branch(root)
    if _is_default_branch(root, branch):
        raise ValueError(
            f"Refusing to run mutating work on default branch {branch!r} in {root}; "
            "use a linked Git worktree on a non-default branch."
        )
    return root, branch


def require_safe_worktree(checkout: Path, base_branch: str | None = None) -> str:
    """Return the linked worktree's non-default branch or raise `ValueError`."""
    try:
        _root, branch = _linked_feature_checkout(checkout)
    except GitError as exc:
        raise ValueError(str(exc)) from exc
    if branch == "HEAD":
        raise ValueError("Checkout is in detached HEAD state; check out a branch first.")
    if branch == base_branch:
        raise ValueError(f"Refusing to run mutating work on base_branch {branch!r} in {checkout}")
    return branch


def _in_python_cache(directory: Path) -> bool:
    return not _PYTHON_CACHE_DIRS.isdisjoint(directory.parts)


def _untracked_python_caches(checkout: Path) -> list[str]:
    """Return untracked Python cache files, or nothing if any other file is untracked."""
    listing = run_git(checkout, "ls-files", "--others", "--exclude-standard", "-z").stdout
    names = [name for name in listing.split("\0") if name]
    if all(
        _in_python_cache(Path(name).parent) or Path(name).suffix in _BYTECODE_SUFFIXES
        for name in names
    ):
        return names
    return []


def _remove_python_caches(checkout: Path, names: list[str]) -> None:
    try:
        for path in map(Path, names):
            (checkout / path).unlink()
            for parent in path.parents:
                if not _in_python_cache(parent) or any((checkout / parent).iterdir()):
                    break
                (checkout / parent).rmdir()
    except OSError as exc:
        raise ValueError(f"Cannot remove Python cache files from {checkout}: {exc}") from exc


def require_clean_head(
    checkout: Path, expected: str, *, allow_python_caches: bool = False
) -> list[str]:
    """Raise unless `checkout` is clean at `expected`. Return any allowed Python cache files."""
    caches: list[str] = []
    try:
        head = head_sha(checkout)
        if head != expected:
            raise ValueError(f"Worktree {checkout} is at HEAD {head}, expected {expected}.")
        git_dir = Path(run_git(checkout, "rev-parse", "--absolute-git-dir").stdout.strip())
        for marker in (
            "MERGE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "REBASE_HEAD",
            "rebase-merge",
            "rebase-apply",
            "sequencer",
            "BISECT_START",
        ):
            if (git_dir / marker).exists():
                raise ValueError(f"Unfinished Git operation ({marker}) in {checkout}.")
        dirty = dirty_status(checkout, strict=True)
        if allow_python_caches and dirty and all(line.startswith("?? ") for line in dirty):
            caches = _untracked_python_caches(checkout)
        if dirty and not caches:
            raise ValueError(
                f"Worktree {checkout} has uncommitted changes: {', '.join(dirty[:5])}. "
                "Inspect the changes before resuming review."
            )
    except GitError as exc:
        raise ValueError(str(exc)) from exc
    return caches


def verify_review_checkout(
    checkout: Path, head: str, expected_branch: str | None, base_branch: str | None = None
) -> tuple[bool, list[str]]:
    """Verify review left the checkout intact. Return whether we reattached HEAD, and the
    Python cache files we removed."""
    caches = require_clean_head(checkout, head, allow_python_caches=True)
    reattached = _restore_review_branch(checkout, head, expected_branch, base_branch)
    _remove_python_caches(checkout, caches)
    if reattached or caches:
        require_clean_head(checkout, head)
    return reattached, caches


def _restore_review_branch(
    checkout: Path, head: str, expected_branch: str | None, base_branch: str | None
) -> bool:
    """Require the review branch, reattaching a detached HEAD. Return whether we reattached."""
    if base_branch is not None and expected_branch == base_branch:
        raise ValueError(f"Review branch must differ from base_branch {base_branch!r}")
    if expected_branch is None:  # Older checkpoints have no branch to restore.
        require_safe_worktree(checkout, base_branch)
        return False
    try:
        _, branch = _linked_feature_checkout(checkout)
        if branch == expected_branch:
            return False
        if branch != "HEAD":
            raise ValueError(f"Review worktree is on {branch!r}, expected {expected_branch!r}.")
        if _is_default_branch(checkout, expected_branch):
            raise ValueError(f"Refusing to reattach default branch {expected_branch!r}.")
        ref = run_git(
            checkout, "show-ref", "--verify", "--hash", f"refs/heads/{expected_branch}", check=False
        )
        if ref.returncode or ref.stdout.strip() != head:
            raise ValueError(f"Review branch {expected_branch!r} no longer points to {head}.")
        run_git(checkout, "switch", "--no-guess", "--", expected_branch)
    except GitError as exc:
        raise ValueError(f"Cannot restore review branch {expected_branch!r}: {exc}") from exc
    if require_safe_worktree(checkout, base_branch) != expected_branch:
        raise ValueError(f"Failed to reattach review branch {expected_branch!r}.")
    return True


def is_reusable_feature_worktree(checkout: Path) -> bool:
    """Return True iff `checkout` already is a linked worktree on a non-default branch."""
    try:
        require_safe_worktree(checkout)
    except ValueError:
        return False
    return True


def should_create_worktree(checkout: Path, base_branch: str | None = None) -> bool:
    """Return True if a job on `checkout` needs a fresh linked worktree, False if it reuses it."""
    if not _is_linked_worktree(checkout):
        return True
    branch = current_branch(checkout)
    if branch == "HEAD":
        raise ValueError(
            f"Linked worktree {checkout} is in detached HEAD state; "
            "check out a feature branch or pass the repository root to create a new worktree."
        )
    if _is_default_branch(checkout, branch):
        return True
    if base_branch is not None:
        raise ValueError("base_branch requires a new worktree. Pass the primary checkout instead.")
    return False


def _worktree_entries(checkout: Path) -> Iterator[tuple[Path, set[str]]]:
    """Yield registered worktree paths and their porcelain field names in Git's order."""
    listing = run_git(checkout, "worktree", "list", "--porcelain", "-z").stdout
    for record in filter(None, listing.split("\0\0")):
        path, *fields = record.split("\0")
        yield (
            Path(path.removeprefix("worktree ")).resolve(),
            {field.partition(" ")[0] for field in fields},
        )


def _primary_repo_root(checkout: Path) -> Path:
    """Return the repository's main worktree, which Git always lists first."""
    return next(_worktree_entries(checkout))[0]


def _can_reuse_claimed_worktree(checkout: Path, branch: str, repo_root: Path) -> bool:
    try:
        root, actual_branch = _linked_feature_checkout(checkout)
    except ValueError:
        return False
    entries = _worktree_entries(root)
    return (
        actual_branch == branch
        and next(entries)[0] == repo_root
        and any(
            path == root and fields.isdisjoint(("locked", "prunable")) for path, fields in entries
        )
    )


def _origin_default_branch(repo: Path) -> str:
    if run_git(repo, "remote", "get-url", "origin", check=False).returncode != 0:
        raise GitError(
            f"Repository {repo} has no 'origin' remote; "
            "cannot fetch default branch to create a linked worktree."
        )
    if (head := _origin_head_branch(repo)) is not None:
        return head
    for line in run_git(repo, "ls-remote", "--symref", "origin", "HEAD").stdout.splitlines():
        if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
            return line.removeprefix("ref: refs/heads/").removesuffix("\tHEAD")
    raise GitError(f"Could not determine default branch for origin in {repo}")


def _local_branch_exists(repo: Path, branch: str) -> bool:
    ref = f"refs/heads/{branch}"
    return run_git(repo, "show-ref", "--verify", "--quiet", ref, check=False).returncode == 0


def _origin_branch_tip(repo: Path, branch: str) -> str | None:
    proc = run_git(
        repo, "ls-remote", "--exit-code", "--heads", "origin", f"refs/heads/{branch}", check=False
    )
    if proc.returncode not in (0, 2):  # 2: no matching ref on origin
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise GitError(f"git ls-remote origin failed in {repo}: {detail}")
    # ls-remote patterns also match suffixes, so check the full advertised ref.
    for line in proc.stdout.splitlines():
        oid, ref = line.split("\t")
        if ref == f"refs/heads/{branch}":
            return oid
    return None


@contextlib.contextmanager
def _repo_lock(repo_root: Path, check_stop: Callable[[], None]) -> Iterator[None]:
    """Serialize fetch and worktree creation per repository with an advisory flock."""
    fd = os.open(repo_root, os.O_RDONLY)
    try:
        while True:
            check_stop()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(_LOCK_POLL_SECONDS)
        yield
    finally:
        os.close(fd)  # Closing the descriptor releases the flock.


def _fetch_base(repo: Path, base_branch: str | None) -> str:
    base = base_branch or _origin_default_branch(repo)
    tracking = f"refs/remotes/origin/{base}"
    refspec = f"+refs/heads/{base}:{tracking}"
    if base_branch is None:
        run_git(repo, "fetch", "origin", refspec)
        return tracking

    # Git fetch can resolve a missing branch to a tag named refs/heads/<base>.
    tip = _origin_branch_tip(repo, base)
    if tip is None:
        raise GitError(f"Cannot find base_branch {base!r} on origin in {repo}")
    fetch = run_git(repo, "fetch", "origin", refspec, check=False)
    if fetch.returncode:
        raise GitError(
            f"Cannot fetch base_branch {base!r} from origin into {tracking} in {repo}: "
            f"{fetch.stderr.strip()}"
        )
    fetched = run_git(repo, "show-ref", "--verify", "--hash", tracking)
    if fetched.stdout.strip() != tip:
        raise GitError(f"Base branch {base!r} changed during fetch. Retry setup.")
    return tip


def create_linked_worktree(
    checkout: Path,
    *,
    branch_name: str,
    base_branch: str | None = None,
    job_id: UUID,
    claim_path: Callable[[Path], None],
    claimed_path: Callable[[], Path | None],
    check_stop: Callable[[], None],
) -> Path:
    """Create and claim a worktree on new `branch_name` from a freshly fetched origin branch.

    On retry, reuse a valid worktree already created at this job's claimed path.
    If the branch, its directory, or its checkout lock is taken, `-<job8>` is appended to both.
    """
    if base_branch is not None:
        validate_base_branch(base_branch)
    require_distinct_branch(branch_name, base_branch)
    repo_root = _primary_repo_root(checkout)
    candidates = [
        (branch, repo_root / _WORKTREES_REL_DIR / branch.replace("/", "-"))
        for branch in (branch_name, f"{branch_name}-{job_id.hex[:8]}")
        if branch != base_branch
    ]

    def create() -> Path:
        with _repo_lock(repo_root, check_stop), retry.scope(max_attempts=1):
            ordered = candidates
            if (claimed := claimed_path()) is not None:
                ordered = sorted(
                    candidates, key=lambda candidate: candidate[1].resolve() != claimed
                )
                branch, path = ordered[0]
                if (
                    path.exists()
                    and path.resolve() == claimed
                    and _can_reuse_claimed_worktree(path, branch, repo_root)
                ):
                    return path

            start_ref = _fetch_base(repo_root, base_branch)
            for branch, path in ordered:
                if (
                    os.path.lexists(path)
                    or _local_branch_exists(repo_root, branch)
                    or _origin_branch_tip(repo_root, branch) is not None
                ):
                    continue
                try:
                    claim_path(path)
                except JobStateError:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                run_git(
                    repo_root, "worktree", "add", "--no-track", "-b", branch, str(path), start_ref
                )
                return path
        raise GitError(
            f"Cannot create worktree: branch {branch!r} or directory {path} already exists "
            "or is locked by another job"
        )

    with retry.scope(stop_check=check_stop):
        return retry.retry_external("prepare linked worktree", create)


def _require_own_detached_worktree(path: Path, repo_root: Path, claimed: Path | None) -> None:
    """Refuse to discard anything at `path` except the detached worktree this job claimed."""
    if claimed != path.resolve() or not _can_reuse_claimed_worktree(path, "HEAD", repo_root):
        raise GitError(
            f"Refusing to reset or remove {path}: it is not this job's detached worktree. "
            "Move it elsewhere, then resume the job."
        )


def refresh_detached_worktree(
    checkout: Path,
    *,
    base_branch: str | None = None,
    job_id: UUID,
    claim_path: Callable[[Path], None],
    claimed_path: Callable[[], Path | None],
    check_stop: Callable[[], None],
) -> tuple[Path, str]:
    """Create and claim, or reset, this job's detached worktree at the fetched origin base branch.

    Return its path and HEAD. The worktree is for reading only, so any changes left in it are lost.
    """
    repo_root = _primary_repo_root(checkout)
    path = repo_root / _WORKTREES_REL_DIR / f"cleanup-{job_id}"

    def refresh() -> None:
        with _repo_lock(repo_root, check_stop), retry.scope(max_attempts=1):
            start_ref = _fetch_base(repo_root, base_branch)
            if os.path.lexists(path):
                _require_own_detached_worktree(path, repo_root, claimed_path())
                run_git(path, "checkout", "--force", "--detach", start_ref)
                run_git(path, "clean", "-fd")
            else:
                claim_path(path)
                # --force replaces the registration left behind if the directory was deleted.
                run_git(repo_root, "worktree", "add", "--force", "--detach", str(path), start_ref)

    with retry.scope(stop_check=check_stop):
        retry.retry_external("refresh detached worktree", refresh)
    return path, head_sha(path)


def remove_detached_worktree(checkout: Path, path: Path, *, claimed: Path | None) -> None:
    """Remove a worktree from `refresh_detached_worktree`, if it still exists."""
    if os.path.lexists(path):
        _require_own_detached_worktree(path, _primary_repo_root(checkout), claimed)
        run_git(checkout, "worktree", "remove", "--force", str(path))


def _deletable_merged_branch(repo: Path, pr: int) -> str | None:
    """Return merged `pr`'s head branch if it still exists locally.

    Refuses unless the local branch tip is exactly the merged PR head.
    """
    merged = merged_pr_head(repo, pr)
    if merged is None or not _local_branch_exists(repo, merged[0]):
        return None
    head_branch, merged_sha = merged
    local_tip = run_git(repo, "rev-parse", f"refs/heads/{head_branch}").stdout.strip()
    if local_tip != merged_sha:
        raise GitError(
            f"Refusing to delete local branch {head_branch!r}: "
            f"tip {local_tip} != merged PR head {merged_sha}"
        )
    return head_branch


def cleanup_merged_branch(
    checkout: Path, pr: int, *, created_from: Path | None = None
) -> str | None:
    """Delete merged `pr`'s local branch from linked worktree `checkout`.

    `created_from` is the checkout the engine created that worktree from. When given, the
    worktree is removed too (resuming from `created_from` if it is already gone); otherwise
    `checkout` is a reused worktree and is only detached from the branch.
    """
    branch: str | None = None  # None: worktree already removed by an interrupted cleanup
    if checkout.exists():
        repo, branch = _linked_feature_checkout(checkout)
        if dirty_status(repo):
            raise GitError(f"Refusing to clean branch: checkout {repo} is dirty")
    elif created_from is not None and created_from.is_dir():
        repo = created_from
    else:
        raise GitError(f"Refusing to clean branch: checkout {checkout} does not exist")

    head_branch = _deletable_merged_branch(repo, pr)
    if head_branch is None:
        return None
    if branch == head_branch:  # Clean and on the verified branch, so HEAD is the merged PR head.
        if created_from is None:
            run_git(repo, "checkout", "--detach", "HEAD")
        else:
            worktree, repo = repo, _primary_repo_root(repo)
            run_git(repo, "worktree", "remove", str(worktree))
    elif branch is not None and created_from is not None:
        raise GitError(
            f"Refusing to remove worktree {repo}: expected branch {head_branch!r}, found {branch!r}"
        )

    if run_git(repo, "branch", "-d", head_branch, check=False).returncode != 0:
        # Safe for squash-merged branches: PR is verified MERGED and local tip matches.
        run_git(repo, "branch", "-D", head_branch)
    return head_branch
