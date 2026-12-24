"""Local Git CLI execution, diff measurement, and commit lineage helpers."""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Collection, Sequence
from pathlib import Path

from castle_steward_coding._git_cli import GitError, run_once
from castle_steward_engine import retry

logger = logging.getLogger(__name__)

SHORT_SHA_LENGTH = 12


def short_sha(sha: str) -> str:
    """Return a shortened Git commit SHA prefix for human-facing display."""
    return sha[:SHORT_SHA_LENGTH]


def run_git(checkout: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run `git -C checkout ...`, retrying transient failures on remote-touching commands."""
    if args and args[0] in ("fetch", "ls-remote"):
        return retry.retry_external(
            f"git {args[0]}",
            lambda: run_once(checkout, "git", *args, check=check),
        )
    return run_once(checkout, "git", *args, check=check, external=False)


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
    raise GitError(f"git symbolic-ref HEAD failed in {checkout}: {detail}")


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
    raise GitError(f"git check-ignore failed for {pathspec} in {checkout}: {detail}")


def is_ancestor(checkout: Path, ancestor: str, descendant: str) -> bool:
    return (
        run_git(
            checkout, "merge-base", "--is-ancestor", ancestor, descendant, check=False
        ).returncode
        == 0
    )


def diff_counts(checkout: Path, base_sha: str, head_sha: str) -> tuple[int, int, int]:
    """Return `(files, added, deleted)` in `base_sha..head_sha`."""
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
    return files, added, deleted


def local_commit(checkout: Path, ref: str) -> str | None:
    """Resolve `ref` to a local commit SHA without touching remotes, or None if missing."""
    proc = run_git(
        checkout,
        "rev-parse",
        "--verify",
        "--end-of-options",
        f"{ref}^{{commit}}",
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def has_merges(checkout: Path, base_sha: str, head_sha: str) -> bool:
    """Return whether `base_sha..head_sha` contains any merge commits."""
    return bool(
        run_git(checkout, "rev-list", "--merges", "-n1", f"{base_sha}..{head_sha}").stdout.strip()
    )


def commit_count(checkout: Path, base_sha: str, head_sha: str) -> int:
    """Return the number of commits in `base_sha..head_sha`."""
    return int(run_git(checkout, "rev-list", "--count", f"{base_sha}..{head_sha}").stdout)


def merge_base_diff_counts(checkout: Path, base_sha: str, head_sha: str) -> tuple[int, int, int]:
    """Return `(files, added, deleted)` from merge-base(`base_sha`, `head_sha`) to `head_sha`."""
    mb = run_git(checkout, "merge-base", base_sha, head_sha).stdout.strip()
    return diff_counts(checkout, mb, head_sha)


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


def safe_diff_counts(
    checkout: Path, base_sha: str | None, head_sha: str, *, merge_base: bool = False
) -> tuple[int, int, int] | None:
    """Return `(files, added, deleted)` for `base_sha..head_sha`, or `None` on Git failure."""
    if not base_sha or not head_sha:
        return None
    counts = merge_base_diff_counts if merge_base else diff_counts
    try:
        return counts(checkout, base_sha, head_sha)
    except GitError as exc:
        logger.warning("Could not compute diff %s..%s: %s", base_sha[:12], head_sha[:12], exc)
        return None


def commit_delta(
    checkout: Path,
    base_sha: str | None,
    head_sha: str,
    *,
    pr_bases: Sequence[str] | None = None,
    exclude_shas: Sequence[str] = (),
    from_pr_base: bool = False,
) -> tuple[int, tuple[int, int, int] | None, tuple[tuple[str, str], ...]]:
    """Return `(count, diff_counts, subjects)` for commits in `base_sha..head_sha`."""
    if not head_sha or not base_sha or base_sha == head_sha:
        return 0, None, ()
    try:
        bases = pr_bases or ()
        merges = (
            pr_bases is not None and not from_pr_base and has_merges(checkout, base_sha, head_sha)
        )
        if merges and not bases:
            logger.warning(
                "Skipping commit delta %s..%s: merges present but no base ref exists locally",
                base_sha[:12],
                head_sha[:12],
            )
            return 0, None, ()
        count, subjects = list_commits(
            checkout,
            base_sha,
            head_sha,
            exclude_refs=set(bases) - {base_sha},
            exclude_shas=exclude_shas,
        )
        if count <= 0:
            return 0, None, ()
        diff = None if merges or from_pr_base else safe_diff_counts(checkout, base_sha, head_sha)
        return count, diff, subjects
    except GitError as exc:
        logger.warning(
            "Could not compute commit delta %s..%s: %s", base_sha[:12], head_sha[:12], exc
        )
        return 0, None, ()


def require_clean_checkout(checkout: Path) -> None:
    dirty = dirty_status(checkout)
    if dirty:
        preview = ", ".join(dirty[:5])
        raise ValueError(
            f"Checkout has uncommitted changes ({len(dirty)} file(s): {preview}). "
            "Commit your changes first (never discard pre-existing changes you did not make)."
        )


def require_branch(checkout: Path) -> str:
    branch = current_branch(checkout)
    if branch == "HEAD":
        raise ValueError("Checkout is in detached HEAD state; check out a branch first.")
    return branch


def verify_commit_lineage(
    checkout: Path,
    *,
    baseline_sha: str,
    require_new_commit: bool = True,
) -> str:
    """Validate clean checkout and descendant Git lineage from `baseline_sha`."""
    try:
        require_clean_checkout(checkout)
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
    except GitError as exc:
        raise ValueError(str(exc)) from exc


def fetch_objects(checkout: Path, *shas: str) -> None:
    """Fetch objects without writing remote-tracking refs so linked worktrees do not contend."""
    run_git(checkout, "fetch", "--no-tags", "--no-write-fetch-head", "--refmap=", "origin", *shas)
