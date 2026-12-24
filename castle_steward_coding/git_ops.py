"""Local Git CLI execution, diff measurement, and commit lineage helpers."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from collections.abc import Collection
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from castle_steward_engine import TransientExternalError, retry

logger = logging.getLogger(__name__)

SHORT_SHA_LENGTH = 12
COMMAND_TIMEOUT_SECONDS = 60.0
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


class GitError(RuntimeError):
    """Raised when a `git` CLI operation fails unexpectedly."""


class TransientGitError(GitError, TransientExternalError):
    """A temporary failure contacting a Git remote."""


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


def short_sha(sha: str) -> str:
    """Return a shortened Git commit SHA prefix for human-facing display."""
    return sha[:SHORT_SHA_LENGTH]


def scrubbed_git_env() -> dict[str, str]:
    """Return process environment without repo-local `GIT_*` overrides."""
    return {k: v for k, v in os.environ.items() if k not in _REPO_LOCAL_GIT_ENV}


def is_transient_cli_failure(detail: str) -> bool:
    """Classify retryable HTTP/rate-limit/network failures from `git` or `gh` stderr."""
    if match := _HTTP_STATUS.search(detail):
        return retry.is_transient_http(int(match[1]), rate_limited=retry.is_rate_limit(detail))
    return (
        retry.is_rate_limit(detail)
        or detail.lower().endswith((": eof", "\neof"))
        or detail.lower() == "eof"
        or _NETWORK_ERROR.search(detail) is not None
    )


def _run_git_once(
    checkout: Path,
    args: tuple[str, ...],
    *,
    check: bool = True,
    external: bool,
) -> subprocess.CompletedProcess[str]:
    command = ["git", "-C", str(checkout), *args]
    # Use only the subcommand in errors without leaking remote arguments.
    label = " ".join(("git", *args[:1]))
    timeout = (
        retry.remaining_seconds(COMMAND_TIMEOUT_SECONDS) if external else COMMAND_TIMEOUT_SECONDS
    )
    env = scrubbed_git_env()
    if args[:1] == ("rev-parse",):
        # Older Git ignores GIT_NO_LAZY_FETCH. Block transport there too.
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    try:
        proc = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise GitError(f"git executable or working directory missing for {label}") from exc
    except subprocess.TimeoutExpired as exc:
        error = TransientGitError if external else GitError
        raise error(f"{label} timed out in {checkout} after {timeout:g}s") from exc
    if proc.returncode:
        transient = external and is_transient_cli_failure(proc.stderr.strip())
        if check or transient:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            error = TransientGitError if transient else GitError
            raise error(f"{label} failed in {checkout}: {detail}")
    return proc


def run_git(checkout: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run `git -C checkout ...`, retrying transient failures on remote-touching commands."""
    if args and args[0] in ("fetch", "ls-remote"):
        return retry.retry_external(
            f"git {args[0]}",
            lambda: _run_git_once(checkout, args, check=check, external=True),
        )
    return _run_git_once(checkout, args, check=check, external=False)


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
