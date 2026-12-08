"""Git lineage verification (`git -C`) and `gh` CLI PR readiness/merge/cleanup."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints

from castle_steward_engine import NonBlankStr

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
_STOP_CHECK_INTERVAL = 0.2
# Bounded timeouts so hung git/gh calls fail loudly instead of pinning daemon workers.
_GIT_COMMAND_TIMEOUT_SECONDS = 60.0
_GH_COMMAND_TIMEOUT_SECONDS = 60.0
_PR_VIEW_FIELDS = (
    "number,title,url,state,isDraft,mergeStateStatus,headRefOid,headRefName,"
    "baseRefName,statusCheckRollup,mergeCommit"
)
_MERGE_METHOD_FIELDS: tuple[tuple[MergeMethod, str], ...] = (
    ("squash", "squashMergeAllowed"),
    ("merge", "mergeCommitAllowed"),
    ("rebase", "rebaseMergeAllowed"),
)
_REPO_MERGE_FIELDS = ",".join(field for _, field in _MERGE_METHOD_FIELDS)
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
    return run_git(checkout, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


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


def _require_clean_checkout(checkout: Path) -> None:
    dirty = dirty_status(checkout)
    if dirty:
        preview = ", ".join(dirty[:5])
        raise ValueError(
            f"Checkout has uncommitted changes ({len(dirty)} file(s): {preview}). "
            "Commit or discard all changes first."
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


def _parse_pr_json(stdout: str, args: Sequence[str], checkout: Path) -> dict[str, Any]:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise GitHubError(f"Invalid JSON from gh {' '.join(args)} in {checkout}: {exc}") from exc
    if not isinstance(data, dict):
        raise GitHubError(f"Expected JSON object from gh CLI, got {type(data).__name__}")
    return data


def _validate_open_branch_pr(
    data: dict[str, Any], *, branch: str, expected_pr: int | None = None
) -> int:
    raw_number = data.get("number")
    if type(raw_number) is not int or raw_number <= 0:
        raise ValueError(f"Pull request has invalid number: {raw_number!r}")
    if expected_pr is not None and raw_number != expected_pr:
        raise ValueError(f"PR #{raw_number} does not match expected PR #{expected_pr}")
    state = str(data.get("state") or "")
    if state != "OPEN":
        raise ValueError(f"PR #{raw_number} state is {state or 'UNKNOWN'}, expected OPEN")
    head_branch = str(data.get("headRefName") or "")
    if head_branch != branch:
        raise ValueError(
            f"PR #{raw_number} branch {head_branch!r} does not match checked-out branch {branch!r}"
        )
    return raw_number


def verify_shipped_pr(
    checkout: Path,
    *,
    expected_head: str,
    expected_pr: int | None = None,
) -> tuple[int, str]:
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
        data = _view_pr(checkout, expected_pr)
    except GitHubError as exc:
        raise ValueError(f"Could not read pull request via gh: {exc}") from exc

    pr_number = _validate_open_branch_pr(data, branch=branch, expected_pr=expected_pr)
    if bool(data.get("isDraft", False)):
        raise ValueError(f"PR #{pr_number} is still a draft; mark it ready for review")

    remote_head = str(data.get("headRefOid") or "")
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
        data = _view_pr(checkout, expected_pr)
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
        stdout = _run_gh(checkout, *args).stdout
        try:
            items = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise GitHubError(
                f"Invalid JSON from gh {' '.join(args)} in {checkout}: {exc}"
            ) from exc
        if not isinstance(items, list):
            raise GitHubError(f"Expected JSON list from gh pr list, got {type(items).__name__}")
        if not items:
            return None
        if len(items) > 1:
            raise GitHubError(
                f"Expected at most one open PR for branch {branch!r}, found {len(items)}"
            )
        if not isinstance(items[0], dict):
            raise GitHubError(f"Expected JSON object in gh pr list, got {type(items[0]).__name__}")
        data = items[0]

    pr_number = _validate_open_branch_pr(data, branch=branch, expected_pr=expected_pr)
    remote_head = str(data.get("headRefOid") or "")
    if bool(data.get("isDraft", False)) or remote_head != expected_head:
        return None
    return pr_number, remote_head


def _view_pr(checkout: Path, pr_number: int | None = None) -> dict[str, Any]:
    args = ["pr", "view"]
    if pr_number is not None:
        args.append(str(pr_number))
    args.extend(["--json", _PR_VIEW_FIELDS])
    return _parse_pr_json(_run_gh(checkout, *args).stdout, args, checkout)


def _merge_commit_sha(data: dict[str, Any]) -> str | None:
    mc = data.get("mergeCommit")
    oid = mc.get("oid") if isinstance(mc, dict) else None
    return str(oid) if oid else None


def _classify_rollup_item(item: dict[str, Any]) -> tuple[Literal["ok", "pending", "failed"], str]:
    """Normalize a GitHub CheckRun or StatusContext rollup entry into `(kind, reason)`."""
    name = str(item.get("name") or item.get("context") or "check")
    status = str(item.get("status") or "").upper()
    conclusion = str(item.get("conclusion") or "").upper()
    check_state = str(item.get("state") or "").upper()
    if status in _PENDING_STATUSES or check_state in ("PENDING", "EXPECTED"):
        return ("pending", f"check {name!r} is {status or check_state}")
    if status and status != "COMPLETED":
        return ("failed", f"check {name!r} is {status}")
    if conclusion and conclusion not in ("SUCCESS", "NEUTRAL", "SKIPPED"):
        return ("failed", f"check {name!r} concluded {conclusion}")
    if check_state and check_state != "SUCCESS":
        return ("failed", f"status {name!r} is {check_state}")
    return ("ok", "")


def _eval_readiness(data: dict[str, Any], head: str) -> PrReadiness:
    raw_number = data.get("number")
    if type(raw_number) is not int or raw_number <= 0:
        raise GitHubError(f"Pull request has invalid number: {raw_number!r}")
    number = raw_number
    pr_head = str(data.get("headRefOid") or "")
    state = str(data.get("state") or "")
    is_draft = bool(data.get("isDraft", False))
    merge_state = str(data.get("mergeStateStatus") or "").upper()

    failures: list[str] = []
    pending_reasons: list[str] = []
    if state != "OPEN":
        failures.append(f"PR #{number} state is {state or 'UNKNOWN'}, expected OPEN")
    if is_draft:
        failures.append(f"PR #{number} is still a draft")
    if pr_head != head:
        failures.append(f"PR #{number} head {pr_head!r} does not match expected {head!r}")

    buckets: dict[Literal["pending", "failed"], list[str]] = {
        "pending": pending_reasons,
        "failed": failures,
    }
    rollup = data.get("statusCheckRollup")
    if isinstance(rollup, list):
        for item in rollup:
            if isinstance(item, dict):
                kind, reason = _classify_rollup_item(item)
                if kind != "ok":
                    buckets[kind].append(reason)

    has_pending_checks = bool(pending_reasons)
    if merge_state == "UNKNOWN" or (has_pending_checks and merge_state in _PENDING_MERGE_STATES):
        pending_reasons.append(f"PR #{number} mergeStateStatus is {merge_state}")
    elif merge_state and merge_state not in ("CLEAN", "HAS_HOOKS"):
        failures.append(f"PR #{number} mergeStateStatus is {merge_state}")

    reasons = tuple(failures + pending_reasons)
    return PrReadiness(
        pr_number=number,
        title=str(data.get("title") or "").strip(),
        url=str(data.get("url") or ""),
        head_sha=pr_head,
        head_branch=str(data.get("headRefName") or ""),
        base_branch=str(data.get("baseRefName") or ""),
        ready=not reasons,
        pending=bool(pending_reasons) and not failures,
        reasons=reasons,
    )


def pr_readiness(checkout: Path, head: str, pr_number: int | None = None) -> PrReadiness:
    """Inspect PR state, head SHA, mergeability, and checks via `gh pr view`."""
    return _eval_readiness(_view_pr(checkout, pr_number), head)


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


def _gh_api_pages(checkout: Path, *args: str) -> list[Any]:
    """Run `gh api --paginate --slurp` and return the JSON array of fetched pages."""
    proc = _run_gh(checkout, "api", "--paginate", "--slurp", *args)
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise GitHubError(f"Invalid JSON from gh api {args[0] if args else ''}: {exc}") from exc
    if not isinstance(data, list):
        raise GitHubError(f"Expected JSON list from gh api --slurp, got {type(data).__name__}")
    return data


def _fetch_rest_pages(checkout: Path, endpoint: str) -> list[dict[str, Any]]:
    """Flatten paginated GitHub REST JSON array pages into a single list of objects."""
    items: list[dict[str, Any]] = []
    for page in _gh_api_pages(checkout, endpoint):
        if not isinstance(page, list):
            raise GitHubError(
                f"Expected JSON array page from gh api {endpoint}, got {type(page).__name__}"
            )
        for item in page:
            if not isinstance(item, dict):
                raise GitHubError(
                    f"Expected JSON object in gh api {endpoint}, got {type(item).__name__}"
                )
            items.append(item)
    return items


def _login(entry: dict[str, Any], key: str = "user") -> str:
    """Extract a GitHub login from a nested user/author object, defaulting to 'unknown'."""
    user = entry.get(key)
    login = user.get("login") if isinstance(user, dict) else None
    return str(login).strip() if login else "unknown"


def _positive_int(raw: Any, label: str) -> int:
    """Validate a positive int or ASCII-digit BigInt string (e.g. GraphQL fullDatabaseId)."""
    if type(raw) is int and raw > 0:
        return raw
    if type(raw) is str and raw.isascii() and raw.isdigit() and (val := int(raw)) > 0:
        return val
    raise GitHubError(f"Expected positive integer for {label}, got {raw!r}")


def _parse_review_thread(node: dict[str, Any], excluded_ids: set[int]) -> PrComment | None:
    """Convert one GraphQL reviewThread node into a PrComment, or None if resolved or excluded."""
    if node.get("isResolved"):
        return None
    conn = node.get("comments") or {}
    if not isinstance(conn, dict):
        raise GitHubError(f"Expected JSON object reviewThread comments, got {type(conn).__name__}")
    if (conn.get("pageInfo") or {}).get("hasNextPage"):
        raise GitHubError("PR review thread exceeds 100 comments and cannot be fetched completely")
    raw_comments = conn.get("nodes") or ()
    if not raw_comments:
        return None
    pairs: list[tuple[int, dict[str, Any]]] = []
    for item in raw_comments:
        if not isinstance(item, dict):
            raise GitHubError(
                f"Expected JSON object reviewThread comment, got {type(item).__name__}"
            )
        pairs.append(
            (_positive_int(item.get("fullDatabaseId"), "reviewThread comment fullDatabaseId"), item)
        )
    root_id = pairs[0][0]
    visible = [item for cid, item in pairs if cid not in excluded_ids]
    if not visible:
        return None
    first = visible[0]
    parts = [str(first.get("body") or "").strip()] + [
        f"Follow-up ({_login(f, 'author')}):\n{str(f.get('body') or '').strip()}"
        for f in visible[1:]
    ]
    path, line = node.get("path"), node.get("line") or node.get("originalLine")
    return PrComment(
        kind="thread",
        github_id=root_id,
        updated_at=max(str(c.get("updatedAt") or c.get("createdAt") or "") for c in visible),
        author=_login(first, "author"),
        url=str(first.get("url") or ""),
        body="\n\n".join(parts),
        required=True,
        location=(f"{path}:{line}" if line else str(path)) if path else None,
        outdated=bool(node.get("isOutdated")),
    )


def _parse_review_threads(pages: list[Any], excluded_ids: set[int]) -> list[PrComment]:
    """Extract open inline review threads from paginated GraphQL `reviewThreads` responses."""
    out: list[PrComment] = []
    for page in pages:
        if not isinstance(page, dict):
            raise GitHubError(
                f"Expected JSON object page from gh api graphql, got {type(page).__name__}"
            )
        pr = ((page.get("data") or {}).get("repository") or {}).get("pullRequest")
        if not isinstance(pr, dict):
            raise GitHubError("GraphQL pullRequest payload missing from gh api graphql")
        for node in (pr.get("reviewThreads") or {}).get("nodes") or ():
            if not isinstance(node, dict):
                raise GitHubError(
                    f"Expected JSON object reviewThread node, got {type(node).__name__}"
                )
            if comment := _parse_review_thread(node, excluded_ids):
                out.append(comment)
    return out


def _parse_reviews(raw: list[dict[str, Any]]) -> list[PrComment]:
    """Normalize submitted non-empty PR reviews from REST payloads into PrComment items."""
    entries: list[tuple[int, str, str, str, str, str]] = []
    latest_decisive: dict[str, tuple[str, int]] = {}
    for rev in raw:
        state = str(rev.get("state") or "").upper()
        submitted_at = str(rev.get("submitted_at") or "").strip()
        if state in ("PENDING", "DISMISSED") or not submitted_at:
            continue
        rid = _positive_int(rev.get("id"), "review id")
        author = _login(rev)
        if state in ("APPROVED", "CHANGES_REQUESTED"):
            order = (submitted_at, rid)
            if author not in latest_decisive or order > latest_decisive[author]:
                latest_decisive[author] = order
        if body := str(rev.get("body") or "").strip():
            entries.append((rid, state, submitted_at, author, str(rev.get("html_url") or ""), body))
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


def _parse_issue_comments(raw: list[dict[str, Any]], excluded_ids: set[int]) -> list[PrComment]:
    """Normalize non-excluded PR issue comments from REST payloads into PrComment items."""
    out: list[PrComment] = []
    for item in raw:
        cid = _positive_int(item.get("id"), "issue comment id")
        body = str(item.get("body") or "").strip()
        if cid in excluded_ids or not body:
            continue
        out.append(
            PrComment(
                kind="comment",
                github_id=cid,
                updated_at=str(item.get("updated_at") or item.get("created_at") or ""),
                author=_login(item),
                url=str(item.get("html_url") or ""),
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
        _gh_api_pages(
            checkout,
            "graphql",
            "-F",
            "owner={owner}",
            "-F",
            "repo={repo}",
            "-F",
            f"pr={pr_number}",
            "-f",
            f"query={_PR_THREADS_QUERY}",
        ),
        set(excluded_reply_ids.get("thread", ())),
    )
    reviews = _parse_reviews(
        _fetch_rest_pages(checkout, f"repos/{{owner}}/{{repo}}/pulls/{pr_number}/reviews")
    )
    issue_comments = _parse_issue_comments(
        _fetch_rest_pages(checkout, f"repos/{{owner}}/{{repo}}/issues/{pr_number}/comments"),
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
    args = ("api", endpoint, "-f", f"body={body}")
    data = _parse_pr_json(_run_gh(checkout, *args).stdout, args, checkout)
    return _positive_int(data.get("id"), f"reply id from {endpoint}")


def _reconcile_pr_view(data: dict[str, Any], pr: int, head: str) -> MergeResult | None:
    """Return a merged/readiness_changed MergeResult from `gh pr view`, or None if ready."""
    if str(data.get("state") or "") == "MERGED" and str(data.get("headRefOid") or "") == head:
        return MergeResult(
            status="merged",
            pr_number=pr,
            head_sha=head,
            merge_commit_sha=_merge_commit_sha(data),
        )
    readiness = _eval_readiness(data, head)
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
    data = _parse_pr_json(_run_gh(checkout, *args).stdout, args, checkout)
    chosen: MergeMethod | None = None
    for method, field in _MERGE_METHOD_FIELDS:
        val = data.get(field)
        if type(val) is not bool:
            raise GitHubError(f"Expected boolean {field!r} from gh repo view, got {val!r}")
        if val and chosen is None:
            chosen = method
    if chosen is not None:
        return chosen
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
    if result := _reconcile_pr_view(_view_pr(checkout, pr), pr, head):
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
        if result := _reconcile_pr_view(_view_pr(checkout, pr), pr, head):
            return result, None
        raise
    if proc.returncode != 0:
        if result := _reconcile_pr_view(_view_pr(checkout, pr), pr, head):
            return result, None
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise GitHubError(f"gh pr merge #{pr} failed: {detail}")
    return MergeResult(status="merged", pr_number=pr, head_sha=head), None


def verify_pr_merged(checkout: Path, pr: int, head: str) -> MergeResult:
    """Confirm via `gh pr view` that `pr` is MERGED at exact `head`."""
    data = _view_pr(checkout, pr)
    state = str(data.get("state") or "")
    pr_head = str(data.get("headRefOid") or "")
    if state != "MERGED":
        raise GitHubError(f"PR #{pr} expected state MERGED, got {state!r}")
    if pr_head != head:
        raise GitHubError(f"PR #{pr} merged head {pr_head!r} does not match expected {head!r}")
    return MergeResult(
        status="merged", pr_number=pr, head_sha=head, merge_commit_sha=_merge_commit_sha(data)
    )


def cleanup_merged_branch(checkout: Path, pr: int) -> str | None:
    """Safely delete the local PR head branch after verifying merge and exact local tip."""
    data = _view_pr(checkout, pr)
    if str(data.get("state") or "") != "MERGED":
        raise GitHubError(f"Refusing to clean branch: PR #{pr} is not MERGED")
    if dirty_status(checkout):
        raise GitHubError(f"Refusing to clean branch: checkout {checkout} is dirty")

    head_branch = str(data.get("headRefName") or "")
    base_branch = str(data.get("baseRefName") or "")
    merged_head_sha = str(data.get("headRefOid") or "")
    if not head_branch or head_branch == base_branch:
        return None

    ref = f"refs/heads/{head_branch}"
    if run_git(checkout, "show-ref", "--verify", "--quiet", ref, check=False).returncode != 0:
        return None
    local_tip = run_git(checkout, "rev-parse", ref).stdout.strip()
    if merged_head_sha and local_tip != merged_head_sha:
        raise GitHubError(
            f"Refusing to delete local branch {head_branch!r}: "
            f"tip {local_tip} != merged PR head {merged_head_sha}"
        )

    if current_branch(checkout) == head_branch:
        git_dir, common_dir = run_git(
            checkout, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"
        ).stdout.splitlines()
        base_ref = f"refs/heads/{base_branch}"
        try_base = (
            git_dir == common_dir
            and bool(base_branch)
            and run_git(
                checkout, "show-ref", "--verify", "--quiet", base_ref, check=False
            ).returncode
            == 0
        )
        if not try_base or run_git(checkout, "checkout", base_branch, check=False).returncode != 0:
            run_git(checkout, "checkout", "--detach", "HEAD")

    if run_git(checkout, "branch", "-d", head_branch, check=False).returncode != 0:
        # Safe for squash-merged branches: PR is verified MERGED and local tip matches.
        run_git(checkout, "branch", "-D", head_branch)
    return head_branch
