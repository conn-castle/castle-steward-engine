"""GitHub `gh` CLI subprocess transport and Pydantic wire-response schemas."""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from pydantic import (
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from castle_steward_coding._git_cli import GitHubError, cli_label, run_once
from castle_steward_engine import NonBlankStr, retry

logger = logging.getLogger(__name__)

_COMPARE_TIMEOUT_SECONDS = 8.0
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


# `gh` returns no check IDs, and a different run can otherwise look the same.
_CHECK_ROLLUP_QUERY = """query(
  $owner: String!, $repo: String!, $head: GitObjectID!, $endCursor: String
) {
  repository(owner: $owner, name: $repo) {
    commit: object(oid: $head) {
      ... on Commit {
        statusCheckRollup {
          contexts(first: 100, after: $endCursor) {
            pageInfo { hasNextPage endCursor }
            nodes {
              ... on CheckRun {
                id name status conclusion detailsUrl startedAt completedAt
              }
              ... on StatusContext { id context state targetUrl startedAt: createdAt }
            }
          }
        }
      }
    }
  }
}"""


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


class Actor(_WireModel):
    login: str | None = None


class CommitRef(_WireModel):
    oid: str | None = None


class RollupItem(_WireModel):
    name: str | None = None
    context: str | None = None
    status: str | None = None
    conclusion: str | None = None
    state: str | None = None
    detailsUrl: str | None = None  # CheckRun
    targetUrl: str | None = None  # StatusContext
    startedAt: str | None = None  # When a StatusContext was reported
    completedAt: str | None = None  # CheckRun
    id: str | None = None  # Only `fetch_check_rollup` provides it


class IdentifiedRollupItem(RollupItem):
    id: NonBlankStr


class RequiredCheck(_WireModel):
    name: str
    state: str
    bucket: str


class PrView(_WireModel):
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
    statusCheckRollup: tuple[RollupItem, ...] | None = None
    mergeCommit: CommitRef | None = None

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


class PullRequestMergeDetails(_WireModel):
    """Validate the GitHub response fields used to verify a merge and report PR stats."""

    is_merged: StrictBool = Field(validation_alias="merged")
    head_sha: NonBlankStr = Field(validation_alias=AliasPath("head", "sha"))
    merge_commit_sha: NonBlankStr | None = None
    files_changed: StrictInt = Field(ge=0, validation_alias="changed_files")
    lines_added: StrictInt = Field(ge=0, validation_alias="additions")
    lines_deleted: StrictInt = Field(ge=0, validation_alias="deletions")
    commit_count: StrictInt = Field(ge=0, validation_alias="commits")


class PageInfo(_WireModel):
    hasNextPage: StrictBool


class ThreadComment(_WireModel):
    fullDatabaseId: _PositiveId
    author: Actor | None = None
    body: str | None = None
    url: str | None = None
    createdAt: NonBlankStr
    updatedAt: str | None = None


class ThreadComments(_WireModel):
    pageInfo: PageInfo
    nodes: tuple[ThreadComment, ...]


class ReviewThread(_WireModel):
    isResolved: StrictBool
    isOutdated: StrictBool
    path: str | None = None
    line: StrictInt | None = None
    originalLine: StrictInt | None = None
    comments: ThreadComments


class ReviewThreadConnection(_WireModel):
    nodes: tuple[ReviewThread, ...]


class GraphQlPullRequest(_WireModel):
    reviewThreads: ReviewThreadConnection | None = None


class CheckContextConnection(_WireModel):
    nodes: tuple[IdentifiedRollupItem, ...]


class CheckRollup(_WireModel):
    contexts: CheckContextConnection


class GraphQlCommit(_WireModel):
    statusCheckRollup: CheckRollup | None = None


class GraphQlRepository(_WireModel):
    pullRequest: GraphQlPullRequest | None = None
    commit: GraphQlCommit | None = None


class GraphQlData(_WireModel):
    repository: GraphQlRepository | None = None


class GraphQlPage(_WireModel):
    data: GraphQlData | None = None
    errors: list[Any] | None = None


class RestReview(_WireModel):
    id: _PositiveId
    state: str | None = None
    submitted_at: str | None = None
    body: str | None = None
    html_url: str | None = None
    user: Actor | None = None


class RestIssueComment(_WireModel):
    id: _PositiveId
    body: str | None = None
    updated_at: str | None = None
    created_at: NonBlankStr
    html_url: str | None = None
    user: Actor | None = None


class ReplyPayload(_WireModel):
    id: _PositiveId


class RestReply(ReplyPayload):
    body: str | None = None
    in_reply_to_id: _PositiveId | None = None
    user: Actor | None = None


class RepoMergeMethods(_WireModel):
    squashMergeAllowed: StrictBool
    mergeCommitAllowed: StrictBool
    rebaseMergeAllowed: StrictBool


class CompareCommitInner(_WireModel):
    message: str | None = None


class CompareCommit(_WireModel):
    sha: str | None = None
    commit: CompareCommitInner | None = None


class ComparePayload(_WireModel):
    ahead_by: StrictInt | None = None
    commits: tuple[CompareCommit, ...] = ()


class CheckSuiteApp(_WireModel):
    name: str | None = None


class CheckSuite(_WireModel):
    status: str | None = None
    latest_check_runs_count: StrictInt
    app: CheckSuiteApp | None = None


class CheckSuitesPage(_WireModel):
    check_suites: tuple[CheckSuite, ...]


_PR_VIEW_FIELDS = ",".join(PrView.model_fields)
_REQUIRED_CHECK_FIELDS = ",".join(RequiredCheck.model_fields)
_REPO_MERGE_FIELDS = ",".join(RepoMergeMethods.model_fields)
_PR_LIST_ADAPTER = TypeAdapter(tuple[PrView, ...])
_REQUIRED_CHECKS_ADAPTER = TypeAdapter(tuple[RequiredCheck, ...])
_GRAPHQL_PAGES_ADAPTER = TypeAdapter(tuple[GraphQlPage, ...])
_REST_REVIEW_PAGES_ADAPTER = TypeAdapter(tuple[tuple[RestReview, ...], ...])
_REST_COMMENT_PAGES_ADAPTER = TypeAdapter(tuple[tuple[RestIssueComment, ...], ...])
_REST_REPLY_PAGES_ADAPTER = TypeAdapter(tuple[tuple[RestReply, ...], ...])
_CHECK_SUITES_PAGES_ADAPTER = TypeAdapter(tuple[CheckSuitesPage, ...])


def _parse_json[T](stdout: str, validate: Callable[[str], T], context: str) -> T:
    try:
        return validate(stdout)
    except ValidationError as exc:
        raise GitHubError(f"Invalid JSON from {context}: {exc}") from exc


def _run_gh(
    checkout: Path,
    *args: str,
    check: bool = True,
    attempts: int = retry.DEFAULT_ATTEMPTS,
) -> subprocess.CompletedProcess[str]:
    """Run `gh` with interruptible backoff on transient transport/API errors."""
    return retry.retry_external(
        cli_label("gh", *args),
        lambda: run_once(checkout, "gh", *args, check=check),
        attempts=attempts,
    )


def _fetch_rest_pages[T](
    checkout: Path, endpoint: str, adapter: TypeAdapter[tuple[tuple[T, ...], ...]]
) -> list[T]:
    """Fetch and flatten paginated GitHub REST JSON array pages."""
    proc = _run_gh(checkout, "api", "--paginate", "--slurp", endpoint)
    pages = _parse_json(proc.stdout, adapter.validate_json, f"gh api {endpoint}")
    return [item for page in pages for item in page]


def view_pr(
    checkout: Path, pr_number: int | None = None, *, attempts: int = retry.DEFAULT_ATTEMPTS
) -> PrView:
    args = ["pr", "view"]
    if pr_number is not None:
        args.append(str(pr_number))
    args.extend(["--json", _PR_VIEW_FIELDS])
    return _parse_json(
        _run_gh(checkout, *args, attempts=attempts).stdout,
        PrView.model_validate_json,
        f"gh {' '.join(args)} in {checkout}",
    )


def list_open_prs(checkout: Path, head_branch: str) -> tuple[PrView, ...]:
    args = (
        "pr",
        "list",
        "--head",
        head_branch,
        "--state",
        "open",
        "--limit",
        "2",
        "--json",
        _PR_VIEW_FIELDS,
    )
    return _parse_json(
        _run_gh(checkout, *args).stdout,
        _PR_LIST_ADAPTER.validate_json,
        f"gh {' '.join(args)} in {checkout}",
    )


def fetch_required_checks(checkout: Path, pr_number: int) -> tuple[RequiredCheck, ...] | None:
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
    return (
        _parse_json(proc.stdout, _REQUIRED_CHECKS_ADAPTER.validate_json, "gh pr checks --required")
        or None
    )


def fetch_check_suites(checkout: Path, head_sha: str) -> tuple[CheckSuite, ...]:
    """Fetch commit check suites; warn and return empty on non-transient API errors."""
    endpoint = f"repos/{{owner}}/{{repo}}/commits/{quote(head_sha, safe='')}/check-suites"
    proc = _run_gh(checkout, "api", "--paginate", "--slurp", endpoint, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        logger.warning("Could not query check suites for %s: %s", head_sha[:12], detail)
        return ()
    pages = _parse_json(
        proc.stdout, _CHECK_SUITES_PAGES_ADAPTER.validate_json, f"gh api {endpoint}"
    )
    return tuple(suite for page in pages for suite in page.check_suites)


def compare_commits(checkout: Path, head_sha: str, base_branch: str) -> ComparePayload | None:
    """Best-effort short-timeout GitHub compare query between `head_sha` and `base_branch`."""
    encoded_base = quote(base_branch, safe="")
    try:
        with retry.scope(timeout=_COMPARE_TIMEOUT_SECONDS):
            proc = _run_gh(
                checkout,
                "api",
                f"repos/{{owner}}/{{repo}}/compare/{head_sha}...{encoded_base}",
                check=False,
                attempts=1,
            )
    except GitHubError as exc:
        logger.warning("gh compare failed for %s...%s: %s", head_sha[:12], base_branch, exc)
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        logger.warning(
            "gh compare returned %d for %s...%s", proc.returncode, head_sha[:12], base_branch
        )
        return None
    try:
        return ComparePayload.model_validate_json(proc.stdout)
    except ValidationError as exc:
        logger.warning(
            "Invalid gh compare payload for %s...%s: %s", head_sha[:12], base_branch, exc
        )
        return None


def update_pr_branch_once(checkout: Path, pr_number: int, *, expected_head_sha: str) -> None:
    """Issue one unretried GitHub update-branch PUT (callers reconcile asynchronously)."""
    run_once(
        checkout,
        "gh",
        "api",
        f"repos/{{owner}}/{{repo}}/pulls/{pr_number}/update-branch",
        "--method",
        "PUT",
        "-f",
        f"expected_head_sha={expected_head_sha}",
    )


def _fetch_graphql_pages(checkout: Path, query: str, *variables: str) -> tuple[GraphQlPage, ...]:
    proc = _run_gh(
        checkout,
        "api",
        "--paginate",
        "--slurp",
        "graphql",
        "-F",
        "owner={owner}",
        "-F",
        "repo={repo}",
        *variables,
        "-f",
        f"query={query}",
    )
    pages = _parse_json(proc.stdout, _GRAPHQL_PAGES_ADAPTER.validate_json, "gh api graphql")
    for page in pages:
        if page.errors:
            raise GitHubError(f"GraphQL errors from gh api graphql: {page.errors!r}")
    return pages


def fetch_review_thread_pages(checkout: Path, pr_number: int) -> tuple[GraphQlPage, ...]:
    return _fetch_graphql_pages(checkout, _PR_THREADS_QUERY, "-F", f"pr={pr_number}")


def fetch_check_rollup(checkout: Path, head_sha: str) -> tuple[RollupItem, ...]:
    """Fetch every check run and commit status on `head_sha` with its GitHub ID."""
    items: list[RollupItem] = []
    for page in _fetch_graphql_pages(checkout, _CHECK_ROLLUP_QUERY, "-f", f"head={head_sha}"):
        commit = page.data.repository.commit if page.data and page.data.repository else None
        if commit is None:
            raise GitHubError(f"GitHub returned no check details for commit {head_sha}")
        if commit.statusCheckRollup:
            items.extend(commit.statusCheckRollup.contexts.nodes)
    return tuple(items)


def fetch_pr_reviews(checkout: Path, pr_number: int) -> list[RestReview]:
    return _fetch_rest_pages(
        checkout,
        f"repos/{{owner}}/{{repo}}/pulls/{pr_number}/reviews",
        _REST_REVIEW_PAGES_ADAPTER,
    )


def fetch_issue_comments(checkout: Path, pr_number: int) -> list[RestIssueComment]:
    return _fetch_rest_pages(
        checkout,
        f"repos/{{owner}}/{{repo}}/issues/{pr_number}/comments",
        _REST_COMMENT_PAGES_ADAPTER,
    )


def fetch_comment_replies(checkout: Path, pr_number: int, *, is_thread: bool) -> list[RestReply]:
    stream = "pulls" if is_thread else "issues"
    return _fetch_rest_pages(
        checkout,
        f"repos/{{owner}}/{{repo}}/{stream}/{pr_number}/comments",
        _REST_REPLY_PAGES_ADAPTER,
    )


def fetch_viewer_login(checkout: Path) -> str:
    viewer = _parse_json(
        _run_gh(checkout, "api", "user").stdout, Actor.model_validate_json, "gh api user"
    )
    if not viewer.login:
        raise GitHubError("Could not identify the authenticated GitHub user")
    return viewer.login


def post_comment_once(
    checkout: Path,
    pr_number: int,
    *,
    body: str,
    thread_root_id: int | None = None,
) -> int:
    """Issue one unretried comment/reply POST (callers reconcile with an idempotency marker)."""
    if thread_root_id is not None:
        endpoint = f"repos/{{owner}}/{{repo}}/pulls/{pr_number}/comments/{thread_root_id}/replies"
    else:
        endpoint = f"repos/{{owner}}/{{repo}}/issues/{pr_number}/comments"
    proc = run_once(checkout, "gh", "api", endpoint, "-f", f"body={body}")
    return _parse_json(
        proc.stdout, ReplyPayload.model_validate_json, f"gh api {endpoint} in {checkout}"
    ).id


def view_repo_merge_methods(checkout: Path) -> RepoMergeMethods:
    args = ("repo", "view", "--json", _REPO_MERGE_FIELDS)
    return _parse_json(
        _run_gh(checkout, *args).stdout,
        RepoMergeMethods.model_validate_json,
        f"gh {' '.join(args)} in {checkout}",
    )


def merge_pr_once(checkout: Path, pr_number: int, *, method: str, head_sha: str) -> str | None:
    """Attempt one exact-head merge and return any non-transient rejection detail."""
    proc = run_once(
        checkout,
        "gh",
        "pr",
        "merge",
        str(pr_number),
        f"--{method}",
        "--match-head-commit",
        head_sha,
        check=False,
    )
    if proc.returncode:
        return (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
    return None


def fetch_pr_merge_details(checkout: Path, pr_number: int) -> PullRequestMergeDetails:
    endpoint = f"repos/{{owner}}/{{repo}}/pulls/{pr_number}"
    return _parse_json(
        _run_gh(checkout, "api", endpoint).stdout,
        PullRequestMergeDetails.model_validate_json,
        f"gh api {endpoint} in {checkout}",
    )
