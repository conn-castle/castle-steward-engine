"""Tests for `git_ops`, `github_client`, `github` PR orchestration, and Engine `retry`."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from uuid import uuid4

import pytest

from castle_steward_coding import git_ops, github, github_client, worktree
from castle_steward_coding.git_ops import GitError, is_ignored, run_git, verify_commit_lineage
from castle_steward_coding.github import (
    GitHubError,
    MergeMethodPreference,
    MergeOutcome,
    MergeResult,
    PrComment,
    PrReadiness,
    exact_head_merge,
    fetch_pr_comments,
    post_pr_comment_reply,
    pr_readiness,
    verify_shipped_pr,
    wait_for_readiness,
)
from castle_steward_engine import TransientExternalError, retry
from tests._fake_gh_cli import gh_comment, gh_tcomment
from tests.coding_fakes import (
    fake_polling_clock,
    gh_pr_state,
    gh_review,
    gh_suite,
    gh_thread,
    install_fake_gh,
    make_comment,
)
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")
_CI_OK = {"name": "ci", "status": "COMPLETED", "conclusion": "SUCCESS"}


def _prepare(repo: Path, pr_number: int, sha: str, **kw: Any) -> Callable[[], MergeOutcome]:
    return exact_head_merge(
        repo,
        expected=kw.pop("expected", None) or pr_readiness(repo, sha, pr_number),
        expected_comment_keys=kw.pop("expected_comment_keys", frozenset()),
        excluded_reply_ids=kw.pop("excluded_reply_ids", {}),
        **kw,
    )


def _merge(repo: Path, pr_number: int, sha: str, **kw: Any) -> MergeOutcome:
    return _prepare(repo, pr_number, sha, **kw)()


@pytest.mark.parametrize(
    ("ignore_rule", "expected"),
    [("/.agent-layer/cache\n", True), ("/.agent-layer/cache/\n", False)],
    ids=["ignored-symlink", "directory-only-rule"],
)
def test_is_ignored_checks_symlink_entry(tmp_path: Path, ignore_rule: str, expected: bool) -> None:
    repo = _init_repo(tmp_path, gitignore=ignore_rule)
    target, alias = tmp_path / "shared-cache", tmp_path / "alias"
    target.mkdir()
    cache = Path(".agent-layer/cache")
    (repo / cache).parent.mkdir()
    (repo / cache).symlink_to(target, target_is_directory=True)
    alias.symlink_to(tmp_path, target_is_directory=True)
    for rel in (cache / "steward-engine/probe.md", f"./{cache}/", cache):
        assert is_ignored(alias / repo.name, rel) is expected


def test_readiness_and_shipped_pr_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    gh = install_fake_gh(
        tmp_path / "gh",
        monkeypatch,
        gh_pr_state(11, sha, pending_views=2, pending_merge_state="BLOCKED", checks=[_CI_OK]),
    )
    with pytest.raises(ValueError, match="expected base_branch"):
        wait_for_readiness(
            repo, head=sha, pr_number=11, expected_base="dev", poll_seconds=0, timeout_seconds=1
        )
    assert gh.read()["views"] == 1
    ready = wait_for_readiness(repo, head=sha, pr_number=11, poll_seconds=0.01, timeout_seconds=1.0)
    assert (ready.ready, ready.pending, ready.reasons, gh.read()["views"]) == (True, False, (), 3)

    gh.write(
        gh_pr_state(
            12,
            sha,
            pending_views=1,
            pending_merge_state="UNSTABLE",
            pending_checks=[{"name": "ci", "status": "QUEUED", "conclusion": ""}],
            mergeStateStatus="BLOCKED",
            checks=[_CI_OK],
        )
    )
    assert pr_readiness(repo, sha, 12).pending is True
    blocked = pr_readiness(repo, sha, 12)
    assert (
        not blocked.ready and not blocked.pending and any("BLOCKED" in r for r in blocked.reasons)
    )

    base_pr = gh_pr_state(11, sha, isDraft=False)
    gh.write(base_pr)
    v = verify_shipped_pr(repo, expected_head=sha, expected_pr=11)
    assert (v.number, v.head, v.url) == (11, sha, base_pr["url"])
    gh.update(state="MERGED")
    assert verify_shipped_pr(repo, expected_head=sha, expected_pr=11) == v


def test_local_git_errors(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    non_git = tmp_path / "not-a-repo"
    non_git.mkdir()
    with pytest.raises(ValueError, match="git status"):
        verify_commit_lineage(non_git, baseline_sha=sha)
    (non_git / "cache").symlink_to(repo, target_is_directory=True)
    with pytest.raises(GitError, match=r"git check-ignore.*not a git repository"):
        is_ignored(non_git, "cache/probe.md")


@pytest.mark.parametrize(
    ("override", "pattern"),
    [
        ({"baseRefName": "dev"}, "targets 'dev'.*expected base_branch 'main'"),
        ({"isDraft": True}, "draft"),
        ({"state": "CLOSED"}, "expected OPEN"),
        ({"state": "MERGED", "headRefOid": "0" * 40}, "already merged at 0000"),
        ({"headRefOid": "0" * 40}, "does not match expected commit"),
        ({"headRefName": "other-branch"}, "does not match checked-out branch"),
        ({"number": 99}, "pull request not found"),
        ({"view_number": 99}, "does not match expected PR"),
        ({"gh_error": "no pull requests found"}, "Could not read pull request via gh"),
    ],
)
def test_reject_invalid_shipped_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: dict[str, Any], pattern: str
) -> None:
    repo = _init_worktree(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    install_fake_gh(tmp_path / "gh", monkeypatch, {**gh_pr_state(11, sha), **override})
    with pytest.raises(ValueError, match=pattern):
        verify_shipped_pr(repo, expected_head=sha, expected_pr=11, expected_base="main")


def test_fetch_pr_comments_pagination_grouping_and_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, "fb")
    sha = _git(repo, "rev-parse", "HEAD")

    def _gql(*threads: dict[str, Any]) -> dict[str, Any]:
        return {
            "data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": list(threads)}}}}
        }

    big_id = 4_745_174_531  # >32-bit GitHub fullDatabaseId
    t_open = gh_thread(
        gh_tcomment(big_id, "root note", "rev1"),
        gh_tcomment(11, "wf reply", "pr-owner", "2026T02Z", updated_at="2026T09Z"),
        gh_tcomment(12, "still need fix", "rev1", "2026T03Z", updated_at="2026T03:30Z"),
        path="a.py",
        line=None,
        original_line=7,
        outdated=True,
    )
    t_res = gh_thread(gh_tcomment(20, "resolved", "rev1"), path="b.py", line=3, resolved=True)
    gh_st = gh_pr_state(
        19,
        sha,
        graphql_pages=[_gql(t_open), _gql(t_res)],
        review_pages=[
            [
                gh_review(30, "PENDING", sha, "draft", "rev1"),
                gh_review(31, "DISMISSED", sha, "old", "rev1"),
                gh_review(32, "CHANGES_REQUESTED", "oldsha", "split", "rev1", "2026T02Z"),
                gh_review(34, "CHANGES_REQUESTED", "oldsha", "old req", "rev3", "2026T02Z"),
            ],
            [
                gh_review(33, "APPROVED", sha, "", "rev2", "2026T04Z"),
                gh_review(35, "APPROVED", sha, "", "rev3", "2026T05Z"),
            ],
        ],
        issue_comment_pages=[
            [
                gh_comment(40, "bot", "ci-bot", bot=True),
                gh_comment(41, "wf", "pr-owner", "2026T02Z"),
            ],
            [gh_comment(42, "human author note", "pr-owner", "2026T03Z")],
        ],
    )
    gh = install_fake_gh(tmp_path / "gh-fb", monkeypatch, gh_st)
    excl: dict[Literal["thread", "review", "comment"], set[int]] = {"thread": {11}, "comment": {41}}
    comments = fetch_pr_comments(repo, 19, excluded_reply_ids=excl)
    assert [(c.id, c.required) for c in comments] == [
        ("comment-40", False),
        ("comment-42", False),
        ("review-32", True),
        ("review-34", False),  # superseded by rev3's later empty-body APPROVED review
        (f"thread-{big_id}", True),
    ]
    th = comments[4]
    assert (th.location, th.outdated, th.updated_at) == ("a.py:7", True, "2026T03:30Z")
    assert th.body == "root note\n\nFollow-up (rev1):\nstill need fix"

    def merge_after_edit(previous: tuple[PrComment, ...]) -> MergeOutcome:
        gh.write(gh_st)
        keys = frozenset(github.feedback_keys(previous))
        return _merge(repo, 19, sha, expected_comment_keys=keys, excluded_reply_ids=excl)

    gh_st["review_pages"][0][2]["body"] = "split AND rename"
    updated = merge_after_edit(comments)
    assert isinstance(updated, tuple) and updated[2].key != comments[2].key

    gh_st["review_pages"][0][2]["body"] = "split"
    approval = gh_st["review_pages"][1].pop()
    reopened = merge_after_edit(comments)
    assert isinstance(reopened, tuple) and reopened[3].required
    gh_st["review_pages"][1].append(approval)
    assert isinstance(merge_after_edit(reopened), MergeResult)

    for bad_page, pattern in (
        (_gql(gh_thread(gh_tcomment(10, "huge"), has_next=True)), "exceeds 100 comments"),
        ({**_gql(), "errors": [{"message": "API rate limit exceeded"}]}, "GraphQL errors"),
        (
            {"data": {"repository": {"pullRequest": {"reviewThreads": None}}}},
            "reviewThreads payload",
        ),
        (_gql({"isResolved": False, "isOutdated": False, "comments": None}), "Invalid JSON"),
    ):
        gh.write({**gh_st, "graphql_pages": [bad_page]})
        with pytest.raises(GitHubError, match=pattern):
            fetch_pr_comments(repo, 19, excluded_reply_ids={})


def test_github_wire_validation_and_unstable_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_worktree(tmp_path, "wire")
    sha = _git(repo, "rev-parse", "HEAD")
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(15, sha, mergeStateStatus=""))
    missing = pr_readiness(repo, sha, 15)
    assert (
        not missing.ready and not missing.pending and any("MISSING" in r for r in missing.reasons)
    )
    for bad_checks in ("not-a-list", ["not-an-object"]):
        gh.write(gh_pr_state(15, sha, checks=bad_checks))
        with pytest.raises(GitHubError, match="Invalid JSON"):
            pr_readiness(repo, sha, 15)
    for bad_item in ({}, {"name": "ci", "status": "COMPLETED", "conclusion": None}):
        gh.write(gh_pr_state(15, sha, checks=[bad_item]))
        res = pr_readiness(repo, sha, 15)
        assert not res.ready and not res.pending and res.reasons
    gh.write(gh_pr_state(16, "", state="MERGED", headRefName="feat/task"))
    with pytest.raises(GitHubError, match="missing headRefOid"):
        worktree.cleanup_merged_branch(repo, 16)
    assert _git(repo, "branch", "--list", "feat/task") != ""

    checks = [_CI_OK, {"name": "opt-fail", "status": "COMPLETED", "conclusion": "FAILURE"}]
    link = "https://example.test/ci"
    req_pass = [{"name": "ci", "state": "SUCCESS", "bucket": "pass", "link": link}]
    gh.write(
        gh_pr_state(21, sha, mergeStateStatus="UNSTABLE", checks=checks, required_checks=req_pass)
    )
    ok = pr_readiness(repo, sha, 21)
    assert (ok.ready, ok.pending, ok.reasons) == (True, False, ())
    assert ok.checks[0].url == link
    merged = _merge(repo, 21, sha, merge_method="squash")
    assert isinstance(merged, MergeResult) and merged.status == "merged"

    gh.write(
        gh_pr_state(
            22,
            sha,
            mergeStateStatus="UNSTABLE",
            pending_merge_state="UNSTABLE",
            pending_views=2,
            pending_checks=[*checks, {"name": "mar", "status": "IN_PROGRESS"}],
            checks=checks,
            required_checks=req_pass,
        )
    )
    pend = pr_readiness(repo, sha, 22)
    assert not pend.ready and pend.pending and "check 'opt-fail' concluded FAILURE" in pend.reasons
    assert "check 'mar' is IN_PROGRESS" in pend.reasons
    assert wait_for_readiness(
        repo, head=sha, pr_number=22, poll_seconds=0.01, timeout_seconds=1
    ).ready

    for substr, extra in (
        ("mergeStateStatus is UNSTABLE", {}),
        (
            "mergeStateStatus is UNSTABLE",
            {"checks_exit": 8, "required_checks": [{"name": "HTTP 502"}]},
        ),
        ("mergeStateStatus is UNSTABLE", {"required_checks": []}),
        (
            "check 'ci' concluded FAILURE",
            {"required_checks": [{"name": "ci", "state": "FAILURE", "bucket": "fail"}]},
        ),
        ("state is CLOSED", {"state": "CLOSED", "mergeStateStatus": "UNKNOWN"}),
    ):
        gh.write(
            gh_pr_state(23, sha, **{"mergeStateStatus": "UNSTABLE", "checks": checks, **extra})
        )
        res = pr_readiness(repo, sha, 23)
        assert not res.ready and not res.pending and any(substr in r for r in res.reasons)


_INTERNAL = "Something went wrong while executing your query."


@pytest.mark.parametrize(
    ("command", "failure", "retries"),
    [
        ("gh", "HTTP 502", True),
        (
            "gh",
            "GraphQL: Something went wrong while executing your query on "
            "2026-12-26T15:46:54Z. Please include `abc` when reporting this issue.",
            True,
        ),
        ("gh", "gh: Something went wrong while executing your query. Please include ID.", True),
        (
            "gh",
            "warning\nrequest failed: GraphQL: Something went wrong while executing your query. "
            "This may be the result of a timeout, or it could be a GitHub bug.",
            True,
        ),
        ("gh", f"graphql: {_INTERNAL.lower()}", True),
        ("gh", f"GraphQL: {_INTERNAL}, Unknown field", False),
        ("gh", f"GraphQL: Unknown field, {_INTERNAL}", False),
        ("gh", f"gh: {_INTERNAL}\nResource not accessible by integration", False),
        ("graphql", [{"message": _INTERNAL}], True),
        ("graphql", [{"type": "INTERNAL", "message": "Server error"}], True),
        ("graphql", [{"message": _INTERNAL}, {"type": "FORBIDDEN"}], False),
        ("graphql", [{"message": _INTERNAL, "extensions": {"code": "undefinedField"}}], False),
        ("gh", "gh: Could not resolve to a Repository", False),
        ("gh", "GraphQL: Resource not accessible by integration", False),
        ("gh", "GraphQL: Field 'unknown' does not exist on type 'Query'", False),
        ("gh", "HTTP 429", True),
        ("gh", "API rate limit exceeded (HTTP 403)", True),
        *[("gh", f"HTTP {code}", False) for code in (400, 401, 403, 404, 422)],
        ("gh", FileNotFoundError(), False),
        (
            "ls-remote",
            "ssh: Could not resolve hostname github.com: Name or service not known",
            True,
        ),
        ("fetch", subprocess.TimeoutExpired("git", 60), True),
        ("rev-parse", subprocess.TimeoutExpired("git", 60), False),
    ],
)
def test_external_command_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    failure: str | Exception | list[dict[str, Any]],
    retries: bool,
) -> None:
    sleeps: list[float] = []
    ready = gh_pr_state(1, "abc", isDraft=False, mergeStateStatus="CLEAN")

    def run(args: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if isinstance(failure, list):
            if sleeps:
                return subprocess.CompletedProcess(args, 0, "[]", "")
            body = json.dumps([{"errors": failure}])
            detail = failure[0].get("message", "Request failed")
            return subprocess.CompletedProcess(args, 1, body, f"gh: {detail}")
        if sleeps:
            return subprocess.CompletedProcess(args, 0, json.dumps(ready), "")
        if isinstance(failure, Exception):
            raise failure
        return subprocess.CompletedProcess(args, 1, "", failure)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(retry, "interruptible_sleep", lambda d, _s=None: sleeps.append(d))
    op: partial[Any]
    if command == "graphql":
        op = partial(github_client.fetch_review_thread_pages, tmp_path, 1)
    elif command == "gh":
        op = partial(pr_readiness, tmp_path, "abc", 1)
    else:
        op = partial(run_git, tmp_path, command, "origin")
    if retries:
        op()
    else:
        with pytest.raises(GitHubError if command in ("gh", "graphql") else GitError):
            op()
    assert sleeps == ([5] if retries else [])


def test_readiness_retries_use_remaining_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeouts: list[float] = []

    def _fail(args: list[str], *, timeout: float, **_kw: Any) -> subprocess.CompletedProcess[str]:
        timeouts.append(timeout)
        return subprocess.CompletedProcess(args, 1, "", "HTTP 503")

    with monkeypatch.context() as patch:
        sleeps = fake_polling_clock(patch)
        patch.setattr(subprocess, "run", _fail)
        with pytest.raises(GitHubError, match="HTTP 503"):
            wait_for_readiness(tmp_path, head="abc", poll_seconds=1, timeout_seconds=6)
    assert timeouts == [6, 1] and sleeps == [5, 1]


def test_reply_deduplication_is_scoped_to_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(7, "abc"))
    comment = make_comment(12, kind="comment", body="Feedback", url="", required=False)
    reply = partial(post_pr_comment_reply, tmp_path, 7, comment, "Thanks")
    assert reply() != reply()
    jid = uuid4()
    assert reply(job_id=jid) == reply(job_id=jid)


@pytest.mark.parametrize("cancel", [False, True])
def test_external_backoff(monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    sleeps: list[float] = []
    clock = SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleeps.append)
    monkeypatch.setattr(retry, "time", clock)

    def fail() -> None:
        raise TransientExternalError("service offline")

    def stop() -> None:
        if sleeps:
            raise InterruptedError("paused")

    with (
        retry.scope(stop_check=stop if cancel else None),
        pytest.raises(InterruptedError if cancel else TransientExternalError),
    ):
        retry.retry_external("req", fail, attempts=5, max_delay=12)
    assert sleeps == ([0.2] if cancel else [5, 10, 12, 12])


def test_retry_scope_limits() -> None:
    with pytest.raises(ValueError, match="not both"), retry.scope(deadline=1.0, timeout=1.0):
        pass
    with pytest.raises(ValueError, match="positive"), retry.scope(max_attempts=0):
        pass
    with retry.scope(deadline=10.0), retry.scope(deadline=20.0):
        assert retry.current_deadline() == 10.0


@pytest.mark.parametrize(
    ("code", "changes", "status", "attempts"),
    [
        (502, {}, "merged", 2),
        (502, {"state": "MERGED"}, "merged", 1),
        (502, {"state": "MERGED", "gh_error_once": "HTTP 503"}, "merged", 1),
        (422, {"state": "MERGED"}, "merged", 1),
        (422, {"headRefOid": "def"}, "readiness_changed", 1),
        (422, {}, None, 1),
        (422, {"gh_error": "HTTP 502"}, None, 1),
        (422, {"mergeStateStatus": "UNSTABLE", "checks_error": "HTTP 502"}, None, 1),
    ],
)
def test_merge_reconciles_failed_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    changes: dict[str, str],
    status: str | None,
    attempts: int,
) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    gh = install_fake_gh(
        tmp_path / "gh", monkeypatch, gh_pr_state(7, sha, merge_failure=(code, changes))
    )
    sleeps: list[float] = []
    monkeypatch.setattr(retry, "interruptible_sleep", lambda d, _s=None: sleeps.append(d))
    if status is None:
        with pytest.raises(GitHubError, match="HTTP 422"):
            _merge(repo, 7, sha)
    else:
        res = _merge(repo, 7, sha)
        if status == "readiness_changed":
            assert isinstance(res, PrReadiness) and res.head_sha == "def"
        else:
            assert isinstance(res, MergeResult) and (res.status, res.head_sha) == (status, sha)
    assert gh.read()["merge_attempts"] == attempts
    assert sleeps == ([5] if code == 502 else []) + ([10] if "gh_error_once" in changes else [])


def test_merge_idempotent_already_merged_and_auto_detects_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    gh = install_fake_gh(
        tmp_path / "gh", monkeypatch, gh_pr_state(5, sha, state="MERGED", mergeCommit="abc123")
    )
    res = _merge(repo, 5, sha)
    assert isinstance(res, MergeResult) and (res.status, res.merge_commit_sha) == (
        "merged",
        "abc123",
    )
    assert gh.read().get("merges", 0) == 0

    methods: tuple[tuple[MergeMethodPreference, int], ...] = (("auto", 1), ("merge", 0))
    for method, views in methods:
        gh.write({**gh_pr_state(7, sha), "squashMergeAllowed": False, "rebaseMergeAllowed": False})
        res = _merge(repo, 7, sha, merge_method=method)
        saved = gh.read()
        assert (
            isinstance(res, MergeResult)
            and res.status == "merged"
            and saved["merge_method"] == "--merge"
            and saved.get("repo_views", 0) == views
        )


def test_admin_merge_skips_only_what_was_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    failed = {**_CI_OK, "conclusion": "FAILURE", "workflowName": "CI", "startedAt": "1"}
    state = gh_pr_state(7, sha, mergeable="MERGEABLE", mergeStateStatus="BLOCKED")
    state |= {"viewerPermission": "ADMIN", "checks": [failed]}
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, state)
    shown = pr_readiness(repo, sha, 7)
    gh.update(reviewDecision="REVIEW_REQUIRED")
    earlier = pr_readiness(repo, sha, 7)
    remembered = shown.keep_review_requirement(earlier)
    assert remembered.known_reasons == earlier.reasons
    assert remembered.allows_merge(earlier, admin=True)
    assert not shown.allows_merge(earlier, admin=True)
    merge = partial(_merge, repo, 7, sha, expected=remembered, admin=True)
    review = {"reviewDecision": "CHANGES_REQUESTED", "checks": [_CI_OK]}
    changes: tuple[tuple[dict[str, Any], bool], ...] = (
        ({"mergeable": "CONFLICTING"}, False),
        ({"mergeStateStatus": "UNKNOWN"}, False),
        ({"isDraft": True}, False),
        ({"headRefOid": "def"}, False),
        ({"mergeStateStatus": "UNSTABLE", **review}, True),
        ({"reviewDecision": "CHANGES_REQUESTED"}, True),
        ({"checks": [failed, failed]}, True),
        ({"checks": [{**failed, "workflowName": "Nightly"}]}, True),
        ({"checks": [{**failed, "startedAt": "2"}]}, True),
    )
    for change, offered in changes:
        gh.write({**state, **change})
        live = merge()
        assert isinstance(live, PrReadiness) and live.can_admin_merge is offered, change
    gh.write({**state, "viewerPermission": None})
    assert not pr_readiness(repo, sha, 7).can_admin_merge
    gh.write({**state, "mergeStateStatus": "CLEAN", "checks": []})
    assert isinstance(merge(), MergeResult) and not gh.read()["admin_merge"]

    # Once the PR is seen ready, a withdrawn approval is new, even during a merge-lock wait.
    ready = {**state, "mergeStateStatus": "CLEAN", "reviewDecision": "APPROVED", "checks": []}
    withdrawn = {**state, "reviewDecision": "REVIEW_REQUIRED"}
    gh.write({**ready, "merge_failure": [github._MERGE_IN_PROGRESS_MESSAGE, {}]})
    attempt = _prepare(repo, 7, sha, expected=remembered, admin=True)
    with pytest.raises(github.MergeInProgressError):
        attempt()
    gh.write(withdrawn)
    assert isinstance(attempt(), PrReadiness) and "merge_attempts" not in gh.read()
    gh.write(ready)

    def withdraw(*_: object, **__: object) -> tuple[PrComment, ...]:
        gh.write(withdrawn)
        return ()

    with monkeypatch.context() as patch:
        patch.setattr(github, "fetch_pr_comments", withdraw)
        assert isinstance(merge(), PrReadiness) and "merge_attempts" not in gh.read()
    gh.write(state)

    # A comment posted while the merge method is looked up stops the merge.
    def lookup(*_: object) -> str:
        gh.update(review_threads=[gh_thread(gh_tcomment(901, "late"))])
        return "squash"

    monkeypatch.setattr(github, "_resolve_merge_method", lookup)
    assert isinstance(merge(), tuple) and "merge_attempts" not in gh.read()


def test_polling_carries_a_review_requirement_until_it_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    required = {"reviewDecision": "REVIEW_REQUIRED"}
    settled = gh_pr_state(1, "sha", mergeStateStatus="BLOCKED", checks=[_CI_OK])
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, {**settled, **required})
    prior = pr_readiness(tmp_path, "sha", 1)
    monkeypatch.setattr(retry, "interruptible_sleep", lambda *_: gh.write(settled))
    wait = partial(wait_for_readiness, tmp_path, head="sha", poll_seconds=1, timeout_seconds=60)
    for earlier, first_poll, kept in (
        (None, required, True),
        (prior, {"mergeStateStatus": "UNKNOWN"}, True),
        (prior, {"reviewDecision": "APPROVED"}, False),
        (prior, {"mergeStateStatus": "UNSTABLE"}, False),
    ):
        gh.write({**settled, **first_poll, "checks": [{"name": "ci", "status": "IN_PROGRESS"}]})
        final = wait(earlier=earlier)
        assert not final.pending and final.reasons == ("PR #1 mergeStateStatus is BLOCKED",)
        assert ("Review approval required" in final.known_reasons) is kept, first_poll


def test_check_registration_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    delays = fake_polling_clock(monkeypatch)
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, gh_pr_state(1, "sha"))
    run = {"name": "review", "status": "IN_PROGRESS", "conclusion": ""}

    def registering(**fields: Any) -> dict[str, Any]:
        suite = {**gh_suite("Review App"), **fields}
        return {"check_suites_by_view": {"1": [suite]}, "checks_by_view": {"2": [run]}}

    silent = {"check_suites": [gh_suite("Preview App")]}
    opt = {"name": "optional", "status": "COMPLETED", "conclusion": "SUCCESS"}
    blocked = {"mergeStateStatus": "BLOCKED", "checks": [opt]}
    wait = partial(wait_for_readiness, tmp_path, head="sha", pr_number=1, timeout_seconds=1800)
    for extra, poll, reg, waited, ready in (
        ({}, 5, True, 0, True),
        (registering(), 5, True, 10, True),
        (registering(latest_check_runs_count=1), 5, True, 5, True),
        ({"check_suites_error": "HTTP 403: missing Checks: read"}, 5, True, 0, True),
        (silent, 90, True, 30, True),
        (silent, 5, False, 0, True),
        (blocked, 90, True, 30, False),
        ({**blocked, "checks": [{**opt, "conclusion": "FAILURE"}]}, 90, True, 0, False),
        ({**blocked, "reviewDecision": "CHANGES_REQUESTED"}, 90, True, 0, False),
    ):
        delays.clear()
        gh.write(gh_pr_state(1, "sha", **extra))
        r = wait(poll_seconds=poll, wait_for_registration=reg)
        assert (r.eligible, r.pending, sum(delays)) == (ready, False, waited)
    assert "Preview App" in caplog.text and "HTTP 403" in caplog.text
    gh.write(gh_pr_state(1, "sha", **silent))
    assert pr_readiness(tmp_path, "sha", 1, registering=True).pending


def test_retarget_stops_base_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_worktree(tmp_path, "retarget")
    head = git_ops.head_sha(repo)
    data = gh_pr_state(1, head, mergeStateStatus="BEHIND", updated_head="unexpected")
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, data)
    expected = pr_readiness(repo, head, 1)
    gh.write({**data, "baseRefName": "release"})
    with pytest.raises(GitHubError, match="branches changed"):
        github.request_base_update(repo, expected, poll_seconds=1, check_stop=lambda: None)
    assert gh.read()["headRefOid"] == head


def test_idle_pending_status_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    delays = fake_polling_clock(monkeypatch)
    repo, head = tmp_path, "sha"
    parked = [_CI_OK, {"context": "ready-for-merge", "state": "PENDING"}]
    admin = {"mergeable": "MERGEABLE", "viewerPermission": "ADMIN"}
    state = partial(gh_pr_state, 61, head, mergeStateStatus="BLOCKED", checks=parked, **admin)
    gh = install_fake_gh(tmp_path / "gh", monkeypatch, state())
    wait = partial(wait_for_readiness, repo, head=head, pr_number=61, timeout_seconds=120)
    for extra in (
        {"name": "e2e", "status": "IN_PROGRESS"},
        {"context": "deploy", "state": "EXPECTED"},
    ):
        delays.clear()
        gh.write(state(checks=[*parked, extra]))
        assert wait(poll_seconds=90).pending
        # Admin permission is looked up once, not on every poll.
        assert sum(delays) == 120 and gh.read()["repo_views"] == 1
    delays.clear()
    other = [{"context": "other", "state": "PENDING"}]
    linked = [_CI_OK, {**parked[1], "targetUrl": "https://example.test/ready"}]
    gh.write(state(checks_by_view={"1": other, "2": linked}))
    changed = wait(poll_seconds=30)
    assert not changed.pending and not changed.ready and sum(delays) == 90


def test_cli_label_and_single_arg_gh_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from castle_steward_coding import _git_cli, github_client

    cases: tuple[tuple[Literal["git", "gh"], tuple[str, ...], str], ...] = (
        ("git", (), "git"),
        ("git", ("fetch", "origin", "abc"), "git fetch"),
        ("gh", (), "gh"),
        ("gh", ("status",), "gh status"),
        ("gh", ("api", "repos/o/r"), "gh api"),
        ("gh", ("pr", "view", "1"), "gh pr view"),
    )
    for program, args, expected in cases:
        assert _git_cli.cli_label(program, *args) == expected

    def fail_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "HTTP 401")

    monkeypatch.setattr(subprocess, "run", fail_run)
    with pytest.raises(GitHubError, match="gh status failed"):
        github_client._run_gh(tmp_path, "status", attempts=1)


def test_pre_upgrade_diff_stats_checkpoint_deserializes_under_strict_msgpack() -> None:
    import sqlite3

    import ormsgpack
    from langgraph.checkpoint.serde.jsonplus import EXT_PYDANTIC_V2, _msgpack_enc
    from langgraph.checkpoint.sqlite import SqliteSaver

    from castle_steward_engine import load_workflows
    from castle_steward_engine.graph_builder import build_state_graph

    old_payload = ormsgpack.packb(
        {
            "final_diff": ormsgpack.Ext(
                EXT_PYDANTIC_V2,
                _msgpack_enc(
                    (
                        "castle_steward_coding.github",
                        "DiffStats",
                        {"files": 2, "added": 10, "deleted": 3},
                        "model_validate_json",
                    )
                ),
            )
        }
    )
    conn = sqlite3.connect(":memory:")
    try:
        saver = SqliteSaver(conn)
        for name, wf in sorted(load_workflows().items()):
            graph = build_state_graph(wf, checkpointer=saver)
            cp = graph._state_checkpointer({"configurable": {"thread_id": name}})
            decoded = cp.serde.loads_typed(("msgpack", old_payload))
            assert decoded["final_diff"] == github.DiffStats(files=2, added=10, deleted=3)
            assert isinstance(decoded["final_diff"], github.DiffStats)
    finally:
        conn.close()
