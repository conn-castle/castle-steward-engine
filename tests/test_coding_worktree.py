"""Tests for linked worktree safety guards, creation, review checkout integrity, and cleanup."""

from __future__ import annotations

import fcntl
import itertools
import os
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from pydantic import ValidationError

from castle_steward_coding import CodeInput, CodeState, TaskAssessment, git_ops, review, worktree
from castle_steward_coding.git_ops import GitError
from castle_steward_coding.models import CodeRevision
from castle_steward_coding.roles import CODER
from castle_steward_engine import JobStateError
from castle_steward_engine.errors import AgentLayerError
from castle_steward_engine.sdk import events, retry, waits
from castle_steward_engine.sdk.providers import ReadinessOption
from castle_steward_engine.testing import FakeTurnContext, fake_options
from tests.coding_fakes import (
    AGENTS_WITH_SKILLS,
    ASSESS_LOW,
    base_input,
    coding_engine,
    coding_handler,
    coding_job,
    fake_al,
    gh_pr_state,
    install_fake_gh,
    start_error,
)
from tests.conftest import commit as _commit
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo
from tests.conftest import init_repo_with_origin as _init_repo_with_origin
from tests.conftest import init_worktree as _init_worktree

pytestmark = pytest.mark.usefixtures("isolate_git_env")


@pytest.mark.parametrize(
    ("collect", "mutation", "error"),
    [
        (False, "commit", "expected"),
        (False, "detach", "detached HEAD"),
        (False, "modified", "uncommitted"),
        (False, "merge", "Unfinished Git operation"),
        (True, "merge", "Unfinished Git operation"),
        (True, "default", "default branch"),
        (True, "modified", "uncommitted"),
        (True, "staged", "uncommitted"),
        (True, "untracked", "uncommitted"),
        (True, "untracked+cache", "uncommitted"),
        (True, "modified+cache", "uncommitted"),
        (True, "different+cache", "expected"),
        (True, "busy+cache", "Cannot restore review branch 'feat/task'"),
        (True, "moved+cache", "no longer points"),
        (True, "other+cache", "expected 'feat/task'"),
    ],
)
def test_review_rejects_changed_checkout(
    tmp_path: Path, collect: bool, mutation: str, error: str
) -> None:
    mutation, _, cache = mutation.partition("+")
    repo = _init_worktree(tmp_path)
    head = _commit(repo, "file", "original", "review")
    state = CodeState(
        input=CodeInput(task="Review", checkout=repo),
        revisions=(
            CodeRevision(
                base_sha=_git(repo, "rev-parse", "HEAD^"), head_sha=head, review_branch="feat/task"
            ),
        ),
    )
    if (collect and mutation != "merge") or mutation == "detach":
        _git(repo, "switch", "--detach", "HEAD^" if mutation == "different" else "HEAD")
    if mutation == "commit":
        _commit(repo, "file", "new", "new")
    elif mutation == "busy":
        _git(repo, "worktree", "add", str(tmp_path / "busy"), "feat/task")
    elif mutation == "default":
        _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/feat/task")
    elif mutation == "merge":
        _git(repo, "switch", "-c", "empty")
        _git(repo, "commit", "--allow-empty", "-m", "empty")
        _git(repo, "switch", "-")
        _git(repo, "merge", "--no-commit", "--no-ff", "empty")
        assert not _git(repo, "status", "--porcelain")
    elif mutation == "moved":
        _git(repo, "branch", "-f", "feat/task", "HEAD^")
    elif mutation == "other":
        _git(repo, "switch", "-c", "other")
    elif mutation in ("modified", "staged", "untracked"):
        (repo / ("new" if mutation == "untracked" else "file")).write_text("changed")
        if mutation == "untracked":
            _git(repo, "config", "status.showUntrackedFiles", "no")
            assert not git_ops.dirty_status(repo)
        if mutation == "staged":
            _git(repo, "add", "file")
    if cache:
        (repo / "__pycache__").mkdir()
        (repo / "__pycache__/m.pyc").touch()
    step = review._step_collect_code_reviews if collect else review._step_dispatch_code_review
    before = _git(repo, "status", "--porcelain", "--branch")
    with pytest.raises(ValueError, match=error):
        step(state, Mock(), safe_worktree=True, allow_reviewer_fallback=False)
    assert _git(repo, "status", "--porcelain", "--branch") == before


def test_review_checkout_invalidation_caches_and_no_branch(tmp_path: Path) -> None:
    repo = _init_worktree(tmp_path)
    restored = False
    caches = ("pkg/__pycache__/m.cpython-315.pyc", ".pytest_cache/v/cache/lastfailed", "old.pyo")

    def on_review(ctx: FakeTurnContext) -> dict[str, Any]:
        for name in caches if restored else ("scratch",):
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).touch()
        return {"summary": "fresh" if restored else "suspect"}

    with coding_job(tmp_path, "code", base_input(repo), fake_al(submit_code_review=on_review)) as (
        eng,
        jid,
    ):
        with pytest.raises(ValueError, match="uncommitted"):
            eng.run(jid)
        (repo / "scratch").unlink()
        restored = True
        eng.resume(jid)
        done = eng.run(jid)
        warnings = [e for e in eng.events(jid) if isinstance(e, events.JobWarningEvent)]
    assert done.phase == "completed"
    state = CodeState.model_validate(done.state)
    assert {r.summary for r in state.code_reviews} == {"suspect", "fresh"}
    assert {
        r.summary for r in state.code_reviews_for(state.revision, state.revisions[-1].head_sha)
    } == {"fresh"}
    assert state.code_reviews_clean(head_sha=state.head) and len(state.review_invalidations) == 1
    [warning] = [w for w in warnings if w.code == "review_python_caches_removed"]
    assert all(name in warning.message for name in caches)
    assert not any((repo / n).exists() for n in ("pkg/__pycache__", ".pytest_cache", "old.pyo"))

    # Legacy checkpoints without recorded review_branch still guard detached HEAD.
    head = git_ops.head_sha(repo)
    assert worktree.verify_review_checkout(repo, head, None) == (False, [])
    _git(repo, "switch", "--detach", head)
    (repo / "m.pyc").touch()
    with pytest.raises(ValueError, match="detached HEAD"):
        worktree.verify_review_checkout(repo, head, None)
    assert worktree.verify_review_checkout(repo, head, "feat/task") == (True, ["m.pyc"])
    assert _git(repo, "branch", "--show-current") == "feat/task" and not (repo / "m.pyc").exists()


@pytest.mark.parametrize(
    ("crash_after_add", "options"), [(False, {}), (True, {"base_branch": "release/staging"})]
)
def test_worktree_creation_from_dirty_main_and_merge_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_after_add: bool, options: dict[str, str]
) -> None:
    repo, origin = _init_repo_with_origin(tmp_path, "main-dirty")
    pusher = tmp_path / "pusher"
    _git(tmp_path, "clone", str(origin), str(pusher))
    origin_head = _commit(pusher, "upstream.txt", "from-origin\n", "upstream")
    target = options.get("base_branch", "main")
    _git(pusher, "push", "origin", f"HEAD:refs/heads/{target}")

    local_main_sha = _git(repo, "rev-parse", "HEAD")
    wip = {"README.md": "dirty wip\n", ".gitignore": "# no ignore\n", "wip.txt": "untracked\n"}
    for name, content in wip.items():
        (repo / name).write_text(content, encoding="utf-8")

    expected_wt = (repo / ".agent-layer/worktrees/feat-engine-owned-worktrees").resolve()
    gh = install_fake_gh(
        tmp_path / "gh-wt",
        monkeypatch,
        gh_pr_state(41, headRefName="feat/engine-owned-worktrees", baseRefName=target),
    )
    base = coding_handler(gh=gh, branch_name="feat/engine-owned-worktrees", difficulty="high")
    seen_workdirs: list[tuple[str, Path]] = []
    real_run_git = worktree.run_git

    def interrupted_add(
        checkout: Path, *args: str, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        if args[:2] == ("worktree", "remove"):
            fd = os.open(repo, os.O_RDONLY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
        if args[:2] == ("worktree", "add") and "-b" in args:
            if crash_after_add:
                real_run_git(checkout, *args, check=check)
            raise RuntimeError("interrupted worktree creation")
        return real_run_git(checkout, *args, check=check)

    def handler(ctx: FakeTurnContext) -> Any:
        key = ctx.active_turn.expects_tool or ctx.active_turn.expects_check or ""
        seen_workdirs.append((key, ctx.workdir))
        if key in ("submit_assessment", "submit_task_check"):
            assert _git(ctx.workdir, "rev-parse", "HEAD") == origin_head
            assert not _git(ctx.workdir, "branch", "--show-current")
        if key == "submit_assessment" and "base_branch" in options:
            assert (
                target in ctx.prompt
                and ctx.call_tool(key, {**ASSESS_LOW, "branch_name": target}).is_error
            )
        if key == "pr" and "base_branch" in options:
            assert f"--base {target}" in ctx.prompt
        if key == "commit":
            assert (
                al.synced_workdirs == [seen_workdirs[0][1], expected_wt]
                and ctx.active_turn.context["safe_worktree"] is True
            )
            assert (ctx.workdir / "upstream.txt").read_text() == "from-origin\n"
            assert not (ctx.workdir / "wip.txt").exists()
        return base(ctx)

    al = fake_al(handler)
    inspections = Mock(wraps=al.inspect_config)
    monkeypatch.setattr(al, "inspect_config", inspections)
    with coding_engine(tmp_path, al) as eng:
        cfg = {"allow_unattended_merge": True, "require_human_code_review": True}
        jid = eng.start("code-and-ship", base_input(repo, config=cfg, **options)).job_id
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="interrupted"):
            patch.setattr(worktree, "run_git", interrupted_add)
            eng.run(jid)
        assert (
            eng.store.get_job(jid).lock_path == str(expected_wt)
            and expected_wt.exists() is crash_after_add
        )

        trust = ReadinessOption(ready=False, reason="worktree home")
        with (
            monkeypatch.context() as patch,
            pytest.raises(ValueError, match="worktree home") as exc,
        ):
            patch.setattr(al, "discovery", fake_options(AGENTS_WITH_SKILLS, codex_trust=trust))
            eng.run(jid)
        assert str(expected_wt) in str(exc.value) and len(seen_workdirs) == 2
        paused = eng.run(jid)
        inspections.assert_called_with(expected_wt)
        assert paused.phase == "waiting" and paused.target_path == str(expected_wt)
        assert list(expected_wt.parent.iterdir()) == [expected_wt]
        assert isinstance(paused.diff, waits.CommitDiff) and paused.diff.repo == expected_wt
        assert _git(expected_wt, "rev-parse", "HEAD~1") == origin_head
        assert _git(expected_wt, "symbolic-ref", "--short", "HEAD") == "feat/engine-owned-worktrees"

        eng.reply(jid, paused.pending_waits[0].wait_id, {"approved": True})
        done = eng.run(jid)
        assert done.phase == "completed" and not expected_wt.exists()
        assert _git(repo, "branch", "--list", "feat/engine-owned-worktrees") == ""
        post_diff = eng.resolve_job_diff(jid)
        assert isinstance(post_diff, waits.CommitDiff) and post_diff.repo == repo.resolve()

    preflight = seen_workdirs[0][1]
    assert seen_workdirs[:2] == [("submit_assessment", preflight), ("submit_task_check", preflight)]
    assert all(wd == expected_wt for _, wd in seen_workdirs[2:])
    assert _git(repo, "rev-parse", "HEAD") == local_main_sha
    assert {name: (repo / name).read_text(encoding="utf-8") for name in wip} == wip


@pytest.mark.parametrize("failure", ["locked", "prunable", "inspection-error"])
def test_worktree_retry_checks_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    repo, _ = _init_repo_with_origin(tmp_path, "retry")
    claims: list[Path] = []
    jid = uuid4()
    create_wt = partial(
        worktree.create_linked_worktree,
        repo,
        branch_name="feat/retry",
        job_id=jid,
        target=Mock(claim=claims.append, claimed=lambda: claims[-1] if claims else None),
        check_stop=lambda: None,
    )
    claimed = create_wt()
    if failure == "inspection-error":
        real_run_git = worktree.run_git

        def fail_list(
            checkout: Path, *args: str, check: bool = True
        ) -> subprocess.CompletedProcess[str]:
            if checkout == claimed and args[:2] == ("worktree", "list"):
                raise GitError("git worktree list timed out")
            return real_run_git(checkout, *args, check=check)

        monkeypatch.setattr(worktree, "run_git", fail_list)
        with pytest.raises(GitError, match="timed out"):
            create_wt()
        assert claims == [claimed] and list(claimed.parent.iterdir()) == [claimed]
        return
    if failure == "locked":
        _git(repo, "worktree", "lock", "--reason", "initializing", str(claimed))
    else:
        git_dir = Path(_git(claimed, "rev-parse", "--absolute-git-dir"))
        (git_dir / "gitdir").write_text(f"{claimed}/missing/../.git\n", encoding="utf-8")
    fallback = claimed.with_name(f"{claimed.name}-{jid.hex[:8]}")
    assert create_wt() == fallback and claims == [claimed, fallback]


@pytest.mark.parametrize("change", ["branch", "clone", "unclaimed", "missing-gitfile"])
def test_detached_worktree_keeps_unowned_checkout(tmp_path: Path, change: str) -> None:
    repo, origin = _init_repo_with_origin(tmp_path)
    target, jid = Mock(), uuid4()
    refresh = partial(
        worktree.refresh_detached_worktree, repo, None, job_id=jid, target=target, check_stop=Mock()
    )
    path, _ = refresh()
    target.claim.assert_called_once_with(path)
    target.claimed.return_value = None if change == "unclaimed" else path
    if change == "branch":
        _git(path, "switch", "-c", "feat/other")
    elif change == "missing-gitfile":
        (path / ".git").unlink()
    elif change == "clone":
        path.rename(tmp_path / "moved")
        _git(repo, "clone", str(origin), str(path))
        _git(path, "switch", "--detach")
    (path / "README.md").write_text("unsaved", encoding="utf-8")
    with pytest.raises(GitError, match="not this job's detached worktree"):
        refresh()
    with pytest.raises(GitError, match="not this job's detached worktree"):
        worktree.remove_detached_worktree(repo, path, target, Mock())
    assert (path / "README.md").read_text(encoding="utf-8") == "unsaved"


def test_worktree_collisions_branch_validation_and_lock_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for ok in ("fix/worktree-gitignore-coverage", "chore/cli"):
        assert TaskAssessment(difficulty="low", rationale="ok", branch_name=ok).branch_name == ok
    for bad in ("main", "Feat/Upper", "feat/a..b", "feat/a/b", "feat/" + "a" * 60):
        with pytest.raises(ValidationError):
            TaskAssessment(difficulty="low", rationale="ok", branch_name=bad)

    repo, origin = _init_repo_with_origin(tmp_path, "col")

    create_wt = partial(
        worktree.create_linked_worktree, target=Mock(claimed=lambda: None), check_stop=Mock()
    )
    for bad in ("-dev", " dev", "dev\n", "a..b", "a.lock", "a//b", "HEAD", "a\0b"):
        with pytest.raises(ValidationError, match="base_branch"):
            CodeInput(task="t", checkout=repo, base_branch=bad)
    _git(
        repo,
        "push",
        str(origin),
        "HEAD:refs/tags/refs/heads/missing",
        "HEAD:refs/heads/nested/refs/heads/missing",
    )
    with pytest.raises(GitError, match=r"missing.*origin"):
        create_wt(repo, branch_name="feat/a", base_branch="missing", job_id=uuid4())
    with pytest.raises(ValueError, match="base_branch"):
        create_wt(repo, branch_name="feat/a", base_branch="feat/a", job_id=uuid4())
    with monkeypatch.context() as patch:
        patch.setenv("PATH", str(tmp_path))
        with pytest.raises(ValidationError, match="Cannot validate base_branch"):
            CodeInput(task="t", checkout=repo, base_branch="git-unavailable")

    _git(repo, "branch", "fix/local")
    (repo / ".agent-layer/worktrees/fix-dir").mkdir(parents=True)
    _git(repo, "push", str(origin), "HEAD:refs/heads/fix/remote")
    for branch in ("fix/local", "fix/dir", "fix/remote"):
        jid = uuid4()
        wt = create_wt(repo, branch_name=branch, job_id=jid)
        assert wt.name == f"{branch.replace('/', '-')}-{jid.hex[:8]}"
        assert _git(wt, "symbolic-ref", "--short", "HEAD") == f"{branch}-{jid.hex[:8]}"

    dev_repo, _ = _init_repo_with_origin(tmp_path, "dev", default_branch="develop")
    _git(dev_repo, "checkout", "--detach", "HEAD")
    wt_dev = tmp_path / "wt-dev"
    _git(dev_repo, "worktree", "add", str(wt_dev), "develop")
    assert worktree.should_create_worktree(wt_dev) is True
    sib = create_wt(wt_dev, branch_name="feat/from-dev", job_id=uuid4())
    assert sib == (dev_repo / ".agent-layer/worktrees/feat-from-dev").resolve()
    assert not (wt_dev / ".agent-layer/worktrees").exists()
    with pytest.raises(GitError, match="no 'origin' remote"):
        create_wt(
            _init_repo(tmp_path, "no-origin", checkout_branch=None),
            branch_name="feat/x",
            job_id=uuid4(),
        )

    # Repo lock is released while backing off on a transient remote fetch failure.
    retry_repo, _ = _init_repo_with_origin(tmp_path, "retry-fetch")
    real_run, fetches = subprocess.run, 0

    def run(args: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal fetches
        if args[0] == "git" and args[3:4] == ["fetch"]:
            fetches += 1
            if fetches == 1:
                return subprocess.CompletedProcess(args, 1, "", "connection reset by peer")
        return real_run(args, **kw)

    def take_lock(_delay: float, _stop: Callable[[], None] | None = None) -> None:
        fd = os.open(retry_repo, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _git(retry_repo, "branch", "feat/retrying")
        finally:
            os.close(fd)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(retry, "interruptible_sleep", take_lock)
    jid = uuid4()
    assert (
        create_wt(retry_repo, branch_name="feat/retrying", job_id=jid).name
        == f"feat-retrying-{jid.hex[:8]}"
    )
    assert fetches == 2


def test_concurrent_jobs_share_repo_root_and_lock_effective_worktrees(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_origin(tmp_path, "concurrent-repo")
    barrier = threading.Barrier(2, timeout=10.0)
    base = coding_handler(branch_name="feat/same-slug")

    def parallel_handler(ctx: FakeTurnContext) -> Any:
        res = base(ctx)
        if ctx.active_turn.expects_tool == "submit_assessment":
            barrier.wait()
        return res

    with coding_engine(tmp_path, fake_al(parallel_handler)) as eng:
        cfg = {"require_human_code_review": True}
        j1, j2 = (eng.start("code", base_input(repo, config=cfg)).job_id for _ in range(2))
        with ThreadPoolExecutor(max_workers=2) as pool:
            st1, st2 = (f.result() for f in (pool.submit(eng.run, j1), pool.submit(eng.run, j2)))
        assert st1.phase == st2.phase == "waiting" and st1.target_path and st2.target_path
        assert st1.target_path != st2.target_path
        wt1 = Path(st1.target_path)
        reused = _init_worktree(tmp_path, "shared-wt", branch="feat/shared")
        ja = eng.start("code", base_input(reused)).job_id
        for target, owner in ((wt1, j1), (reused, ja)):
            with pytest.raises(JobStateError, match=str(owner)):
                eng.start("ship", {"checkout": target, "difficulty": "low"})
        eng.abandon(j1)
        assert wt1.is_dir() and eng.inspect(
            eng.start("code", base_input(wt1)).job_id
        ).target_path == str(wt1)


def test_parallel_setup_coordinates_inspect_with_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _ = _init_repo_with_origin(tmp_path)
    lock = repo / ".agent-layer/sync.lock"
    lock.parent.mkdir()
    lock.touch()
    al = fake_al()

    def locked[T](mode: int, call: Callable[[Path], T], path: Path) -> T:
        with lock.open("a") as file:
            if mode == fcntl.LOCK_SH:
                # A writer must already be excluded when inspect starts.
                with pytest.raises(BlockingIOError):
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(file, mode | fcntl.LOCK_NB)
            return call(path)

    monkeypatch.setattr(al, "sync_if_unsynced", partial(locked, fcntl.LOCK_EX, al.sync_if_unsynced))
    monkeypatch.setattr(al, "inspect_config", partial(locked, fcntl.LOCK_SH, al.inspect_config))
    raw = base_input(repo, config={"require_human_code_review": True})
    with coding_engine(tmp_path, al) as eng, ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [eng.start("code-and-ship", raw).job_id for _ in range(8)]
        assert {r.phase for r in pool.map(eng.run, jobs)} == {"waiting"}
        assert len(al.synced_workdirs) == 2 * len(jobs)

        failing = Mock(side_effect=AgentLayerError("bad config"))
        jid = eng.start("code", raw).job_id
        monkeypatch.setattr(al, "inspect_config", failing)
        with lock.open() as writer, patch("castle_steward_engine.fsutil.time") as clock:
            fcntl.flock(writer, fcntl.LOCK_EX)
            clock.monotonic.return_value = 0.0
            clock.sleep.side_effect = lambda _: eng.pause(jid)
            assert eng.run(jid).phase == "paused" and not failing.called
            # Agent Layer reports a writer that never finishes, or a lock that cannot be opened.
            clock.sleep.side_effect = None
            clock.monotonic.side_effect = itertools.count(step=10)
            start_error(eng, "code", raw, "bad config")
        lock.chmod(0)
        start_error(eng, "code", raw, "bad config")
        lock.unlink()
        start_error(eng, "code", raw, "bad config")
        assert failing.call_count == 3 and not lock.exists()


def test_worktree_safety_guards_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    al_none = fake_al(
        lambda _c: pytest.fail("agent must not run"),
        quota=lambda _wd: pytest.fail("invalid checkout must fail before quota lookup"),
    )
    primary = _init_repo(tmp_path, "primary-feat", checkout_branch="feat/local")
    wt = _init_worktree(tmp_path, "wt-guard", branch="feat/late")
    main_wt = tmp_path / "wt-guard-main"
    _git(main_wt, "checkout", "--detach", "HEAD")
    head = _commit(wt, "late.py", "v = 1\n", "late")
    _git(wt, "tag", "main")

    with coding_engine(tmp_path / "st-bad", al_none) as eng:
        primary_in = {"checkout": primary, "difficulty": "low"}
        start_error(eng, "ship", primary_in, "primary repository checkout")
        based = base_input(wt, base_branch="dev")
        start_error(eng, "code", based, "base_branch requires a new worktree")
        with pytest.raises(ValidationError, match="base_branch"):
            CODER.checks["pr"]({"checkout": str(wt), "expected_head": head, "base_branch": " dev"})
        with pytest.raises(ValueError, match="base_branch 'feat/late'"):
            CODER.checks["pr"](
                {"checkout": str(wt), "expected_head": head, "base_branch": "feat/late"}
            )
        _git(wt, "checkout", "main")
        start_error(eng, "ship", {"checkout": wt, "difficulty": "low"}, "default branch 'main'")
        _git(wt, "checkout", "--detach", "HEAD")
        start_error(eng, "code", base_input(wt), "detached HEAD")
    assert al_none.calls == []

    sha = _git(primary, "rev-parse", "HEAD")
    commit_ctx: dict[str, Any] = {
        "checkout": str(primary),
        "baseline": sha,
        "require_new_commit": False,
    }
    with pytest.raises(ValidationError, match="safe_worktree"):
        CODER.checks["commit"](commit_ctx)
    with pytest.raises(ValueError, match="primary repository checkout"):
        CODER.checks["commit"]({**commit_ctx, "safe_worktree": True})
    with pytest.raises(ValueError, match="primary repository checkout"):
        CODER.checks["pr"]({"checkout": str(primary), "expected_head": sha})

    install_fake_gh(
        tmp_path / "gh-clean",
        monkeypatch,
        gh_pr_state(91, head, state="MERGED", headRefName="feat/late"),
    )
    with pytest.raises(ValueError, match="primary repository checkout"):
        worktree.cleanup_merged_branch(primary, 91)
    for git_args, exc_type, pat in (
        (("checkout", "main"), ValueError, "default branch 'main'"),
        (("checkout", "-b", "feat/unrelated"), GitError, "expected branch 'feat/late'"),
        (("checkout", "--detach", "feat/late"), GitError, "expected branch 'feat/late'"),
    ):
        _git(wt, *git_args)
        with pytest.raises(exc_type, match=pat):
            worktree.cleanup_merged_branch(wt, 91, created_from=main_wt)
    assert worktree.cleanup_merged_branch(wt, 91) == "feat/late"
    assert wt.is_dir() and _git(wt, "branch", "--list", "feat/late") == ""

    _git(wt, "checkout", "-b", "feat/late", head)
    _git(main_wt, "checkout", "main")
    assert worktree.cleanup_merged_branch(wt, 91) == "feat/late"
    assert (git_ops.current_branch(wt), git_ops.current_branch(main_wt)) == ("HEAD", "main")
    assert wt.is_dir() and _git(wt, "branch", "--list", "feat/late") == ""

    _git(main_wt, "branch", "feat/late", head)
    missing = main_wt / ".agent-layer/worktrees/feat-late"
    assert worktree.cleanup_merged_branch(missing, 91, created_from=main_wt) == "feat/late"
    assert _git(main_wt, "branch", "--list", "feat/late") == ""


def test_follow_up_checkout_with_bare_primary(tmp_path: Path) -> None:
    _, bare = _init_repo_with_origin(tmp_path)
    feature, main = tmp_path / "feature", tmp_path / "main"
    _git(bare, "worktree", "add", "-b", "feat/task", str(feature))
    with pytest.raises(ValueError, match="No main or default-branch checkout"):
        worktree.follow_up_checkout(feature)
    _git(bare, "worktree", "add", str(main), "main")
    assert worktree.follow_up_checkout(feature) == main
