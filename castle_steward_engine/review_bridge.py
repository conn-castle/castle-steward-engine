"""Launch the code and HTML review tools shipped with this Engine."""

from __future__ import annotations

import json
import logging
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError

from castle_steward_engine.errors import (
    EngineError,
    JobNotFoundError,
    JobStateError,
    ReviewLaunchError,
    ReviewRequestError,
    ReviewUnavailableError,
    UnknownWaitError,
)
from castle_steward_engine.events import JobWarningEvent
from castle_steward_engine.store import validate_job_replyable
from castle_steward_engine.supervisor import Supervisor
from castle_steward_engine.urls import is_loopback_url
from castle_steward_engine.waits import (
    CodeDiff,
    CodeReviewReply,
    CodeReviewWait,
    CommitDiff,
    File,
    HtmlReviewReply,
    HtmlReviewWait,
    Link,
    PatchFile,
    WaitReply,
    WorkingTreeDiff,
    parse_wait,
)

logger = logging.getLogger(__name__)

_START_TIMEOUT = 65.0
_EXITED_WATCHER_GRACE_SECONDS = 2.0
# Source checkouts use the canonical imports in place; release wheels bundle a copy.
_PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_TOOLS_DIR = _PACKAGE_DIR.parent / ".agent-layer/skills-imported"
_BUNDLED_TOOLS_DIR = _PACKAGE_DIR / "_review_tools"
_CODE_SCRIPT = "request-human-code-review/scripts/code_review.py"
_HTML_SCRIPT = "request-human-html-review/scripts/html_review.mjs"
_CODE_COMMENT_KEYS = ("body", "path", "side", "start_line", "end_line", "selected_text")


class ReviewKind(StrEnum):
    """Supported interactive review tool kinds."""

    CODE = "code"
    HTML = "html"

    @property
    def label(self) -> str:
        return "Code" if self is ReviewKind.CODE else "HTML"


class ReviewSessionState(StrEnum):
    """Lifecycle phase of a tracked interactive review session."""

    LAUNCHING = "launching"
    OPEN = "open"
    SETTLING = "settling"
    CLOSING = "closing"


class ActiveReviewSession(BaseModel):
    """Structured snapshot of a live interactive review session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    wait_id: str
    kind: ReviewKind
    alternate: bool = False
    state: ReviewSessionState = ReviewSessionState.OPEN

    def describe(self) -> str:
        tags = [
            *(["alternate"] if self.alternate else []),
            *([self.state.value] if self.state is not ReviewSessionState.OPEN else []),
        ]
        suffix = f" ({', '.join(tags)})" if tags else ""
        return f"{self.kind.value} {self.job_id}/{self.wait_id}{suffix}"


def _reap(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        with suppress(OSError):
            proc.terminate()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            proc.kill()
        with suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=2.0)


def _cancel_code_review(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return
    req = urllib.request.Request(
        f"{url.rstrip('/')}/cancel",
        data=b"{}",
        method="POST",
        headers={"Content-Type": "application/json", "Origin": f"{parts.scheme}://{parts.netloc}"},
    )
    with suppress(Exception), urllib.request.urlopen(req, timeout=2.0):
        pass


def _find_script(rel: str) -> Path:
    # Prefer the source imports so a checkout never sees `make wheel`'s transient bundle.
    tools_dir = _SOURCE_TOOLS_DIR if _SOURCE_TOOLS_DIR.is_dir() else _BUNDLED_TOOLS_DIR
    path = tools_dir / rel
    if not path.is_file():
        raise ReviewUnavailableError(
            f"Review tool missing at {path}. Reinstall a release wheel built with 'make wheel'."
        )
    return path


def _with_output(message: str, output: str) -> str:
    return f"{message}: {detail}" if (detail := output.strip()) else message


def _diff_args(diff: CommitDiff | WorkingTreeDiff | PatchFile) -> list[str]:
    if isinstance(diff, CommitDiff):
        args = ["--repo", str(diff.repo), f"--base={diff.base}", f"--head={diff.head}"]
        return [*args, "--merge-base"] if diff.merge_base else args
    if isinstance(diff, WorkingTreeDiff):
        return ["--repo", str(diff.repo), f"--base={diff.base}"]
    if isinstance(diff, PatchFile):
        return ["--patch", str(diff.path)]
    raise ReviewRequestError(f"Unsupported diff target: {type(diff).__name__}")


def _hop(entry: Any) -> str:
    if isinstance(entry, dict):
        if shadow := entry.get("shadow_path"):
            return " >>> ".join(str(p).strip() for p in shadow if str(p).strip())
        return str(entry.get("css_selector") or "").strip()
    return str(entry or "").strip()


def _map_html_comments(raw: list[dict[str, Any]], base_url: str) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    for item in raw:
        if not (body := str(item.get("comment") or "").strip()):
            continue
        page = urljoin(base_url, str(item.get("page_url") or "").strip())
        sel = _hop(item.get("element"))
        selection = item.get("selection")
        text = (
            str(selection.get("selected_text") or "").strip() if isinstance(selection, dict) else ""
        )
        hops = [_hop(h) for h in item.get("iframe_path") or [] if _hop(h)] if (sel or text) else []
        mapped.append(
            {
                "body": body,
                **({"page_url": page} if urlsplit(page).scheme in ("http", "https") else {}),
                **({"selector": sel} if sel else {}),
                **({"selected_text": text} if text else {}),
                **({"iframe_path": hops} if hops else {}),
            }
        )
    return mapped


def _read_bounded_stderr(proc: subprocess.Popen[bytes]) -> str:
    if proc.stderr is None:
        return ""
    try:
        _, err = proc.communicate(timeout=1.0)
    except subprocess.TimeoutExpired, OSError:
        with suppress(OSError):
            proc.stderr.close()
        return ""
    return err.decode("utf-8", errors="replace").strip() if err else ""


def _read_ready_url(proc: subprocess.Popen[bytes], ready_path: Path) -> str:
    deadline = time.monotonic() + _START_TIMEOUT
    while time.monotonic() < deadline:
        if ready_path.is_file():
            try:
                data = json.loads(ready_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                _reap(proc)
                raise ReviewLaunchError(
                    f"html_review.mjs wrote unreadable ready JSON: {exc}"
                ) from exc
            url = data.get("url") if isinstance(data, dict) else None
            if isinstance(url, str) and url.strip():
                return url.strip()
            _reap(proc)
            raise ReviewLaunchError(f"html_review.mjs wrote invalid ready JSON: {data!r}")
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    _reap(proc)
    stderr = _read_bounded_stderr(proc)
    raise ReviewLaunchError(
        f"html_review.mjs failed to start: {stderr or f'exit {proc.returncode}'}"
    )


type _SessionKey = tuple[UUID, str, bool]


@dataclass(eq=False)
class _Session:
    key: _SessionKey
    kind: ReviewKind
    ready: threading.Event = field(default_factory=threading.Event)
    url: str | None = None
    error: Exception | None = None
    proc: subprocess.Popen[Any] | None = None
    watcher: threading.Thread | None = None
    launching: bool = False
    settling: bool = False
    closing: bool = False
    done: bool = False

    @property
    def in_flight(self) -> bool:
        return self.launching or self.settling or self.closing

    def process_alive(self) -> bool:
        return self.launching or (self.proc is not None and self.proc.poll() is None)

    def await_ready(self) -> str:
        self.ready.wait(timeout=_START_TIMEOUT + 5.0)
        if self.error is not None:
            raise self.error
        if self.url is None:
            raise ReviewLaunchError("Review session failed to become ready")
        return self.url

    def snapshot(self) -> ActiveReviewSession:
        state = (
            ReviewSessionState.CLOSING
            if self.closing
            else ReviewSessionState.SETTLING
            if self.settling
            else ReviewSessionState.LAUNCHING
            if self.launching
            else ReviewSessionState.OPEN
        )
        return ActiveReviewSession(
            job_id=self.key[0],
            wait_id=self.key[1],
            kind=self.kind,
            alternate=self.key[2],
            state=state,
        )


@dataclass(eq=False)
class _DiffSession:
    url: str | None = None


def _close_resources(kind: ReviewKind, url: str | None, proc: subprocess.Popen[Any] | None) -> None:
    if kind is ReviewKind.CODE and url:
        _cancel_code_review(url)
    if proc is not None:
        _reap(proc)


class ReviewBridge:
    """Spawn `code_review.py` / `html_review.mjs` on demand and submit replies to `Supervisor`."""

    def __init__(self, supervisor: Supervisor) -> None:
        self._supervisor = supervisor
        self._state_dir = supervisor.store.job_dir.reviews_dir
        self._cond = threading.Condition()
        self._sessions: dict[_SessionKey, _Session] = {}
        # Sessions launching, settling, or closing; invariant: s in _in_flight <=> s.in_flight.
        self._in_flight: set[_Session] = set()
        self._diff_sessions: dict[UUID, _DiffSession] = {}
        self._closed = False

    def _is_idle_locked(self) -> bool:
        return not self._sessions and not self._in_flight

    def _has_settling_wait_locked(self, job_id: UUID, wait_id: str) -> bool:
        return any(
            s.settling
            for s in (*self._sessions.values(), *self._in_flight)
            if s.key[0] == job_id and s.key[1] == wait_id
        )

    def _detach_locked(self, predicate: Callable[[_SessionKey, _Session], bool]) -> list[_Session]:
        keys = [k for k, s in self._sessions.items() if predicate(k, s)]
        detached = [self._sessions.pop(k) for k in keys]
        for session in detached:
            session.done = True
            session.closing = True
            self._in_flight.add(session)
        if detached:
            self._cond.notify_all()
        return detached

    def _finish_closing(self, sessions: list[_Session]) -> None:
        if not sessions:
            return
        try:
            for session in sessions:
                _close_resources(session.kind, session.url, session.proc)
        finally:
            with self._cond:
                for session in sessions:
                    session.closing = False
                    if not session.in_flight:
                        self._in_flight.discard(session)
                self._cond.notify_all()
                became_idle = self._is_idle_locked()
            if became_idle:
                self._supervisor.notify()

    def _stale_reason(self, session: _Session, *, launching: bool, settling: bool) -> str | None:
        job_id, wait_id, _ = session.key
        if session.done:
            return "already_closed"
        if settling:
            return None
        if not self._wait_replyable(job_id, wait_id):
            return "wait_not_replyable"
        if not launching and (session.proc is None or session.proc.poll() is not None):
            return "process_exited"
        return None

    def _wait_for_watcher_locked(self, session: _Session) -> bool:
        """Wait briefly for a post-exit watcher to drop `session` or enter settling.

        Caller holds `self._cond`. Returns True when the watcher took ownership (dropped or
        settling), so callers must not prune or replace `session` as `process_exited`.
        """
        watcher = session.watcher
        if watcher is None or watcher is threading.current_thread() or not watcher.is_alive():
            return session.settling or self._sessions.get(session.key) is not session
        deadline = time.monotonic() + _EXITED_WATCHER_GRACE_SECONDS
        while (
            not self._closed
            and not session.settling
            and self._sessions.get(session.key) is session
            and watcher.is_alive()
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._cond.wait(timeout=min(remaining, 0.05))
        return session.settling or self._sessions.get(session.key) is not session

    def _reconcile_stale_sessions(self) -> None:
        with self._cond:
            candidates = [(s, s.launching, s.settling) for s in self._sessions.values()]

        stale_reasons: dict[_Session, str] = {}
        for session, launching, settling in candidates:
            reason = self._stale_reason(session, launching=launching, settling=settling)
            if reason is None:
                continue
            if reason == "process_exited":
                with self._cond:
                    if self._wait_for_watcher_locked(session):
                        continue
            stale_reasons[session] = reason

        if not stale_reasons:
            return
        with self._cond:
            pre_snapshots = {s: s.snapshot() for s in stale_reasons}
            to_close = self._detach_locked(lambda _k, s: s in stale_reasons and not s.settling)
        if to_close:
            details = ", ".join(
                f"{pre_snapshots[s].describe()} [{stale_reasons[s]}]" for s in to_close
            )
            logger.info("Pruning %d stale review session(s): %s", len(to_close), details)
            self._finish_closing(to_close)

    def active_sessions(self) -> tuple[ActiveReviewSession, ...]:
        """Reconcile stale review sessions and return genuinely active interactive sessions."""
        self._reconcile_stale_sessions()
        with self._cond:
            tracked = dict.fromkeys((*self._sessions.values(), *self._in_flight))
            snapshots = [s.snapshot() for s in tracked]
        return tuple(
            sorted(snapshots, key=lambda s: (str(s.job_id), s.wait_id, s.alternate, s.state))
        )

    def _load_wait(self, job_id: UUID, wait_id: str) -> CodeReviewWait | HtmlReviewWait:
        validate_job_replyable(self._supervisor.store.get_job(job_id))
        row = self._supervisor.store.get_wait(job_id, wait_id)
        if row is None or row.answered_at is not None:
            raise UnknownWaitError(f"Wait {wait_id!r} is not pending on job {job_id}")
        try:
            wait = parse_wait(row.wait_json)
        except ValidationError as exc:
            raise EngineError(f"Corrupt wait {wait_id!r} on job {job_id}: {exc}") from exc
        if not isinstance(wait, (CodeReviewWait, HtmlReviewWait)):
            raise ReviewRequestError(f"Wait {wait_id!r} is not a code or HTML review wait")
        return wait

    def _select_code_diff(self, wait: CodeReviewWait, wait_id: str, *, alternate: bool) -> CodeDiff:
        diff = wait.alternate_diff if alternate else wait.diff
        if diff is None:
            raise ReviewRequestError(f"Wait {wait_id!r} has no alternate diff")
        return diff

    def _acquire_session(self, key: _SessionKey, kind: ReviewKind) -> tuple[bool, _Session]:
        stale: list[_Session] = []
        with self._cond:
            while True:
                if self._closed:
                    raise ReviewLaunchError("Review bridge is shutting down")
                if self._has_settling_wait_locked(key[0], key[1]):
                    self._cond.wait(timeout=0.05)
                    continue
                existing = self._sessions.get(key)
                if existing is not None and not existing.done:
                    if existing.process_alive():
                        return False, existing
                    if self._wait_for_watcher_locked(existing):
                        continue
                if existing is not None:
                    stale = self._detach_locked(lambda k, s: k == key and not s.settling)
                session = _Session(key=key, kind=kind, launching=True)
                self._sessions[key] = session
                self._in_flight.add(session)
                break
        self._finish_closing(stale)
        return True, session

    def open_review(
        self,
        job_id: UUID,
        wait_id: str,
        *,
        alternate: bool = False,
        return_url: str | None = None,
        tailscale: bool = False,
    ) -> str:
        """Return an active review URL for `(job_id, wait_id, alternate)`, launching if needed."""
        wait = self._load_wait(job_id, wait_id)
        diff = (
            self._select_code_diff(wait, wait_id, alternate=alternate)
            if isinstance(wait, CodeReviewWait)
            else None
        )
        if isinstance(wait, HtmlReviewWait):
            if alternate:
                raise ReviewRequestError(f"Wait {wait_id!r} has no alternate diff")
            if isinstance(wait.page, Link) and not is_loopback_url(url_str := str(wait.page.url)):
                return url_str

        kind = ReviewKind.CODE if isinstance(wait, CodeReviewWait) else ReviewKind.HTML
        leader, session = self._acquire_session((job_id, wait_id, alternate), kind)
        if not leader:
            return session.await_ready()

        try:
            # Re-verify pending state after inserting `session` so a concurrent reply+close_wait
            # cannot slip between the initial DB check and `_sessions[key] = session`.
            self._load_wait(job_id, wait_id)
            if isinstance(wait, CodeReviewWait):
                assert diff is not None
                url = self._launch_code(
                    session, diff, wait.version, return_url=return_url, tailscale=tailscale
                )
            else:
                url = self._launch_html(session, wait, return_url=return_url, tailscale=tailscale)
            session.ready.set()
            return url
        except Exception as exc:
            session.error = exc
            self._drop(session)
            session.ready.set()
            raise
        finally:
            self._finish_launch(session)

    def _finish_launch(self, session: _Session) -> None:
        with self._cond:
            session.launching = False
            if not session.in_flight:
                self._in_flight.discard(session)
            self._cond.notify_all()
            became_idle = self._is_idle_locked()
        if became_idle:
            self._supervisor.notify()

    def _close_matching(self, predicate: Callable[[_SessionKey, _Session], bool]) -> None:
        with self._cond:
            sessions = self._detach_locked(predicate)
        self._finish_closing(sessions)

    def close_wait(self, job_id: UUID, wait_id: str, *, exclude: _Session | None = None) -> None:
        """Cancel and reap any open review sessions for `(job_id, wait_id)`."""
        self._close_matching(
            lambda k, s: k[0] == job_id and k[1] == wait_id and s is not exclude and not s.settling
        )

    def close_job(self, job_id: UUID) -> None:
        """Cancel and reap any open interactive review sessions for `job_id`."""
        self._close_matching(lambda k, s: k[0] == job_id and not s.settling)

    def _register_session(
        self,
        session: _Session,
        *,
        proc: subprocess.Popen[Any],
        url: str | None = None,
    ) -> None:
        with self._cond:
            aborted = self._closed or session.done or self._sessions.get(session.key) is not session
            if not aborted:
                session.proc = proc
                if url is not None:
                    session.url = url
        if aborted:
            _close_resources(session.kind, url, proc)
            raise ReviewLaunchError("Wait is no longer pending or bridge is shutting down")

    def _drop(self, session: _Session) -> None:
        with self._cond:
            session.done = True
            if self._sessions.get(session.key) is session:
                self._sessions.pop(session.key, None)
            self._cond.notify_all()
            became_idle = self._is_idle_locked()
        if became_idle:
            self._supervisor.notify()

    def _begin_settling(self, session: _Session) -> bool:
        """Mark `session` settling under lock; return False if already closed."""
        with self._cond:
            if session.done or self._closed:
                return False
            if not session.settling:
                session.settling = True
                self._in_flight.add(session)
                self._cond.notify_all()
            return True

    def _finish_watch(self, session: _Session) -> None:
        with self._cond:
            session.done = True
            session.settling = False
            if self._sessions.get(session.key) is session:
                self._sessions.pop(session.key, None)
            if not session.in_flight:
                self._in_flight.discard(session)
            self._cond.notify_all()
            became_idle = self._is_idle_locked()
        if became_idle:
            self._supervisor.notify()

    def _spawn_watcher(
        self,
        session: _Session,
        version: str | None,
        collect: Callable[[], WaitReply | None],
    ) -> None:
        job_id, wait_id, _ = session.key

        def _watch() -> None:
            settled = False
            try:
                if (reply := collect()) is not None:
                    if not self._begin_settling(session):
                        return
                    self._supervisor.reply(job_id, wait_id, reply, version=version)
                    settled = True
            except Exception as exc:
                if not self._begin_settling(session):
                    logger.info("Closed review %s/%s ended: %s", job_id, wait_id, exc)
                elif self._wait_replyable(job_id, wait_id):
                    _close_resources(session.kind, session.url, session.proc)
                    self._report_collect_failure(job_id, wait_id, session.kind, exc)
                else:
                    # Answered, ended, or the reply was recorded before a later error.
                    settled = True
                    logger.warning(
                        "Review %s/%s no longer accepts replies: %s", job_id, wait_id, exc
                    )
            finally:
                if settled:
                    self.close_wait(job_id, wait_id, exclude=session)
                self._finish_watch(session)

        thread = threading.Thread(target=_watch, daemon=True, name=f"review-{job_id}")
        with self._cond:
            session.watcher = thread
        thread.start()

    def _wait_replyable(self, job_id: UUID, wait_id: str) -> bool:
        store = self._supervisor.store
        try:
            validate_job_replyable(store.get_job(job_id))
        except JobNotFoundError, JobStateError:
            return False
        row = store.get_wait(job_id, wait_id)
        return row is not None and row.answered_at is None

    def _report_collect_failure(
        self, job_id: UUID, wait_id: str, kind: ReviewKind, exc: Exception
    ) -> None:
        logger.error("Failed to collect %s review for %s/%s", kind, job_id, wait_id, exc_info=exc)
        try:
            self._supervisor.store.append_event(
                job_id,
                JobWarningEvent,
                code="review_collect_failed",
                message=(
                    f"{kind.label} review feedback was not recorded ({type(exc).__name__}: "
                    f"{exc}). The wait is still pending. Reopen the review from the dashboard "
                    "and submit again."
                ),
                details={"wait_id": wait_id},
            )
        except Exception:
            logger.exception("Failed to record review failure warning for %s/%s", job_id, wait_id)
        self._supervisor.notify()

    def open_diff(
        self,
        job_id: UUID,
        diff: CodeDiff,
        *,
        return_url: str | None = None,
        tailscale: bool = False,
    ) -> str:
        """Open a fresh view-only `code_review.py --read-only` diff, replacing any prior one."""
        session = _DiffSession()
        with self._cond:
            if self._closed:
                raise ReviewLaunchError("Review bridge is shutting down")
            prev = self._diff_sessions.get(job_id)
            self._diff_sessions[job_id] = session
        if prev is not None and prev.url:
            _cancel_code_review(prev.url)
        try:
            url, _ = self._start_code_review(
                job_id, diff, read_only=True, return_url=return_url, tailscale=tailscale
            )
            with self._cond:
                aborted = self._closed or self._diff_sessions.get(job_id) is not session
                if not aborted:
                    session.url = url
            if aborted:
                _cancel_code_review(url)
                raise ReviewLaunchError("Diff session was superseded or bridge is shutting down")
            return url
        except Exception:
            with self._cond:
                if self._diff_sessions.get(job_id) is session:
                    self._diff_sessions.pop(job_id, None)
            raise

    def _code_review_env(self) -> tuple[str, Path, Path]:
        script = _find_script(_CODE_SCRIPT)
        state_dir = self._state_dir / "code"
        state_dir.mkdir(parents=True, exist_ok=True)
        return sys.executable, script, state_dir

    def _start_code_review(
        self,
        job_id: UUID,
        diff: CodeDiff,
        *,
        read_only: bool,
        return_url: str | None,
        tailscale: bool,
    ) -> tuple[str, str]:
        py, script, state_dir = self._code_review_env()
        cmd = [
            py,
            "-B",
            str(script),
            "--state-dir",
            str(state_dir),
            "start",
            *_diff_args(diff),
        ]
        if read_only:
            cmd.append("--read-only")
        elif isinstance(diff, CommitDiff):
            cmd.append(f"--review-sequence={job_id}")
        if tailscale:
            cmd.append("--tailscale")
        if return_url:
            cmd.append(f"--return-url={return_url}")
        try:
            started = subprocess.run(
                cmd, capture_output=True, text=True, timeout=_START_TIMEOUT, check=False
            )
        except OSError as exc:
            raise ReviewLaunchError(f"Failed to launch code_review.py: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ReviewLaunchError(
                f"code_review.py start timed out after {_START_TIMEOUT:.0f}s"
            ) from exc
        if started.returncode != 0:
            raise ReviewLaunchError(
                f"code_review.py start failed: {started.stderr.strip() or started.stdout.strip()}"
            )
        try:
            info = json.loads(started.stdout)
        except json.JSONDecodeError as exc:
            raise ReviewLaunchError(f"code_review.py start returned invalid JSON: {exc}") from exc
        if not isinstance(info, dict) or "url" not in info or "session" not in info:
            raise ReviewLaunchError(f"code_review.py start returned unexpected payload: {info!r}")
        return str(info["url"]), str(info["session"])

    def _launch_code(
        self,
        session: _Session,
        diff: CodeDiff,
        version: str | None,
        *,
        return_url: str | None,
        tailscale: bool,
    ) -> str:
        py, script, state_dir = self._code_review_env()
        url, review_id = self._start_code_review(
            session.key[0], diff, read_only=False, return_url=return_url, tailscale=tailscale
        )
        try:
            waiter = subprocess.Popen(
                [
                    py,
                    "-B",
                    str(script),
                    "--state-dir",
                    str(state_dir),
                    "result",
                    review_id,
                    "--wait",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                # Keep terminal Ctrl-C from killing helpers before `close()` marks sessions done.
                start_new_session=True,
            )
        except OSError as exc:
            _cancel_code_review(url)
            raise ReviewLaunchError(f"Failed to watch code_review.py: {exc}") from exc
        self._register_session(session, proc=waiter, url=url)

        def _collect() -> CodeReviewReply | None:
            stdout, stderr = waiter.communicate()
            if waiter.returncode != 0:
                raise ReviewLaunchError(
                    _with_output(
                        f"code_review.py result --wait exited {waiter.returncode}",
                        stderr or stdout,
                    )
                )
            data = json.loads(stdout)
            # Matches html_review.mjs: cancel and idle expiry end a review with nothing submitted.
            if (status := data.get("status")) in ("cancelled", "expired"):
                return None
            if status != "submitted":
                raise ReviewLaunchError(f"Code review ended with status {status!r}")
            comments = [
                {k: c[k] for k in _CODE_COMMENT_KEYS if c.get(k) not in (None, "")}
                for c in (data.get("comments") or [])
                if str(c.get("body") or "").strip()
            ]
            return CodeReviewReply.model_validate(
                {
                    "approved": bool(data["approved"]),
                    "comments": comments,
                    **({"summary": data["summary"]} if data.get("summary") else {}),
                }
            )

        self._spawn_watcher(session, version, _collect)
        return url

    def _launch_html(
        self,
        session: _Session,
        wait: HtmlReviewWait,
        *,
        return_url: str | None,
        tailscale: bool,
    ) -> str:
        script = _find_script(_HTML_SCRIPT)
        node = shutil.which("node")
        if node is None:
            raise ReviewUnavailableError("Node.js (`node`) is required to run html_review.mjs")
        out_dir = self._state_dir / "html"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{session.key[0]}-{secrets.token_hex(6)}"
        output_path = out_dir / f"{stem}.json"
        ready_path = out_dir / f"{stem}.ready.json"
        target = str(wait.page.path) if isinstance(wait.page, File) else str(wait.page.url)
        cmd = [
            node,
            str(script),
            target,
            "--no-open",
            "--verdict",
            "--output",
            str(output_path),
            "--ready-json",
            str(ready_path),
        ]
        if tailscale:
            cmd.append("--tailscale")
        if return_url:
            cmd.extend(("--return-url", return_url))

        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True
            )
        except OSError as exc:
            raise ReviewLaunchError(f"Failed to launch html_review.mjs: {exc}") from exc
        self._register_session(session, proc=proc)
        url = _read_ready_url(proc, ready_path)
        self._register_session(session, proc=proc, url=url)

        def _collect() -> HtmlReviewReply | None:
            _, stderr_bytes = proc.communicate()
            err = stderr_bytes.decode("utf-8", errors="replace").strip()
            if not output_path.is_file():
                if proc.returncode == 2:  # Cancelled or idle timeout with nothing submitted.
                    return None
                raise ReviewLaunchError(
                    _with_output(f"html_review.mjs exited {proc.returncode} without feedback", err)
                )
            if proc.returncode != 0:
                logger.warning(
                    "html_review.mjs exited %s after writing feedback: %s", proc.returncode, err
                )
            data = json.loads(output_path.read_text(encoding="utf-8"))
            base_url = str(wait.page.url) if isinstance(wait.page, Link) else url
            return HtmlReviewReply.model_validate(
                {
                    "approved": bool(data["approved"]),
                    "comments": _map_html_comments(data.get("comments") or [], base_url),
                    **({"summary": data["summary"]} if data.get("summary") else {}),
                }
            )

        self._spawn_watcher(session, wait.version, _collect)
        return url

    def close(self) -> None:
        """Cancel owned code reviews and reap active subprocesses on daemon shutdown."""
        with self._cond:
            self._closed = True
            sessions = list(dict.fromkeys((*self._sessions.values(), *self._in_flight)))
            diff_urls = [d.url for d in self._diff_sessions.values() if d.url]
            for session in sessions:
                session.done = True
            self._sessions.clear()
            self._diff_sessions.clear()
            self._cond.notify_all()
        for session in sessions:
            _close_resources(session.kind, session.url, session.proc)
        for url in diff_urls:
            _cancel_code_review(url)
