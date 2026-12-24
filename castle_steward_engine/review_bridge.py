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
from castle_steward_engine.status import DesiredState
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
# Source checkouts use the canonical imports in place; release wheels bundle a copy.
_PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_TOOLS_DIR = _PACKAGE_DIR.parent / ".agent-layer/skills-imported"
_BUNDLED_TOOLS_DIR = _PACKAGE_DIR / "_review_tools"
_CODE_SCRIPT = "request-human-code-review/scripts/code_review.py"
_HTML_SCRIPT = "request-human-html-review/scripts/html_review.mjs"
_KIND_LABELS = {"code": "Code", "html": "HTML"}
_CODE_COMMENT_KEYS = ("body", "path", "side", "start_line", "end_line", "selected_text")


class ActiveReviewSession(BaseModel):
    """Interactive review session that is launching, open, or closing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    wait_id: str
    alternate: bool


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
    stderr = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
    raise ReviewLaunchError(
        f"html_review.mjs failed to start: {stderr or f'exit {proc.returncode}'}"
    )


@dataclass(eq=False)
class _Session:
    kind: str = ""
    ready: threading.Event = field(default_factory=threading.Event)
    url: str | None = None
    error: Exception | None = None
    done: bool = False
    settling: bool = False
    proc: subprocess.Popen[Any] | None = None


type _SessionKey = tuple[UUID, str, bool]


def _close_session(session: _Session) -> None:
    if session.kind == "code" and session.url:
        _cancel_code_review(session.url)
    if session.proc is not None:
        _reap(session.proc)


class ReviewBridge:
    """Spawn `code_review.py` / `html_review.mjs` on demand and submit replies to `Supervisor`."""

    def __init__(self, supervisor: Supervisor) -> None:
        self._supervisor = supervisor
        self._state_dir = supervisor.store.job_dir.reviews_dir
        self._lock = threading.Lock()
        self._sessions: dict[_SessionKey, _Session] = {}
        self._launching: dict[_Session, _SessionKey] = {}
        self._closing: dict[_Session, _SessionKey] = {}
        self._diff_sessions: dict[UUID, _Session] = {}
        self._closed = False

    def _is_idle_locked(self) -> bool:
        return not self._sessions and not self._launching and not self._closing

    def active_sessions(self) -> list[ActiveReviewSession]:
        """Return interactive review sessions that are launching, open, or closing."""
        with self._lock:
            keys = {*self._sessions, *self._launching.values(), *self._closing.values()}
        return [
            ActiveReviewSession(job_id=job_id, wait_id=wait_id, alternate=alternate)
            for job_id, wait_id, alternate in sorted(keys)
        ]

    def _wait_is_stale(self, job_id: UUID, wait_id: str) -> bool:
        """Return True when the wait is answered or its job ended, is abandoning, or is missing."""
        store = self._supervisor.store
        try:
            job = store.get_job(job_id)
        except JobNotFoundError:
            return True
        except Exception as exc:
            logger.warning("Failed to check review wait %s/%s: %s", job_id, wait_id, exc)
            return False
        if job.ended_at is not None or job.desired_state == DesiredState.ABANDONED:
            return True
        try:
            row = store.get_wait(job_id, wait_id)
        except Exception as exc:
            logger.warning("Failed to check review wait %s/%s: %s", job_id, wait_id, exc)
            return False
        return row is None or row.answered_at is not None

    def prune_stale_sessions(self) -> None:
        """Close non-settling sessions whose wait is answered or whose job ended/abandoned."""
        with self._lock:
            waits = {key[:2] for key, session in self._sessions.items() if not session.settling}
        stale = {
            (job_id, wait_id) for job_id, wait_id in waits if self._wait_is_stale(job_id, wait_id)
        }
        if not stale:
            return
        logger.info(
            "Closing review session(s) for non-pending wait(s): %s",
            ", ".join(f"{job_id}/{wait_id}" for job_id, wait_id in sorted(stale)),
        )
        self._close_matching(lambda k, s: k[:2] in stale and not s.settling)

    def _load_wait(self, job_id: UUID, wait_id: str) -> CodeReviewWait | HtmlReviewWait:
        job = self._supervisor.store.get_job(job_id)
        if job.ended_at is not None or job.desired_state == DesiredState.ABANDONED:
            raise JobStateError(f"Cannot open review for ended or abandoned job {job_id}")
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

        key: _SessionKey = (job_id, wait_id, alternate)
        with self._lock:
            if self._closed:
                raise ReviewLaunchError("Review bridge is shutting down")
            if (existing := self._sessions.get(key)) is not None and not existing.done:
                leader, session = False, existing
            else:
                leader, session = True, _Session()
                self._sessions[key] = session
                self._launching[session] = key

        if not leader:
            session.ready.wait(timeout=_START_TIMEOUT + 5.0)
            if session.error is not None:
                raise session.error
            if session.url is None:
                raise ReviewLaunchError("Review session failed to become ready")
            return session.url

        try:
            # Re-verify pending state after inserting `session` so a concurrent reply+close_wait
            # cannot slip between the initial DB check and `_sessions[key] = session`.
            self._load_wait(job_id, wait_id)
            if isinstance(wait, CodeReviewWait):
                assert diff is not None
                url = self._launch_code(
                    key,
                    diff,
                    wait.version,
                    session,
                    return_url=return_url,
                    tailscale=tailscale,
                )
            else:
                url = self._launch_html(
                    key,
                    wait,
                    session,
                    return_url=return_url,
                    tailscale=tailscale,
                )
            session.url = url
            session.ready.set()
            return url
        except Exception as exc:
            session.error = exc
            self._drop(key, session)
            session.ready.set()
            raise
        finally:
            self._finish_launch(session)

    def _finish_launch(self, session: _Session) -> None:
        with self._lock:
            self._launching.pop(session, None)
            became_idle = self._is_idle_locked()
        if became_idle:
            self._supervisor.notify()

    def _close_matching(self, predicate: Callable[[_SessionKey, _Session], bool]) -> None:
        with self._lock:
            keys = [k for k, s in self._sessions.items() if predicate(k, s)]
            sessions = [self._sessions.pop(k) for k in keys]
            for k, s in zip(keys, sessions, strict=True):
                s.done = True
                self._closing[s] = k
        if not sessions:
            return
        try:
            for s in sessions:
                _close_session(s)
        finally:
            with self._lock:
                for s in sessions:
                    self._closing.pop(s, None)
                became_idle = self._is_idle_locked()
            if became_idle:
                self._supervisor.notify()

    def close_wait(self, job_id: UUID, wait_id: str, *, exclude: _Session | None = None) -> None:
        """Cancel and reap any open review sessions for `(job_id, wait_id)`."""
        self._close_matching(
            lambda k, s: k[0] == job_id and k[1] == wait_id and s is not exclude and not s.settling
        )

    def _register_session(
        self,
        key: _SessionKey,
        session: _Session,
        *,
        kind: str,
        proc: subprocess.Popen[Any],
        url: str | None = None,
    ) -> None:
        with self._lock:
            aborted = self._closed or session.done or self._sessions.get(key) is not session
            if not aborted:
                session.kind, session.proc = kind, proc
                if url is not None:
                    session.url = url
        if aborted:
            if kind == "code" and url:
                _cancel_code_review(url)
            _reap(proc)
            raise ReviewLaunchError("Wait is no longer pending or bridge is shutting down")

    def _drop(self, key: _SessionKey, session: _Session) -> None:
        with self._lock:
            session.done = True
            session.settling = False
            if self._sessions.get(key) is session:
                self._sessions.pop(key, None)
            became_idle = self._is_idle_locked()
        if became_idle:
            self._supervisor.notify()

    def _drop_diff(self, job_id: UUID, session: _Session) -> None:
        with self._lock:
            session.done = True
            if self._diff_sessions.get(job_id) is session:
                self._diff_sessions.pop(job_id, None)

    def _spawn_watcher(
        self,
        key: _SessionKey,
        session: _Session,
        version: str | None,
        collect: Callable[[], WaitReply | None],
    ) -> None:
        job_id, wait_id, _ = key

        def _watch() -> None:
            settled = False
            try:
                if (reply := collect()) is not None:
                    with self._lock:
                        if session.done or self._closed:
                            return
                        session.settling = True
                    self._supervisor.reply(job_id, wait_id, reply, version=version)
                    settled = True
            except Exception as exc:
                if session.done or self._closed:
                    logger.info("Closed review %s/%s ended: %s", job_id, wait_id, exc)
                elif self._wait_replyable(job_id, wait_id):
                    _close_session(session)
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
                self._drop(key, session)

        threading.Thread(target=_watch, daemon=True, name=f"review-{job_id}").start()

    def _wait_replyable(self, job_id: UUID, wait_id: str) -> bool:
        store = self._supervisor.store
        try:
            validate_job_replyable(store.get_job(job_id))
        except JobNotFoundError, JobStateError:
            return False
        row = store.get_wait(job_id, wait_id)
        return row is not None and row.answered_at is None

    def _report_collect_failure(
        self, job_id: UUID, wait_id: str, kind: str, exc: Exception
    ) -> None:
        logger.error("Failed to collect %s review for %s/%s", kind, job_id, wait_id, exc_info=exc)
        try:
            self._supervisor.store.append_event(
                job_id,
                JobWarningEvent,
                code="review_collect_failed",
                message=(
                    f"{_KIND_LABELS[kind]} review feedback was not recorded ({type(exc).__name__}: "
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
        session = _Session(kind="code")
        with self._lock:
            if self._closed:
                raise ReviewLaunchError("Review bridge is shutting down")
            prev = self._diff_sessions.get(job_id)
            if prev is not None:
                prev.done = True
            self._diff_sessions[job_id] = session
        if prev is not None and prev.url:
            _cancel_code_review(prev.url)
        try:
            url, _ = self._start_code_review(
                job_id, diff, read_only=True, return_url=return_url, tailscale=tailscale
            )
            with self._lock:
                if self._closed or self._diff_sessions.get(job_id) is not session:
                    _cancel_code_review(url)
                    raise ReviewLaunchError(
                        "Diff session was superseded or bridge is shutting down"
                    )
                session.url = url
            return url
        except Exception:
            self._drop_diff(job_id, session)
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
        key: _SessionKey,
        diff: CodeDiff,
        version: str | None,
        session: _Session,
        *,
        return_url: str | None,
        tailscale: bool,
    ) -> str:
        py, script, state_dir = self._code_review_env()
        url, review_id = self._start_code_review(
            key[0], diff, read_only=False, return_url=return_url, tailscale=tailscale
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
        self._register_session(key, session, kind="code", proc=waiter, url=url)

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

        self._spawn_watcher(key, session, version, _collect)
        return url

    def _launch_html(
        self,
        key: _SessionKey,
        wait: HtmlReviewWait,
        session: _Session,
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
        stem = f"{key[0]}-{secrets.token_hex(6)}"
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
        self._register_session(key, session, kind="html", proc=proc)
        url = _read_ready_url(proc, ready_path)
        self._register_session(key, session, kind="html", proc=proc, url=url)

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

        self._spawn_watcher(key, session, wait.version, _collect)
        return url

    def close(self) -> None:
        """Cancel owned code reviews and reap active subprocesses on daemon shutdown."""
        with self._lock:
            self._closed = True
            sessions = [
                *self._sessions.values(),
                *self._closing,
                *self._diff_sessions.values(),
            ]
            for session in sessions:
                session.done = True
            self._sessions.clear()
            self._diff_sessions.clear()
        for session in sessions:
            _close_session(session)
