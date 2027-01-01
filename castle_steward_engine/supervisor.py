"""Slim single-DB job supervisor managing detached `run` subprocesses and SSE wakeups."""

from __future__ import annotations

import fcntl
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from pydantic import JsonValue

from castle_steward_engine.agent_layer import AgentLayer, AgentLayerClient
from castle_steward_engine.devices import DeviceStore
from castle_steward_engine.engine import Engine
from castle_steward_engine.errors import (
    EngineDrainingError,
    EngineError,
    ErrorKind,
    JobBusyError,
    SupervisorBusyError,
)
from castle_steward_engine.fsutil import LOCK_FILE_MODE
from castle_steward_engine.job_dir import JobDir
from castle_steward_engine.sdk.events import JobFailedEvent, JobWarningEvent
from castle_steward_engine.sdk.waits import WaitReply
from castle_steward_engine.sdk.workflow import Workflow
from castle_steward_engine.status import (
    DesiredState,
    JobStatus,
    Phase,
    parse_checkpoint_summary,
)
from castle_steward_engine.store import JobRecord, Store
from castle_steward_engine.version import engine_version, version_python

logger = logging.getLogger(__name__)

_WATCHER_JOIN_TIMEOUT_SECONDS = 5.0
_IDLE_POLL_INTERVAL_SECONDS = 1.0
_UNSET = object()


class RunHandle(Protocol):
    """Minimal handle for a detached `stew-engine run` subprocess."""

    def poll(self) -> int | None: ...


RunSpawner = Callable[[UUID], RunHandle]


def spawn_job_runner(
    state_dir: Path,
    store: Store,
    job_id: UUID,
    *,
    agent_layer_executable: str | None = None,
    python_executable: Path | str | None = None,
) -> subprocess.Popen[bytes]:
    """Spawn a detached `stew-engine run <job_id>` subprocess that survives daemon restarts."""
    cmd = [
        str(python_executable) if python_executable is not None else sys.executable,
        "-P",
        "-m",
        "castle_steward_engine",
        "--state-dir",
        str(state_dir),
        "run",
        str(job_id),
    ]
    env = os.environ.copy()
    if agent_layer_executable is not None:
        env["STEW_ENGINE_AGENT_LAYER_EXECUTABLE"] = agent_layer_executable
    stderr_path = store.artifacts_dir(job_id) / "runner.stderr.log"
    with stderr_path.open("ab") as stderr_fh:
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_fh,
            start_new_session=True,
            close_fds=True,
            env=env,
        )


class Supervisor:
    """Single-instance supervisor backed directly by `engine.db`."""

    def __init__(
        self,
        state_dir: Path,
        *,
        max_runners: int,
        poll_interval_seconds: float,
        agent_layer_executable: str | None = None,
        agent_layer: AgentLayerClient | None = None,
        workflows: dict[str, Workflow] | None = None,
        spawner: RunSpawner | None = None,
        installed_version: str | None = None,
        install_root: Path | None = None,
    ) -> None:
        if max_runners < 1 or poll_interval_seconds <= 0:
            raise ValueError("max_runners must be >= 1 and poll_interval_seconds must be > 0")
        self.state_dir = state_dir.resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._max_runners = max_runners
        self._poll_interval_seconds = poll_interval_seconds
        self._agent_layer_executable = agent_layer_executable
        self._install_root = install_root.resolve() if install_root is not None else None
        self._running_version = installed_version or engine_version()
        self._lock_fd: int | None = self._acquire_lock()
        try:
            al = agent_layer or (
                AgentLayer(agent_layer_executable) if agent_layer_executable is not None else None
            )
            self.engine = Engine(
                state_dir=self.state_dir,
                agent_layer=al,
                workflows=workflows,
                create=True,
                installed_version=installed_version,
            )
        except BaseException:
            self._release_lock()
            raise
        self.store = self.engine.store
        devices = DeviceStore(self.store.db_engine)
        self.list_devices = devices.list_devices
        self.add_device = devices.add_device
        self.remove_device = devices.remove_device

        # Bind the daemon's read operations without duplicating their signatures.
        self.list_workflows = self.engine.list_workflows
        self.list_jobs = self.engine.list_jobs
        self.inspect = self.engine.inspect
        self.stats = self.engine.stats
        self.unfinished_stats = self.engine.unfinished_stats
        self.stats_summary = self.engine.stats_summary
        self.resolve_job_diff = self.engine.resolve_job_diff
        self.review_wait = self.engine.review_wait
        self.is_wait_pending = self.engine.is_wait_pending
        self.list_groups = self.store.list_groups
        self.count_jobs = self.store.count_jobs
        self.list_open_waits = self.store.list_open_waits
        self.latest_event_id = self.store.latest_event_id
        self._custom_spawner = spawner

        self._cond = threading.Condition(threading.Lock())
        self._poll_lock = threading.Lock()
        self._sub_lock = threading.Lock()
        self._admission_lock = threading.Lock()
        self._draining_for: str | None = None
        self._admission_closed = False
        # Active runners: `RunHandle` for spawned children, `None` for adopted pre-existing locks.
        self._active: dict[UUID, RunHandle | None] = {}
        # Jobs mid-`resume`; reaping and spawning skip them so `_cond` is not held across its I/O.
        self._resuming: set[UUID] = set()
        # Set when work is deferred for a resuming job or an inspection error so a later poll runs.
        self._needs_schedule = False
        # Set only when work was skipped for `_resuming`, so the watcher retries once immediately.
        self._wake_poll = False
        # Superseded handles reaped silently so stale exit codes never fail a resumed run.
        self._retired: list[RunHandle] = []
        self._subscribers: set[Callable[[], None]] = set()
        self._last_event_id = self.store.latest_event_id()
        self._scheduled_event_id = self._last_event_id
        self._thread: threading.Thread | None = None
        self._started = False
        self._stopped = False

    def __enter__(self) -> Supervisor:
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _acquire_lock(self) -> int:
        lock_path = JobDir(self.state_dir).supervisor_lock_path
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, LOCK_FILE_MODE)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(lock_fd)
            raise SupervisorBusyError(f"Another supervisor already holds {lock_path}") from exc
        except BaseException:
            os.close(lock_fd)
            raise
        return lock_fd

    def _release_lock(self) -> None:
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register an SSE wakeup callback invoked whenever new events are persisted."""
        with self._sub_lock:
            self._subscribers.add(callback)

        def _unsubscribe() -> None:
            with self._sub_lock:
                self._subscribers.discard(callback)

        return _unsubscribe

    def notify(self) -> None:
        """Wake all subscribers immediately (used on runner reap or review session close)."""
        with self._sub_lock:
            callbacks = tuple(self._subscribers)
        for callback in callbacks:
            with suppress(Exception):
                callback()

    def _sync_events_and_notify(self, *, force: bool = False) -> None:
        latest = self.store.latest_event_id()
        with self._sub_lock:
            if not force and latest <= self._last_event_id:
                return
            if latest > self._last_event_id:
                self._last_event_id = latest
        self.notify()

    def _record_runner_crash(self, job_id: UUID, message: str) -> None:
        try:
            with self.store.job_lock(job_id, retry_attempts=1):
                job = self.store.get_job(job_id)
                if (
                    job.ended_at is None
                    and job.desired_state == DesiredState.ACTIVE
                    and not job.last_error
                ):
                    self.store.set_last_error(job_id, message)
                    self.store.append_event(
                        job_id,
                        JobFailedEvent,
                        error=message,
                        error_kind=ErrorKind.WORKFLOW_ERROR,
                    )
                    logger.error(
                        "Job %s runner crash [%s]: %s",
                        job_id,
                        ErrorKind.WORKFLOW_ERROR.value,
                        message,
                    )
        except JobBusyError:
            return

    def _finalize_if_abandoning(self, job_id: UUID) -> None:
        try:
            job = self.store.get_job(job_id)
            if (
                job.ended_at is None
                and job.desired_state == DesiredState.ABANDONED
                and self.engine.abandon(job_id).phase == Phase.ABANDONING
            ):
                with self._cond:
                    if not self._stopped:
                        self._active.setdefault(job_id, None)
                        self._cond.notify_all()
        except Exception:
            logger.exception("Failed to finalize abandoning job %s", job_id)

    def _is_runnable(self, job: JobRecord) -> bool:
        """Decide from SQLite alone whether to spawn a runner for `job`.

        Requires an active, non-ended job with no error, open children or queue predecessors.
        An unanswered wait can block it only if it belongs to the current checkpoint.
        """
        if job.ended_at is not None or job.desired_state != DesiredState.ACTIVE:
            return False
        if job.last_error is not None or self.store.is_running(job.job_id):
            return False
        if self.store.waiting_in_queue(job.job_id) or self.store.has_open_child_jobs(job.job_id):
            return False
        waits = self.store.list_waits(job.job_id)
        unanswered = [wait for wait in waits if wait.answered_at is None]
        if not unanswered or self.store.list_active_turns(job.job_id):
            return True
        if job.checkpoint_summary_json is None:
            return True
        blocking = set(parse_checkpoint_summary(job.checkpoint_summary_json).live_wait_ids)
        answered_ids = {wait.wait_id for wait in waits if wait.answered_at is not None}
        unanswered_ids = {wait.wait_id for wait in unanswered}
        return bool(answered_ids & blocking) or not (unanswered_ids <= blocking)

    def _resolve_runner_python(self, job: JobRecord) -> Path:
        if self.engine.owns_job_checkpoint(job):
            return Path(sys.executable)
        version = job.engine_version
        assert version is not None
        if self._install_root is None:
            raise EngineError(
                f"Cannot run job {job.job_id} pinned to engine version {version!r} "
                "without a versioned install root"
            )
        return version_python(self._install_root, version)

    def _spawn_runner(self, job: JobRecord) -> RunHandle:
        if self._custom_spawner is not None:
            return self._custom_spawner(job.job_id)
        return spawn_job_runner(
            self.state_dir,
            self.store,
            job.job_id,
            agent_layer_executable=self._agent_layer_executable,
            python_executable=self._resolve_runner_python(job),
        )

    def _try_spawn(self, job_id: UUID) -> None:
        with self._cond:
            if self._stopped:
                return
            if job_id in self._resuming:
                self._needs_schedule = True
                self._wake_poll = True
                return
            if job_id in self._active or len(self._active) >= self._max_runners:
                return
            if self.store.is_running(job_id):
                self._active[job_id] = None
                self._cond.notify_all()
                return
            try:
                job = self.store.get_job(job_id)
                runnable = self._is_runnable(job)
            except Exception:
                logger.exception("Skipping spawn for uninspectable job %s", job_id)
                self._needs_schedule = True
                return
            if not runnable:
                return
            try:
                self._active[job_id] = self._spawn_runner(job)
            except (OSError, EngineError) as exc:
                self._record_runner_crash(job_id, f"Failed to spawn runner: {exc}")
                return
            self._cond.notify_all()

    def _schedule_runnable(self) -> None:
        for job in self.store.list_active_jobs():
            if job.desired_state == DesiredState.ACTIVE and job.last_error is None:
                self._try_spawn(job.job_id)

    def start(self) -> None:
        """Verify active jobs, reconcile locks/abandons, and launch the watcher (single-use)."""
        with self._cond:
            if self._started or self._stopped:
                raise EngineError("Supervisor is single-use and cannot be restarted")
            self._started = True
        check = self.engine.check_active_jobs()
        if not check.ok:
            details = "; ".join(f"{i.job_id} ({i.workflow}): {i.reason}" for i in check.issues)
            raise EngineError(f"Incompatible active job(s) in engine.db: {details}")
        for job in self.store.list_active_jobs():
            if self.store.is_running(job.job_id):
                with self._cond:
                    self._active[job.job_id] = None
            else:
                self._finalize_if_abandoning(job.job_id)
        self._schedule_runnable()
        self._sync_events_and_notify()
        self._thread = threading.Thread(
            target=self._watch_loop, name="stew-engine-supervisor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the watcher promptly without interrupting detached job runners."""
        with self._cond:
            if self._stopped:
                return
            self._stopped = True
            thread = self._thread
            self._thread = None
            self._cond.notify_all()
        # Cancel only local `al dispatch wait` helpers owned by this daemon's Engine instance.
        self.engine.detach()
        loop_alive = False
        if thread is not None:
            thread.join(timeout=_WATCHER_JOIN_TIMEOUT_SECONDS)
            loop_alive = thread.is_alive()
        deadline = time.monotonic() + _WATCHER_JOIN_TIMEOUT_SECONDS
        with self._cond:
            while self._resuming:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            resuming_alive = bool(self._resuming)
            self._active.clear()
            self._retired.clear()
        if loop_alive or resuming_alive:
            logger.warning(
                "Supervisor watcher or resume did not exit within %.1fs; leaving engine open",
                _WATCHER_JOIN_TIMEOUT_SECONDS,
            )
        else:
            self.engine.close()
        self._release_lock()

    def _reap_runner(self, job_id: UUID, handle: RunHandle | None) -> bool:
        if handle is not None:
            rc = handle.poll()
            if rc is None:
                return False
        elif self.store.is_running(job_id):
            return False
        else:
            rc = None
        with self._cond:
            if job_id in self._resuming:
                self._needs_schedule = True
                self._wake_poll = True
                return False
            if self._active.get(job_id, _UNSET) is not handle:
                return False
            del self._active[job_id]
            if rc not in (None, 0):
                logger.warning("Job %s detached runner exited with code %s", job_id, rc)
                try:
                    self._record_runner_crash(job_id, f"Runner exited with code {rc}")
                except Exception:
                    logger.exception("Failed to record crash for job %s", job_id)
            return True

    def poll_once(self) -> None:
        """Reap exited/adopted runners, finalize dead abandons, wake SSE, and fill open slots."""
        with self._poll_lock:
            self._poll_once_locked()

    def _poll_once_locked(self) -> None:
        with self._cond:
            snapshot = list(self._active.items())
            had_retired = bool(self._retired)
            self._retired = [handle for handle in self._retired if handle.poll() is None]
            retired_drained = had_retired and not self._retired
            needs_schedule = self._needs_schedule
            if not self._resuming:
                self._needs_schedule = False
                self._wake_poll = False
        try:
            finished = [job_id for job_id, handle in snapshot if self._reap_runner(job_id, handle)]

            for job_id in finished:
                self._finalize_if_abandoning(job_id)

            latest_event = self.store.latest_event_id()
            if (
                self.store.advance_queues()
                or finished
                or needs_schedule
                or latest_event > self._scheduled_event_id
            ):
                self._schedule_runnable()
                self._scheduled_event_id = latest_event
        except Exception:
            if needs_schedule:
                with self._cond:
                    self._needs_schedule = True
            raise
        self._sync_events_and_notify(force=bool(finished) or retired_drained)

    def _wait_for_cycle(self) -> bool:
        with self._cond:
            if self._stopped:
                return False
            if self._wake_poll and not self._resuming:
                return True
            timeout = (
                self._poll_interval_seconds
                if (self._active or self._retired or self._needs_schedule)
                else max(self._poll_interval_seconds, _IDLE_POLL_INTERVAL_SECONDS)
            )
            self._cond.wait(timeout=timeout)
            return not self._stopped

    def _watch_loop(self) -> None:
        while self._wait_for_cycle():
            try:
                self.poll_once()
            except Exception:
                logger.exception("Supervisor watcher cycle failed")

    def _spawn_and_inspect(self, job_id: UUID) -> JobStatus:
        self._try_spawn(job_id)
        self._sync_events_and_notify()
        return self.engine.inspect(job_id)

    @property
    def reviews_dir(self) -> Path:
        """Canonical directory for review bridge session state."""
        return self.store.job_dir.reviews_dir

    @property
    def agent_layer_executable(self) -> str | None:
        """Configured Agent Layer executable override for this supervisor, if any."""
        return self._agent_layer_executable

    def job_event_payloads(
        self, job_id: UUID, *, after_seq: int = 0, limit: int | None = None
    ) -> list[str]:
        """Return persisted event JSON payloads for `job_id` as stored for HTTP replay."""
        self.store.get_job(job_id)
        return [
            row.payload_json
            for row in self.store.list_job_events(job_id, after_seq=after_seq, limit=limit)
        ]

    def events_after(self, *, after_id: int, limit: int) -> list[tuple[int, str, str]]:
        """Return persisted `(event_id, event_type, payload_json)` rows for SSE replay."""
        events: list[tuple[int, str, str]] = []
        for row in self.store.list_events_after(after_id=after_id, limit=limit):
            assert row.id is not None
            events.append((row.id, row.type, row.payload_json))
        return events

    def job_artifacts_dir(self, job_id: UUID) -> Path:
        self.store.get_job(job_id)
        return self.store.job_dir.artifacts_path(job_id)

    def record_warning(
        self, job_id: UUID, *, code: str, message: str, details: dict[str, JsonValue]
    ) -> None:
        self.store.append_event(
            job_id, JobWarningEvent, code=code, message=message, details=details
        )

    def active_engine_versions(self) -> set[str]:
        """Return pinned `engine_version` strings across all non-ended jobs."""
        return {
            job.engine_version
            for job in self.store.list_active_jobs()
            if job.engine_version is not None
        }

    @property
    def running_version(self) -> str:
        """Engine version reported by this supervisor daemon."""
        return self._running_version

    @property
    def draining_for(self) -> str | None:
        """Target upgrade version while draining for a breaking schema epoch, else None."""
        return self._draining_for

    def drain(self, version: str) -> None:
        """Pause normal job admission while waiting for open jobs to finish before upgrading."""
        with self._admission_lock:
            changed = self._draining_for != version
            if changed:
                logger.info("Entering drain mode for engine version %s", version)
            self._draining_for = version
        if changed:
            self.notify()

    def clear_drain(self) -> None:
        """Exit drain mode and re-allow job submissions."""
        with self._admission_lock:
            changed = self._draining_for is not None
            if changed:
                logger.info("Clearing drain mode (was draining for %s)", self._draining_for)
            self._draining_for = None
            self._admission_closed = False
        if changed:
            self.notify()

    def cutover(self, activate: Callable[[], bool], *, require_idle: bool = True) -> bool:
        """Atomically activate an upgrade and close admission (requiring idle if breaking)."""
        with self._admission_lock:
            if require_idle:
                with self._cond:
                    if self._active or self._retired:
                        return False
                if self.store.list_active_jobs():
                    return False
            if not activate():
                return False
            self._admission_closed = True
            return True

    def create_job(
        self,
        workflow: str,
        raw_input: Mapping[str, Any],
        *,
        job_id: UUID | None = None,
        force: bool = False,
    ) -> JobStatus:
        """Record a new job in `engine.db`, notify SSE, and spawn a detached runner."""
        # Start checks can be slow, so run them before taking the lock that upgrades also need.
        job = self.engine.prepare_start(workflow, dict(raw_input), job_id=job_id)
        with self._admission_lock:
            if self._admission_closed:
                suffix = f" to v{self._draining_for}" if self._draining_for else ""
                raise EngineDrainingError(
                    f"Engine is shutting down to activate upgrade{suffix}; retry after restart."
                )
            if self._draining_for is not None and not force:
                raise EngineDrainingError(
                    f"Engine is draining for breaking upgrade to v{self._draining_for} and not "
                    "accepting new jobs. Wait for open jobs to finish, or pass force=true to "
                    "submit on the current version."
                )
            self.store.create_jobs([job])
        return self._spawn_and_inspect(job.job_id)

    def reply(
        self,
        job_id: UUID,
        wait_id: str,
        value: WaitReply | Mapping[str, Any],
        *,
        version: str | None = None,
    ) -> JobStatus:
        """Record a wait reply, notify SSE, and schedule the job to resume."""
        self.engine.reply(job_id, wait_id, value, version=version)
        return self._spawn_and_inspect(job_id)

    def pause(self, job_id: UUID) -> JobStatus:
        try:
            status = self.engine.pause(job_id)
            if status.phase == Phase.PAUSING:
                with self._cond:
                    if not self._stopped:
                        self._active.setdefault(job_id, None)
                        self._cond.notify_all()
            return status
        finally:
            self._sync_events_and_notify()

    def resume(self, job_id: UUID) -> JobStatus:
        """Resume a job, retrying a failed first turn fresh if its conversation is lost."""
        with self._cond:
            while job_id in self._resuming:
                self._cond.wait()
            self._resuming.add(job_id)
            prior = self._active.get(job_id, _UNSET)
        status: JobStatus | None = None
        dropped_handle = False
        stopped = False
        try:
            status = self.engine.resume(job_id, auto_fresh_retry=True)
        finally:
            with self._cond:
                try:
                    self._resuming.discard(job_id)
                    stopped = self._stopped
                    # If resume acquired the job lock (not RUNNING), retire any stale pre-resume
                    # handle without popping a `None` added concurrently by `pause`/`abandon`.
                    if (
                        status is not None
                        and status.phase != Phase.RUNNING
                        and prior is not _UNSET
                        and self._active.get(job_id, _UNSET) is prior
                    ):
                        old = self._active.pop(job_id, None)
                        dropped_handle = True
                        if not stopped and old is not None and old.poll() is None:
                            self._retired.append(old)
                finally:
                    self._cond.notify_all()
        if stopped:
            assert status is not None
            return status
        # An abandon, pause, or poll that ran mid-resume left cleanup/slot-fill to us.
        if dropped_handle:
            self._finalize_if_abandoning(job_id)
            self.store.advance_queues()
        self._try_spawn(job_id)
        if dropped_handle:
            self._schedule_runnable()
        self._sync_events_and_notify(force=dropped_handle)
        return self.engine.inspect(job_id)

    def abandon(self, job_id: UUID) -> JobStatus:
        try:
            status = self.engine.abandon(job_id)
            if status.phase == Phase.ABANDONING:
                with self._cond:
                    if not self._stopped:
                        self._active.setdefault(job_id, None)
                        self._cond.notify_all()
            return status
        finally:
            self._sync_events_and_notify()
