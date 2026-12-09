"""Canonical single-root state directory layout and per-job POSIX flock coordination."""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

from castle_steward_engine.errors import JobBusyError
from castle_steward_engine.fsutil import LOCK_FILE_MODE

# Fixed internal layout names (not configurable; root state_dir comes from EngineSettings).
_DEFAULT_STATE_DIR_NAME = "castle-steward-engine"
_DB_FILENAME = "engine.db"
_SUPERVISOR_LOCK_FILENAME = "supervisor.lock"
_LOCKS_DIRNAME = "locks"
_SESSIONS_DIRNAME = "sessions"
_ARTIFACTS_DIRNAME = "artifacts"
_REVIEWS_DIRNAME = "reviews"

# Brief non-blocking flock retries smooth over transient lock handoffs (~50 ms total).
DEFAULT_JOB_LOCK_RETRY_ATTEMPTS = 10
_JOB_LOCK_RETRY_DELAY_SECONDS = 0.005


def default_state_dir() -> Path:
    """Return default engine state directory (~/.local/state/castle-steward-engine)."""
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "state"
    return base / _DEFAULT_STATE_DIR_NAME


class JobDir:
    """Canonical path layout and per-job flock manager for one engine state directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    @property
    def db_path(self) -> Path:
        return self.root / _DB_FILENAME

    @property
    def supervisor_lock_path(self) -> Path:
        return self.root / _SUPERVISOR_LOCK_FILENAME

    @property
    def locks_dir(self) -> Path:
        return self.root / _LOCKS_DIRNAME

    @property
    def sessions_dir(self) -> Path:
        return self.root / _SESSIONS_DIRNAME

    @property
    def artifacts_root(self) -> Path:
        return self.root / _ARTIFACTS_DIRNAME

    @property
    def reviews_dir(self) -> Path:
        return self.root / _REVIEWS_DIRNAME

    def lock_path(self, job_id: UUID) -> Path:
        return self.locks_dir / f"{job_id}.lock"

    def session_dir(self, session_id: str) -> Path:
        return self.sessions_dir / session_id

    def artifacts_path(self, job_id: UUID) -> Path:
        """Pure path to `job_id`'s artifacts directory (does not create it)."""
        return self.artifacts_root / str(job_id)

    def artifacts_dir(self, job_id: UUID) -> Path:
        path = self.artifacts_path(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_runtime_dirs(self) -> None:
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def job_lock(
        self,
        job_id: UUID,
        *,
        retry_attempts: int = DEFAULT_JOB_LOCK_RETRY_ATTEMPTS,
    ) -> Iterator[None]:
        """Acquire a non-blocking exclusive flock for `job_id`, raising JobBusyError if held."""
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path(job_id), os.O_CREAT | os.O_RDWR, LOCK_FILE_MODE)
        try:
            for attempt in range(retry_attempts):
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    if attempt + 1 == retry_attempts:
                        raise JobBusyError(f"Job {job_id} is already running") from exc
                    time.sleep(_JOB_LOCK_RETRY_DELAY_SECONDS)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def is_running(self, job_id: UUID) -> bool:
        """Non-blocking probe via LOCK_SH | LOCK_NB to check if a job is currently running."""
        path = self.lock_path(job_id)
        if not path.exists():
            return False
        fd = os.open(path, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        finally:
            os.close(fd)
