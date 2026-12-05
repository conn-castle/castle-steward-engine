"""Canonical per-job directory layout, manifest I/O, and per-job flock coordination."""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from castle_steward_engine.errors import JobBusyError
from castle_steward_engine.fsutil import LOCK_FILE_MODE, atomic_write_text
from castle_steward_engine.waits import NonBlankStr

# Fixed internal layout names (not configurable; root state_dir comes from EngineSettings).
_DEFAULT_STATE_DIR_NAME = "castle-steward-engine"
_JOBS_DIRNAME = "jobs"
_JOB_MANIFEST_FILENAME = "job.json"
_DB_FILENAME = "engine.db"
_LOCKS_DIRNAME = "locks"
_SESSIONS_DIRNAME = "sessions"
_ARTIFACTS_DIRNAME = "artifacts"
_EVENTS_DIRNAME = "events"

# Brief non-blocking flock retries smooth over transient lock handoffs (~50 ms total).
DEFAULT_JOB_LOCK_RETRY_ATTEMPTS = 10
_JOB_LOCK_RETRY_DELAY_SECONDS = 0.005


class JobManifest(BaseModel):
    """Supervisor-owned per-job manifest stored at `<root>/jobs/<job_id>/job.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    workflow: NonBlankStr
    release_id: NonBlankStr
    group: NonBlankStr
    title: NonBlankStr | None = None
    created_at: NonBlankStr
    ended_at: str | None = None


def default_state_dir() -> Path:
    """Return default engine state directory (~/.local/state/castle-steward-engine)."""
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "state"
    return base / _DEFAULT_STATE_DIR_NAME


def jobs_root(state_dir: Path) -> Path:
    """Return the root directory containing isolated per-job directories."""
    return state_dir.resolve() / _JOBS_DIRNAME


def read_manifest(path: Path) -> JobManifest:
    """Read and validate a `job.json` manifest from `path`."""
    return JobManifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: JobManifest) -> None:
    """Atomically write a validated `job.json` manifest to `path`."""
    atomic_write_text(path, manifest.model_dump_json(indent=2))


class JobDir:
    """Canonical path layout and lock manager for one job state directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    @classmethod
    def for_job(cls, state_dir: Path, job_id: UUID) -> JobDir:
        """Return the isolated `<state_dir>/jobs/<job_id>` directory."""
        return cls(jobs_root(state_dir) / str(job_id))

    @property
    def db_path(self) -> Path:
        return self.root / _DB_FILENAME

    @property
    def locks_dir(self) -> Path:
        return self.root / _LOCKS_DIRNAME

    @property
    def sessions_dir(self) -> Path:
        return self.root / _SESSIONS_DIRNAME

    @property
    def events_dir(self) -> Path:
        return self.root / _EVENTS_DIRNAME

    @property
    def artifacts_root(self) -> Path:
        return self.root / _ARTIFACTS_DIRNAME

    @property
    def manifest_path(self) -> Path:
        return self.root / _JOB_MANIFEST_FILENAME

    def lock_path(self, job_id: UUID) -> Path:
        return self.locks_dir / f"{job_id}.lock"

    def session_dir(self, session_id: str) -> Path:
        return self.sessions_dir / session_id

    def artifacts_dir(self, job_id: UUID) -> Path:
        path = self.artifacts_root / str(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def events_path(self, job_id: UUID) -> Path:
        return self.events_dir / f"{job_id}.jsonl"

    def ensure_runtime_dirs(self) -> None:
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def read_manifest(self) -> JobManifest:
        return read_manifest(self.manifest_path)

    def write_manifest(self, manifest: JobManifest) -> None:
        write_manifest(self.manifest_path, manifest)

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


def iter_manifests(state_dir: Path) -> Iterator[tuple[JobDir, JobManifest]]:
    """Yield `(JobDir, JobManifest)` for every isolated job directory under `state_dir`."""
    root = jobs_root(state_dir)
    if not root.is_dir():
        return
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        job_dir = JobDir(entry)
        if job_dir.manifest_path.is_file():
            yield job_dir, job_dir.read_manifest()
