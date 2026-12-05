"""Isolated per-job directory listing via pinned releases (never migrates DBs via current code)."""

from __future__ import annotations

import fcntl
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, ValidationError

from castle_steward_engine.agent_layer import DEFAULT_AGENT_LAYER_EXECUTABLE
from castle_steward_engine.errors import ReleaseError
from castle_steward_engine.job_dir import JobDir, JobManifest, iter_manifests
from castle_steward_engine.releases import gc_lock, has_release, invoke_release, release_dir_for
from castle_steward_engine.status import JOB_SUMMARY_PHASES, JobStatus, JobSummaryPhase
from castle_steward_engine.waits import NonBlankStr


class JobSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    workflow: NonBlankStr
    release_id: NonBlankStr
    group: NonBlankStr
    title: NonBlankStr | None = None
    phase: JobSummaryPhase
    inspect_error: str | None = None
    created_at: NonBlankStr
    ended_at: str | None = None


def _summarize_job(
    state_dir: Path,
    job_dir: JobDir,
    manifest: JobManifest,
    *,
    agent_layer_executable: str,
) -> JobSummary:
    phase: JobSummaryPhase = "ended" if manifest.ended_at is not None else "unknown"
    inspect_error: str | None = None
    ended_at = manifest.ended_at

    with gc_lock(state_dir, fcntl.LOCK_SH):
        if has_release(state_dir, manifest.release_id):
            release_dir = release_dir_for(state_dir, manifest.release_id)
            try:
                raw = invoke_release(
                    release_dir,
                    ["--state-dir", str(job_dir.root), "inspect", str(manifest.job_id)],
                    agent_layer_executable=agent_layer_executable,
                )
                status = JobStatus.model_validate(raw)
                phase = status.phase
                ended_at = status.ended_at or ended_at
            except (ReleaseError, ValidationError) as exc:
                inspect_error = f"release_inspect_failed: {exc}"
        elif manifest.ended_at is None:
            inspect_error = f"release_missing: {manifest.release_id}"

    return JobSummary(
        job_id=manifest.job_id,
        workflow=manifest.workflow,
        release_id=manifest.release_id,
        group=manifest.group,
        title=manifest.title,
        phase=phase,
        inspect_error=inspect_error,
        created_at=manifest.created_at,
        ended_at=ended_at,
    )


def list_jobs(
    state_dir: Path,
    *,
    phase: JobSummaryPhase | None = None,
    group: str | None = None,
    workflow: str | None = None,
    agent_layer_executable: str = DEFAULT_AGENT_LAYER_EXECUTABLE,
) -> list[JobSummary]:
    """List isolated jobs under `<state_dir>/jobs/*/job.json` with optional filters."""
    if phase is not None and phase not in JOB_SUMMARY_PHASES:
        raise ValueError(
            f"Unknown job phase filter {phase!r}; expected one of {JOB_SUMMARY_PHASES}"
        )
    summaries: list[JobSummary] = []
    for job_dir, manifest in iter_manifests(state_dir):
        if group is not None and manifest.group != group:
            continue
        if workflow is not None and manifest.workflow != workflow:
            continue
        summary = _summarize_job(
            state_dir,
            job_dir,
            manifest,
            agent_layer_executable=agent_layer_executable,
        )
        if phase is not None and summary.phase != phase:
            continue
        summaries.append(summary)
    summaries.sort(key=lambda item: (item.created_at, str(item.job_id)), reverse=True)
    return summaries
