"""Immutable pinned release building, listing, garbage collection, and subprocess invocation."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from castle_steward_engine.agent_layer import DEFAULT_AGENT_LAYER_EXECUTABLE
from castle_steward_engine.errors import (
    ReleaseCommandError,
    ReleaseError,
    ReleaseNotFoundError,
)
from castle_steward_engine.fsutil import atomic_write_text, flock
from castle_steward_engine.job_dir import iter_manifests
from castle_steward_engine.waits import NonBlankStr

# Increment whenever release layout or build inputs change so release IDs stay distinct.
BUILDER_FORMAT = 1
# 12 hex chars (48 bits) of SHA-256 keep release directory names short while avoiding collisions.
_RELEASE_ID_HEX_LENGTH = 12
# Immutable release manifests are world-readable with all write bits stripped.
_MANIFEST_READONLY_MODE = 0o444
_RELEASES_DIRNAME = "releases"
_RELEASE_LOCKS_DIRNAME = ".locks"
_CURRENT_SYMLINK = "current"
_RELEASE_MANIFEST = "release.json"
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
# Bounded timeouts so hung subprocesses cannot pin daemon threads in Job 2b.
_SHORT_COMMAND_TIMEOUT_SECONDS = 60.0
_BUILD_SYNC_TIMEOUT_SECONDS = 300.0
_RELEASE_COMMAND_TIMEOUT_SECONDS = 60.0


class ReleaseSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonBlankStr
    repo: NonBlankStr
    commit: NonBlankStr
    tree_sha: NonBlankStr


class ReleaseRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    release_id: NonBlankStr
    builder_format: int = Field(ge=1)
    python_version: NonBlankStr
    platform: NonBlankStr
    agent_layer_version: str | None = None
    sources: tuple[ReleaseSource, ...] = Field(min_length=1)
    built_at: NonBlankStr


class ReleaseInfo(ReleaseRecord):
    is_current: bool


class GcResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    deleted: list[str] = Field(default_factory=list)
    kept: list[str] = Field(default_factory=list)


def current_platform_tag() -> str:
    """Return canonical platform identifier (`<sys.platform>-<machine>`)."""
    return f"{sys.platform}-{platform.machine()}"


def compute_release_id(
    *,
    python_version: str,
    platform_tag: str,
    source_trees: Sequence[tuple[str, str]],
    builder_format: int = BUILDER_FORMAT,
) -> str:
    """Compute deterministic 12-hex-char release ID from builder, Python, platform, and trees."""
    if not source_trees:
        raise ValueError("source_trees must contain at least one (source_name, git_tree_sha) pair")
    normalized = sorted([str(name), str(tree_sha)] for name, tree_sha in source_trees)
    payload = json.dumps(
        [builder_format, python_version, platform_tag, normalized],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:_RELEASE_ID_HEX_LENGTH]


def releases_root(state_dir: Path) -> Path:
    return state_dir.resolve() / _RELEASES_DIRNAME


def release_dir_for(state_dir: Path, release_id: str) -> Path:
    return releases_root(state_dir) / release_id


def release_python(release_dir: Path) -> Path:
    return release_dir / "venv" / "bin" / "python"


def _is_complete_release_dir(release_dir: Path) -> bool:
    return (release_dir / _RELEASE_MANIFEST).is_file() and release_python(release_dir).is_file()


def has_release(state_dir: Path, release_id: str) -> bool:
    """True iff `release_id` has both `release.json` and `venv/bin/python`."""
    return _is_complete_release_dir(release_dir_for(state_dir, release_id))


def current_release_id(state_dir: Path) -> str | None:
    link = releases_root(state_dir) / _CURRENT_SYMLINK
    if not link.is_symlink():
        return None
    return Path(os.readlink(link)).name


def _lock_path(state_dir: Path, filename: str) -> Path:
    return releases_root(state_dir) / _RELEASE_LOCKS_DIRNAME / filename


@contextmanager
def gc_lock(state_dir: Path, mode: int) -> Iterator[None]:
    """Acquire the shared/exclusive release garbage-collection lock."""
    with flock(_lock_path(state_dir, "gc.lock"), mode):
        yield


def _set_current_release(state_dir: Path, release_id: str) -> None:
    root = releases_root(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    with flock(_lock_path(state_dir, "current.lock"), fcntl.LOCK_EX):
        tmp_link = root / f".{_CURRENT_SYMLINK}.{os.getpid()}.tmp"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(release_id, tmp_link)
        os.replace(tmp_link, root / _CURRENT_SYMLINK)


def _run_command(
    cmd: Sequence[str],
    *,
    error_context: str,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = _SHORT_COMMAND_TIMEOUT_SECONDS,
) -> str:
    try:
        process = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ReleaseError(f"{error_context}: timed out after {timeout:.0f}s") from exc
    if process.returncode != 0:
        detail = (process.stderr or process.stdout).strip() or f"exit code {process.returncode}"
        raise ReleaseError(f"{error_context}: {detail}")
    return process.stdout.strip()


def _git_stdout(repo: Path, *args: str) -> str:
    return _run_command(
        ["git", "-C", str(repo), *args],
        error_context=f"git {' '.join(args)} failed in {repo}",
    )


def _resolve_exact_python(python_spec: str | None) -> str:
    if python_spec is None:
        return platform.python_version()
    found = _run_command(
        ["uv", "python", "find", python_spec],
        error_context=f"Unable to find Python {python_spec!r} via uv",
    )
    python_executable = found.splitlines()[-1]
    return _run_command(
        [python_executable, "-c", "import platform; print(platform.python_version())"],
        error_context=f"Unable to query Python version from {python_executable}",
    )


def _detect_agent_layer_version(executable: str = DEFAULT_AGENT_LAYER_EXECUTABLE) -> str | None:
    try:
        stdout = _run_command(
            [executable, "-q", "--version"],
            error_context=f"Failed to read {executable!r} version",
        )
    except FileNotFoundError:
        return None
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    return lines[-1] if lines else None


def _archive_commit(repo: Path, commit: str, destination: Path) -> None:
    try:
        process = subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar", commit],
            capture_output=True,
            check=False,
            timeout=_SHORT_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise ReleaseError(
            f"git archive {commit} timed out in {repo} after {_SHORT_COMMAND_TIMEOUT_SECONDS:.0f}s"
        ) from exc
    if process.returncode != 0:
        detail = process.stderr.decode("utf-8", errors="replace").strip()
        raise ReleaseError(f"git archive {commit} failed in {repo}: {detail}")
    with tarfile.open(fileobj=io.BytesIO(process.stdout), mode="r:") as tar:
        tar.extractall(path=destination, filter="data")


def _read_project_name(source_dir: Path, fallback: str) -> str:
    pyproject = source_dir / "pyproject.toml"
    if not pyproject.is_file():
        return fallback
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    name = data.get("project", {}).get("name")
    return str(name) if isinstance(name, str) and name.strip() else fallback


def _chmod_tree_readonly(root: Path) -> None:
    """Remove write bits recursively (bottom-up), never following symlinks outside `root`."""
    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        directory = Path(dirpath)
        for name in (*filenames, *dirnames):
            entry = directory / name
            if entry.is_symlink():
                continue
            os.chmod(entry, os.lstat(entry).st_mode & ~_WRITE_BITS)
    if not root.is_symlink():
        os.chmod(root, os.lstat(root).st_mode & ~_WRITE_BITS)


def _rmtree_force(root: Path) -> None:
    """Restore owner write bits (skipping symlinks) and remove a read-only release tree."""
    if not root.exists() and not root.is_symlink():
        return
    if not root.is_symlink():
        os.chmod(root, os.lstat(root).st_mode | stat.S_IRWXU)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        directory = Path(dirpath)
        for dirname in dirnames:
            entry = directory / dirname
            if not entry.is_symlink():
                os.chmod(entry, os.lstat(entry).st_mode | stat.S_IRWXU)
        for filename in filenames:
            entry = directory / filename
            if not entry.is_symlink():
                os.chmod(entry, os.lstat(entry).st_mode | stat.S_IWUSR)
    shutil.rmtree(root)


def read_release_record(release_dir: Path) -> ReleaseRecord:
    """Read and validate `release.json` for an installed release directory."""
    if not _is_complete_release_dir(release_dir):
        raise ReleaseNotFoundError(f"Release not found or incomplete: {release_dir}")
    manifest_path = release_dir / _RELEASE_MANIFEST
    return ReleaseRecord.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def _build_release_venv(
    release_dir: Path,
    source_dir: Path,
    *,
    release_id: str,
    exact_python: str,
    platform_tag: str,
    source: ReleaseSource,
    agent_layer_executable: str,
) -> ReleaseRecord:
    if release_dir.exists():
        _rmtree_force(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)
    venv_dir = release_dir / "venv"
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv_dir)}
    env.pop("VIRTUAL_ENV", None)
    try:
        _run_command(
            [
                "uv",
                "sync",
                "--locked",
                "--no-dev",
                "--no-editable",
                "--link-mode",
                "copy",
                "--compile-bytecode",
                "--python",
                exact_python,
            ],
            error_context=f"uv sync failed for release {release_id}",
            cwd=source_dir,
            env=env,
            timeout=_BUILD_SYNC_TIMEOUT_SECONDS,
        )
        if not release_python(release_dir).is_file():
            raise ReleaseError(
                f"Built release {release_id} is missing {release_python(release_dir)}"
            )

        record = ReleaseRecord(
            release_id=release_id,
            builder_format=BUILDER_FORMAT,
            python_version=exact_python,
            platform=platform_tag,
            agent_layer_version=_detect_agent_layer_version(agent_layer_executable),
            sources=(source,),
            built_at=datetime.now(UTC).isoformat(),
        )
        _chmod_tree_readonly(venv_dir)
        atomic_write_text(
            release_dir / _RELEASE_MANIFEST,
            record.model_dump_json(indent=2),
            mode=_MANIFEST_READONLY_MODE,
        )
        os.chmod(release_dir, os.lstat(release_dir).st_mode & ~_WRITE_BITS)
        return record
    except BaseException:
        _rmtree_force(release_dir)
        raise


def build_release(
    state_dir: Path,
    *,
    repo: Path | None = None,
    ref: str = "HEAD",
    python_version: str | None = None,
    activate: bool = True,
    agent_layer_executable: str = DEFAULT_AGENT_LAYER_EXECUTABLE,
) -> ReleaseInfo:
    """Build an immutable pinned release from a Git commit via `git archive` + `uv sync`."""
    repo_root = Path(_git_stdout((repo or Path.cwd()).resolve(), "rev-parse", "--show-toplevel"))
    commit = _git_stdout(repo_root, "rev-parse", "--verify", f"{ref}^{{commit}}")
    tree_sha = _git_stdout(repo_root, "rev-parse", "--verify", f"{commit}^{{tree}}")
    exact_python = _resolve_exact_python(python_version)
    platform_tag = current_platform_tag()

    with tempfile.TemporaryDirectory(prefix="stew-release-src-") as temp_dir:
        source_dir = Path(temp_dir)
        _archive_commit(repo_root, commit, source_dir)
        source_name = _read_project_name(source_dir, repo_root.name)
        release_id = compute_release_id(
            python_version=exact_python,
            platform_tag=platform_tag,
            source_trees=[(source_name, tree_sha)],
        )
        source = ReleaseSource(
            name=source_name,
            repo=str(repo_root),
            commit=commit,
            tree_sha=tree_sha,
        )
        release_dir = release_dir_for(state_dir, release_id)
        with (
            gc_lock(state_dir, fcntl.LOCK_SH),
            flock(_lock_path(state_dir, f"build-{release_id}.lock"), fcntl.LOCK_EX),
        ):
            if _is_complete_release_dir(release_dir):
                record = read_release_record(release_dir)
            else:
                record = _build_release_venv(
                    release_dir,
                    source_dir,
                    release_id=release_id,
                    exact_python=exact_python,
                    platform_tag=platform_tag,
                    source=source,
                    agent_layer_executable=agent_layer_executable,
                )
            if activate:
                _set_current_release(state_dir, release_id)
            is_current = current_release_id(state_dir) == release_id
    return ReleaseInfo(**record.model_dump(), is_current=is_current)


def _iter_release_dirs(root: Path) -> Iterator[Path]:
    for entry in sorted(root.iterdir()):
        if entry.name == _CURRENT_SYMLINK or entry.name.startswith(".") or not entry.is_dir():
            continue
        yield entry


def list_releases(state_dir: Path) -> list[ReleaseInfo]:
    """List all complete releases under `<state_dir>/releases`."""
    root = releases_root(state_dir)
    if not root.is_dir():
        return []
    current = current_release_id(state_dir)
    items: list[ReleaseInfo] = []
    for entry in _iter_release_dirs(root):
        if not _is_complete_release_dir(entry):
            continue
        record = read_release_record(entry)
        items.append(ReleaseInfo(**record.model_dump(), is_current=record.release_id == current))
    items.sort(key=lambda item: (item.built_at, item.release_id), reverse=True)
    return items


def _collect_protected_releases(state_dir: Path) -> set[str]:
    current = current_release_id(state_dir)
    protected: set[str] = {current} if current is not None else set()
    for _job_dir, manifest in iter_manifests(state_dir):
        if manifest.ended_at is None:
            protected.add(manifest.release_id)
    return protected


def gc_releases(state_dir: Path) -> GcResult:
    """Delete unreferenced releases (not `current` and not pinned by any non-ended job)."""
    root = releases_root(state_dir)
    if not root.is_dir():
        return GcResult()
    with gc_lock(state_dir, fcntl.LOCK_EX):
        protected = _collect_protected_releases(state_dir)
        deleted: list[str] = []
        kept: list[str] = []
        for entry in _iter_release_dirs(root):
            if entry.name in protected:
                kept.append(entry.name)
            else:
                _rmtree_force(entry)
                deleted.append(entry.name)
        return GcResult(deleted=sorted(deleted), kept=sorted(kept))


def _parse_release_error(stderr: str, stdout: str, returncode: int) -> tuple[str | None, str]:
    raw = (stderr or stdout).strip()
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            error_type = parsed.get("error")
            message = parsed.get("message")
            if isinstance(error_type, str) and error_type.strip():
                detail = message if isinstance(message, str) and message.strip() else raw
                return error_type.strip(), detail
        return None, raw
    return None, f"exit code {returncode}"


def invoke_release(
    release_dir: Path,
    args: Sequence[str],
    *,
    agent_layer_executable: str | None = None,
    timeout: float | None = _RELEASE_COMMAND_TIMEOUT_SECONDS,
) -> Any:
    """Invoke a short pinned JSON CLI command (`inspect`, `workflows`, etc.) and parse stdout."""
    read_release_record(release_dir)
    python_executable = release_python(release_dir)
    env = dict(os.environ)
    env.pop("STEW_ENGINE_STATE_DIR", None)
    env.pop("PYTHONPATH", None)
    if agent_layer_executable is not None:
        env["STEW_ENGINE_AGENT_LAYER_EXECUTABLE"] = agent_layer_executable
    try:
        process = subprocess.run(
            [str(python_executable), "-P", "-m", "castle_steward_engine", *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        timeout_label = f"{timeout:.0f}s" if timeout is not None else "timeout"
        raise ReleaseCommandError(
            f"Release {release_dir.name} command {list(args)} timed out after {timeout_label}"
        ) from exc
    if process.returncode != 0:
        error_type, detail = _parse_release_error(
            process.stderr, process.stdout, process.returncode
        )
        raise ReleaseCommandError(
            f"Release {release_dir.name} command {list(args)} failed: {detail}",
            error_type=error_type,
        )
    try:
        return json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise ReleaseCommandError(
            f"Release {release_dir.name} returned non-JSON output for {list(args)}: {exc}"
        ) from exc
