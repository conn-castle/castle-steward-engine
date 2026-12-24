"""Local versioned `uv` wheel installer, atomic symlink switcher, and POSIX launcher."""

from __future__ import annotations

import fcntl
import hashlib
import os
import secrets
import shutil
import signal
import subprocess
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from email.parser import Parser
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from pydantic import ValidationError

from castle_steward_engine.errors import EngineError
from castle_steward_engine.fsutil import LOCK_FILE_MODE, atomic_write_bytes, atomic_write_text
from castle_steward_engine.version import (
    PACKAGE_NAME,
    VersionInfo,
    validate_version,
    version_dir,
    version_python,
)

_INSTALL_TIMEOUT_SECONDS = 1800.0
_CHECK_TIMEOUT_SECONDS = 300.0
_REQUIREMENTS_MEMBER = "castle_steward_engine/_install_meta/requirements.txt"
_PYTHON_VERSION_MEMBER = "castle_steward_engine/_install_meta/python-version.txt"
_ENV_SEP = "+extra+"
_ENGINE_WHEEL_DIR = "engine-wheel"
_EXTRA_WHEEL_DIR = "extra-wheel"


def _run_cmd(step: str, cmd: list[str], *, timeout: float = _CHECK_TIMEOUT_SECONDS) -> str:
    try:
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
        ) as proc:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except BaseException:
                # Stop build backends too before the caller removes the staging directory.
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                raise
    except subprocess.TimeoutExpired as exc:
        raise EngineError(f"{step} timed out after {timeout:g} seconds") from exc
    except OSError as exc:
        raise EngineError(f"Failed to execute {cmd[0]!r} for {step}: {exc}") from exc
    if proc.returncode != 0:
        detail = stderr.strip() or stdout.strip() or f"exit code {proc.returncode}"
        raise EngineError(f"{step} failed: {detail}")
    return stdout


def _inspect_wheel(wheel_path: Path) -> tuple[str, str, bytes]:
    if not wheel_path.is_file():
        raise EngineError(f"Wheel not found: {wheel_path}")
    try:
        with zipfile.ZipFile(wheel_path) as zf:
            metadata_members = [
                name
                for name in zf.namelist()
                if len(PurePosixPath(name).parts) == 2
                and PurePosixPath(name).parts[0].endswith(".dist-info")
                and PurePosixPath(name).parts[1] == "METADATA"
            ]
            if len(metadata_members) != 1:
                raise EngineError(
                    f"Wheel {wheel_path.name} must contain exactly one .dist-info/METADATA entry"
                )
            meta = Parser().parsestr(zf.read(metadata_members[0]).decode("utf-8"))
            version = (meta.get("Version") or "").strip()
            validate_version(version)
            if _ENV_SEP in version:
                raise EngineError(f"Engine wheel version {version!r} cannot contain {_ENV_SEP!r}")
            try:
                requirements_bytes = zf.read(_REQUIREMENTS_MEMBER)
                python_version = zf.read(_PYTHON_VERSION_MEMBER).decode("utf-8").strip()
            except KeyError as exc:
                raise EngineError(
                    f"Wheel {wheel_path.name} is missing bundled {PACKAGE_NAME} install metadata "
                    f"({exc}); build wheels with 'make wheel'"
                ) from exc
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise EngineError(f"Failed to read wheel {wheel_path}: {exc}") from exc

    if not requirements_bytes.strip() or not python_version:
        raise EngineError(f"Wheel {wheel_path.name} contains empty bundled install metadata")
    return version, python_version, requirements_bytes


class ExtraWheel(NamedTuple):
    """Loaded optional extra wheel bytes and content fingerprint."""

    name: str
    data: bytes
    fingerprint: str


def split_env_id(env_id: str) -> tuple[str, str | None]:
    """Split an environment ID into `(engine_version, extra_fingerprint)`."""
    engine_ver, sep, fp = env_id.rpartition(_ENV_SEP)
    return (engine_ver, fp) if sep and engine_ver and fp else (env_id, None)


def _format_env_id(engine_ver: str, fp: str | None) -> str:
    return f"{engine_ver}{_ENV_SEP}{fp}" if fp else engine_ver


def env_id_for_release(engine_ver: str, running_version: str) -> str:
    """Return the target environment ID for `engine_ver` matching `running_version`'s extra."""
    return _format_env_id(engine_ver, split_env_id(running_version)[1])


def _read_extra_wheel(path: Path) -> ExtraWheel:
    resolved = path.expanduser().resolve()
    if not resolved.is_file() or resolved.suffix != ".whl":
        raise EngineError(f"Extra wheel not found or not a .whl file: {path}")
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        raise EngineError(f"Failed to read extra wheel {path}: {exc}") from exc
    return ExtraWheel(resolved.name, data, hashlib.sha256(data).hexdigest()[:12])


def _cached_wheel(install_dir: Path, version: str, subdir: str) -> Path | None:
    wheel_dir = version_dir(install_dir, version) / subdir
    wheels = sorted(wheel_dir.glob("*.whl")) if wheel_dir.is_dir() else []
    if len(wheels) > 1:
        raise EngineError(f"Expected at most one wheel in {wheel_dir}, found {len(wheels)}")
    return wheels[0] if wheels and wheels[0].is_file() else None


def stored_extra_wheel(install_dir: Path, version: str) -> ExtraWheel | None:
    """Load and verify the cached extra wheel for `versions/<version>`, if active."""
    if not (fp := split_env_id(version)[1]):
        return None
    wheel = _cached_wheel(install_dir.resolve(), version, _EXTRA_WHEEL_DIR)
    if wheel is None:
        raise EngineError(
            f"Stored extra wheel for {version!r} is missing; "
            "pass --extra-wheel <path> or --clear-extra-wheel"
        )
    extra = _read_extra_wheel(wheel)
    if extra.fingerprint != fp:
        raise EngineError(
            f"Stored extra wheel for {version!r} was modified; "
            "pass --extra-wheel <path> or --clear-extra-wheel"
        )
    return extra


def _read_venv_version_info(venv_python: Path) -> VersionInfo:
    stdout = _run_cmd(
        "Engine version check", [str(venv_python), "-P", "-m", "castle_steward_engine", "version"]
    )
    try:
        return VersionInfo.model_validate_json(stdout)
    except ValidationError as exc:
        raise EngineError(f"Staged venv returned invalid version JSON: {exc}") from exc


def _smoke_check_venv(
    venv_python: Path, expected_version: str, *, has_extra: bool, uv_executable: str
) -> None:
    _run_cmd("Dependency check", [uv_executable, "pip", "check", "--python", str(venv_python)])
    _run_cmd(
        "Engine import and UI check",
        [
            str(venv_python),
            "-P",
            "-c",
            "import castle_steward_engine.serve; "
            "from importlib import resources; "
            "assert resources.files('castle_steward_engine').joinpath('ui/index.html').is_file()",
        ],
    )
    info = _read_venv_version_info(venv_python)
    if info.version != expected_version:
        raise EngineError(
            f"Staged venv reported version {info.version!r}, expected {expected_version!r}"
        )
    if has_extra and not info.extra_wheel_pinning:
        raise EngineError(
            f"Engine wheel {expected_version!r} does not support extra-wheel "
            "environment pinning; pass --clear-extra-wheel to install without an extra wheel"
        )
    _run_cmd(
        "Workflow discovery", [str(venv_python), "-I", "-m", "castle_steward_engine", "workflows"]
    )


def installed_schema_epoch(install_dir: Path, version: str) -> int:
    """Read `schema_epoch` from `<install_dir>/versions/<version>` via `version` JSON."""
    python_path = version_python(install_dir.resolve(), version)
    if not python_path.is_file():
        raise EngineError(f"Installed version {version!r} not found at {python_path}")
    return _read_venv_version_info(python_path).schema_epoch


def _repair_cached_wheels(
    resolved_dir: Path,
    env_id: str,
    resolved_wheel: Path,
    extra_wheel: ExtraWheel | None,
) -> None:
    target_dir = version_dir(resolved_dir, env_id)
    if _cached_wheel(resolved_dir, env_id, _ENGINE_WHEEL_DIR) is None:
        atomic_write_bytes(
            target_dir / _ENGINE_WHEEL_DIR / resolved_wheel.name,
            resolved_wheel.read_bytes(),
            mode=0o644,
        )
    if extra_wheel is None:
        return
    cached_extra = _cached_wheel(resolved_dir, env_id, _EXTRA_WHEEL_DIR)
    if cached_extra is None:
        atomic_write_bytes(
            target_dir / _EXTRA_WHEEL_DIR / extra_wheel.name, extra_wheel.data, mode=0o644
        )
    elif _read_extra_wheel(cached_extra).fingerprint != extra_wheel.fingerprint:
        if cached_extra.name != extra_wheel.name:
            raise EngineError(
                f"Stored extra wheel {cached_extra} does not match {extra_wheel.name!r}"
            )
        atomic_write_bytes(cached_extra, extra_wheel.data, mode=0o644)


def install_wheel(
    install_dir: Path,
    *,
    wheel_path: Path,
    extra_wheel: ExtraWheel | None = None,
    uv_executable: str = "uv",
) -> tuple[str, bool]:
    """Install `wheel_path` (plus optional extra wheel) into `versions/<id>/` if missing."""
    resolved_dir = install_dir.resolve()
    resolved_wheel = wheel_path.expanduser().resolve()
    version, python_version, requirements_bytes = _inspect_wheel(resolved_wheel)
    env_id = _format_env_id(version, extra_wheel.fingerprint if extra_wheel is not None else None)
    if version_python(resolved_dir, env_id).is_file():
        _repair_cached_wheels(resolved_dir, env_id, resolved_wheel, extra_wheel)
        return env_id, False

    target_dir = version_dir(resolved_dir, env_id)
    versions_dir = target_dir.parent
    if target_dir.exists() or target_dir.is_symlink():
        raise EngineError(f"Version {env_id!r} is already installed at {target_dir}")

    versions_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = versions_dir / f".staging-{env_id}-{secrets.token_hex(6)}"
    staging_dir.mkdir(mode=0o755)
    try:
        engine_dir = staging_dir / _ENGINE_WHEEL_DIR
        engine_dir.mkdir(mode=0o755)
        staged_wheel = engine_dir / resolved_wheel.name
        shutil.copyfile(resolved_wheel, staged_wheel)
        venv_dir = staging_dir / "venv"
        venv_python = venv_dir / "bin" / "python"
        _run_cmd(
            "Virtual environment creation",
            [uv_executable, "venv", "--relocatable", "--python", python_version, str(venv_dir)],
            timeout=_INSTALL_TIMEOUT_SECONDS,
        )
        with tempfile.TemporaryDirectory(prefix="stew-engine-install-") as tmp_dir:
            req_path = Path(tmp_dir) / "requirements.txt"
            req_path.write_bytes(requirements_bytes)
            pip_install = [uv_executable, "pip", "install", "--python", str(venv_python)]
            _run_cmd(
                "Dependency installation",
                [*pip_install, "--require-hashes", "-r", str(req_path)],
                timeout=_INSTALL_TIMEOUT_SECONDS,
            )
            if extra_wheel is None:
                _run_cmd(
                    "Engine wheel installation",
                    [*pip_install, "--no-deps", str(staged_wheel)],
                    timeout=_INSTALL_TIMEOUT_SECONDS,
                )
            else:
                extra_dir = staging_dir / _EXTRA_WHEEL_DIR
                extra_dir.mkdir(mode=0o755)
                staged_extra = extra_dir / extra_wheel.name
                staged_extra.write_bytes(extra_wheel.data)
                _run_cmd(
                    "Engine and extra wheel installation",
                    [*pip_install, "-c", str(req_path), str(staged_wheel), str(staged_extra)],
                    timeout=_INSTALL_TIMEOUT_SECONDS,
                )
        _smoke_check_venv(
            venv_python, version, has_extra=extra_wheel is not None, uv_executable=uv_executable
        )
        if target_dir.exists() or target_dir.is_symlink():
            raise EngineError(f"Version {env_id!r} is already installed at {target_dir}")
        os.rename(staging_dir, target_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return env_id, True


def _atomic_symlink(link_path: Path, target: str) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.{secrets.token_hex(6)}.tmp"
    try:
        os.symlink(target, tmp_link)
        os.replace(tmp_link, link_path)
    except BaseException:
        with suppress(OSError):
            tmp_link.unlink()
        raise


def read_link_version(install_dir: Path, link_name: str) -> str | None:
    """Return the installed version directory name targeted by `install_dir / link_name`."""
    resolved_dir = install_dir.resolve()
    link_path = resolved_dir / link_name
    if not link_path.is_symlink():
        return None
    resolved = link_path.resolve()
    versions_dir = (resolved_dir / "versions").resolve()
    if resolved.parent != versions_dir or not resolved.is_dir():
        return None
    return resolved.name


@contextmanager
def _install_lock(install_dir: Path) -> Iterator[None]:
    install_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(install_dir / ".install.lock", os.O_CREAT | os.O_RDWR, LOCK_FILE_MODE)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _activate_locked(resolved_dir: Path, version: str) -> str | None:
    python_path = version_python(resolved_dir, version)
    if not python_path.is_file():
        raise EngineError(f"Installed version {version!r} not found at {python_path}")
    old_version = read_link_version(resolved_dir, "current")
    _atomic_symlink(resolved_dir / "current", f"versions/{version}")
    if old_version is not None and old_version != version:
        try:
            _atomic_symlink(resolved_dir / "previous", f"versions/{old_version}")
        except BaseException:
            with suppress(OSError):
                _atomic_symlink(resolved_dir / "current", f"versions/{old_version}")
            raise
    return old_version


def activate_version(
    install_dir: Path, version: str, *, expected_current: str | None = None
) -> str | None:
    """Atomically point `current` to `versions/<version>`, updating `previous` if changed."""
    resolved_dir = install_dir.resolve()
    with _install_lock(resolved_dir):
        if (
            expected_current is not None
            and read_link_version(resolved_dir, "current") != expected_current
        ):
            return None
        return _activate_locked(resolved_dir, version)


def ensure_installed(
    install_dir: Path,
    *,
    wheel_path: Path,
    extra_wheel: ExtraWheel | None = None,
    uv_executable: str = "uv",
) -> str:
    """Install `wheel_path` (plus optional extra wheel) under the install lock if missing."""
    resolved_dir = install_dir.resolve()
    with _install_lock(resolved_dir):
        version, _ = install_wheel(
            resolved_dir,
            wheel_path=wheel_path,
            extra_wheel=extra_wheel,
            uv_executable=uv_executable,
        )
        return version


def install_and_activate(
    install_dir: Path,
    *,
    wheel_path: Path | None = None,
    extra_wheel: Path | None = None,
    clear_extra_wheel: bool = False,
    uv_executable: str = "uv",
) -> tuple[str, str | None]:
    """Install `wheel_path` (or cached Engine wheel) with optional extra wheel and activate."""
    resolved_dir = install_dir.resolve()
    with _install_lock(resolved_dir):
        current = read_link_version(resolved_dir, "current")
        if wheel_path is None:
            wheel_path = (
                _cached_wheel(resolved_dir, current, _ENGINE_WHEEL_DIR)
                if current is not None
                else None
            )
            if wheel_path is None:
                raise EngineError("No cached engine wheel found; pass --wheel <path>")
        if clear_extra_wheel:
            loaded_extra: ExtraWheel | None = None
        elif extra_wheel is not None:
            loaded_extra = _read_extra_wheel(extra_wheel)
        else:
            loaded_extra = stored_extra_wheel(resolved_dir, current) if current else None

        version, installed = install_wheel(
            resolved_dir,
            wheel_path=wheel_path,
            extra_wheel=loaded_extra,
            uv_executable=uv_executable,
        )
        try:
            previous = _activate_locked(resolved_dir, version)
        except BaseException:
            if installed:
                shutil.rmtree(version_dir(resolved_dir, version), ignore_errors=True)
            raise
    return version, previous


def rollback_version(install_dir: Path) -> tuple[str, str | None]:
    """Atomically swap `current` and `previous` so rolling forward again needs no reinstall."""
    resolved_dir = install_dir.resolve()
    with _install_lock(resolved_dir):
        target_version = read_link_version(resolved_dir, "previous")
        if target_version is None:
            raise EngineError(f"No previous version symlink found in {resolved_dir}")
        if read_link_version(resolved_dir, "current") == target_version:
            raise EngineError(f"Current and previous both point to version {target_version!r}")
        previous = _activate_locked(resolved_dir, target_version)
        return target_version, previous


def prune_versions(install_dir: Path, keep: set[str]) -> list[str]:
    """Delete every `versions/<entry>` not in `keep` (or `current`/`previous`) under lock."""
    resolved_dir = install_dir.resolve()
    versions_dir = resolved_dir / "versions"
    removed: list[str] = []
    with _install_lock(resolved_dir):
        if not versions_dir.is_dir():
            return removed
        protected = set(keep)
        for link_name in ("current", "previous"):
            if (linked := read_link_version(resolved_dir, link_name)) is not None:
                protected.add(linked)
        for entry in sorted(versions_dir.iterdir(), key=lambda p: p.name):
            if entry.name in protected:
                continue
            if entry.is_symlink() or not entry.is_dir():
                entry.unlink()
            else:
                trash = (
                    entry
                    if entry.name.startswith(".trash-")
                    else versions_dir / f".trash-{secrets.token_hex(6)}"
                )
                if trash != entry:
                    os.rename(entry, trash)
                shutil.rmtree(trash)
            removed.append(entry.name)
    return removed


def install_launcher(bin_dir: Path | None = None) -> Path:
    """Atomically install the POSIX `stew-engine` launcher script with mode 0755."""
    target_dir = bin_dir if bin_dir is not None else Path.home() / ".local" / "bin"
    launcher_path = target_dir / "stew-engine"
    content = (
        resources.files("castle_steward_engine").joinpath("launcher.sh").read_text(encoding="utf-8")
    )
    atomic_write_text(launcher_path, content, mode=0o755)
    return launcher_path
