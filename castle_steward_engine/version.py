"""Installed engine version, schema epoch, and versioned install layout helpers."""

from __future__ import annotations

import importlib.metadata
import os
import re
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from castle_steward_engine.errors import EngineError

PACKAGE_NAME = "castle-steward-engine"

# Bump ONLY when an Alembic migration drops/renames a table or column, adds a NOT NULL column
# without a SQL server_default, performs an Alembic batch table rewrite, or removes/renames/adds
# a required field on a stored JSON payload. Adding a new `Wait` or `RunEvent` union variant also
# breaks older-version deserialization on rollback unless `SCHEMA_EPOCH` is bumped.
SCHEMA_EPOCH: int = 1

_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")


class VersionInfo(BaseModel):
    """Structured JSON payload printed by `stew-engine version`."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    version: str
    schema_epoch: int
    install_root: str | None = None
    extra_wheel_pinning: bool = False


def engine_version() -> str:
    """Return the installed `castle-steward-engine` distribution version."""
    return importlib.metadata.version(PACKAGE_NAME)


def versioned_install_root(prefix: Path | None = None) -> Path | None:
    """Return `<install_dir>` iff `prefix` matches `<install_dir>/versions/<ver>/venv`."""
    venv = Path(prefix if prefix is not None else sys.prefix).resolve()
    ver_dir = venv.parent
    if venv.name != "venv" or ver_dir.parent.name != "versions" or ver_dir.name.startswith("."):
        return None
    return ver_dir.parent.parent


def installed_version() -> str | None:
    """Return the installed environment ID when running from a versioned venv, else None."""
    venv = Path(sys.prefix).resolve()
    return venv.parent.name if versioned_install_root(venv) is not None else None


def validate_version(version: str) -> None:
    """Reject versions that are unsafe as install directory names."""
    if not _VERSION_RE.fullmatch(version):
        raise EngineError(f"Invalid engine version {version!r}")


def version_dir(install_dir: Path, version: str) -> Path:
    """Return `<install_dir>/versions/<version>` after validating `version`."""
    validate_version(version)
    return install_dir / "versions" / version


def version_python(install_dir: Path, version: str) -> Path:
    """Return `<install_dir>/versions/<version>/venv/bin/python`."""
    return version_dir(install_dir, version) / "venv" / "bin" / "python"


def default_install_dir() -> Path:
    """Return default versioned install root (~/.local/share/castle-steward-engine)."""
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / PACKAGE_NAME
