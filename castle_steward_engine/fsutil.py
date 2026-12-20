"""Small filesystem primitives: atomic UTF-8 writes and lock file mode."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Restrict lock files to owner read/write so sibling users cannot lock or overwrite them.
LOCK_FILE_MODE = 0o600


def _fsync_directory(directory: Path) -> None:
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    """Atomically write `data` to `path` via a sibling temp file and directory fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temp_name, mode)
        os.replace(temp_name, path)
        _fsync_directory(path.parent)
    except BaseException:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


def atomic_write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    """Atomically write UTF-8 text to `path` via a sibling temp file and directory fsync."""
    atomic_write_bytes(path, text.encode("utf-8"), mode=mode)
