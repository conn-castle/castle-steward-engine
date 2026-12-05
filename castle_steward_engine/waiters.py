"""Instance-scoped lifecycle tracking for local `al dispatch wait` subprocesses."""

from __future__ import annotations

import contextlib
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path

from castle_steward_engine.errors import WaitDetachedError

# Grace period after SIGTERM before escalating to SIGKILL on local wait subprocesses.
_TERMINATE_GRACE_SECONDS = 1.0


class WaiterGroup:
    """Tracks live local wait subprocesses so `detach()` stops only waiters, never workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detaching = False
        self._active: set[subprocess.Popen[str]] = set()

    @property
    def is_detaching(self) -> bool:
        """True once `detach()` has been called on this waiter group."""
        with self._lock:
            return self._detaching

    def run_waiter(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path,
        label: str,
    ) -> tuple[int, str, str]:
        """Run a tracked wait subprocess in its own session; raise `WaitDetachedError` on detach."""
        with self._lock:
            if self._detaching:
                raise WaitDetachedError(f"Detached while waiting for {label}")
            process = subprocess.Popen(
                list(cmd),
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            self._active.add(process)
        try:
            stdout, stderr = process.communicate()
        finally:
            with self._lock:
                self._active.discard(process)
        if self.is_detaching:
            raise WaitDetachedError(f"Detached while waiting for {label}")
        return process.returncode, stdout, stderr

    def detach(self) -> None:
        """Mark detaching and terminate only tracked local wait subprocesses."""
        with self._lock:
            self._detaching = True
            processes = list(self._active)
        for process in processes:
            with contextlib.suppress(OSError):
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    process.kill()
                    process.wait()
            except OSError:
                pass
