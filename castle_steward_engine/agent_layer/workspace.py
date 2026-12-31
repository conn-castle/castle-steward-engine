"""Agent Layer checkout, lock, sign-in, and quota-warning helpers."""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from threading import Lock
from typing import Final, Literal

from castle_steward_engine.fsutil import hold_flock
from castle_steward_engine.sdk.events import JobWarningEvent
from castle_steward_engine.sdk.job import ExecutionControl
from castle_steward_engine.sdk.providers import QuotaSnapshot

logger = logging.getLogger(__name__)

AGENT_LAYER_DIR: Final = ".agent-layer"
_LOCK_SECONDS = 30.0  # Agent Layer's writers wait this long for `sync.lock`.
SIGN_IN_STATUSES = ("credentials_unavailable", "login_expired")


def primary_checkout(workdir: Path) -> Path:
    """Return the primary checkout root for a linked Git worktree, else `workdir` unchanged."""
    # These two variables would make Git list a different repository than the one at `workdir`.
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_COMMON_DIR")}
    try:
        proc = subprocess.run(
            ["git", "-C", str(workdir), "worktree", "list", "--porcelain", "-z"],
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError) as exc:
        logger.warning("Cannot resolve primary checkout for %s: %s", workdir, exc)
        return workdir
    if proc.returncode != 0:  # Not a Git repository, or the directory is gone.
        return workdir
    # Git always lists the main worktree first.
    main, *linked = (record.split("\0") for record in proc.stdout.split("\0\0") if record)
    primary = Path(main[0].removeprefix("worktree "))
    current = workdir.resolve()
    in_linked_worktree = any(
        current.is_relative_to(Path(fields[0].removeprefix("worktree ")).resolve())
        for fields in linked
    )
    # With --separate-git-dir Git lists the metadata directory, which has no `.git`.
    is_checkout = "bare" not in main and (primary / ".git").exists()
    return primary if in_linked_worktree and is_checkout else workdir


def sign_in_guidance(agent: str, checkout: Path | None) -> str:
    where = f"in {checkout}" if checkout is not None else "in this repository"
    return f"run `al {agent}` {where} to sign in"


@contextlib.contextmanager
def agent_layer_lock(
    workdir: Path, check_stop: Callable[[], None], *, inspect: bool = False
) -> Iterator[None]:
    """Queue syncs here so jobs can stop before `al sync` starts its own wait."""
    config = primary_checkout(workdir) / AGENT_LAYER_DIR
    with contextlib.ExitStack() as locks:
        # If locking fails, run `al` anyway: it uses the same files and reports any problem.
        with contextlib.suppress(OSError):
            locks.enter_context(hold_flock(config, check_stop, shared=inspect))
            if inspect:
                # `al inspect` never waits. Exclude other writers such as `al dispatch`.
                lock = hold_flock(
                    config / "sync.lock",
                    check_stop,
                    shared=True,
                    timeout=_LOCK_SECONDS,
                )
                locks.enter_context(lock)
        yield


type QuotaWarningState = (
    tuple[Literal["unavailable"], str, str | None] | tuple[Literal["blocked", "ok"]]
)


def _seed_states(history: Iterable[JobWarningEvent]) -> dict[str, QuotaWarningState]:
    """Rebuild each provider's state from its latest recorded warning."""
    states: dict[str, QuotaWarningState] = {}
    for warning in history:
        if warning.provider is None:
            continue
        if warning.code == "quota_blocked":
            states[warning.provider] = ("blocked",)
        elif warning.code == "quota_unavailable":
            status, reason = warning.details.get("status"), warning.details.get("reason")
            if isinstance(status, str) and (reason is None or isinstance(reason, str)):
                states[warning.provider] = ("unavailable", status, reason)
    return states


class QuotaWarnings:
    """Warn once per provider quota change across one job's parallel nodes."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._states: dict[str, QuotaWarningState] | None = None

    def emit(
        self,
        snapshot: QuotaSnapshot,
        control: ExecutionControl,
        workdir: Path | None,
        history: Iterable[JobWarningEvent],
    ) -> None:
        """Warn about changed readings, reading `history` only on the first call."""
        needs_sign_in = any(r.status in SIGN_IN_STATUSES for r in snapshot.by_agent.values())
        # Run Git before taking the lock so parallel nodes do not wait on it.
        sign_in_dir = primary_checkout(workdir) if workdir and needs_sign_in else workdir
        with self._lock:
            if self._states is None:
                self._states = _seed_states(history)
            for agent, reading in sorted(snapshot.by_agent.items()):
                state: QuotaWarningState
                if reading.status is not None and reading.status != "ok":
                    state = ("unavailable", reading.status, reading.reason)
                else:
                    state = ("blocked",) if reading.blocked else ("ok",)
                if self._states.get(agent) == state:
                    continue

                if state[0] == "unavailable":
                    _, status, reason = state
                    reason_suffix = f" ({reason})" if reason else ""
                    hint = (
                        f" — {sign_in_guidance(agent, sign_in_dir)}"
                        if status in SIGN_IN_STATUSES
                        else ""
                    )
                    control.warn(
                        code="quota_unavailable",
                        message=f"{agent} quota {status}{reason_suffix}{hint}",
                        provider=agent,
                        details={
                            "status": status,
                            **({"reason": reason} if reason else {}),
                            **({"workdir": str(workdir)} if workdir is not None else {}),
                        },
                    )
                elif state[0] == "blocked":
                    control.warn(
                        code="quota_blocked",
                        message=(
                            f"{agent} subscription quota reports blocked "
                            "(model-specific overrides may still be eligible)"
                        ),
                        provider=agent,
                        details={"blocked": True},
                    )
                self._states[agent] = state
