"""Reproducible, unreferenced Git commits for review comparisons."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from castle_steward_engine.errors import ReviewLaunchError
from castle_steward_engine.sdk.waits import CommitDiff


def _git(repo: Path, *args: str, allow_one: bool = False) -> subprocess.CompletedProcess[bytes]:
    # Use fixed metadata so recreating a pruned commit also restores the viewer's marks.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "Steward"
        env[f"GIT_{role}_EMAIL"] = "review@localhost"
        env[f"GIT_{role}_DATE"] = "@0 +0000"
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, env=env, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReviewLaunchError(f"git {args[0]} failed in {repo}: {exc}") from exc
    if proc.returncode and not (allow_one and proc.returncode == 1):
        detail = proc.stderr.decode(errors="replace").strip()
        raise ReviewLaunchError(f"git {args[0]} failed in {repo}: {detail or proc.returncode}")
    return proc


def merge_review_base(repo: Path, reviewed: str, upstream: str) -> tuple[str, bool]:
    """Return the synthetic base and conflict flag without moving refs or touching the index."""
    # Exit 1 gives a usable tree containing conflict markers. With -z the first
    # field is the tree ID, even when the remaining records include arbitrary paths.
    merged = _git(
        repo,
        "merge-tree",
        "--write-tree",
        "--no-messages",
        "-z",
        "--",
        reviewed,
        upstream,
        allow_one=True,
    )
    tree = merged.stdout.partition(b"\0")[0].strip().decode("ascii")
    parents = ("-p", reviewed, "-p", upstream)
    commit = _git(repo, "commit-tree", "--no-gpg-sign", tree, *parents, "-m", "Since Last Review")
    return commit.stdout.strip().decode("ascii"), merged.returncode == 1


def ensure_review_base(diff: CommitDiff) -> None:
    """A stored wait may outlive Git's grace period for unreachable objects."""
    if not diff.base_parents:
        return
    probe = _git(
        diff.repo,
        "rev-parse",
        "--verify",
        "--quiet",
        "--end-of-options",
        f"{diff.base}^{{commit}}",
        allow_one=True,
    )
    if probe.returncode:
        restored, _ = merge_review_base(diff.repo, *diff.base_parents)
        if restored != diff.base:
            raise ReviewLaunchError(
                f"Could not reproduce review base {diff.base} in {diff.repo} (got {restored})"
            )
