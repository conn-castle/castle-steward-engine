"""Behavioral tests for immutable pinned releases, GC protection, and isolated job listing."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from castle_steward_engine import (
    Engine,
    JobDir,
    JobManifest,
    ReleaseCommandError,
    ReleaseNotFoundError,
)
from castle_steward_engine.cli import main as cli_main
from castle_steward_engine.jobs import list_jobs
from castle_steward_engine.releases import (
    build_release,
    compute_release_id,
    current_release_id,
    gc_releases,
    invoke_release,
    list_releases,
    release_dir_for,
)
from tests.conftest import commit as _commit
from tests.conftest import init_repo as _init_repo

# Matches the 12-hex-char SHA-256 prefix produced by `releases.compute_release_id`.
_RELEASE_ID_LENGTH = 12


def _install_fake_uv_bin(bin_dir: Path) -> None:
    """Install a tiny `uv` shim on PATH that creates a real venv-like python symlink."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "uv"
    shim.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['python', 'find']:\n"
        f"    print({sys.executable!r})\n"
        "    raise SystemExit(0)\n"
        "if args[:1] == ['sync']:\n"
        "    venv = Path(os.environ['UV_PROJECT_ENVIRONMENT'])\n"
        "    py = venv / 'bin' / 'python'\n"
        "    py.parent.mkdir(parents=True, exist_ok=True)\n"
        f"    py.write_text('#!/bin/sh\\nexec {sys.executable} \"$@\"\\n', encoding='utf-8')\n"
        "    py.chmod(0o755)\n"
        "    (venv / 'marker.txt').write_text('built', encoding='utf-8')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(f'unexpected uv args: {args}')\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)


def test_compute_release_id_determinism_and_sensitivity() -> None:
    base = compute_release_id(
        python_version="3.15.2",
        platform_tag="linux-x86_64",
        source_trees=[("engine", "aaa111"), ("coding", "bbb222")],
    )
    reordered = compute_release_id(
        python_version="3.15.2",
        platform_tag="linux-x86_64",
        source_trees=[("coding", "bbb222"), ("engine", "aaa111")],
    )
    assert len(base) == _RELEASE_ID_LENGTH and base == reordered
    assert base != compute_release_id(
        python_version="3.14.0",
        platform_tag="linux-x86_64",
        source_trees=[("engine", "aaa111"), ("coding", "bbb222")],
    )
    assert base != compute_release_id(
        python_version="3.15.2",
        platform_tag="darwin-arm64",
        source_trees=[("engine", "aaa111"), ("coding", "bbb222")],
    )
    assert base != compute_release_id(
        python_version="3.15.2",
        platform_tag="linux-x86_64",
        source_trees=[("engine", "ccc333"), ("coding", "bbb222")],
    )
    assert base != compute_release_id(
        python_version="3.15.2",
        platform_tag="linux-x86_64",
        source_trees=[("engine", "aaa111"), ("coding", "bbb222")],
        builder_format=2,
    )
    with pytest.raises(ValueError, match="at least one"):
        compute_release_id(python_version="3.15.2", platform_tag="linux-x86_64", source_trees=[])


@pytest.mark.usefixtures("isolate_git_env")
def test_build_list_gc_protection_invoke_and_isolated_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bin_dir = tmp_path / "bin"
    _install_fake_uv_bin(bin_dir)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    repo = _init_repo(tmp_path, "engine-src")
    (repo / "pyproject.toml").write_text('[project]\nname = "castle-steward-engine"\n', "utf-8")
    _commit(repo, "pyproject.toml", '[project]\nname = "castle-steward-engine"\n', "v1")
    state_dir = tmp_path / "state"

    rel1 = build_release(state_dir, repo=repo)
    assert rel1.is_current and current_release_id(state_dir) == rel1.release_id
    rel1_dir = release_dir_for(state_dir, rel1.release_id)
    assert (os.lstat(rel1_dir).st_mode & stat.S_IWUSR) == 0
    assert (os.lstat(rel1_dir / "release.json").st_mode & stat.S_IWUSR) == 0

    _commit(repo, "README.md", "v2\n", "v2")
    rel2 = build_release(state_dir, repo=repo)
    _commit(repo, "README.md", "v3\n", "v3")
    rel3 = build_release(state_dir, repo=repo)
    assert current_release_id(state_dir) == rel3.release_id
    assert {item.release_id for item in list_releases(state_dir)} == {
        rel1.release_id,
        rel2.release_id,
        rel3.release_id,
    }

    # Pin an active job to rel1 (protected) and an ended job to rel2 (collectible).
    active_id = uuid4()
    active_dir = JobDir.for_job(state_dir, active_id)
    with Engine(state_dir=active_dir.root) as eng:
        started = eng.start(
            "code", {"task": "Pinned task", "checkout": str(repo)}, job_id=active_id
        )
    active_dir.write_manifest(
        JobManifest(
            job_id=active_id,
            workflow=started.workflow,
            release_id=rel1.release_id,
            group=started.group,
            title=started.title,
            created_at="2026-12-05T10:00:00+00:00",
        )
    )

    ended_id = uuid4()
    ended_dir = JobDir.for_job(state_dir, ended_id)
    ended_dir.write_manifest(
        JobManifest(
            job_id=ended_id,
            workflow="ship",
            release_id=rel2.release_id,
            group="other-repo",
            title="PR #9",
            created_at="2026-12-05T09:00:00+00:00",
            ended_at="2026-12-05T09:30:00+00:00",
        )
    )

    gc_result = gc_releases(state_dir)
    assert gc_result.deleted == [rel2.release_id]
    assert set(gc_result.kept) == {rel1.release_id, rel3.release_id}
    assert not release_dir_for(state_dir, rel2.release_id).exists()

    # invoke_release executes via venv/bin/python -P -m castle_steward_engine and keeps error_type.
    inspected = invoke_release(
        rel1_dir, ["--state-dir", str(active_dir.root), "inspect", str(active_id)]
    )
    assert inspected["job_id"] == str(active_id) and inspected["phase"] == "queued"
    with pytest.raises(ReleaseCommandError) as exc_info:
        invoke_release(
            rel1_dir,
            [
                "--state-dir",
                str(active_dir.root),
                "inspect",
                "00000000-0000-0000-0000-000000000000",
            ],
        )
    assert exc_info.value.error_type == "JobNotFoundError"
    with pytest.raises(ReleaseNotFoundError):
        invoke_release(release_dir_for(state_dir, "missing"), ["workflows"])

    # Isolated job listing inspects active jobs via their pinned release and filters cleanly.
    summaries = list_jobs(state_dir)
    by_id = {item.job_id: item for item in summaries}
    assert by_id[active_id].phase == "queued" and by_id[active_id].inspect_error is None
    assert by_id[ended_id].phase == "ended" and by_id[ended_id].inspect_error is None
    assert [item.job_id for item in list_jobs(state_dir, group=started.group)] == [active_id]
    assert [item.job_id for item in list_jobs(state_dir, phase="ended")] == [ended_id]
    with pytest.raises(ValueError, match="Unknown job phase filter"):
        list_jobs(state_dir, phase="bogus")  # type: ignore[arg-type]

    assert cli_main(["--state-dir", str(state_dir), "release", "list"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
    assert cli_main(["--state-dir", str(state_dir), "jobs", "--workflow", "code"]) == 0
    cli_jobs = json.loads(capsys.readouterr().out)
    assert [entry["job_id"] for entry in cli_jobs] == [str(active_id)]
    with pytest.raises(SystemExit) as invalid_phase:
        cli_main(["--state-dir", str(state_dir), "jobs", "--phase", "bogus"])
    assert invalid_phase.value.code == 2
