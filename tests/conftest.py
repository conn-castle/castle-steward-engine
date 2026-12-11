"""Shared Git environment isolation and repository helpers for workflow tests."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, Field

import castle_steward_engine  # noqa: F401 — set LANGGRAPH_STRICT_MSGPACK before langgraph loads
from castle_steward_engine import AgentSpec, AppendList, Role

SPEC = AgentSpec(agent="codex", model="gpt-test")


class DemoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    items: list[str] = Field(default_factory=lambda: ["a", "b"])
    loops: int = 1


class StepChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    go: bool
    note: str


class WorkItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    label: str


class WorkResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    value: str


class FinalReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    summary: str


class DemoState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: DemoInput
    iteration: int = 0
    note: str = ""
    results: AppendList[str] = Field(default_factory=list)
    approved: bool = False
    summary: str = ""


LEAD = Role(
    name="lead",
    tools={"submit_choice": StepChoice, "submit_report": FinalReport},
    can_ask_human=True,
)
WORKER = Role(name="worker", tools={"submit_work": WorkResult}, can_ask_human=True)


@pytest.fixture(autouse=True)
def fail_on_unregistered_msgpack_serde() -> Iterator[None]:
    from langgraph.checkpoint.serde.event_hooks import SerdeEvent, register_serde_event_listener

    events: list[SerdeEvent] = []
    unregister = register_serde_event_listener(events.append)
    try:
        yield
    finally:
        unregister()
    bad = [e for e in events if e["kind"] in ("msgpack_blocked", "msgpack_unregistered_allowed")]
    assert not bad, f"Unexpected msgpack serde event(s): {bad}"


@pytest.fixture
def isolate_git_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(("GIT_", "STEW_ENGINE_CODING_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Test User")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "test@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Test User")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "test@example.com")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def init_repo(
    tmp_path: Path,
    name: str = "repo",
    *,
    gitignore_path: str | None = ".gitignore",
    gitignore: str = "/.agent-layer/\n",
    default_branch: str = "main",
    checkout_branch: str | None = "feat/task",
) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    git(repo, "init", "-b", default_branch)
    (repo / "README.md").write_text("init\n", encoding="utf-8")
    files = ["README.md"]
    if gitignore_path is not None:
        gi = repo / gitignore_path
        gi.parent.mkdir(parents=True, exist_ok=True)
        gi.write_text(gitignore, encoding="utf-8")
        files.append(gitignore_path)
    git(repo, "add", *files)
    git(repo, "commit", "-m", "initial")
    if checkout_branch is not None:
        git(repo, "checkout", "-b", checkout_branch)
    return repo


def init_worktree(
    tmp_path: Path,
    name: str = "repo",
    *,
    gitignore_path: str | None = ".gitignore",
    gitignore: str = "/.agent-layer/\n",
    branch: str = "feat/task",
) -> Path:
    """Create a primary repo on `main` plus a linked feature worktree at `tmp_path / name`."""
    main_repo = init_repo(
        tmp_path,
        f"{name}-main",
        gitignore_path=gitignore_path,
        gitignore=gitignore,
        checkout_branch=None,
    )
    wt = tmp_path / name
    git(main_repo, "worktree", "add", "-b", branch, str(wt), "main")
    return wt


def init_repo_with_origin(
    tmp_path: Path,
    name: str = "repo",
    *,
    default_branch: str = "main",
    gitignore_path: str | None = ".gitignore",
    gitignore: str = "/.agent-layer/\n",
) -> tuple[Path, Path]:
    """Create a primary repo on `default_branch` backed by a local bare `origin` remote."""
    origin = tmp_path / f"{name}-origin.git"
    origin.mkdir()
    git(origin, "init", "--bare", "-b", default_branch)
    repo = init_repo(
        tmp_path,
        name,
        gitignore_path=gitignore_path,
        gitignore=gitignore,
        default_branch=default_branch,
        checkout_branch=None,
    )
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-u", "origin", default_branch)
    git(repo, "remote", "set-head", "origin", default_branch)
    return repo, origin


def commit(repo: Path, filename: str, content: str, msg: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    git(repo, "add", filename)
    git(repo, "commit", "-m", msg)
    return git(repo, "rev-parse", "HEAD")
