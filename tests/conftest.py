"""Shared Git environment isolation and repository helpers for workflow tests."""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import threading
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from email.message import Message
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from pydantic import BaseModel, ConfigDict, Field

import castle_steward_engine  # noqa: F401 — set LANGGRAPH_STRICT_MSGPACK before langgraph loads
from castle_steward_engine import (
    AgentLayerEntry,
    AgentLayerInspect,
    AgentLayerUserConfig,
    AgentPricing,
    AgentSpec,
    AppendList,
    AvailableAgent,
    Role,
)
from castle_steward_engine.db import utc_now
from castle_steward_engine.store import JobRecord, Store

priced_agent = partial(
    AvailableAgent,
    session_mcp=True,
    pricing=AgentPricing(kind="provider_reported", provider_reported=True),
)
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
def isolate_xdg_homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent of personal engine data and policies."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("STEW_ENGINE_CODING_POLICY_FILE", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))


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


def add_job(store: Store, job_id: UUID | None = None, **fields: Any) -> UUID:
    """Create a queued job row without a registered workflow."""
    now = utc_now()
    row = {"workflow": "demo", "group_name": "grp", "input_json": "{}", **fields}
    job = JobRecord(job_id=job_id or uuid4(), created_at=now, updated_at=now, **row)
    store.create_jobs([job])
    return job.job_id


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
    tmp_path: Path, name: str = "repo", *, branch: str = "feat/task", **repo_kwargs: Any
) -> Path:
    """Create a primary repo on `main` plus a linked feature worktree at `tmp_path / name`."""
    main_repo = init_repo(tmp_path, f"{name}-main", checkout_branch=None, **repo_kwargs)
    wt = tmp_path / name
    git(main_repo, "worktree", "add", "-b", branch, str(wt), "main")
    return wt


def init_repo_with_origin(
    tmp_path: Path, name: str = "repo", *, default_branch: str = "main"
) -> tuple[Path, Path]:
    """Create a primary repo on `default_branch` backed by a local bare `origin` remote."""
    origin = tmp_path / f"{name}-origin.git"
    origin.mkdir()
    git(origin, "init", "--bare", "-b", default_branch)
    repo = init_repo(tmp_path, name, default_branch=default_branch, checkout_branch=None)
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-u", "origin", default_branch)
    git(repo, "remote", "set-head", "origin", default_branch)
    return repo, origin


def commit(repo: Path, filename: str, content: str, msg: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    git(repo, "add", filename)
    git(repo, "commit", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


def make_test_wheel(dest: Path, ver: str, *, meta: bool = True) -> Path:
    """Write a minimal valid wheel zip for local installer/updater tests."""
    path = dest / f"castle_steward_engine-{ver}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            f"castle_steward_engine-{ver}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: castle-steward-engine\nVersion: {ver}\n",
        )
        if meta:
            zf.writestr("castle_steward_engine/_install_meta/requirements.txt", "pydantic==2.14\n")
            zf.writestr("castle_steward_engine/_install_meta/python-version.txt", "3.15.2\n")
    return path


def write_app_key(path: Path) -> rsa.RSAPublicKey:
    """Write an owner-only GitHub App private key and return its public key."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path.touch(mode=0o600)
    path.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    return key.public_key()


class LocalReleaseServer:
    """Loopback GitHub API: App tokens, releases with ETag 304, browser and API assets."""

    latest = "/repos/acme/plugin/releases/latest"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.etag = '"e0"'
        self.payload: dict[str, Any] = {}
        self.wheels: dict[str, bytes] = {}
        self.fail_next: dict[str, int | tuple[int, dict[str, str]]] = {}
        self.not_modified_count = 0
        self.requests: list[tuple[str, Message]] = []
        self.token_requests: list[dict[str, Any]] = []
        self.token_lifetime = timedelta(hours=1)
        self.token_prefix = "ghs_"
        outer = self

        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def _send_json(self, payload: object) -> None:
                body = json.dumps(payload).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, self.headers))
                outer.token_requests.append(body)
                expires_at = (datetime.now(UTC) + outer.token_lifetime).isoformat()
                token = f"{outer.token_prefix}{len(outer.token_requests)}"
                self.send_response(201)
                self._send_json({"token": token, "expires_at": expires_at})

            def do_GET(self) -> None:
                with outer._lock:
                    etag, payload = outer.etag, outer.payload
                    whl = outer.wheels.get(self.path.rpartition("/")[2])
                    outer.requests.append((self.path, self.headers))
                    failure = outer.fail_next.pop(self.path, None)
                if failure is not None:
                    status, headers = (failure, {}) if isinstance(failure, int) else failure
                    self.send_response(status)
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    return
                if self.path == "/repos/acme/plugin/installation":
                    self.send_response(200)
                    self._send_json({"id": 7})
                    return
                if self.path in ("/releases/latest", outer.latest):
                    if self.headers.get("If-None-Match") == etag:
                        with outer._lock:
                            outer.not_modified_count += 1
                        self.send_response(304)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("ETag", etag)
                    self._send_json(payload)
                    return
                if self.path.startswith(("/wheels/", "/assets/")) and whl is not None:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(whl)))
                    self.end_headers()
                    self.wfile.write(whl)
                    return
                self.send_response(404)
                self.end_headers()

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.base_url = f"http://127.0.0.1:{self._srv.server_port}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def publish(self, ver: str, whl: Path, sha256: str, *, etag: str | None = None) -> None:
        with self._lock:
            self.wheels[whl.name] = whl.read_bytes()
            self.etag = etag or f'"v{ver}"'
            self.payload = {
                "tag_name": f"v{ver}",
                "assets": [
                    {
                        "name": whl.name,
                        "url": f"{self.base_url}/assets/{whl.name}",
                        "browser_download_url": f"{self.base_url}/wheels/{whl.name}",
                        "digest": f"sha256:{sha256}",
                    }
                ],
            }

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def fake_inspect(*project_skills: str) -> AgentLayerInspect:
    """Active user defaults plus any project skills needed by the test."""
    return AgentLayerInspect(
        schema_version=1,
        user_config=AgentLayerUserConfig(path="/test/config.toml", status="active"),
        instructions=tuple(
            AgentLayerEntry(name=name, scope="user", source="imported", status="active")
            for name in ("rules.md", "rules-personal.md")
        ),
        skills=(
            AgentLayerEntry(name="playwright", scope="user", source="imported", status="active"),
            *(
                AgentLayerEntry(name=name, scope="project", source="local", status="active")
                for name in project_skills
            ),
        ),
    )
