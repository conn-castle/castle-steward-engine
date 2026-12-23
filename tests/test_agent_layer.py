"""Tests for AgentLayer CLI contract and quota parsing."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from castle_steward_engine import (
    AgentLayer,
    AgentLayerError,
    AgentSpec,
    AvailableAgent,
    CostKind,
    NoProviderConversationError,
    QuotaReading,
    QuotaSnapshot,
    SandboxMode,
    TurnUsage,
    WaitDetachedError,
    resolve_agent,
)
from castle_steward_engine.agent_layer import (
    EXIT_QUOTA_NONE,
    EXIT_QUOTA_PARTIAL,
    resolve_turn_usage,
)
from castle_steward_engine.routing import is_usable
from tests.conftest import SPEC

QUOTA_NOW = "2026-11-27T12:00:00Z"
QUOTA_WEEK_START = "2026-11-24T00:00:00Z"  # 3.5 days (50%) elapsed at QUOTA_NOW
QUOTA_WEEK_RESET = "2026-12-01T00:00:00Z"
QUOTA_WEEK_SECONDS = 604800
QUOTA_SHORT_SECONDS = 18000
_WAITER_POLL_TIMEOUT_SECONDS = 5.0
_WAITER_POLL_INTERVAL_SECONDS = 0.01
_SLEEPING_WAITER_SECONDS = 30


def test_real_agent_layer_cli_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    responses: list[tuple[int, dict[str, Any]]] = [
        (
            0,
            {
                "agents": [
                    {
                        "agent": "codex",
                        "pricing": {
                            "kind": "estimated_api_equivalent",
                            "models": ["gpt-x"],
                            "currency": "USD",
                        },
                        "available": True,
                        "model": {"supported": True, "configured": "gpt-x"},
                        "reasoning_effort": {"supported": True, "configured": "high"},
                        "session_mcp_servers": {"supported": True},
                        "session_skills": {"supported": True},
                    },
                    {
                        "agent": "legacy",
                        "pricing": {"kind": "provider_reported", "provider_reported": True},
                        "available": True,
                        "model": {"supported": True, "configured": "   "},
                        "reasoning_effort": {"supported": False, "configured": ""},
                        "session_mcp_servers": {"supported": False},
                        "session_skills": {"supported": False},
                    },
                    {
                        "agent": "muse",
                        "available": True,
                        "session_mcp_servers": {"supported": True},
                        "pricing": {"kind": "unavailable", "reason": "  No rates  "},
                    },
                    {
                        "agent": "minimal",
                        "available": True,
                        "session_mcp_servers": {"supported": True},
                    },
                ]
            },
        ),
        (
            0,
            {
                "handle": "h1",
                "invocation_id": "inv1",
                "state": "reserved",
                "reservation_expires_at": "2026-11-26T00:00:00Z",
            },
        ),
        (82, {}),  # start already started -> inspect by invocation_id
        (0, {"handle": "h1", "invocation_id": "inv1", "state": "running"}),
        (0, {"handle": "h2", "invocation_id": "inv_s0", "state": "running"}),
        (0, {"handle": "h3", "invocation_id": "inv_s1", "state": "running"}),
        (0, {"handle": "h4", "invocation_id": "inv_iso", "state": "running"}),
        (1, {}),  # Agent Layer without --sandbox support rejects the launch
        (0, {"handle": "h1", "invocation_id": "inv2", "state": "reserved"}),
        (82, {}),  # continue already started -> inspect by reservation_id
        (0, {"handle": "h1", "invocation_id": "inv2", "state": "running"}),
        (
            0,
            {
                "handle": "h1",
                "invocation_id": "inv2",
                "state": "cancelled",
                "termination_confirmed": True,
            },
        ),
        (0, dict(handle="h", invocation_id="i", state="failed", failure_kind="auth_required")),
        (0, {"schema_version": 1, "results": []}),
        (0, {"handle": "h1", "invocation_id": "inv2"}),  # missing required `state`
        (0, {"content": "missing offsets"}),
    ]
    wait_responses: list[tuple[int, dict[str, Any]]] = [
        (
            0,
            {
                "handle": "h1",
                "invocation_id": "inv2",
                "state": "running",
                "condition_met": False,
                "last_activity_at": "2026-11-26T00:00:01Z",
            },
        ),
        (
            0,
            {
                "handle": "h1",
                "invocation_id": "inv2",
                "state": "completed",
                "result_path": "/tmp/result.json",
                "error": None,
                "termination_confirmed": True,
                "condition_met": True,
                "usage": {
                    "model": "claude-opus-4-6",
                    "input_tokens": 1200,
                    "cached_input_tokens": 0,
                    "output_tokens": 300,
                    "provider_cost_usd": 0.042,
                    "cost_usd": 0.042,
                    "cost_kind": "provider_reported",
                    "future_usage_field": "ignored",
                },
                "future_additive_field": {"nested": True},
            },
        ),
        (70, dict(handle="h1", invocation_id="inv3", state="failed", condition_met=True)),
    ]

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        rc, payload = responses.pop(0)
        return subprocess.CompletedProcess(cmd, rc, stdout=json.dumps(payload), stderr="")

    class _FakePopen:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            calls.append(list(cmd))
            self.returncode, payload = wait_responses.pop(0)
            self._stdout = json.dumps(payload)

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return self._stdout, ""

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    al = AgentLayer("al")
    opts = al.options(tmp_path).available_agents()
    assert opts["codex"].session_mcp is True and opts["legacy"].session_mcp is False
    assert [opts[k].session_skills for k in ("codex", "legacy", "minimal")] == [True, False, False]
    assert [opts[k].reasoning_effort_supported for k in ("codex", "legacy", "minimal")] == [
        True,
        False,
        None,
    ]
    assert opts["legacy"].default_model is None and opts["legacy"].default_reasoning_effort is None
    assert opts["legacy"].covers_model_pricing("any-alias")
    assert resolve_agent(AgentSpec(agent="codex"), opts).model == "gpt-x"
    assert opts["codex"].covers_model_pricing("openai/gpt-x")
    assert not opts["codex"].covers_model_pricing("openai/openai/gpt-x")
    assert not opts["codex"].covers_model_pricing("gpt-X")
    with pytest.raises(ValueError, match=r"al dispatch options.*minimal.*al upgrade"):
        resolve_agent(AgentSpec(agent="minimal", model="x"), opts)
    with pytest.raises(ValueError, match=r"muse/x.*unavailable: No rates.*choose a priced model"):
        resolve_agent(AgentSpec(agent="muse", model="x"), opts)
    res = al.reserve_start(tmp_path)
    assert res.handle == "h1" and res.invocation_id == "inv1" and res.state == "reserved"
    start_kw: dict[str, Any] = {
        "reservation_handle": "h1",
        "invocation_id": "inv1",
        "agent": SPEC,
        "prompt_file": tmp_path / "p.md",
        "mcp_config": tmp_path / "m.json",
        "role": "lead",
    }
    started = al.start(tmp_path, **start_kw)
    start_cmd = calls[-2]
    assert "--mcp-config" in start_cmd
    assert start_cmd[:4] == ["al", "-q", "dispatch", "start"]
    assert not {"--no-skills", "--allow-skill", "--sandbox"} & set(start_cmd)
    max_depth_idx = start_cmd.index("--max-depth")
    assert start_cmd[max_depth_idx : max_depth_idx + 2] == ["--max-depth", "2"]
    assert started.invocation_id == "inv1" and calls[-1][-2:] == ["inspect", "inv1"]
    for skills in ((), ("alpha", "beta")):
        al.start(tmp_path, **start_kw, allowed_skills=skills)
    assert "--no-skills" in calls[-2] and "--allow-skill" not in calls[-2]
    idx = calls[-1].index("--allow-skill")
    expected_flags = ["--allow-skill", "alpha", "--allow-skill", "beta"]
    assert "--no-skills" not in calls[-1] and calls[-1][idx : idx + 4] == expected_flags
    al.start(tmp_path, **start_kw, sandbox=SandboxMode.ISOLATED)
    assert calls[-1][-2:] == ["--sandbox", "isolated"]
    with pytest.raises(AgentLayerError):
        al.start(tmp_path, **start_kw, sandbox=SandboxMode.ISOLATED)
    cres = al.reserve_continue(tmp_path, "h1")
    cont = al.continue_session(
        tmp_path, handle="h1", reservation_id=cres.invocation_id, prompt_file=tmp_path / "p.md"
    )
    assert cont.invocation_id == "inv2" and calls[-1][-2:] == ["inspect", "inv2"]
    waited = al.wait(tmp_path, "inv2")
    assert waited.condition_met is True and waited.termination_confirmed is True
    assert waited.usage == TurnUsage(
        model="claude-opus-4-6",
        input_tokens=1200,
        cached_input_tokens=0,
        output_tokens=300,
        cost_usd=0.042,
        cost_kind=CostKind.PROVIDER_REPORTED,
    )
    cancelled = al.cancel(tmp_path, "inv2")
    assert cancelled.state == "cancelled" and cancelled.termination_confirmed is True
    assert cancelled.usage is None

    # Fallback model fills omitted wire model; malformed/unpaired payloads warn without crashing.
    fallback_usage, warn = resolve_turn_usage(
        {"input_tokens": 10, "output_tokens": 5, "thinking_tokens": 2},
        fallback_model="grok-4.7",
    )
    assert warn is None and fallback_usage == TurnUsage(
        model="grok-4.7", input_tokens=10, output_tokens=5
    )
    bad_usage, bad_warn = resolve_turn_usage(
        {"model": "grok-4.7", "input_tokens": 10, "cost_usd": 0.5, "cost_kind": "provider_reported"}
    )
    assert bad_usage is None and bad_warn is not None and "dropped cost_usd=0.5" in bad_warn
    unpaired, unpaired_warn = resolve_turn_usage(
        {"model": "grok-4.7", "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.5}
    )
    assert unpaired is None and unpaired_warn is not None and "cost_usd" in unpaired_warn
    assert calls[-1] == ["al", "-q", "dispatch", "cancel", "inv2"]
    assert al.inspect(tmp_path, "i").auth_required
    al.quota(tmp_path)
    assert calls[-1][-4:] == ["dispatch", "quota", "--timeout", "45s"]
    with pytest.raises(AgentLayerError):
        al.inspect(tmp_path, "inv2")
    failed = al.wait(tmp_path, "inv3", condition="terminal", timeout_seconds=5)
    assert failed.state == "failed" and failed.condition_met is True
    assert calls[-1][-2:] == ["--condition", "terminal"]
    with pytest.raises(ValueError, match="timeout_seconds"):
        al.wait(tmp_path, "inv1", timeout_seconds=0)
    with pytest.raises(AgentLayerError, match="Invalid al dispatch output"):
        al.output(tmp_path, "inv1")
    assert calls[-1][-4:] == ["--artifact", "final_answer", "--offset", "0"]
    with pytest.raises(ValueError, match="offset"):
        al.output(tmp_path, "inv1", offset=-1)
    assert not responses and not wait_responses


def test_inspect_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "schema_version": 1,
        "future": True,
        "user_config": {"path": "/config.toml", "status": "active", "extra": 1},
        "instructions": [],
        "skills": [
            {"name": "ui", "scope": "team", "source": "remote", "status": "disabled", "origin": "x"}
        ],
    }

    def fake_run(cmd: list[str], *, cwd: str, **_kw: Any) -> subprocess.CompletedProcess[str]:
        assert cmd == ["al", "-q", "inspect", "--json"] and cwd == str(tmp_path)
        return subprocess.CompletedProcess(cmd, rc, stdout, "unknown command")

    monkeypatch.setattr(subprocess, "run", fake_run)
    al = AgentLayer()
    rc, stdout = 0, json.dumps(payload)
    assert al.inspect_config(tmp_path).skills[0].name == "ui"
    for fields in ({}, {"path": None}, {"path": ""}):
        stdout = json.dumps(payload | {"user_config": {"status": "missing", **fields}})
        assert al.inspect_config(tmp_path).user_config.status == "missing"
    stdout = json.dumps(payload | {"schema_version": 2})
    with pytest.raises(AgentLayerError, match="schema_version"):
        al.inspect_config(tmp_path)
    stdout = "{"
    with pytest.raises(AgentLayerError, match="Invalid al inspect"):
        al.inspect_config(tmp_path)
    rc = 1
    with pytest.raises(AgentLayerError, match=r"unknown command.*upgrade"):
        al.inspect_config(tmp_path)


def test_sync_if_unsynced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    returncodes = iter((0, 1))

    def fake_run(cmd: list[str], *, cwd: str, **_kw: Any) -> subprocess.CompletedProcess[str]:
        assert cmd == ["al", "-q", "sync", "--if-unsynced"] and cwd == str(tmp_path)
        return subprocess.CompletedProcess(cmd, next(returncodes), stdout="", stderr="sync warning")

    monkeypatch.setattr(subprocess, "run", fake_run)
    al = AgentLayer("al")
    al.sync_if_unsynced(tmp_path)
    with pytest.raises(AgentLayerError, match="sync warning") as exc:
        al.sync_if_unsynced(tmp_path)
    assert exc.value.returncode == 1


def test_reserve_continue_classifications_and_command_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = (
        (81, False),  # reservation expired before launch
        (83, False),  # reservation cancelled before launch
        (86, False),  # reservation never started
        (87, True),  # continuation acceptance unknown
    )
    for exit_code, expect_unknown in cases:
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda cmd, _rc=exit_code, **_kw: subprocess.CompletedProcess(
                cmd, _rc, stdout="", stderr=""
            ),
        )
        with pytest.raises(NoProviderConversationError) as exc_info:
            AgentLayer("al").reserve_continue(tmp_path, "h1")
        assert exc_info.value.returncode == exit_code
        assert exc_info.value.provider_acceptance_unknown is expect_unknown

    # Non-matching exit codes raise plain AgentLayerError regardless of stderr prose.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="provider acceptance is unknown; is a reservation that never started",
        ),
    )
    with pytest.raises(AgentLayerError) as plain_exc:
        AgentLayer("al").reserve_continue(tmp_path, "h1")
    assert type(plain_exc.value) is AgentLayerError

    def _timeout_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kw["timeout"])

    monkeypatch.setattr(subprocess, "run", _timeout_run)
    with pytest.raises(AgentLayerError, match="timed out"):
        AgentLayer("al").inspect(tmp_path, "inv-1")
    with pytest.raises(AgentLayerError, match="timed out"):
        AgentLayer("al").sync_if_unsynced(tmp_path)


def test_missing_executable(tmp_path: Path) -> None:
    missing = AgentLayer(str(tmp_path / "no-such-al"))
    for call in (missing.inspect, missing.wait):
        with pytest.raises(AgentLayerError, match="Failed to execute"):
            call(tmp_path, "inv1")


def test_agent_layer_detach_terminates_live_wait_subprocess(tmp_path: Path) -> None:
    marker = tmp_path / "started"
    fake_al = tmp_path / "fake-al"
    fake_al.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import time\n"
        f"Path({str(marker)!r}).write_text('ok', encoding='utf-8')\n"
        f"time.sleep({_SLEEPING_WAITER_SECONDS})\n",
        encoding="utf-8",
    )
    fake_al.chmod(0o755)
    client = AgentLayer(str(fake_al))
    errors: list[BaseException] = []

    def _run_wait() -> None:
        try:
            client.wait(tmp_path, "inv-live")
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run_wait)
    thread.start()
    deadline = time.monotonic() + _WAITER_POLL_TIMEOUT_SECONDS
    while not marker.is_file() and time.monotonic() < deadline:
        time.sleep(_WAITER_POLL_INTERVAL_SECONDS)
    assert marker.is_file()

    client.detach()
    thread.join(timeout=_WAITER_POLL_TIMEOUT_SECONDS)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], WaitDetachedError)

    # Subsequent waits on a detached client fail immediately without spawning.
    with pytest.raises(WaitDetachedError):
        client.wait(tmp_path, "inv-after")


def _win(used: Any, dur: int = QUOTA_WEEK_SECONDS, **kw: Any) -> dict[str, Any]:
    return {"used_percent": used, "duration_seconds": dur, "state": "fixed", **kw}


def _pool(pid: str, windows: list[dict[str, Any]], scope: str = "models") -> dict[str, Any]:
    return {"id": pid, "scope": scope, "windows": windows}


def test_agent_layer_quota_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agy_cases = (
        (
            "neon",
            [
                _win(20, starts_at=QUOTA_WEEK_START),
                _win(80, QUOTA_SHORT_SECONDS, starts_at="2026-11-27T09:30:00Z"),
            ],
            0.4,
        ),
        (
            "zero",
            [
                _win(90, starts_at=QUOTA_WEEK_START, state="not_started"),
                _win(0, QUOTA_SHORT_SECONDS),
            ],
            0.0,
        ),
        ("rolling", [_win(35, state="rolling", resets_at=QUOTA_WEEK_RESET)], 0.35),
        ("unk", [_win(40, state="unknown", starts_at=QUOTA_WEEK_START)], None),
        ("early", [_win(1, starts_at="2026-11-27T11:59:00Z")], 0.07),
        ("future", [_win(0, starts_at="2026-11-27T12:05:00Z")], None),
        ("past", [_win(40, resets_at="2026-11-27T11:00:00Z")], 0.4),
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "results": [
            {
                "agent": "claude",
                "status": "ok",
                "observed_at": QUOTA_NOW,
                "blocked": False,
                "pools": [
                    _pool(
                        "claude",
                        [
                            _win(30, starts_at=QUOTA_WEEK_START, resets_at=QUOTA_WEEK_RESET),
                            _win(100, starts_at=QUOTA_WEEK_START, disabled=True),
                        ],
                        "all",
                    ),
                    _pool("fable_wk", [_win(45, resets_at=QUOTA_WEEK_RESET)]),
                    _pool("web", [_win(100, starts_at=QUOTA_WEEK_START)], "other_surface"),
                ],
                "models": [
                    {"id": "fable", "pools": ["claude", "fable_wk", "web"]},
                    {"id": "opus", "pools": ["claude"]},
                ],
            },
            {
                "agent": "antigravity",
                "status": "ok",
                "observed_at": QUOTA_NOW,
                "pools": [_pool(mid, wins) for mid, wins, _ in agy_cases],
                "models": [{"id": mid, "pools": [mid]} for mid, _, _ in agy_cases],
            },
            {
                "agent": "codex",
                "status": "ok",
                "attempted_at": QUOTA_NOW,
                "blocked": True,
                "pools": [
                    _pool(
                        "codex",
                        [_win(25, QUOTA_SHORT_SECONDS, starts_at="2026-11-27T09:30:00Z")],
                        "all",
                    )
                ],
                "models": [{"id": "gpt-credits", "pools": ["codex"], "blocked": False}],
            },
            {
                "agent": "nil",
                "status": "ok",
                "observed_at": QUOTA_NOW,
                "pools": None,
                "models": None,
            },
            {
                "agent": "muse",
                "status": "unavailable",
                "reason": "timeout",
                "observed_at": QUOTA_NOW,
            },
            {
                "agent": "needs_login",
                "status": "credentials_unavailable",
                "reason": "missing_credentials",
                "reauth_required": True,
                "blocked": None,
                "observed_at": QUOTA_NOW,
            },
            {
                "agent": "expired",
                "status": "credentials_unavailable",
                "reason": "access_token_expired",
                "reauth_required": None,
                "observed_at": QUOTA_NOW,
            },
            {"agent": "logged_out", "status": "login_expired", "observed_at": QUOTA_NOW},
            {
                "agent": "reauth_ok",
                "status": "ok",
                "reauth_required": True,
                "blocked": False,
                "observed_at": QUOTA_NOW,
                "models": [{"id": "m1", "pools": [], "blocked": False}],
            },
            {"agent": "unblk", "status": "error", "observed_at": QUOTA_NOW, "blocked": False},
            {"agent": "grok", "status": "error", "observed_at": QUOTA_NOW, "blocked": True},
            {
                "agent": "exhausted",
                "status": "ok",
                "observed_at": QUOTA_NOW,
                "blocked": None,
                "pools": [_pool("inc", [_win(100, starts_at=QUOTA_WEEK_START)], "all")],
                "models": [{"id": "m1", "pools": ["inc"], "blocked": None}],
            },
            {
                "agent": "prepaid",
                "status": "ok",
                "observed_at": QUOTA_NOW,
                "blocked": False,
                "pools": [
                    _pool("inc", [_win(100, starts_at=QUOTA_WEEK_START, blocked=False)], "all"),
                    _pool("capped", [_win(100, starts_at=QUOTA_WEEK_START)], "models"),
                ],
                "models": [
                    {"id": "ok-model", "pools": ["inc"], "blocked": None},
                    {"id": "capped-model", "pools": ["capped"], "blocked": None},
                ],
            },
        ],
    }
    responses = [
        (EXIT_QUOTA_PARTIAL, json.dumps(payload)),
        (EXIT_QUOTA_NONE, '{"schema_version": 1, "results": []}'),
        (1, "{}"),
        (0, "not-json"),
        (0, '{"schema_version": 2, "results": []}'),
    ]
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, *responses.pop(0), stderr=""),
    )
    al = AgentLayer("al")
    snap = al.quota(tmp_path)
    obs = "2026-11-27T12:00:00+00:00"

    assert snap.for_spec(AgentSpec(agent="claude", model="fable")).pace_ratio == pytest.approx(0.9)
    assert snap.for_spec(AgentSpec(agent="claude", model="opus")).pace_ratio == pytest.approx(0.6)
    assert snap.by_agent["antigravity"].pace_ratio is None
    for mid, _, expected in agy_cases:
        actual = snap.for_spec(AgentSpec(agent="antigravity", model=mid)).pace_ratio
        assert actual is None if expected is None else actual == pytest.approx(expected)

    credit_model = snap.for_spec(AgentSpec(agent="codex", model="gpt-credits"))
    unlisted = snap.for_spec(AgentSpec(agent="codex", model="gpt-6.2-sol"))
    assert credit_model.status == "ok" and credit_model.blocked is False
    assert credit_model.pace_ratio == pytest.approx(0.5)
    assert unlisted.status == "ok" and unlisted.blocked is True
    assert snap.by_agent["nil"] == QuotaReading(status="ok", blocked=False, observed_at=obs)
    assert snap.by_agent["muse"] == QuotaReading(
        status="unavailable", reason="timeout", observed_at=obs
    )
    assert snap.by_agent["needs_login"] == QuotaReading(
        status="credentials_unavailable",
        reason="missing_credentials",
        blocked=True,
        observed_at=obs,
    )
    assert snap.by_agent["expired"].blocked is True
    assert snap.by_agent["reauth_ok"].blocked is True
    assert snap.for_spec(AgentSpec(agent="reauth_ok", model="m1")).blocked is True
    avail = {
        name: AvailableAgent(agent=name, session_mcp=True)
        for name in ("needs_login", "expired", "logged_out", "reauth_ok", "muse")
    }
    assert is_usable(AgentSpec(agent="needs_login"), avail, snap) is False
    assert is_usable(AgentSpec(agent="expired"), avail, snap) is False
    assert is_usable(AgentSpec(agent="logged_out"), avail, snap) is False
    assert is_usable(AgentSpec(agent="reauth_ok", model="m1"), avail, snap) is False
    assert is_usable(AgentSpec(agent="muse"), avail, snap) is True
    assert snap.by_agent["unblk"] == QuotaReading(status="error", observed_at=obs)
    assert snap.for_spec(AgentSpec(agent="grok")) == QuotaReading(
        status="error", blocked=True, observed_at=obs
    )
    assert snap.by_agent["exhausted"].blocked is True
    assert snap.for_spec(AgentSpec(agent="exhausted", model="m1")).blocked is True
    assert snap.by_agent["prepaid"].blocked is False
    assert snap.for_spec(AgentSpec(agent="prepaid", model="ok-model")).blocked is False
    assert snap.for_spec(AgentSpec(agent="prepaid", model="capped-model")).blocked is True

    assert al.quota(tmp_path) == QuotaSnapshot()
    for _ in range(3):
        with pytest.raises(AgentLayerError):
            al.quota(tmp_path)
    assert not responses


def test_bounded_wait_process_group_detach_and_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from castle_steward_engine.agent_layer import _WAIT_INSPECT_TIMEOUT_SECONDS

    child_pid_file, inspect_marker = tmp_path / "child.pid", tmp_path / "inspected"
    fake_al = tmp_path / "fake-al-group"
    fake_al.write_text(
        f"#!{sys.executable}\nimport json, subprocess, sys, time\nfrom pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if 'wait' in args:\n"
        "    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"    Path({str(child_pid_file)!r}).write_text(str(p.pid))\n"
        "    time.sleep(30)\n"
        "elif 'inspect' in args:\n"
        f"    Path({str(inspect_marker)!r}).write_text('yes')\n"
        "    print(json.dumps({'handle': 'h', 'invocation_id': args[-1], 'state': 'running'}))\n",
        encoding="utf-8",
    )
    fake_al.chmod(0o755)

    timeouts: list[float] = []
    real_run = subprocess.run

    def spying_run(*a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
        if "timeout" in kw:
            timeouts.append(kw["timeout"])
        return real_run(*a, **kw)

    monkeypatch.setattr(subprocess, "run", spying_run)
    res = AgentLayer(str(fake_al)).wait(tmp_path, "inv-pg", timeout_seconds=0.2)
    assert res.condition_met is False and timeouts == [_WAIT_INSPECT_TIMEOUT_SECONDS]
    child_pid = int(child_pid_file.read_text())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        raise AssertionError("grandchild process survived bounded wait timeout")

    # Detach during timeout must raise WaitDetachedError and never call inspect().
    inspect_marker.unlink()
    client = AgentLayer(str(fake_al))
    orig_kill = os.killpg

    def detach_on_kill(pgid: int, sig: int) -> None:
        if not client.is_detaching():
            client.detach()
        orig_kill(pgid, sig)

    monkeypatch.setattr(os, "killpg", detach_on_kill)
    with pytest.raises(WaitDetachedError):
        client.wait(tmp_path, "inv-det", timeout_seconds=0.1)
    assert not inspect_marker.exists()

    # Rapid condition_met=False exits sleep with backoff instead of tight-looping.
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    resps = iter(
        [
            {"handle": "h", "invocation_id": "inv-b", "state": "running", "condition_met": False},
            {"handle": "h", "invocation_id": "inv-b", "state": "completed", "condition_met": True},
        ]
    )

    class _FastWaitPopen:
        returncode = 0

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._out = json.dumps(next(resps))

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            del timeout
            return self._out, ""

    monkeypatch.setattr(subprocess, "Popen", _FastWaitPopen)
    out = AgentLayer("al").wait(tmp_path, "inv-b", timeout_seconds=5.0)
    assert out.condition_met is True and len(slept) == 1 and slept[0] > 0
