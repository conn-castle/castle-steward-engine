"""Tests for AgentLayer CLI contract and quota parsing."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from castle_steward_engine import (
    AgentLayer,
    AgentLayerError,
    NoProviderConversationError,
    WaitDetachedError,
)
from castle_steward_engine.agent_layer import QuotaWarnings
from castle_steward_engine.agent_layer.client import (
    EXIT_QUOTA_NONE,
    EXIT_QUOTA_PARTIAL,
    resolve_turn_usage,
)
from castle_steward_engine.sdk.events import CostKind, JobWarningEvent, TurnUsage
from castle_steward_engine.sdk.job import JobInfo
from castle_steward_engine.sdk.providers import (
    AgentSpec,
    AvailableAgent,
    QuotaReading,
    QuotaSnapshot,
    SandboxMode,
)
from castle_steward_engine.sdk.routing import is_usable, resolve_agent
from tests.conftest import SPEC

QUOTA_NOW = "2026-11-27T12:00:00Z"
QUOTA_WEEK_START = "2026-11-24T00:00:00Z"  # 3.5 days (50%) elapsed at QUOTA_NOW
QUOTA_WEEK_RESET = "2026-12-01T00:00:00Z"
QUOTA_WEEK_SECONDS = 604800
QUOTA_SHORT_SECONDS = 18000
_WAITER_POLL_TIMEOUT_SECONDS = 5.0
_WAITER_POLL_INTERVAL_SECONDS = 0.01
_SLEEPING_WAITER_SECONDS = 30


type Dispatch = Callable[..., list[list[str]]]


@pytest.fixture
def dispatch(monkeypatch: pytest.MonkeyPatch) -> Iterator[Dispatch]:
    calls: list[list[str]] = []
    pending: list[tuple[int, Any]] = []
    error = ""

    def queue(*responses: tuple[int, Any], stderr: str = "") -> list[list[str]]:
        nonlocal error
        error = stderr
        pending.extend(responses)
        return calls

    def respond(cmd: list[str], *, wait: bool) -> subprocess.CompletedProcess[str]:
        assert (cmd[3:4] == ["wait"]) is wait, cmd
        calls.append(cmd)
        rc, payload = pending.pop(0)
        stdout = payload if isinstance(payload, str) else json.dumps(payload)
        return subprocess.CompletedProcess(cmd, rc, stdout, error)

    def run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return respond(cmd, wait=False)

    class WaitProcess:
        def __init__(self, cmd: list[str], **kw: Any) -> None:
            self.result = respond(cmd, wait=True)
            self.returncode = self.result.returncode

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return self.result.stdout, self.result.stderr

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", WaitProcess)
    yield queue
    assert not pending


def _inv(
    invocation: str, state: str, handle: str = "h1", **extra: Any
) -> tuple[int, dict[str, Any]]:
    return 0, dict(handle=handle, invocation_id=invocation, state=state, **extra)


def test_dispatch_options(tmp_path: Path, dispatch: Dispatch) -> None:
    supported = {"supported": True}
    unsupported = {"supported": False}
    available = {"available": True, "session_mcp_servers": supported}
    agents = [
        dict(
            **available,
            agent="codex",
            pricing=dict(kind="estimated_api_equivalent", models=["gpt-x"], currency="USD"),
            model={**supported, "configured": "gpt-x"},
            reasoning_effort={**supported, "configured": "high"},
            session_skills=supported,
        ),
        dict(
            agent="legacy",
            available=True,
            pricing=dict(kind="provider_reported", provider_reported=True),
            model={**supported, "configured": "   "},
            reasoning_effort={**unsupported, "configured": ""},
            session_mcp_servers=unsupported,
            session_skills=unsupported,
        ),
        dict(**available, agent="muse", pricing=dict(kind="unavailable", reason="  No rates  ")),
        dict(**available, agent="minimal"),
    ]
    calls = dispatch((0, "v1.14.3\n"), (0, {"agents": agents}))
    al = AgentLayer("al")
    opts = al.discover(tmp_path).agents
    assert calls == [
        ["al", "-q", "--version"],
        ["al", "-q", "dispatch", "options", "--no-live-models"],
    ]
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
    with pytest.raises(ValueError, match=r"al dispatch options.*pricing coverage.*minimal"):
        resolve_agent(AgentSpec(agent="minimal", model="x"), opts)
    with pytest.raises(ValueError, match=r"muse/x.*unavailable: No rates.*choose a priced model"):
        resolve_agent(AgentSpec(agent="muse", model="x"), opts)


def test_quota_warnings_warn_once_across_parallel_nodes() -> None:
    warnings, job = QuotaWarnings(), Mock(spec=JobInfo)
    snapshot = QuotaSnapshot(by_agent={"claude": QuotaReading(status="ok", blocked=True)})
    start = threading.Barrier(4)

    def slow_history() -> list[JobWarningEvent]:
        time.sleep(0.05)  # Unlocked callers would all reach this before any records a state.
        return []

    def node(_: int) -> None:
        start.wait(timeout=5)
        warnings.emit(snapshot, job, None, history=slow_history)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(node, range(4)))
    assert [c.kwargs["code"] for c in job.warn.call_args_list] == ["quota_blocked"]


def test_minimum_version(tmp_path: Path, dispatch: Dispatch) -> None:
    al = AgentLayer()
    for version in ("v1.15.0", "v2.0.0", "dev"):
        dispatch((0, version), (0, {"agents": []}))
        al.options(tmp_path)
    for call in (al.options, al.inspect_config):
        for version in ("v1.14.2", "v1.9.6", "unknown"):
            dispatch((0, version))  # No other command may run.
            with pytest.raises(AgentLayerError) as exc:
                call(tmp_path)
            message = str(exc.value)
            assert str(tmp_path) in message and version in message
            if version != "unknown":
                assert "v1.14.3" in message and "al upgrade" in message


def test_dispatch_start_and_continue(tmp_path: Path, dispatch: Dispatch) -> None:
    calls = dispatch(
        _inv("inv1", "reserved", reservation_expires_at="2026-11-26T00:00:00Z"),
        (82, {}),
        _inv("inv1", "running"),
        _inv("inv_s0", "running", "h2"),
        _inv("inv_s1", "running", "h3"),
        _inv("inv_iso", "running", "h4"),
        (1, {}),  # unsupported sandbox
        _inv("inv2", "reserved"),
        (82, {}),
        _inv("inv2", "running"),
    )
    al = AgentLayer("al")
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


def test_dispatch_wait_and_cancel(tmp_path: Path, dispatch: Dispatch) -> None:
    calls = dispatch(
        _inv("inv2", "running", condition_met=False, last_activity_at="2026-11-26T00:00:01Z"),
        _inv(
            "inv2",
            "completed",
            result_path="/tmp/result.json",
            error=None,
            termination_confirmed=True,
            condition_met=True,
            usage={
                "model": "claude-opus-4-6",
                "input_tokens": 1200,
                "cached_input_tokens": 0,
                "output_tokens": 300,
                "provider_cost_usd": 0.042,
                "cost_usd": 0.042,
                "cost_kind": "provider_reported",
                "future_usage_field": "ignored",
            },
            future_additive_field={"nested": True},
        ),
        _inv("inv2", "cancelled", termination_confirmed=True),
        (70, dict(handle="h1", invocation_id="inv3", state="failed", condition_met=True)),
    )
    al = AgentLayer("al")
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
    assert calls[-1] == ["al", "-q", "dispatch", "cancel", "inv2"]
    failed = al.wait(tmp_path, "inv3", condition="terminal", timeout_seconds=5)
    assert failed.state == "failed" and failed.condition_met is True
    assert calls[-1][-2:] == ["--condition", "terminal"]
    with pytest.raises(ValueError, match="timeout_seconds"):
        al.wait(tmp_path, "inv1", timeout_seconds=0)


def test_dispatch_inspect_quota_and_output(tmp_path: Path, dispatch: Dispatch) -> None:
    calls = dispatch(
        (0, dict(handle="h", invocation_id="i", state="failed", failure_kind="auth_required")),
        (0, {"schema_version": 1, "results": []}),
        (0, {"handle": "h1", "invocation_id": "inv2"}),  # missing required `state`
        (0, {"content": "missing offsets"}),
    )
    al = AgentLayer("al")
    assert al.inspect(tmp_path, "i").auth_required
    al.quota(tmp_path)
    assert calls[-1][-4:] == ["dispatch", "quota", "--timeout", "45s"]
    with pytest.raises(AgentLayerError):
        al.inspect(tmp_path, "inv2")
    with pytest.raises(AgentLayerError, match="Invalid al dispatch output"):
        al.output(tmp_path, "inv1")
    assert calls[-1][-4:] == ["--artifact", "final_answer", "--offset", "0"]
    with pytest.raises(ValueError, match="offset"):
        al.output(tmp_path, "inv1", offset=-1)


def test_usage_fallback() -> None:
    fallback_usage, warn = resolve_turn_usage(
        {"input_tokens": 10, "output_tokens": 5, "thinking_tokens": 2},
        fallback_model="grok-4.7",
    )
    assert warn is None and fallback_usage == TurnUsage(
        model="grok-4.7", input_tokens=10, output_tokens=5
    )


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"cost_kind": "provider_reported"}, "dropped cost_usd=0.5"),
        ({"output_tokens": 5}, "cost_usd"),
    ],
)
def test_invalid_cost(fields: dict[str, Any], message: str) -> None:
    usage, warn = resolve_turn_usage(
        {"model": "grok-4.7", "input_tokens": 10, "cost_usd": 0.5, **fields}
    )
    assert usage is None and warn is not None and message in warn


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
        assert cwd == str(tmp_path)
        if cmd == ["al", "-q", "--version"]:
            return subprocess.CompletedProcess(cmd, 0, "v1.14.3\n", "")
        assert cmd == ["al", "-q", "inspect", "--json"]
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
    with pytest.raises(AgentLayerError, match=r"unknown command.*Check Agent Layer configuration"):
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


@pytest.mark.parametrize("code,unknown", [(81, False), (83, False), (86, False), (87, True)])
def test_reservation_exit_codes(
    tmp_path: Path, dispatch: Dispatch, code: int, unknown: bool
) -> None:
    dispatch((code, ""))
    with pytest.raises(NoProviderConversationError) as exc:
        AgentLayer("al").reserve_continue(tmp_path, "h1")
    assert exc.value.returncode == code and exc.value.provider_acceptance_unknown is unknown


def test_unclassified_error_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatch: Dispatch
) -> None:
    # Non-matching exit codes raise plain AgentLayerError regardless of stderr prose.
    prose = "provider acceptance is unknown; is a reservation that never started"
    dispatch((1, ""), stderr=prose)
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


def _fake_al(tmp_path: Path, script: str) -> str:
    path = tmp_path / "fake-al"
    path.write_text(
        f"#!{sys.executable}\nimport json, subprocess, sys, time\nfrom pathlib import Path\n"
        + script
    )
    path.chmod(0o755)
    return str(path)


def test_agent_layer_detach_terminates_live_wait_subprocess(tmp_path: Path) -> None:
    marker = tmp_path / "started"
    client = AgentLayer(
        _fake_al(
            tmp_path,
            f"Path({str(marker)!r}).write_text('ok')\ntime.sleep({_SLEEPING_WAITER_SECONDS})",
        )
    )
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


def _reading(agent: str, status: str = "ok", **fields: Any) -> dict[str, Any]:
    return dict(agent=agent, status=status, observed_at=QUOTA_NOW, **fields)


def test_quota_pace_and_model_overrides(tmp_path: Path, dispatch: Dispatch) -> None:
    def short(used: int) -> dict[str, Any]:
        return _win(used, QUOTA_SHORT_SECONDS, starts_at="2026-11-27T09:30:00Z")

    agy_cases = (
        ("neon", [_win(20, starts_at=QUOTA_WEEK_START), short(80)], 0.4),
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
    results = [
        _reading(
            "claude",
            blocked=False,
            pools=[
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
            models=[
                {"id": "fable", "pools": ["claude", "fable_wk", "web"]},
                {"id": "opus", "pools": ["claude"]},
            ],
        ),
        _reading(
            "antigravity",
            pools=[_pool(mid, wins) for mid, wins, _ in agy_cases],
            models=[{"id": mid, "pools": [mid]} for mid, _, _ in agy_cases],
        ),
        {
            "agent": "codex",
            "status": "ok",
            "attempted_at": QUOTA_NOW,
            "blocked": True,
            "pools": [_pool("codex", [short(25)], "all")],
            "models": [{"id": "gpt-credits", "pools": ["codex"], "blocked": False}],
        },
    ]
    dispatch((EXIT_QUOTA_PARTIAL, {"schema_version": 1, "results": results}))
    snap = AgentLayer().quota(tmp_path)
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


def test_quota_availability(tmp_path: Path, dispatch: Dispatch) -> None:
    results = [
        _reading("nil", pools=None, models=None),
        _reading("muse", "unavailable", reason="timeout"),
        _reading(
            "needs_login",
            "credentials_unavailable",
            reason="missing_credentials",
            reauth_required=True,
            blocked=None,
        ),
        _reading(
            "expired",
            "credentials_unavailable",
            reason="access_token_expired",
            reauth_required=None,
        ),
        _reading("logged_out", "login_expired"),
        _reading(
            "reauth_ok",
            reauth_required=True,
            blocked=False,
            models=[{"id": "m1", "pools": [], "blocked": False}],
        ),
        _reading("unblk", "error", blocked=False),
        _reading("grok", "error", blocked=True),
        _reading(
            "exhausted",
            blocked=None,
            pools=[_pool("inc", [_win(100, starts_at=QUOTA_WEEK_START)], "all")],
            models=[{"id": "m1", "pools": ["inc"], "blocked": None}],
        ),
        _reading(
            "prepaid",
            blocked=False,
            pools=[
                _pool("inc", [_win(100, starts_at=QUOTA_WEEK_START, blocked=False)], "all"),
                _pool("capped", [_win(100, starts_at=QUOTA_WEEK_START)], "models"),
            ],
            models=[
                {"id": "ok-model", "pools": ["inc"], "blocked": None},
                {"id": "capped-model", "pools": ["capped"], "blocked": None},
            ],
        ),
    ]
    dispatch((EXIT_QUOTA_PARTIAL, {"schema_version": 1, "results": results}))
    snap = AgentLayer().quota(tmp_path)
    obs = "2026-11-27T12:00:00+00:00"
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
    for agent in avail:
        spec = AgentSpec(agent=agent, model="m1" if agent == "reauth_ok" else None)
        assert is_usable(spec, avail, snap) is (agent == "muse")
    assert snap.by_agent["unblk"] == QuotaReading(status="error", observed_at=obs)
    assert snap.for_spec(AgentSpec(agent="grok")) == QuotaReading(
        status="error", blocked=True, observed_at=obs
    )
    assert snap.by_agent["exhausted"].blocked is True
    assert snap.for_spec(AgentSpec(agent="exhausted", model="m1")).blocked is True
    assert snap.by_agent["prepaid"].blocked is False
    assert snap.for_spec(AgentSpec(agent="prepaid", model="ok-model")).blocked is False
    assert snap.for_spec(AgentSpec(agent="prepaid", model="capped-model")).blocked is True


def test_quota_none(tmp_path: Path, dispatch: Dispatch) -> None:
    dispatch((EXIT_QUOTA_NONE, {"schema_version": 1, "results": []}))
    assert AgentLayer().quota(tmp_path) == QuotaSnapshot()


@pytest.mark.parametrize(
    "code,output", [(1, "{}"), (0, "not-json"), (0, '{"schema_version": 2, "results": []}')]
)
def test_quota_invalid(tmp_path: Path, dispatch: Dispatch, code: int, output: str) -> None:
    dispatch((code, output))
    with pytest.raises(AgentLayerError):
        AgentLayer().quota(tmp_path)


def test_bounded_wait_process_group_and_detach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from castle_steward_engine.agent_layer.client import _WAIT_INSPECT_TIMEOUT_SECONDS

    child_pid_file, inspect_marker = tmp_path / "child.pid", tmp_path / "inspected"
    fake_al = _fake_al(
        tmp_path,
        "args = sys.argv[1:]\n"
        "if 'wait' in args:\n"
        "    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"    Path({str(child_pid_file)!r}).write_text(str(p.pid))\n"
        "    time.sleep(30)\n"
        "elif 'inspect' in args:\n"
        f"    Path({str(inspect_marker)!r}).write_text('yes')\n"
        "    print(json.dumps({'handle': 'h', 'invocation_id': args[-1], 'state': 'running'}))\n",
    )

    timeouts: list[float] = []
    real_run = subprocess.run

    def spying_run(*a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
        if "timeout" in kw:
            timeouts.append(kw["timeout"])
        return real_run(*a, **kw)

    monkeypatch.setattr(subprocess, "run", spying_run)
    res = AgentLayer(fake_al).wait(tmp_path, "inv-pg", timeout_seconds=0.2)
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
    client = AgentLayer(fake_al)
    orig_kill = os.killpg

    def detach_on_kill(pgid: int, sig: int) -> None:
        if not client.is_detaching():
            client.detach()
        orig_kill(pgid, sig)

    monkeypatch.setattr(os, "killpg", detach_on_kill)
    with pytest.raises(WaitDetachedError):
        client.wait(tmp_path, "inv-det", timeout_seconds=0.1)
    assert not inspect_marker.exists()


def test_wait_backoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatch: Dispatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    dispatch(
        _inv("inv-b", "running", "h", condition_met=False),
        _inv("inv-b", "completed", "h", condition_met=True),
    )
    out = AgentLayer("al").wait(tmp_path, "inv-b", timeout_seconds=5.0)
    assert out.condition_met is True and len(slept) == 1 and slept[0] > 0
