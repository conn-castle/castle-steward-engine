"""CLI, EngineSettings, and real stdio `stew-engine mcp` smoke tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import BaseModel

from castle_steward_engine import Engine, EngineSettings
from castle_steward_engine.cli import main
from castle_steward_engine.runtime.session_files import SessionDir
from castle_steward_engine.sdk.graph import END, Graph
from castle_steward_engine.sdk.waits import Question, QuestionsWait
from castle_steward_engine.sdk.workflow import Workflow
from tests.coding_fakes import fake_al
from tests.conftest import add_job
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo


class _TinyInput(BaseModel):
    pass


class _TinyState(BaseModel):
    input: _TinyInput


@pytest.fixture
def cli_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolate_git_env: None) -> None:
    _git(tmp_path, "init", "-b", "main")
    monkeypatch.setattr("castle_steward_engine.agent_layer.AgentLayer", lambda _exe: fake_al())


@pytest.mark.usefixtures("cli_checkout")
def test_cli_workflows_settings_start_inspect_pause_resume_and_abandon(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["workflows"]) == 0
    wfs = json.loads(capsys.readouterr().out)
    by_name = {item["name"]: item for item in wfs}
    assert set(by_name) >= {"code-and-ship", "code", "ship", "single-agent-code"}
    code_and_ship = by_name["code-and-ship"]
    assert code_and_ship["entry_node"] in {node["name"] for node in code_and_ship["nodes"]}
    assert any(node["kind"] == "agent" and node["role"] for node in code_and_ship["nodes"])
    assert code_and_ship["edges"] and code_and_ship["branches"] and code_and_ship["fan_outs"]
    assert "task" in code_and_ship["input_schema"]["properties"]
    for name in ("code-and-ship", "ship", "cleanup-task"):
        assert {
            "src": "prepare_pr_retrospective",
            "dst": "pr_retrospective",
            "on_empty": "prepare_post_merge_triage",
        } in by_name[name]["fan_outs"]

    env_state = tmp_path / "env-state"
    cli_state = tmp_path / "cli-state"
    monkeypatch.setenv("STEW_ENGINE_STATE_DIR", str(env_state))
    monkeypatch.setenv("STEW_ENGINE_AGENT_LAYER_EXECUTABLE", "custom-al")
    # Verify STEW_ENGINE_CODING_* env vars do not trip EngineSettings(extra="forbid").
    monkeypatch.setenv("STEW_ENGINE_CODING_MAX_AUTO_RESOLUTIONS", "0")
    settings = EngineSettings()
    assert settings.state_dir == env_state and settings.agent_layer_executable == "custom-al"

    missing = json.dumps({"task": "demo task", "checkout": str(tmp_path / "missing")})
    assert main(["start", "code-and-ship", "--input", missing]) == 1
    rejected = json.loads(capsys.readouterr().err)
    assert rejected["error"] == "StartRejectedError" and "does not exist" in rejected["message"]
    assert main(["jobs"]) == 0 and json.loads(capsys.readouterr().out) == []

    inp = json.dumps({"task": "demo task\nsecond line", "checkout": str(tmp_path)})
    explicit_id = str(uuid4())
    # Uses STEW_ENGINE_STATE_DIR when --state-dir is omitted
    assert main(["start", "code-and-ship", "--job-id", explicit_id, "--input", inp]) == 0
    started = json.loads(capsys.readouterr().out)
    assert started == {
        "job_id": explicit_id,
        "workflow": "code-and-ship",
        "group": tmp_path.name,
        "title": "demo task",
    }
    assert (env_state / "engine.db").is_file()

    assert main(["inspect", explicit_id]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "queued"
    with patch("castle_steward_engine.cli.sleep", side_effect=KeyboardInterrupt):
        assert main(["wait", explicit_id]) == 130
    assert capsys.readouterr() == ("", "")
    assert main(["wait", explicit_id, "--timeout", "0.01"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["timed_out"] and result["triggered_job_ids"] == []
    assert [status["phase"] for status in result["statuses"]] == ["queued"]
    assert main(["inspect", explicit_id, "--waits"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["events", explicit_id]) == 0
    created_events = json.loads(capsys.readouterr().out)
    assert [ev["type"] for ev in created_events] == ["job_created"]
    assert main(["events", "00000000-0000-0000-0000-000000000000"]) == 1
    missing_err = json.loads(capsys.readouterr().err)
    assert missing_err["error"] == "JobNotFoundError"
    assert not missing_err["message"].startswith("'")

    # Read verbs on an empty state dir fail without creating engine.db or runtime directories.
    empty_state = tmp_path / "empty-state"
    assert main(["--state-dir", str(empty_state), "inspect", explicit_id]) == 1
    assert json.loads(capsys.readouterr().err)["error"] == "JobNotFoundError"
    assert not empty_state.exists()

    assert main(["pause", explicit_id]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "paused"
    assert main(["wait", explicit_id]) == 0
    assert json.loads(capsys.readouterr().out)["triggered_job_ids"] == [explicit_id]
    for value in ("0", "-1", "nan", "inf", "1e309"):
        assert main(["wait", explicit_id, "--timeout", value]) == 1
        assert json.loads(capsys.readouterr().err)["error"] == "ValueError"
    assert main(["resume", explicit_id]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "queued"
    assert main(["abandon", explicit_id]) == 0
    abandoned = json.loads(capsys.readouterr().out)
    assert abandoned["phase"] == "abandoned" and abandoned["ended_at"] is not None

    assert main(["wait", explicit_id]) == 0
    assert json.loads(capsys.readouterr().out)["statuses"] == [abandoned]
    for invalid, error in [("bad", "ValueError"), (str(uuid4()), "JobNotFoundError")]:
        assert main(["wait", explicit_id, invalid]) == 1
        assert json.loads(capsys.readouterr().err)["error"] == error

    # `jobs` and `check` work cleanly against both empty and populated state dirs.
    assert main(["--state-dir", str(empty_state), "jobs"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["--state-dir", str(empty_state), "check"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "checked": 0, "issues": []}
    assert main(["jobs", "--phase", "abandoned", "--group", tmp_path.name]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [row["job_id"] for row in listed] == [explicit_id]

    # Explicit --state-dir overrides STEW_ENGINE_STATE_DIR
    assert main(["--state-dir", str(cli_state), "start", "code-and-ship", "--input", inp]) == 0
    capsys.readouterr()
    assert (cli_state / "engine.db").is_file()
    assert main(["--state-dir", str(cli_state), "check"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "checked": 1, "issues": []}

    # Verify --after-seq and --limit against real Engine-emitted events.
    g: Graph[_TinyState] = Graph()
    g.step("prep", lambda _s, _j: {}).entry("prep").edge("prep", END)
    wf = Workflow(name="tiny", input=_TinyInput, state=_TinyState, graph=g)
    with Engine(state_dir=cli_state, workflows={"tiny": wf}) as eng:
        ev_jid = eng.start("tiny", {}).job_id
        eng.run(ev_jid)
        # An active job whose workflow is no longer installed fails `check` loudly.
        orphan_jid = eng.start("tiny", {}).job_id
    assert main(["--state-dir", str(cli_state), "check"]) == 1
    check_fail = json.loads(capsys.readouterr().out)
    assert check_fail["ok"] is False and check_fail["issues"][0]["job_id"] == str(orphan_jid)
    assert (
        main(
            [
                "--state-dir",
                str(cli_state),
                "events",
                str(ev_jid),
                "--after-seq",
                "2",
                "--limit",
                "1",
            ]
        )
        == 0
    )
    ev_out = json.loads(capsys.readouterr().out)
    assert len(ev_out) == 1 and ev_out[0]["seq"] == 3 and ev_out[0]["type"] == "step_started"

    for cmd, flag in (
        (["start", "code-and-ship"], "--input"),
        (["reply", explicit_id, "w"], "--value"),
    ):
        for extra in ([], [flag, "{}", f"{flag}-file", "f"]):
            with pytest.raises(SystemExit) as exc:
                main([*cmd, *extra])
            assert exc.value.code == 2


@pytest.mark.usefixtures("isolate_git_env")
def test_real_stdio_mcp_server_smoke(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    sha = _git(repo, "rev-parse", "HEAD")
    session = SessionDir(tmp_path / "session")
    session.init(workflow="code-and-ship", role="coder")
    session.prepare_turn(
        turn_key="t1:0",
        attempt=1,
        expects_tool="submit_review_response",
        context={
            "checkout": str(repo),
            "baseline": sha,
            "finding_ids": ["r-1"],
            "safe_worktree": False,
        },
        prompt="address review",
    )

    server = json.loads(session.mcp_config_path.read_text(encoding="utf-8"))["mcpServers"][
        "castle-steward"
    ]

    async def _exercise() -> None:
        params = StdioServerParameters(command=server["command"], args=server["args"])
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            listed = (await client.list_tools()).tools
            assert [t.name for t in listed] == [
                "submit_review_response",
                "submit_human_review_response",
                "submit_pr_resolution",
                "request_human_input",
                "request_human_code_review",
                "request_human_html_review",
                "check_done",
            ]
            for tool in listed:
                if tool.name.startswith("request_human_"):
                    assert not ({"is_escalation", "version"} & set(tool.input_schema["properties"]))
            before = await client.call_tool("check_done", {})
            assert "Incomplete" in before.content[0].text  # type: ignore[union-attr]
            ok = await client.call_tool(
                "submit_review_response",
                {
                    "responses": [
                        {"finding_id": "r-1", "disposition": "deferred", "reason": "follow-up"}
                    ],
                },
            )
            assert not ok.is_error
            invalid_ask = await client.call_tool("request_human_input", {"questions": []})
            assert invalid_ask.is_error
            after = await client.call_tool("check_done", {})
            assert not after.is_error
            assert "Complete" in after.content[0].text  # type: ignore[union-attr]
            ask = await client.call_tool(
                "request_human_input", {"questions": [{"prompt": "pause?"}]}
            )
            assert not ask.is_error
            assert "Cleared your previous" in ask.content[0].text  # type: ignore[union-attr]
            waiting = await client.call_tool("check_done", {})
            assert "Waiting for human input" in waiting.content[0].text  # type: ignore[union-attr]

            # Switching the session to a check-only turn rejects submission tools cleanly
            session.prepare_turn(
                turn_key="t2:0",
                attempt=1,
                expects_check="commit",
                context={},
                prompt="commit work",
            )
            inactive = await client.call_tool(
                "submit_review_response",
                {"responses": []},
            )
            assert inactive.is_error
            assert "check_done" in inactive.content[0].text  # type: ignore[union-attr]

    asyncio.run(_exercise())


def test_serve_cross_device_cli_overrides() -> None:
    from castle_steward_engine.cli import _build_parser, _serve_overrides

    # `--skills-dir` stays accepted for existing service commands but never reaches settings.
    parsed = _build_parser().parse_args(
        [
            "serve",
            "--skills-dir",
            "/stale/skills",
            "--device-name",
            "workstation",
            "--allow-origin",
            "https://laptop.example.ts.net",
            "--allow-origin-regex",
            r"^https://[a-z0-9-]+\.example\.ts\.net$",
            "--extra-wheel-release-url",
            "https://api.example/releases/latest",
            "--extra-wheel-github-app-id",
            "123",
            "--extra-wheel-github-app-private-key-file",
            "/private/app.pem",
        ]
    )
    assert _serve_overrides(parsed) == {
        "device_name": "workstation",
        "allowed_origins": ("https://laptop.example.ts.net",),
        "allowed_origin_regex": r"^https://[a-z0-9-]+\.example\.ts\.net$",
        "extra_wheel_release_url": "https://api.example/releases/latest",
        "extra_wheel_github_app_id": "123",
        "extra_wheel_github_app_private_key_file": Path("/private/app.pem"),
    }


def test_cli_start_refuses_to_migrate_existing_behind_db(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import sqlite3
    from contextlib import closing

    from castle_steward_engine.store import Store

    st = tmp_path / "behind"
    Store(st).close()
    with closing(sqlite3.connect(str(st / "engine.db"))) as raw:
        raw.execute("UPDATE alembic_version SET version_num = 'a7b8c9d0e1f2'")
        raw.commit()
    inp = json.dumps({"task": "demo", "checkout": str(tmp_path)})
    assert main(["--state-dir", str(st), "start", "code", "--input", inp]) == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "SchemaVersionError" and "stew-engine serve" in err["message"]
    with closing(sqlite3.connect(str(st / "engine.db"))) as raw:
        assert raw.execute("SELECT version_num FROM alembic_version").fetchone() == (
            "a7b8c9d0e1f2",
        )


@pytest.mark.usefixtures("cli_checkout")
def test_cli_start_accepts_readme_manual_setup_example_and_rejects_partial_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manual_setup: dict[str, object] = {
        "assessment": {
            "difficulty": "medium",
            "rationale": "Updates CLI flags and tests within one package.",
            "branch_name": "feat/deploy-dry-run",
        },
        "orchestrator": {"agent": "antigravity", "model": "gemini-4-neon-high"},
        "coder": {"agent": "codex", "model": "gpt-6.3-astra", "reasoning_effort": "high"},
        "reviewers": [
            {"agent": "claude", "model": "opus", "reasoning_effort": "high"},
            {"agent": "antigravity", "model": "gemini-4-neon-high"},
        ],
        "simplifier": None,
    }

    def _start(manual: dict[str, object]) -> int:
        payload = {
            "task": "Add --dry-run flag to deploy CLI",
            "checkout": str(tmp_path),
            "manual_setup": manual,
        }
        args = ["start", "code-and-ship", "--input", json.dumps(payload)]
        return main(["--state-dir", str(tmp_path / "st"), *args])

    assert _start(manual_setup) == 0
    assert json.loads(capsys.readouterr().out)["workflow"] == "code-and-ship"
    assert _start({k: v for k, v in manual_setup.items() if k != "simplifier"}) == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "ValidationError" and "simplifier" in err["message"]


def test_cli_resume_allow_fresh_retry_recovers_pre_upgrade_exit_87_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from castle_steward_engine import NoProviderConversationError, TurnFailedError
    from castle_steward_engine.agent_layer import DispatchResult
    from castle_steward_engine.sdk.roles import Turn
    from castle_steward_engine.testing import FakeAgentLayer, FakeTurnContext, FakeTurnOutcome
    from tests.conftest import LEAD, SPEC, DemoInput, DemoState, StepChoice

    graph: Graph[DemoState] = Graph()
    graph.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="simplifier", prompt="simplify", agent=SPEC, workdir=tmp_path),
        then=lambda _s, reply: {"note": reply.note},
    ).entry("decide").edge("decide", END)
    wf = Workflow(name="single", input=DemoInput, state=DemoState, graph=graph)

    def fail_once(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error="claude auth expired",
            )
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "recovered"}).is_error
        return FakeTurnOutcome(state="completed")

    class _NoContinueFakeAL(FakeAgentLayer):
        def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult:
            raise AssertionError("runner must adopt the reserved turn without reserve_continue")

    # Seed a failed job whose `job_failed` event has the pre-upgrade shape.
    state_dir = tmp_path / "state"
    seed_al = FakeAgentLayer({"single": wf}, fail_once)
    with Engine(state_dir=state_dir, agent_layer=seed_al, workflows={"single": wf}) as seed:
        job_id = seed.start("single", {}).job_id
        with pytest.raises(TurnFailedError, match="claude auth expired"):
            seed.run(job_id)
        seed.resume(job_id)
        with pytest.raises(NoProviderConversationError):
            seed.run(job_id)
        old_session = seed.store.get_session(job_id, "simplifier")
        assert old_session is not None
        with seed.store._engine.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE events SET payload_json = json_set(payload_json, '$.error_kind', "
                "'turn_failed', '$.al_invocation_id', NULL) WHERE type = 'job_failed'"
            )

    # Fake `al`: exit 87 on `reserve --continue <old handle>`, confirmed terminal on `inspect`,
    # and reserve a fresh handle on `dispatch reserve`.
    fake_al_bin = tmp_path / "fake-al"
    fake_al_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"if '--continue' in sys.argv and {old_session.al_handle!r} in sys.argv:\n"
        "    sys.exit(87)\n"
        "if 'inspect' in sys.argv:\n"
        "    print(json.dumps({\n"
        f"        'handle': {old_session.al_handle!r},\n"
        "        'invocation_id': sys.argv[-1],\n"
        "        'state': 'failed',\n"
        "        'termination_confirmed': True,\n"
        "    }))\n"
        "    sys.exit(0)\n"
        "if sys.argv[-2:] != ['dispatch', 'reserve']:\n"
        "    sys.exit(1)\n"
        "print(json.dumps("
        "{'handle': 'h-fresh', 'invocation_id': 'inv-fresh', 'state': 'reserved'}))\n",
        encoding="utf-8",
    )
    fake_al_bin.chmod(0o755)
    monkeypatch.setenv("STEW_ENGINE_AGENT_LAYER_EXECUTABLE", str(fake_al_bin))

    assert (
        main(["--state-dir", str(state_dir), "resume", str(job_id), "--session", "simplifier"]) == 1
    )
    assert "--session requires allow_fresh_retry" in json.loads(capsys.readouterr().err)["message"]

    assert (
        main(
            [
                "--state-dir",
                str(state_dir),
                "resume",
                str(job_id),
                "--allow-fresh-retry",
                "--session",
                "simplifier",
            ]
        )
        == 0
    )
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["phase"] == "queued" and resumed["last_error"] is None
    [reserved] = resumed["active_turns"]
    assert (reserved["al_handle"], reserved["al_invocation_id"]) == ("h-fresh", "inv-fresh")
    assert (reserved["status"], reserved["attempt"]) == ("reserved", 2)

    # active_turn.json stays on attempt 1 until the runner adopts the RESERVED turn.
    session_dir = SessionDir(state_dir / "sessions" / old_session.session_id)
    assert session_dir.read_active_turn().attempt == 1

    runner_al = _NoContinueFakeAL({"single": wf}, fail_once)
    with Engine(state_dir=state_dir, agent_layer=runner_al, workflows={"single": wf}) as runner:
        done = runner.run(job_id)
    assert done.phase == "completed" and done.state is not None
    assert done.state["note"] == "recovered"
    [call] = runner_al.calls
    assert (call.handle, call.invocation_id, call.is_continue) == ("h-fresh", "inv-fresh", False)


@pytest.mark.parametrize("phase", ["waiting", "completed", "failed", "late"])
def test_wait_for_first_job(phase: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with Engine(state_dir=tmp_path) as engine:
        store = engine.store
        other, job = add_job(store), add_job(store)

        def finish(seconds: float) -> None:
            assert 0 < seconds < 1
            if phase == "late":
                clock.return_value = 2
            if phase == "waiting":
                wait = QuestionsWait(questions=(Question(prompt="Ready?"),))
                store.record_wait(
                    job_id=job, wait_id="w", node="ask", task_id="t", ordinal=0, wait=wait
                )
            elif phase == "failed":
                store.set_last_error(job, "failed")
            else:
                store.mark_ended(job)

        with (
            store.job_lock(other),
            patch("castle_steward_engine.cli.monotonic", return_value=0) as clock,
            patch("castle_steward_engine.cli.sleep", side_effect=finish) as sleep,
        ):
            args = ["--state-dir", str(tmp_path), "wait", str(other), str(job)]
            assert main([*args, "--timeout", "1"]) == 0
            result = json.loads(capsys.readouterr().out)
            late = phase == "late"
            assert result["timed_out"] == late
            assert result["triggered_job_ids"] == ([] if late else [str(job)])
            assert [s["phase"] for s in result["statuses"]] == [
                "running",
                "completed" if late else phase,
            ]
            assert main(args) == 0
            assert json.loads(capsys.readouterr().out)["triggered_job_ids"] == [str(job)]
            sleep.assert_called_once()
