"""CLI, EngineSettings, and real stdio `stew-engine mcp` smoke tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import BaseModel

from castle_steward_engine import END, Engine, EngineSettings, Graph, Workflow
from castle_steward_engine.cli import main
from castle_steward_engine.mcp_server import SessionDir
from tests.conftest import git as _git
from tests.conftest import init_repo as _init_repo


class _TinyInput(BaseModel):
    pass


class _TinyState(BaseModel):
    input: _TinyInput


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

    env_state = tmp_path / "env-state"
    cli_state = tmp_path / "cli-state"
    monkeypatch.setenv("STEW_ENGINE_STATE_DIR", str(env_state))
    monkeypatch.setenv("STEW_ENGINE_AGENT_LAYER_EXECUTABLE", "custom-al")
    # Verify STEW_ENGINE_CODING_* env vars do not trip EngineSettings(extra="forbid").
    monkeypatch.setenv("STEW_ENGINE_CODING_MAX_AUTO_RESOLUTIONS", "0")
    settings = EngineSettings()
    assert settings.state_dir == env_state and settings.agent_layer_executable == "custom-al"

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
    assert main(["resume", explicit_id]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "queued"
    assert main(["abandon", explicit_id]) == 0
    abandoned = json.loads(capsys.readouterr().out)
    assert abandoned["phase"] == "abandoned" and abandoned["ended_at"] is not None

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
        ]
    )
    assert _serve_overrides(parsed) == {
        "device_name": "workstation",
        "allowed_origins": ("https://laptop.example.ts.net",),
        "allowed_origin_regex": r"^https://[a-z0-9-]+\.example\.ts\.net$",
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


def test_cli_resume_allow_fresh_retry_recovers_migrated_pinned_job_and_selects_pinned_runner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import time

    from alembic import command as alembic_command
    from alembic.config import Config
    from sqlalchemy.engine import URL

    from castle_steward_engine import (
        NoProviderConversationError,
        Supervisor,
        Turn,
        TurnFailedError,
    )
    from castle_steward_engine.agent_layer import DispatchResult
    from castle_steward_engine.store import Store, create_sqlite_engine
    from castle_steward_engine.testing import FakeAgentLayer, FakeTurnContext, FakeTurnOutcome
    from tests.conftest import LEAD, SPEC, DemoInput, DemoState, StepChoice

    # 1. Build a DB at an earlier Alembic revision (c423ef382b57) and migrate it to head.
    state_dir = tmp_path / "pinned-state"
    state_dir.mkdir()
    migrations_dir = Path(__file__).resolve().parent.parent / "castle_steward_engine" / "migrations"
    cfg = Config()
    cfg.set_main_option("script_location", str(migrations_dir))
    sa_eng = create_sqlite_engine(URL.create("sqlite", database=str(state_dir / "engine.db")))
    try:
        with sa_eng.begin() as conn:
            cfg.attributes["connection"] = conn
            alembic_command.upgrade(cfg, "c423ef382b57")
    finally:
        sa_eng.dispose()

    # 2. Seed a job pinned to an older engine version ("0.1.139") that hit exit 87 on its first
    #    turn (including an earlier failed turn on another node to verify next_nodes scoping).
    graph: Graph[DemoState] = Graph()
    graph.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(
            session="simplifier", prompt="simplify now", agent=SPEC, workdir=tmp_path
        ),
        then=lambda _s, reply: {"note": reply.note},
    ).entry("decide").edge("decide", END)
    wf = Workflow(name="pinned-wf", input=DemoInput, state=DemoState, graph=graph)

    def fail_once(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error="claude auth expired",
            )
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "pinned-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    fake_al = FakeAgentLayer({"pinned-wf": wf}, fail_once)
    with Engine(
        state_dir=state_dir,
        agent_layer=fake_al,
        workflows={"pinned-wf": wf},
        installed_version="0.1.139",
    ) as old_eng:
        job_id = old_eng.start("pinned-wf", {}).job_id
        with pytest.raises(TurnFailedError, match="claude auth expired"):
            old_eng.run(job_id)
        old_eng.resume(job_id)
        with pytest.raises(NoProviderConversationError):
            old_eng.run(job_id)
        old_sess = old_eng.store.get_session(job_id, "simplifier")
        assert old_sess is not None
        old_handle = old_sess.al_handle
        # Rewrite job_failed to match pre-upgrade 0.1.139 shape (turn_failed, no al_invocation_id).
        with old_eng.store._engine.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE events SET payload_json = json_set(payload_json, "
                "'$.error_kind', 'turn_failed', '$.al_invocation_id', NULL) "
                "WHERE type = 'job_failed'"
            )

    # 3. Run CLI `resume --allow-fresh-retry` under the upgraded engine ("0.1.140") using a fake
    #    `al` binary that exits 87 on `--continue <old_handle>` and returns a fresh reservation.
    al_log = tmp_path / "al.log"
    fake_al_bin = tmp_path / "fake-al"
    fake_al_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        f"with Path({str(al_log)!r}).open('a', encoding='utf-8') as fh:\n"
        "    fh.write(' '.join(args) + '\\n')\n"
        f"if '--continue' in args and {old_handle!r} in args:\n"
        "    sys.stderr.write('provider acceptance unknown\\n')\n"
        "    sys.exit(87)\n"
        "if args[-2:] == ['dispatch', 'reserve']:\n"
        "    print(json.dumps({\n"
        "        'handle': 'h-fresh', 'invocation_id': 'inv-fresh', 'state': 'reserved',\n"
        "    }))\n"
        "    sys.exit(0)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_al_bin.chmod(0o755)
    monkeypatch.setenv("STEW_ENGINE_AGENT_LAYER_EXECUTABLE", str(fake_al_bin))
    monkeypatch.setattr("castle_steward_engine.version.installed_version", lambda: "0.1.140")

    assert main(["--state-dir", str(state_dir), "resume", str(job_id), "--allow-fresh-retry"]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["phase"] == "queued" and resumed["last_error"] is None
    assert len(resumed["active_turns"]) == 1
    assert resumed["active_turns"][0]["al_handle"] == "h-fresh"
    assert resumed["active_turns"][0]["al_invocation_id"] == "inv-fresh"
    assert resumed["active_turns"][0]["status"] == "reserved"
    assert resumed["active_turns"][0]["attempt"] == 2
    assert f"dispatch reserve --continue {old_handle}" in al_log.read_text(encoding="utf-8")

    # Reject --allow-fresh-retry on the now-queued job.
    assert main(["--state-dir", str(state_dir), "resume", str(job_id), "--allow-fresh-retry"]) == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "JobStateError" and "not failed or paused" in err["message"]

    # 4. Verify upgraded Supervisor ("0.1.140") selects the pinned "0.1.139" runner Python!
    install_root = tmp_path / "install"
    invoked_file = tmp_path / "pinned-runner.txt"
    pinned_py = install_root / "versions/0.1.139/venv/bin/python"
    pinned_py.parent.mkdir(parents=True)
    pinned_py.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{invoked_file}"\n', encoding="utf-8")
    pinned_py.chmod(0o755)
    with Supervisor(
        state_dir,
        max_runners=2,
        poll_interval_seconds=60.0,
        workflows={"pinned-wf": wf},
        installed_version="0.1.140",
        install_root=install_root,
    ) as sup:
        assert sup._resolve_runner_python(sup.store.get_job(job_id)) == pinned_py
        deadline = time.monotonic() + 5.0
        while not invoked_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert str(job_id) in invoked_file.read_text(encoding="utf-8")

    # 5. Verify the pinned "0.1.139" runner adopts the pre-reserved attempt 2 via `start()`
    #    (never calling `reserve_continue` again!) and completes the job.
    class _NoContinueFakeAL(FakeAgentLayer):
        def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult:
            raise AssertionError("Pinned runner must adopt RESERVED turn without reserve_continue")

    pinned_al = _NoContinueFakeAL({"pinned-wf": wf}, fail_once)
    with Engine(
        state_dir=state_dir,
        agent_layer=pinned_al,
        workflows={"pinned-wf": wf},
        installed_version="0.1.139",
    ) as pinned_eng:
        done = pinned_eng.run(job_id)
    assert done.phase == "completed" and done.state is not None
    assert done.state["note"] == "pinned-ok"
    assert len(pinned_al.calls) == 1
    assert pinned_al.calls[0].handle == "h-fresh"
    assert pinned_al.calls[0].invocation_id == "inv-fresh"
    assert pinned_al.calls[0].is_continue is False
    # Verify Store opens cleanly at head without needing any new migration.
    st = Store(state_dir, create=False)
    st.close()
