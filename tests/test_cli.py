"""CLI, EngineSettings, and real stdio `stew-engine mcp` smoke tests."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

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


def test_cli_workflows_settings_start_inspect_and_stop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["workflows"]) == 0
    wfs = json.loads(capsys.readouterr().out)
    assert {(item["name"], item["version"]) for item in wfs} >= {
        ("code-and-ship", "0.0.9"),
        ("code", "0.0.9"),
        ("ship", "0.0.9"),
        ("single-agent-code", "0.0.9"),
    }

    env_state = tmp_path / "env-state"
    cli_state = tmp_path / "cli-state"
    monkeypatch.setenv("STEW_ENGINE_STATE_DIR", str(env_state))
    monkeypatch.setenv("STEW_ENGINE_AGENT_LAYER_EXECUTABLE", "custom-al")
    # Verify STEW_ENGINE_CODING_* env vars do not trip EngineSettings(extra="forbid").
    monkeypatch.setenv("STEW_ENGINE_CODING_MAX_AUTO_RESOLUTIONS", "0")
    settings = EngineSettings()
    assert settings.state_dir == env_state and settings.agent_layer_executable == "custom-al"

    inp = json.dumps({"task": "demo", "checkout": str(tmp_path)})
    # Uses STEW_ENGINE_STATE_DIR when --state-dir is omitted
    assert main(["start", "code-and-ship", "--input", inp]) == 0
    job_id = json.loads(capsys.readouterr().out)["job_id"]
    assert (env_state / "engine.db").is_file()

    assert main(["inspect", job_id]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "pending"
    assert main(["inspect", job_id, "--waits"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["events", job_id]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["events", "00000000-0000-0000-0000-000000000000"]) == 1
    assert json.loads(capsys.readouterr().err)["error"] == "JobNotFoundError"

    assert main(["stop", job_id]) == 0
    capsys.readouterr()
    assert main(["inspect", job_id]) == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "stopped"

    # Explicit --state-dir overrides STEW_ENGINE_STATE_DIR
    assert main(["--state-dir", str(cli_state), "start", "code-and-ship", "--input", inp]) == 0
    capsys.readouterr()
    assert (cli_state / "engine.db").is_file()

    # Verify --after-seq and --limit against real Engine-emitted events.
    g: Graph[_TinyState] = Graph()
    g.step("prep", lambda _s, _j: {}).entry("prep").edge("prep", END)
    wf = Workflow(name="tiny", version="1", input=_TinyInput, state=_TinyState, graph=g)
    with Engine(state_dir=cli_state, workflows={"tiny": wf}) as eng:
        ev_jid = eng.start("tiny", {})
        eng.run(ev_jid)
    assert (
        main(
            [
                "--state-dir",
                str(cli_state),
                "events",
                str(ev_jid),
                "--after-seq",
                "1",
                "--limit",
                "1",
            ]
        )
        == 0
    )
    ev_out = json.loads(capsys.readouterr().out)
    assert len(ev_out) == 1 and ev_out[0]["seq"] == 2 and ev_out[0]["type"] == "step_started"

    for cmd, flag in (
        (["start", "code-and-ship"], "--input"),
        (["reply", job_id, "w"], "--value"),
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
        context={"checkout": str(repo), "baseline": sha, "finding_ids": ["r-1"]},
        prompt="address review",
    )

    async def _exercise() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "castle_steward_engine", "mcp", "--session-dir", str(session.path)],
        )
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
                "ask",
                "ask_choice",
                "ask_code_review",
                "ask_html_review",
                "check_done",
            ]
            for tool in listed:
                if tool.name.startswith("ask"):
                    assert not ({"is_escalation", "version"} & set(tool.input_schema["properties"]))
            before = await client.call_tool("check_done", {})
            assert "Incomplete" in before.content[0].text  # type: ignore[union-attr]
            ok = await client.call_tool(
                "submit_review_response",
                {
                    "head_sha": sha,
                    "responses": [
                        {"finding_id": "r-1", "disposition": "deferred", "reason": "follow-up"}
                    ],
                },
            )
            assert not ok.is_error
            conflict = await client.call_tool("ask", {"question": "too late?"})
            assert conflict.is_error
            after = await client.call_tool("check_done", {})
            assert not after.is_error
            assert "Complete" in after.content[0].text  # type: ignore[union-attr]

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
                {"head_sha": sha, "responses": []},
            )
            assert inactive.is_error
            assert "check_done" in inactive.content[0].text  # type: ignore[union-attr]

    asyncio.run(_exercise())
