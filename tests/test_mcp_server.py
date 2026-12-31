"""Tests for MCP server session directory configuration."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from castle_steward_engine.mcp_server import SessionToolHost
from castle_steward_engine.runtime.session_files import SessionDir, SessionMeta
from castle_steward_engine.sdk.roles import ASK_TOOL_MODELS, Role


def test_ask_tool_schemas_include_field_guidance(tmp_path: Path) -> None:
    host = SessionToolHost(tmp_path / "ask-tools", Role(name="lead", can_ask_human=True))
    tools = {t.name: t for t in host.list_tools()}
    assert set(ASK_TOOL_MODELS) == {
        "request_human_input",
        "request_human_code_review",
        "request_human_html_review",
    }
    ask_desc = tools["request_human_input"].description or ""
    assert all(tok in ask_desc for tok in ("answer", "confirmation", "options", "context"))
    html_desc = tools["request_human_html_review"].description or ""
    assert all(
        word in html_desc
        for word in ("rendered", "sibling assets", "web page", "approval", "comments")
    )
    for tool_name in ASK_TOOL_MODELS:
        desc = tools[tool_name].description or ""
        assert all(
            tok in desc
            for tok in ("Blocking:", "check_done", "plain language", "self-contained", "rejected")
        )
        schema = tools[tool_name].input_schema
        props = schema["properties"]
        assert props["context"].get("description"), f"{tool_name} missing context guidance"
        assert "HTTP(S)" in props["links"]["description"]
        link = schema["$defs"][props["links"]["items"]["$ref"].split("/")[-1]]
        assert set(link["properties"]) == set(link["required"]) == {"url", "label"}
        forbidden = {"is_escalation", "version", "badge", "subject", "stats", "meta", "details"}
        assert not (forbidden & set(props))
        assert not ({"WaitBadge", "WaitStat", "DetailSection"} & set(schema.get("$defs", {})))
        if tool_name == "request_human_input":
            assert props["questions"].get("description")
            q_props = schema["$defs"]["Question"]["properties"]
            assert q_props["prompt"].get("description") and q_props["options"].get("description")
        else:
            assert props["question"].get("description"), f"{tool_name} missing question guidance"


def test_tools_list_wire_metadata(tmp_path: Path) -> None:
    tool_only = Role(name="r", tools={"submit_pr_review": SessionMeta}, can_ask_human=False)
    check_backed = Role(name="c", checks={"pr": SessionMeta.model_validate})
    asks = {
        "request_human_input": "Request Human Input",
        "request_human_code_review": "Request Code Review",
        "request_human_html_review": "Request HTML Review",
    }
    submits = {"submit_pr_review": "Submit PR Review"}
    for role, titles in ((tool_only, submits), (check_backed, asks)):
        result = asyncio.run(SessionToolHost(tmp_path, role).handle_list_tools(None, None))
        tools = json.loads(result.model_dump_json(by_alias=True))["tools"]
        expected = titles | {"check_done": "Check Turn Completion"}
        assert {tool["name"]: tool["title"] for tool in tools} == expected
        for tool in tools:
            external = role is check_backed and tool["name"] == "check_done"
            hints = {"readOnlyHint": False, "idempotentHint": False}
            hints |= {"destructiveHint": external, "openWorldHint": external}
            assert hints.items() <= tool["annotations"].items()
            assert tool["_meta"] == {"anthropic/alwaysLoad": True, "antigravity/alwaysLoad": True}


def test_agent_decisions(tmp_path: Path) -> None:
    turn, _ = SessionDir(tmp_path).prepare_turn(
        turn_key="test", attempt=1, expects_tool="submit", context={}, prompt="Ask"
    )
    host = SessionToolHost(tmp_path, Role(name="lead", can_ask_human=True))
    daily = dict(id="daily", label="Daily", pros=["Quiet"], cons=["Delayed"])
    live = dict(id="live", label="Live", pros=["Timely"], cons=["Noisy"])
    advice = dict(option_id="daily", rationale="Reports can wait.")
    for options, recommendation, error in (
        ([daily, live], None, True),
        ([daily, dict(live, pros=[])], advice, True),
        ([daily, dict(live, cons=[" "])], advice, True),
        ([daily, live], dict(advice, option_id="other"), True),
        ([daily, live], dict(advice, rationale=" "), True),
        ([], None, False),
        ([dict(id="ok", label="Confirm")], None, False),
        ([daily, live], advice, False),
    ):
        question = dict(prompt="Report frequency?", options=options, recommendation=recommendation)
        result = host.call_tool("request_human_input", {"questions": [question]})
        assert result.is_error == error, result.text
    assert (
        json.loads((turn / "question.json").read_text())["questions"][0]["recommendation"] == advice
    )


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("missing.html", "No regular file"),
        ("dir.html", "No regular file"),
        ("image.png", "Not an .html or .htm file"),
        ("build/../index.html", None),
        ("loop.html", "Cannot inspect"),
        ("alias/../preview.html", None),
        ("page.HTM", None),
    ],
)
def test_local_html_review(tmp_path: Path, name: str, error: str | None) -> None:
    path = tmp_path / name
    if name == "dir.html":
        path.mkdir()
    elif name == "loop.html":
        path.symlink_to(path)
    elif name != "missing.html":
        (tmp_path / path.name).touch()
    if name.startswith("alias/"):
        target = tmp_path / "other" / "build"
        target.mkdir(parents=True)
        (tmp_path / "alias").symlink_to(target)
    turn, _ = SessionDir(tmp_path).prepare_turn(
        turn_key="test", attempt=1, expects_tool="submit", context={}, prompt="Review"
    )
    host = SessionToolHost(tmp_path, Role(name="lead", can_ask_human=True))
    result = host.call_tool(
        "request_human_html_review",
        {"question": "Approve?", "page": {"type": "file", "path": str(path)}},
    )
    assert result.is_error == (error is not None)
    assert (turn / "question.json").exists() == (error is None)
    if error:
        assert error in result.text and str(path) in result.text
    else:
        recorded = json.loads((turn / "question.json").read_text())["page"]["path"]
        assert recorded == str(tmp_path / path.name)
        subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                "import {parseSource} from './.agent-layer/skills-imported/"
                "request-human-html-review/scripts/html_review.mjs';"
                "import assert from 'node:assert/strict';"
                "assert.equal(parseSource(process.argv[1]).path,"
                "parseSource(process.argv[2]).path);",
                str(path),
                recorded,
            ],
            check=True,
        )


def test_session_dir_forwards_pythonpath_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    s1 = SessionDir(tmp_path / "s1")
    s1.init(workflow="demo", role="lead")
    srv1 = json.loads(s1.mcp_config_path.read_text(encoding="utf-8"))["mcpServers"][
        "castle-steward"
    ]
    assert srv1["args"][0] == "-P"
    assert "PATH" in srv1["env"] and "PYTHONPATH" not in srv1["env"]

    monkeypatch.setenv("PYTHONPATH", "/custom/workflows")
    s2 = SessionDir(tmp_path / "s2")
    s2.init(workflow="demo", role="lead")
    srv2 = json.loads(s2.mcp_config_path.read_text(encoding="utf-8"))["mcpServers"][
        "castle-steward"
    ]
    assert srv2["args"][0] == "-P" and srv2["env"]["PYTHONPATH"] == "/custom/workflows"
