"""Tests for MCP server session directory configuration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from castle_steward_engine.mcp_server import SessionDir, SessionToolHost
from castle_steward_engine.workflow import ASK_TOOL_MODELS, Role


def test_ask_tool_schemas_include_field_guidance(tmp_path: Path) -> None:
    host = SessionToolHost(tmp_path / "ask-tools", Role(name="lead", can_ask_human=True))
    tools = {t.name: t for t in host.list_tools()}
    assert set(ASK_TOOL_MODELS) == {
        "request_human_input",
        "request_human_code_review",
        "request_human_html_review",
    }
    assert not ({"ask", "ask_code_review", "ask_html_review"} & set(tools))

    ask_desc = tools["request_human_input"].description or ""
    assert "Ask or answer" in ask_desc
    assert "confirmation" in ask_desc and "decision" in ask_desc
    assert "options" in ask_desc and "context" in ask_desc and "prose" in ask_desc

    for tool_name in ASK_TOOL_MODELS:
        desc = tools[tool_name].description or ""
        assert "Blocking:" in desc
        assert "no further work happens until the human replies" in desc
        assert "check_done" in desc and "end your turn" in desc
        assert "self-contained" in desc

        schema = tools[tool_name].input_schema
        props = schema["properties"]
        assert props["context"].get("description"), f"{tool_name} missing context guidance"
        assert "is_escalation" not in props and "version" not in props
        if tool_name == "request_human_input":
            q_field_desc = props["questions"].get("description", "")
            assert q_field_desc and "avoid bundling unrelated decisions" in q_field_desc
            q_props = schema["$defs"]["Question"]["properties"]
            assert q_props["prompt"].get("description") and q_props["options"].get("description")
        else:
            assert props["question"].get("description"), f"{tool_name} missing question guidance"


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
