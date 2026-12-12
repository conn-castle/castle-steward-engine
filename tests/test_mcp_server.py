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
    ask_desc = tools["ask"].description or ""
    assert "options" in ask_desc and "context" in ask_desc and "prose" in ask_desc
    for tool_name in ASK_TOOL_MODELS:
        schema = tools[tool_name].input_schema
        props = schema["properties"]
        assert props["context"].get("description"), f"{tool_name} missing context guidance"
        assert "is_escalation" not in props and "version" not in props
        if tool_name == "ask":
            assert props["questions"].get("description")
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
