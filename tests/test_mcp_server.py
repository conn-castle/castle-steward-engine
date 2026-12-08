"""Tests for MCP server session directory configuration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from castle_steward_engine.mcp_server import SessionDir, _ask_tool_schema
from castle_steward_engine.workflow import ASK_TOOL_MODELS


def test_ask_tool_schemas_include_field_guidance() -> None:
    for tool_name, model in ASK_TOOL_MODELS.items():
        props = _ask_tool_schema(model)["properties"]
        assert props["question"].get("description"), f"{tool_name} missing question guidance"
        assert props["context"].get("description"), f"{tool_name} missing context guidance"
        assert "is_escalation" not in props and "version" not in props


def test_session_dir_forwards_pythonpath_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    s1 = SessionDir(tmp_path / "s1")
    s1.init(workflow="demo", role="lead")
    env1 = json.loads(s1.mcp_config_path.read_text(encoding="utf-8"))["mcpServers"][
        "castle-steward"
    ]["env"]
    assert "PATH" in env1 and "PYTHONPATH" not in env1

    monkeypatch.setenv("PYTHONPATH", "/custom/workflows")
    s2 = SessionDir(tmp_path / "s2")
    s2.init(workflow="demo", role="lead")
    env2 = json.loads(s2.mcp_config_path.read_text(encoding="utf-8"))["mcpServers"][
        "castle-steward"
    ]["env"]
    assert env2["PYTHONPATH"] == "/custom/workflows"
