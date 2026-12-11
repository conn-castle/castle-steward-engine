"""Snapshot guard for workflow nodes, branch targets, and schemas."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from castle_steward_engine import load_workflows

SNAPSHOT_PATH = Path(__file__).with_name("workflow_shapes.json")


def _strip_docs(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_docs(v)
            for k, v in obj.items()
            if not (k in ("description", "title") and isinstance(v, str))
        }
    if isinstance(obj, list):
        return [_strip_docs(item) for item in obj]
    return obj


def _shape_hash(shape: dict[str, Any]) -> str:
    canonical = json.dumps(shape, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _current_shapes() -> dict[str, Any]:
    return {
        name: {
            "nodes": sorted(wf.graph.nodes),
            "branches_sha256": _shape_hash({b.src: b.targets for b in wf.graph.branches}),
            "input_schema_sha256": _shape_hash(_strip_docs(wf.input.model_json_schema())),
            "state_schema_sha256": _shape_hash(_strip_docs(wf.state.model_json_schema())),
        }
        for name, wf in sorted(load_workflows().items())
    }


def test_workflow_shapes_match_snapshot() -> None:
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    actual = _current_shapes()
    assert actual == expected, (
        "Workflow shape changed. If breaking (removed/renamed node or removed/narrowed/changed "
        "state or input field), drain active jobs before deploy or keep a temporary bridge; "
        f"then update {SNAPSHOT_PATH.name}."
    )
