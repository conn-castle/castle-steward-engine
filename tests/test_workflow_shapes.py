"""Snapshot guard flagging breaking vs additive workflow node/schema changes."""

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


def _collect_refs(obj: Any, defs: dict[str, Any], out: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        ref = obj.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.removeprefix("#/$defs/")
            if name in defs and name not in out:
                out[name] = defs[name]
                _collect_refs(defs[name], defs, out)
        for value in obj.values():
            _collect_refs(value, defs, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_refs(item, defs, out)


def _field_hashes(schema: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    defs = schema.get("$defs", {})
    fields: dict[str, str] = {}
    for name, prop in sorted(schema.get("properties", {}).items()):
        referenced: dict[str, Any] = {}
        _collect_refs(prop, defs, referenced)
        payload = _strip_docs({"prop": prop, "$defs": referenced})
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        fields[name] = digest
    return fields, sorted(schema.get("required", ()))


def _current_shapes() -> dict[str, Any]:
    shapes: dict[str, Any] = {}
    for name, wf in sorted(load_workflows().items()):
        in_fields, in_req = _field_hashes(wf.input.model_json_schema())
        st_fields, st_req = _field_hashes(wf.state.model_json_schema())
        shapes[name] = {
            "nodes": sorted(wf.graph.nodes),
            "input_fields": in_fields,
            "input_required": in_req,
            "state_fields": st_fields,
            "state_required": st_req,
        }
    return shapes


def _breaking_reasons(name: str, expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    removed_nodes = sorted(set(expected["nodes"]) - set(actual["nodes"]))
    if removed_nodes:
        reasons.append(f"{name}: removed/renamed nodes {removed_nodes}")
    for prefix in ("input", "state"):
        exp_f, act_f = expected[f"{prefix}_fields"], actual[f"{prefix}_fields"]
        removed = sorted(set(exp_f) - set(act_f))
        changed = sorted(k for k in set(exp_f) & set(act_f) if exp_f[k] != act_f[k])
        newly_req = sorted(set(actual[f"{prefix}_required"]) - set(expected[f"{prefix}_required"]))
        if removed:
            reasons.append(f"{name}: removed {prefix} fields {removed}")
        if changed:
            reasons.append(f"{name}: changed {prefix} fields {changed}")
        if newly_req:
            reasons.append(f"{name}: newly required {prefix} fields {newly_req}")
    return reasons


def test_workflow_shapes_match_snapshot() -> None:
    expected: dict[str, Any] = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    actual = _current_shapes()
    if actual == expected:
        return
    breaking = [f"removed workflow {name!r}" for name in sorted(set(expected) - set(actual))]
    for name in sorted(set(expected) & set(actual)):
        breaking.extend(_breaking_reasons(name, expected[name], actual[name]))
    if breaking:
        pytest_msg = (
            "BREAKING workflow shape change detected:\n  - "
            + "\n  - ".join(breaking)
            + "\nDrain active jobs before deploy or keep a temporary bridge, "
            f"then update {SNAPSHOT_PATH.name}."
        )
        raise AssertionError(pytest_msg)
    raise AssertionError(
        f"Additive workflow shape change detected (safe for active jobs). "
        f"Refresh {SNAPSHOT_PATH.name}."
    )
