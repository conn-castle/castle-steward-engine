"""Tests for workflow Role and Graph validation."""

from __future__ import annotations

import pytest

from castle_steward_engine.sdk.graph import END, Graph, GraphPlan
from castle_steward_engine.sdk.providers import SandboxMode
from castle_steward_engine.sdk.roles import Role, Turn
from tests.conftest import WORKER, DemoState, StepChoice, WorkItem, WorkResult


def test_role_and_graph_validation() -> None:
    for builtin in (
        "request_human_input",
        "request_human_code_review",
        "request_human_html_review",
    ):
        with pytest.raises(ValueError, match="built-in"):
            Role(name="r", tools={builtin: StepChoice})
    with pytest.raises(ValueError, match="multiple tools"):
        Role(name="r", tools={"a": StepChoice, "b": StepChoice})
    with pytest.raises(ValueError, match="Invalid tool name"):
        Role(name="r", tools={"bad name": StepChoice})
    with pytest.raises(ValueError, match="built-in"):
        Role(name="r", checks={"check_done": lambda _c: StepChoice(go=True, note="x")})
    with pytest.raises(ValueError, match="Invalid check name"):
        Role(name="r", checks={"bad check": lambda _c: StepChoice(go=True, note="x")})
    with pytest.raises(ValueError, match="not registered"):
        WORKER.tool_name(StepChoice)
    with pytest.raises(ValueError, match="not registered"):
        WORKER.check_fn("missing")

    # Branch directly off a fan_out target is rejected
    g_fo: Graph[DemoState] = Graph()
    g_fo.step("src", lambda _s, _j: {}).step("dst", lambda _s, _j: {}).entry("src")
    g_fo.fan_out("src", "dst", WorkItem, lambda _s: [WorkItem(label="a")])
    g_fo.branch("dst", lambda _s: "end", {"end": END})
    with pytest.raises(ValueError, match="fan-out target"):
        g_fo.validate()

    for g_jobs in (
        Graph[DemoState]().jobs("dst", ask=lambda _s: [], then=lambda _s, _r: {}),
        Graph[DemoState]().spawn("dst", ask=lambda _s: []),
    ):
        g_jobs.step("src", lambda _s, _j: {})
        g_jobs.entry("src").fan_out("src", "dst", WorkItem, lambda _s: []).edge("dst", END)
        with pytest.raises(ValueError, match="Jobs node 'dst' cannot be a fan-out target"):
            g_jobs.validate()

    # Multiple outgoing routing declarations from one node are rejected
    for setup in (
        lambda g: g.edge("a", "b").edge("a", END),
        lambda g: g.edge("a", "b").branch("a", lambda _s: "x", {"x": END}),
        lambda g: g.branch("a", lambda _s: "x", {"x": END}).fan_out(
            "a", "b", WorkItem, lambda _s: []
        ),
    ):
        g_dup: Graph[DemoState] = Graph()
        g_dup.step("a", lambda _s, _j: {}).step("b", lambda _s, _j: {}).entry("a")
        setup(g_dup)
        with pytest.raises(ValueError, match="multiple outgoing"):
            g_dup.validate()

    # AgentNode.expects and check must match role registrations
    for agent_kwargs, match in (
        ({"expects": StepChoice}, "not in role"),
        ({"expects": WorkResult, "check": "missing"}, "references check"),
    ):
        g_agent: Graph[DemoState] = Graph()
        g_agent.agent(
            "a",
            role=WORKER,
            ask=lambda _s: Turn(session="w", prompt="p"),
            then=lambda _s, _r: {},
            **agent_kwargs,
        ).entry("a").edge("a", END)
        with pytest.raises(ValueError, match=match):
            g_agent.validate()

    # Dead-end and unreachable nodes are rejected
    g_dead: Graph[DemoState] = Graph()
    g_dead.step("a", lambda _s, _j: {}).step("b", lambda _s, _j: {}).entry("a").edge("a", "b")
    with pytest.raises(ValueError, match="no outgoing route"):
        g_dead.validate()

    g_unreach: Graph[DemoState] = Graph()
    g_unreach.step("a", lambda _s, _j: {}).step("orphan", lambda _s, _j: {}).entry("a")
    g_unreach.edge("a", END).edge("orphan", END)
    with pytest.raises(ValueError, match="unreachable"):
        g_unreach.validate()

    # Plain edge, branch, or entry targeting a fan_out destination is rejected
    for wire, match in (
        (lambda g: g.edge("a", "w"), "edge or branch"),
        (lambda g: g.branch("a", lambda _s: "x", {"x": "b", "y": "w"}), "edge or branch"),
    ):
        g_bad_fo: Graph[DemoState] = Graph()
        g_bad_fo.step("a", lambda _s, _j: {}).step("b", lambda _s, _j: {}).step(
            "w", lambda _s, _j: {}
        ).entry("a")
        wire(g_bad_fo)
        g_bad_fo.fan_out("b", "w", WorkItem, lambda _s: []).edge("w", END)
        with pytest.raises(ValueError, match=match):
            g_bad_fo.validate()

    g_fo_entry: Graph[DemoState] = Graph()
    g_fo_entry.step("a", lambda _s, _j: {}).entry("a").fan_out("a", "a", WorkItem, lambda _s: [])
    with pytest.raises(ValueError, match="entry node"):
        g_fo_entry.validate()

    plan = Graph[DemoState]().step("a", lambda _s, _j: {}).entry("a").edge("a", END).freeze()
    with pytest.raises(ValueError, match="different key 'b'"):
        GraphPlan("b", {"b": plan.nodes["a"]}, {"b": plan.routes["a"]})

    assert Turn(session="w", prompt="p").sandbox is SandboxMode.HOST
    with pytest.raises(ValueError, match="container"):
        Turn(session="w", prompt="p", sandbox="container")  # type: ignore[arg-type]
