"""End-to-end tests for Engine execution, waits, nudges, crash recovery, and run feeds."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pytest
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    model_validator,
)

from castle_steward_engine import (
    END,
    AgentLayerError,
    AgentSpec,
    CostKind,
    DetailSection,
    Engine,
    EngineError,
    Evaluation,
    Graph,
    IncompleteWorkError,
    JobBusyError,
    JobInfo,
    JobNotFoundError,
    JobStateError,
    NodeSummary,
    QuotaReading,
    QuotaSnapshot,
    RerouteResult,
    Role,
    StaleWaitError,
    Turn,
    TurnFailedError,
    TurnUsage,
    UnknownWaitError,
    WaitGatekeeper,
    Workflow,
    _retry,
    events,
    waits,
)
from castle_steward_engine.cli import main as cli_main
from castle_steward_engine.store import JobRecord
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeTurnContext,
    FakeTurnOutcome,
    SimulatedCrash,
)
from tests.conftest import (
    LEAD,
    SPEC,
    WORKER,
    DemoInput,
    DemoState,
    FinalReport,
    StepChoice,
    WorkItem,
    WorkResult,
)


def _q_wait(prompt: str) -> waits.QuestionsWait:
    return waits.QuestionsWait(questions=(waits.Question(prompt=prompt),))


def _make_workflow(
    on_step: Any = None,
    workdir: Path | None = None,
    lead_skills: tuple[str, ...] | None = None,
    finish_skills: tuple[str, ...] | None = None,
) -> Workflow:
    g: Graph[DemoState] = Graph()

    def _prep(s: DemoState, info: JobInfo) -> dict[str, Any]:
        if on_step:
            on_step(info)
        return {"iteration": s.iteration + 1}

    g.step("prep", _prep)
    g.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda s: Turn(
            session="lead",
            prompt=f"iter {s.iteration}",
            agent=SPEC,
            workdir=workdir,
            allowed_skills=lead_skills,
        ),
        then=lambda _s, r: {"note": r.note},
    )
    g.agent(
        "work",
        role=WORKER,
        expects=WorkResult,
        ask=lambda item: Turn(
            session=f"w-{item.label}", prompt=item.label, agent=SPEC, workdir=workdir
        ),
        then=lambda _item, r: {"results": [r.value]},
    )
    g.wait(
        "confirm",
        ask=lambda s: waits.QuestionsWait(
            questions=(
                waits.Question(
                    prompt=f"ok {len(s.results)}?",
                    allow_other=False,
                    options=(
                        waits.Option(id="yes", label="Approve", note=waits.NotePolicy.NONE),
                        waits.Option(id="no", label="Reject", note=waits.NotePolicy.NONE),
                    ),
                ),
            ),
            version=f"iter-{s.iteration}",
        ),
        then=lambda _s, r: {"approved": r.answers[0].choice == "yes"},
    )
    g.agent(
        "finish",
        role=LEAD,
        expects=FinalReport,
        ask=lambda s: Turn(
            session="lead",
            prompt=f"finish {s.results}",
            agent=SPEC,
            workdir=workdir,
            allowed_skills=finish_skills,
        ),
        then=lambda _s, r: {"summary": r.summary},
    )
    g.entry("prep")
    g.edge("prep", "decide")
    g.fan_out("decide", "work", WorkItem, lambda s: [WorkItem(label=x) for x in s.input.items])
    g.edge("work", "confirm")
    g.branch(
        "confirm",
        lambda s: "loop" if s.iteration < s.input.loops else "done",
        {"loop": "prep", "done": "finish"},
    )
    g.edge("finish", END)
    return Workflow(name="demo", input=DemoInput, state=DemoState, graph=g)


def test_fanout_parallel_ask_partial_reply_exclusivity_and_loop(tmp_path: Path) -> None:
    seen_quota: list[QuotaSnapshot] = []
    wf = _make_workflow(
        workdir=tmp_path, on_step=lambda info: seen_quota.append(info.agent_quota())
    )
    asked: set[str] = set()
    lead_tools: list[str] = []

    def handler(ctx: FakeTurnContext) -> None:
        tool = ctx.active_turn.expects_tool
        if tool == "submit_choice":
            lead_tools[:] = ctx.list_tools()
            assert ctx.call_tool("submit_report", {"summary": "early"}).is_error
            assert "Incomplete" in ctx.call_tool("check_done", {}).text
            assert not ctx.call_tool("submit_choice", {"go": True, "note": "ok"}).is_error
            assert ctx.call_tool("request_human_input", {"questions": []}).is_error
            assert "Complete" in ctx.call_tool("check_done", {}).text
        elif tool == "submit_work":
            label = ctx.prompt if not ctx.is_continue else ("x" if "from-x" in ctx.prompt else "y")
            if ctx.handle not in asked and not ctx.is_continue:
                asked.add(ctx.handle)
                assert not ctx.call_tool("submit_work", {"value": label}).is_error
                ask = ctx.call_tool(
                    "request_human_input", {"questions": [{"prompt": f"need {label}?"}]}
                )
                assert not ask.is_error and "call 'submit_work' again" in ask.text
                turn_dir = Path(ctx.active_turn.turn_dir)
                assert not (turn_dir / "submission.json").exists()
                history = (turn_dir / "history.jsonl").read_text(encoding="utf-8")
                assert "(cleared prior submission)" in history.splitlines()[-1]
                assert ctx.call_tool("submit_work", {"value": "bad"}).is_error
                assert "Waiting for human input" in ctx.call_tool("check_done", {}).text
                return
            ctx.call_tool("submit_work", {"value": ctx.prompt.splitlines()[-1]})
        else:
            assert ctx.is_continue
            ctx.call_tool("submit_report", {"summary": "all done"})

    expected_quota = QuotaSnapshot(by_agent={"codex": QuotaReading(pace_ratio=0.4)})
    al = FakeAgentLayer({"demo": wf}, handler, quota=lambda _wd: expected_quota)
    with Engine(state_dir=tmp_path, agent_layer=al, workflows={"demo": wf}) as eng:
        jid = eng.start("demo", {"items": ["x", "y"], "loops": 1}).job_id
        st = eng.run(jid)
        assert seen_quota == [expected_quota]
        assert st.phase == "waiting" and len(st.pending_waits) == 2
        w1, w2 = st.pending_waits
        assert isinstance(w1.wait, waits.QuestionsWait) and isinstance(w2.wait, waits.QuestionsWait)
        assert {w.session_name for w in (w1, w2)} == {"w-x", "w-y"}
        assert all(w.wait.context is None for w in (w1, w2))
        for bad_reply in ("bare", {"answers": [{"text": "   "}]}):
            with pytest.raises(ValidationError):
                eng.reply(jid, w1.wait_id, bad_reply)  # type: ignore[arg-type]
        ans1 = f"from-{'x' if 'need x' in w1.wait.questions[0].prompt else 'y'}"
        eng.reply(jid, w1.wait_id, {"answers": [{"text": ans1}]})
        st = eng.run(jid)
        assert st.phase == "waiting" and len(st.pending_waits) == 1
        rem = st.pending_waits[0]
        assert rem.wait_id == w2.wait_id and isinstance(rem.wait, waits.QuestionsWait)
        ans2 = f"from-{'x' if 'need x' in rem.wait.questions[0].prompt else 'y'}"
        eng.reply(jid, rem.wait_id, {"answers": [{"text": ans2}]})

        st = eng.run(jid)
        confirm = st.pending_waits[0]
        assert st.phase == "waiting" and confirm.node == "confirm"
        assert isinstance(confirm.wait, waits.QuestionsWait) and confirm.wait.version == "iter-1"
        wid = confirm.wait_id
        with pytest.raises(ValidationError):
            eng.reply(jid, wid, {"answers": [{"choice": "yes"}], "extra": 1})
        with pytest.raises(ValidationError, match="unknown choice"):
            eng.reply(jid, wid, {"answers": [{"choice": "maybe"}]})
        with pytest.raises(StaleWaitError):
            eng.reply(jid, wid, {"answers": [{"choice": "yes"}]}, version="iter-0")
        with pytest.raises(UnknownWaitError):
            eng.reply(jid, "missing", {"answers": [{"choice": "yes"}]})
        eng.reply(jid, wid, {"answers": [{"choice": "yes"}]}, version="iter-1")

        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        assert sorted(str(v) for v in st.state["results"]) == ["from-x", "from-y"]  # type: ignore[union-attr]
        assert lead_tools == [
            "submit_choice",
            "submit_report",
            "request_human_input",
            "request_human_code_review",
            "request_human_html_review",
            "check_done",
        ]


def test_errors_nudge_empty_fanout_and_missing_workdir(tmp_path: Path) -> None:
    wf_no_wd = _make_workflow(workdir=None)
    al = FakeAgentLayer({"demo": wf_no_wd}, lambda _c: None)
    with Engine(state_dir=tmp_path / "s1", agent_layer=al, workflows={"demo": wf_no_wd}) as eng:
        jid = eng.start("demo", {"items": ["a"]}).job_id
        with pytest.raises(EngineError, match="workdir"):
            eng.run(jid)

    mode = {"nudge_submit": True}

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.expects_tool == "submit_choice":
            if not ctx.is_continue:
                if mode["nudge_submit"]:
                    assert ctx.call_tool("submit_choice", {}).is_error
                return FakeTurnOutcome()
            assert ctx.prompt == (
                "Your turn ended without a valid submit_choice submission. "
                "Before you end your turn, you must call check_done "
                "and it must confirm that you are done."
            )
            if mode["nudge_submit"]:
                ctx.call_tool("submit_choice", {"go": True, "note": "nudged"})
            return FakeTurnOutcome()
        ctx.call_tool("submit_work", {"value": ctx.prompt})
        return FakeTurnOutcome()

    wf = _make_workflow(workdir=tmp_path)
    al2 = FakeAgentLayer({"demo": wf}, handler)
    with Engine(state_dir=tmp_path / "s2", agent_layer=al2, workflows={"demo": wf}) as eng:
        j1 = eng.start("demo", {"items": ["a"]}).job_id
        st = eng.run(j1)
        assert st.phase == "waiting" and st.state is not None and st.state["note"] == "nudged"

        j_empty = eng.start("demo", {"items": []}).job_id
        with pytest.raises(EngineError, match="no items"):
            eng.run(j_empty)

        mode["nudge_submit"] = False
        calls_before = len(al2.calls)
        j2 = eng.start("demo", {"items": ["a"]}).job_id
        with pytest.raises(IncompleteWorkError):
            eng.run(j2)
        assert [c.is_continue for c in al2.calls[calls_before:]] == [False, True]
        mode["nudge_submit"] = True
        st2 = eng.run(j2)
        assert st2.phase == "waiting" and st2.state is not None and st2.state["note"] == "nudged"
        decide_calls = [c for c in al2.calls[calls_before:] if c.expects_tool == "submit_choice"]
        assert [c.is_continue for c in decide_calls] == [False, True, True]


def test_crash_recovery_all_boundaries_and_immutable_session_id(tmp_path: Path) -> None:
    wf = _make_workflow(
        workdir=tmp_path, lead_skills=("alpha", "beta"), finish_skills=("beta", "alpha")
    )
    counts = {"decide": 0, "finish": 0}
    flags = {"pre": True, "after_start": True, "on_wait": True, "after_cont": True}

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        tool = ctx.active_turn.expects_tool
        if tool == "submit_choice":
            counts["decide"] += 1
            if counts["decide"] == 1:
                return FakeTurnOutcome(state="running", provider_started=False)
            ctx.call_tool("submit_choice", {"go": True, "note": "ok"})
            return FakeTurnOutcome()
        if tool == "submit_work":
            ctx.call_tool("submit_work", {"value": ctx.prompt})
            return FakeTurnOutcome()
        counts["finish"] += 1
        if counts["finish"] == 1:
            return FakeTurnOutcome(state="failed", provider_started=True, error="provider exploded")
        ctx.call_tool("submit_report", {"summary": "done"})
        return FakeTurnOutcome()

    def crash_before(_inv: str, is_cont: bool) -> bool:
        if not is_cont and flags["pre"]:
            flags["pre"] = False
            return True
        return False

    def crash_after(ctx: FakeTurnContext) -> bool:
        if (
            ctx.active_turn.expects_tool == "submit_choice"
            and counts["decide"] == 2
            and flags["after_start"]
        ):
            flags["after_start"] = False
            return True
        if (
            ctx.active_turn.expects_tool == "submit_report"
            and counts["finish"] == 2
            and flags["after_cont"]
        ):
            flags["after_cont"] = False
            return True
        return False

    def crash_wait(_inv: str) -> bool:
        if counts["decide"] == 2 and not flags["after_start"] and flags["on_wait"]:
            flags["on_wait"] = False
            return True
        return False

    al = FakeAgentLayer(
        {"demo": wf},
        handler,
        crash_before_launch=crash_before,
        crash_after_launch=crash_after,
        crash_on_wait=crash_wait,
    )
    with Engine(state_dir=tmp_path, agent_layer=al, workflows={"demo": wf}) as eng:
        jid = eng.start("demo", {"items": ["a"]}).job_id
        with pytest.raises(SimulatedCrash):
            eng.run(jid)
        sess1 = eng.store.get_session(jid, "lead")
        assert sess1 is not None and not al.adopted

        with pytest.raises(TurnFailedError):
            eng.run(jid)

        with pytest.raises(SimulatedCrash):
            eng.run(jid)
        sess2 = eng.store.get_session(jid, "lead")
        assert sess2 is not None and sess2.session_id == sess1.session_id
        assert sess2.al_handle != sess1.al_handle

        with pytest.raises(SimulatedCrash):
            eng.run(jid)
        assert len(al.adopted) == 1

        st = eng.run(jid)
        assert st.phase == "waiting" and counts["decide"] == 2
        eng.reply(jid, st.pending_waits[0].wait_id, {"answers": [{"choice": "yes"}]})

        with pytest.raises(TurnFailedError, match="provider exploded"):
            eng.run(jid)
        with pytest.raises(SimulatedCrash):
            eng.run(jid)
        st = eng.run(jid)
        assert st.phase == "completed" and counts["finish"] == 2 and len(al.adopted) == 2
        lead_calls = [(c.is_continue, c.allowed_skills) for c in al.calls if c.role == "lead"]
        assert lead_calls[:2] == [(False, ("alpha", "beta")), (False, ("alpha", "beta"))]

    counts["decide"] = 0
    wf_e = _make_workflow(workdir=tmp_path, lead_skills=(), finish_skills=None)
    al_e = FakeAgentLayer({"demo": wf_e}, handler)
    with Engine(state_dir=tmp_path / "e", agent_layer=al_e, workflows={"demo": wf_e}) as e:
        j_e = e.start("demo", {"items": ["a"]}).job_id
        with pytest.raises(TurnFailedError):
            e.run(j_e)
        e.reply(j_e, e.run(j_e).pending_waits[0].wait_id, {"answers": [{"choice": "yes"}]})
        assert e.run(j_e).phase == "completed"
    e_calls = [(c.is_continue, c.allowed_skills) for c in al_e.calls if c.role == "lead"]
    assert e_calls == [(False, ()), (False, ()), (True, None)]
    wf_d = _make_workflow(workdir=tmp_path, lead_skills=("a",), finish_skills=())
    al_d = FakeAgentLayer({"demo": wf_d}, handler)
    with Engine(state_dir=tmp_path / "d", agent_layer=al_d, workflows={"demo": wf_d}) as eng:
        jid_d = eng.start("demo", {"items": ["a"]}).job_id
        eng.reply(jid_d, eng.run(jid_d).pending_waits[0].wait_id, {"answers": [{"choice": "yes"}]})
        with pytest.raises(EngineError, match="allowed_skills"):
            eng.run(jid_d)


def test_pause_drain_unanswered_wait_and_nonblocking_inspect(tmp_path: Path) -> None:
    entered = threading.Event()
    proceed = threading.Event()

    def on_step(_info: JobInfo) -> None:
        entered.set()
        proceed.wait(timeout=5)

    wf = _make_workflow(on_step=on_step, workdir=tmp_path)

    def handler(ctx: FakeTurnContext) -> None:
        tool = ctx.active_turn.expects_tool
        if tool == "submit_choice":
            ctx.call_tool("submit_choice", {"go": True, "note": "ok"})
        elif tool == "submit_work":
            ctx.call_tool("submit_work", {"value": ctx.prompt})
        else:
            ctx.call_tool("submit_report", {"summary": "done"})

    al = FakeAgentLayer({"demo": wf}, handler)
    with Engine(state_dir=tmp_path, agent_layer=al, workflows={"demo": wf}) as eng:
        jid = eng.start("demo", {"items": ["a"]}).job_id
        holder: dict[str, Any] = {}
        t = threading.Thread(target=lambda: holder.setdefault("st", eng.run(jid)))
        t.start()
        assert entered.wait(timeout=5)
        assert eng.inspect(jid).phase == "running"
        with pytest.raises(JobBusyError):
            eng.run(jid)
        eng.pause(jid)
        assert eng.inspect(jid).phase == "pausing"
        proceed.set()
        t.join(timeout=5)
        assert holder["st"].phase == "paused"

        with pytest.raises(JobStateError):
            eng.run(jid)
        assert eng.resume(jid).phase == "queued"

        st = eng.run(jid)
        assert st.phase == "waiting"
        assert eng.pause(jid).phase == "paused"
        assert eng.resume(jid).phase == "waiting"

        eng.reply(jid, st.pending_waits[0].wait_id, {"answers": [{"choice": "yes"}]})
        assert eng.run(jid).phase == "completed"


class _StrictInner(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    count: int = Field(ge=0)


class _TagA(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["a"] = "a"


class _TagB(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["b"] = "b"


class _StrictState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
    input: DemoInput
    inner: _StrictInner = Field(default_factory=lambda: _StrictInner(count=0))
    n: int = Field(default=0, ge=0)
    tagged: _TagA | _TagB = Field(default_factory=_TagA, discriminator="kind")


def test_node_state_update_validation_rejects_unknown_keys_and_invalid_values(
    tmp_path: Path,
) -> None:
    bad_updates: list[tuple[Any, str]] = [
        ("not-a-dict", r"'bad'.*dict"),
        ({"bogus": 1}, r"'bad'.*bogus"),
        ({"n": -1}, r"'bad'.*'n'"),
        ({"inner": _StrictInner(count=0).model_copy(update={"count": -1})}, r"'bad'.*'inner'"),
        ({"tagged": {"kind": "c"}}, r"'bad'.*'tagged'[\s\S]*union_tag_invalid"),
    ]
    for i, (payload, pattern) in enumerate(bad_updates):
        g: Graph[_StrictState] = Graph()

        def _ok(_s: _StrictState, _j: JobInfo) -> dict[str, Any]:
            return {"n": 2, "tagged": {"kind": "b"}}

        def _bad(_s: _StrictState, _j: JobInfo, p: Any = payload) -> Any:
            return p

        g.step("ok", _ok).step("bad", _bad).entry("ok").edge("ok", "bad").edge("bad", END)
        wf = Workflow(name=f"bad{i}", input=DemoInput, state=_StrictState, graph=g)
        al = FakeAgentLayer({wf.name: wf}, lambda _c: None)
        with Engine(state_dir=tmp_path / f"s{i}", agent_layer=al, workflows={wf.name: wf}) as eng:
            jid = eng.start(wf.name, {}).job_id
            with pytest.raises(EngineError, match=pattern):
                eng.run(jid)
            st = eng.inspect(jid)
            assert st.phase == "failed" and st.last_error is not None
            assert "EngineError" in st.last_error
            raw = eng.read_checkpoint_state(jid)
            assert raw is not None and raw["n"] == 2 and raw["inner"] == {"count": 0}
            assert raw["tagged"] == {"kind": "b"} and "bogus" not in raw


def test_check_only_completion_nudge_invalidation_and_inactive_tool(tmp_path: Path) -> None:
    live = {"ok": False, "value": "v1"}
    pause_during_check = False

    def _check(ctx: dict[str, Any]) -> WorkResult:
        nonlocal pause_during_check
        if pause_during_check and (job := _retry.current_job.get()) is not None:
            pause_during_check = False
            eng4.pause(job.job_id)
            job.check_stop()
        if not live["ok"]:
            raise ValueError(f"not ready for {ctx['tag']}")
        return WorkResult(value=str(live["value"]))

    role = Role(
        name="checker",
        tools={"submit_work": WorkResult},
        checks={"done": _check},
        can_ask_human=True,
    )
    g: Graph[DemoState] = Graph()
    g.agent(
        "do_work",
        role=role,
        expects=WorkResult,
        check="done",
        ask=lambda _s: Turn(
            session="checker",
            prompt="run check",
            context={"tag": "x"},
            agent=SPEC,
            workdir=tmp_path,
        ),
        then=lambda _s, r: {"summary": r.value},
        summary=lambda _s, r: NodeSummary(summary=r.value),
    ).entry("do_work").edge("do_work", END)
    wf = Workflow(name="chk", input=DemoInput, state=DemoState, graph=g)

    # A failed check clears the stale submission and triggers the missing-outcome nudge.
    turn_idx = 0

    def handler_ok(ctx: FakeTurnContext) -> None:
        nonlocal turn_idx
        turn_idx += 1
        assert ctx.list_tools() == [
            "submit_work",
            "request_human_input",
            "request_human_code_review",
            "request_human_html_review",
            "check_done",
        ]
        if turn_idx == 1:
            bad_tool = ctx.call_tool("submit_work", {"value": "nope"})
            assert bad_tool.is_error and "check_done" in bad_tool.text
            live["ok"] = True
            passed = ctx.call_tool("check_done", {})
            assert not passed.is_error and "Complete" in passed.text
            sub_file = Path(ctx.active_turn.turn_dir) / "submission.json"
            assert sub_file.is_file()
            live["ok"] = False
            failed = ctx.call_tool("check_done", {})
            assert (
                failed.is_error
                and "Incomplete:" in failed.text
                and "not ready for x" in failed.text
            )
            assert not sub_file.exists()
            return
        assert ctx.prompt == (
            "Your turn ended without successful confirmation from check_done. "
            "Before you end your turn, you must call check_done "
            "and it must confirm that you are done."
        )
        live["ok"] = True
        live["value"] = "final"
        assert not ctx.call_tool("check_done", {}).is_error

    al = FakeAgentLayer({"chk": wf}, handler_ok)
    with Engine(state_dir=tmp_path / "s1", agent_layer=al, workflows={"chk": wf}) as eng:
        jid = eng.start("chk", {}).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None and st.state["summary"] == "final"
        assert [c.expects_check for c in al.calls] == ["done", "done"]
        assert [c.expects_tool for c in al.calls] == [None, None]

    # Post-check_done live drift nudges; persistent drift raises IncompleteWorkError and recovers
    drift_round = 0

    def handler_drift(ctx: FakeTurnContext) -> None:
        nonlocal drift_round
        drift_round += 1
        live["ok"] = True
        live["value"] = f"r{drift_round}"
        assert not ctx.call_tool("check_done", {}).is_error
        if drift_round == 1:
            live["value"] = "mutated-after-check"
        elif drift_round == 2:
            assert "invalid state after check_done" in ctx.prompt
            live["ok"] = False
        else:
            assert "invalid state after check_done" in ctx.prompt

    al2 = FakeAgentLayer({"chk": wf}, handler_drift)
    with Engine(state_dir=tmp_path / "s2", agent_layer=al2, workflows={"chk": wf}) as eng2:
        j2 = eng2.start("chk", {}).job_id
        with pytest.raises(IncompleteWorkError, match="invalid state after check_done"):
            eng2.run(j2)
        recovered = eng2.run(j2)
        assert recovered.phase == "completed" and recovered.state is not None
        assert recovered.state["summary"] == "r3"
        assert [c.is_continue for c in al2.calls] == [False, True, True]

    # Drift on round 0 -> nudge -> round 1 restores state & asks human -> resume delivers reply
    ask_round = 0

    def handler_drift_then_ask(ctx: FakeTurnContext) -> None:
        nonlocal ask_round
        ask_round += 1
        if ask_round == 1:
            live["ok"] = True
            live["value"] = "r0"
            assert not ctx.call_tool("check_done", {}).is_error
            live["value"] = "drifted"
        elif ask_round == 2:
            assert "invalid state after check_done" in ctx.prompt
            live["value"] = "r0"  # Restored to round-0 value; stale submission must NOT replay!
            assert not ctx.call_tool(
                "request_human_input", {"questions": [{"prompt": "confirm value?"}]}
            ).is_error
        else:
            assert "use-human-value" in ctx.prompt
            live["value"] = "use-human-value"
            assert not ctx.call_tool("check_done", {}).is_error

    al3 = FakeAgentLayer({"chk": wf}, handler_drift_then_ask)
    with Engine(state_dir=tmp_path / "s3", agent_layer=al3, workflows={"chk": wf}) as eng3:
        j3 = eng3.start("chk", {}).job_id
        paused = eng3.run(j3)
        paused_wait = paused.pending_waits[0].wait
        assert paused.phase == "waiting" and isinstance(paused_wait, waits.QuestionsWait)
        assert paused_wait.questions[0].prompt == "confirm value?"
        eng3.reply(j3, paused.pending_waits[0].wait_id, {"answers": [{"text": "use-human-value"}]})
        done = eng3.run(j3)
        assert done.phase == "completed" and done.state is not None
        assert done.state["summary"] == "use-human-value"

    def handler_pause(ctx: FakeTurnContext) -> None:
        assert not ctx.call_tool("check_done", {}).is_error

    al4 = FakeAgentLayer({"chk": wf}, handler_pause)
    with Engine(state_dir=tmp_path / "s4", agent_layer=al4, workflows={"chk": wf}) as eng4:
        j4 = eng4.start("chk", {}).job_id
        pause_during_check = True
        assert eng4.run(j4).phase == "paused"
        eng4.resume(j4)
        assert eng4.run(j4).phase == "completed"
        assert len(al4.calls) == 1
        (completed,) = (e for e in eng4.events(j4) if isinstance(e, events.TurnCompletedEvent))
        assert completed.summary == NodeSummary(summary="use-human-value")


class _BranchIn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _BranchBaseState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    input: _BranchIn
    flag: bool = False


class _BranchSubState(_BranchBaseState):
    extra_val: str = "kept"


def test_branch_router_preserves_subclass_state(tmp_path: Path) -> None:
    seen: list[tuple[type[BaseModel], str]] = []
    bad = False

    def route(state: _BranchBaseState) -> str:
        assert isinstance(state, _BranchSubState)
        seen.append((type(state), state.extra_val))
        if bad:
            return "bogus"
        return "done" if state.flag else "go"

    g: Graph[_BranchSubState] = Graph()
    g.step("init", lambda _s, _j: {"flag": True, "extra_val": "updated"})
    g.step("finish", lambda _s, _j: {})
    g.entry("init")
    g.branch("init", route, {"go": "init", "done": "finish"})
    g.edge("finish", END)
    wf = Workflow(name="sub", input=_BranchIn, state=_BranchSubState, graph=g)
    al = FakeAgentLayer({"sub": wf}, lambda _c: None)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"sub": wf}) as eng:
        st = eng.run(eng.start("sub", {}).job_id)
        assert st.phase == "completed" and st.state == {
            "input": {},
            "flag": True,
            "extra_val": "updated",
        }
        assert seen == [(_BranchSubState, "updated")]
        bad = True
        with pytest.raises(EngineError, match=r"'init'.*'bogus'.*done, go"):
            eng.run(eng.start("sub", {}).job_id)


class _MarkerWork(WorkResult):
    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> _MarkerWork:
        if not (info.context and Path(str(info.context["m"])).is_file()):
            raise ValueError("marker missing")
        return self


def test_tool_validation_nudge_and_crash_replay(tmp_path: Path) -> None:
    marker = tmp_path / "m"
    g: Graph[DemoState] = Graph()
    g.agent(
        "work",
        role=Role("r", {"submit_res": _MarkerWork}),
        expects=_MarkerWork,
        ask=lambda _s: Turn("s", "go", {"m": str(marker)}, SPEC, tmp_path),
        then=lambda _s, r: {"summary": r.value},
    ).entry("work").edge("work", END)
    wf = Workflow("val", DemoInput, DemoState, g)

    crashed_before_nudge = False

    def handler(ctx: FakeTurnContext) -> None:
        if len(al.calls) == 1:
            marker.touch()
            assert not ctx.call_tool("submit_res", {"value": "bad"}).is_error
            marker.unlink()
            assert ctx.call_tool("check_done", {}).is_error
        else:
            assert all(t in ctx.prompt for t in ("marker missing", "submit_res", "check_done"))
            assert not ctx.call_tool("submit_res", {"value": "recovered"}).is_error

    def crash_before_nudge(_inv: str, is_continue: bool) -> bool:
        nonlocal crashed_before_nudge
        if is_continue and not crashed_before_nudge:
            crashed_before_nudge = True
            return True
        return False

    al = FakeAgentLayer({"val": wf}, handler, crash_before_launch=crash_before_nudge)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"val": wf}) as eng:
        jid = eng.start("val", {}).job_id
        with pytest.raises(SimulatedCrash):
            eng.run(jid)
        marker.touch()
        done = eng.run(jid)
        assert done.phase == "completed" and done.state and done.state["summary"] == "recovered"


def test_ask_session_payload_and_cli_inspect_waits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    wf = _make_workflow(workdir=tmp_path)

    def handler(ctx: FakeTurnContext) -> None:
        if ctx.active_turn.expects_tool == "submit_work":
            assert not ctx.call_tool("submit_work", {"value": "ok"}).is_error
        elif not ctx.is_continue:
            assert not ctx.call_tool(
                "request_human_input", {"questions": [{"prompt": "clarify?"}]}
            ).is_error
        else:
            assert "yes" in ctx.prompt
            assert not ctx.call_tool("submit_choice", {"go": True, "note": "ok"}).is_error

    al = FakeAgentLayer({"demo": wf}, handler)
    monkeypatch.setattr("castle_steward_engine.engine.load_workflow", lambda _n: wf)
    st_dir = tmp_path / "st"
    with Engine(state_dir=st_dir, agent_layer=al, workflows={"demo": wf}) as eng:
        jid = eng.start("demo", {"items": ["a"]}).job_id
        assert eng.run(jid).phase == "waiting"
        assert cli_main(["--state-dir", str(st_dir), "inspect", str(jid), "--waits"]) == 0
        (w,) = json.loads(capsys.readouterr().out)
        assert w["node"] == "decide" and w["wait"]["type"] == "questions"
        assert (
            w["wait"]["questions"][0]["prompt"] == "clarify?"
            and w["wait"]["context"] is None
            and w["session_name"] == "lead"
        )
        stale_rc = cli_main(
            [
                "--state-dir",
                str(st_dir),
                "reply",
                str(jid),
                w["wait_id"],
                "--value",
                '{"answers": [{"text": "yes"}]}',
                "--wait-version",
                "stale",
            ]
        )
        assert stale_rc == 1
        assert json.loads(capsys.readouterr().err)["error"] == "StaleWaitError"
        assert (
            cli_main(
                [
                    "--state-dir",
                    str(st_dir),
                    "reply",
                    str(jid),
                    w["wait_id"],
                    "--value",
                    '{"answers": [{"text": "yes"}]}',
                ]
            )
            == 0
        )
        capsys.readouterr()
        paused_confirm = eng.run(jid)
        assert (
            paused_confirm.phase == "waiting" and paused_confirm.pending_waits[0].node == "confirm"
        )
        assert (
            cli_main(
                [
                    "--state-dir",
                    str(st_dir),
                    "reply",
                    str(jid),
                    paused_confirm.pending_waits[0].wait_id,
                    "--value",
                    '{"answers": [{"choice": "yes"}]}',
                    "--wait-version",
                    "iter-1",
                ]
            )
            == 0
        )


def test_wait_types_validation_and_subclass_rejection(tmp_path: Path) -> None:
    class _WaitDemoState(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        input: DemoInput
        text: str = ""
        choice: str = ""
        note: str | None = None
        other: str = ""
        code_approved: bool = False
        code_comments: int = 0
        html_approved: bool = False
        html_comments: int = 0

    g: Graph[_WaitDemoState] = Graph()
    g.wait(
        "ask_questions",
        ask=lambda _s: waits.QuestionsWait(
            is_escalation=True,
            version="v1",
            links=(waits.Artifact(name="spec.md", label="Spec"),),
            questions=(
                waits.Question(prompt="Summary?"),
                waits.Question(
                    prompt="Pick action",
                    allow_other=False,
                    options=(
                        waits.Option(id="stop", label="Stop", note=waits.NotePolicy.NONE),
                        waits.Option(id="retry", label="Retry", note=waits.NotePolicy.OPTIONAL),
                        waits.Option(id="fix", label="Fix", note=waits.NotePolicy.REQUIRED),
                    ),
                ),
                waits.Question(
                    prompt="Deployment target",
                    options=(waits.Option(id="prod", label="Production"),),
                ),
            ),
        ),
        then=lambda _s, r: {
            "text": r.answers[0].text,
            "choice": r.answers[1].choice,
            "note": r.answers[1].text,
            "other": r.answers[2].text,
        },
    )
    g.wait(
        "review_code",
        ask=lambda _s: waits.CodeReviewWait(
            question="Review diff",
            diff=waits.CommitDiff(repo=Path("/repo"), base="abc", head="def", merge_base=True),
        ),
        then=lambda _s, r: {"code_approved": r.approved, "code_comments": len(r.comments)},
    )
    g.wait(
        "review_html",
        ask=lambda _s: waits.HtmlReviewWait(
            question="Review preview",
            page=waits.Link(url=AnyHttpUrl("https://preview.example/page.html")),
        ),
        then=lambda _s, r: {"html_approved": r.approved, "html_comments": len(r.comments)},
    )
    g.entry("ask_questions").edge("ask_questions", "review_code")
    g.edge("review_code", "review_html").edge("review_html", END)
    wf = Workflow("waits-demo", DemoInput, _WaitDemoState, g)

    # Custom model-level ref & comment invariants
    with pytest.raises(ValidationError):
        waits.Artifact(name="../escape.md")
    for bad_path in ("", "   ", "relative/spec.md"):
        with pytest.raises(ValidationError):
            waits.File.model_validate({"path": bad_path})
    for bad_q, msg in (
        ({"prompt": "p", "allow_other": "false"}, "bool"),
        ({"prompt": "p", "allow_other": False}, "at least one option"),
        ({"prompt": "p", "options": [{"id": "a", "label": "A"}, {"id": "a", "label": "B"}]}, "id"),
        (
            {"prompt": "p", "options": [{"id": "a", "label": "Yes"}, {"id": "b", "label": "yes"}]},
            "label",
        ),
        ({"prompt": "p", "options": [{"id": "o", "label": "Other"}]}, "already provides"),
    ):
        with pytest.raises(ValidationError, match=msg):
            waits.Question.model_validate(bad_q)
    assert (
        waits.Question(
            prompt="p", allow_other=False, options=(waits.Option(id="o", label="Other"),)
        )
        .options[0]
        .label
        == "Other"
    )
    for bad_cc in (
        {"body": "x", "side": "new"},
        {"body": "x", "path": "a.py", "end_line": 5},
        {"body": "x", "path": "a.py", "side": "new", "start_line": 5, "end_line": 4},
        {"body": "x", "path": "a.py", "start_line": 5},
        {"body": "x", "path": "a.py", "selected_text": "foo"},
    ):
        with pytest.raises(ValidationError):
            waits.CodeComment.model_validate(bad_cc)
    with pytest.raises(ValidationError, match="iframe_path"):
        waits.HtmlComment(body="bad", iframe_path=("iframe#1",))

    al = FakeAgentLayer({"waits-demo": wf}, lambda _c: None)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"waits-demo": wf}) as eng:
        jid = eng.start("waits-demo", {}).job_id
        st = eng.run(jid)
        qw = st.pending_waits[0]
        assert isinstance(qw.wait, waits.QuestionsWait) and qw.wait.is_escalation is True
        for bad_answers in (
            {"answers": [{"text": "only-one"}]},
            {"answers": [{"choice": "a", "text": "x"}, {"choice": "stop"}, {"choice": "prod"}]},
            {"answers": [{"text": "ok"}, {"text": "off-menu"}, {"choice": "prod"}]},
            {"answers": [{"text": "ok"}, {"choice": "stop", "text": "nope"}, {"choice": "prod"}]},
            {"answers": [{"text": "ok"}, {"choice": "fix"}, {"choice": "prod"}]},
            {"answers": [{"text": "ok"}, {"choice": "fix", "text": "   "}, {"choice": "prod"}]},
            {"answers": [{"text": "ok"}, {"choice": "retry"}, {}]},
        ):
            with pytest.raises(ValidationError):
                eng.reply(jid, qw.wait_id, bad_answers)
        good_reply = waits.QuestionsReply(
            answers=(
                waits.Answer(text="hello"),
                waits.Answer(choice="fix", text="tighten guard"),
                waits.Answer(text="staging"),
            )
        )
        eng.reply(jid, qw.wait_id, good_reply, version="v1")

        st = eng.run(jid)
        rw = st.pending_waits[0]
        assert isinstance(rw.wait, waits.CodeReviewWait)
        for bad_cr in (
            {"approved": False},
            {"approved": "yes"},
        ):
            with pytest.raises(ValidationError):
                eng.reply(jid, rw.wait_id, bad_cr)
        eng.reply(
            jid,
            rw.wait_id,
            {
                "approved": False,
                "comments": [
                    {"body": "General feedback"},
                    {"body": "File note", "path": "app.py"},
                    {
                        "body": "Inline note",
                        "path": "app.py",
                        "side": "new",
                        "start_line": 10,
                        "end_line": 12,
                        "selected_text": "x = 1",
                    },
                ],
            },
        )

        st = eng.run(jid)
        hw = st.pending_waits[0]
        assert isinstance(hw.wait, waits.HtmlReviewWait)
        with pytest.raises(ValidationError):
            eng.reply(jid, hw.wait_id, {"approved": False})
        eng.reply(
            jid,
            hw.wait_id,
            {
                "approved": True,
                "summary": "looks great",
                "comments": [
                    {"body": "Header tweak", "selector": "h1", "iframe_path": ["iframe#main"]}
                ],
            },
        )

        done = eng.run(jid)
        assert done.phase == "completed" and done.state == {
            "input": {"items": ["a", "b"], "loops": 1},
            "text": "hello",
            "choice": "fix",
            "note": "tighten guard",
            "other": "staging",
            "code_approved": False,
            "code_comments": 3,
            "html_approved": True,
            "html_comments": 1,
        }

    # Custom Wait subclass is rejected before interrupt
    class _CustomQuestionsWait(waits.QuestionsWait):
        pass

    g_bad: Graph[DemoState] = Graph()
    g_bad.wait(
        "bad_wait",
        ask=lambda _s: _CustomQuestionsWait(questions=(waits.Question(prompt="bad?"),)),
        then=lambda _s, _r: {},
    ).entry("bad_wait").edge("bad_wait", END)
    wf_bad = Workflow("bad-wait", DemoInput, DemoState, g_bad)
    al_bad = FakeAgentLayer({"bad-wait": wf_bad}, lambda _c: None)
    with Engine(
        state_dir=tmp_path / "st-bad", agent_layer=al_bad, workflows={"bad-wait": wf_bad}
    ) as eng:
        jid_bad = eng.start("bad-wait", {}).job_id
        with pytest.raises(EngineError, match="must return a Wait variant"):
            eng.run(jid_bad)


def test_agent_ask_all_wait_types(tmp_path: Path) -> None:
    g: Graph[DemoState] = Graph()
    g.agent(
        "work",
        role=WORKER,
        expects=WorkResult,
        ask=lambda _s: Turn(session="w", prompt="go", agent=SPEC, workdir=tmp_path),
        then=lambda _s, r: {"summary": r.value},
    ).entry("work").edge("work", END)
    wf = Workflow("ask-waits", DemoInput, DemoState, g)
    opts = [
        {
            "id": "pg",
            "label": "PostgreSQL",
            "pros": ["Concurrent writes"],
            "cons": ["Server setup"],
        },
        {
            "id": "sq",
            "label": "SQLite",
            "note": "required",
            "pros": ["Embedded"],
            "cons": ["Single writer"],
        },
    ]
    diff = {"type": "working_tree_diff", "repo": str(tmp_path)}
    link = {"url": "https://preview.example/ui.html", "label": "Preview"}
    page = {"type": "link", **link}
    multi_q = [
        {
            "prompt": "Primary DB?",
            "recommendation": {"option_id": "pg", "rationale": "Workers write concurrently."},
            "options": opts,
        },
        {"prompt": "Cache?", "options": [{"id": "redis", "label": "Redis"}]},
        {"prompt": "Region?"},
    ]
    multi_a = [
        {"choice": "sq", "text": "WAL mode"},
        {"text": "In-memory LRU"},
        {"text": "us-east-1"},
    ]
    cases: list[tuple[str, dict[str, Any], type[Any], dict[str, Any]]] = [
        (
            "request_human_input",
            {"context": "Ctx", "questions": [{"prompt": "DB?"}], "links": [link]},
            waits.QuestionsWait,
            {"answers": [{"text": "pg"}]},
        ),
        (
            "request_human_input",
            {"questions": multi_q},
            waits.QuestionsWait,
            {"answers": multi_a},
        ),
        (
            "request_human_code_review",
            {"question": "Diff?", "diff": diff},
            waits.CodeReviewWait,
            {"approved": False, "summary": "Fix"},
        ),
        (
            "request_human_html_review",
            {"question": "UI?", "page": page},
            waits.HtmlReviewWait,
            {"approved": True},
        ),
    ]
    prompts: list[str] = []

    def handler(ctx: FakeTurnContext) -> None:
        idx = len(prompts)
        prompts.append(ctx.prompt)
        if idx == 0:
            bad_asks: tuple[dict[str, Any], ...] = (
                {"questions": []},
                {"questions": [{"prompt": "x"}], "is_escalation": True},
                {"questions": [{"prompt": "x"}], "version": "v1"},
            )
            for bad_link in (
                page,
                {"type": "artifact", "name": "log"},
                {"type": "file", "path": "/tmp/a.png"},
                {"url": "file:///tmp/a.png", "label": "Image"},
                {"url": link["url"]},
                {**link, "label": " "},
            ):
                assert ctx.call_tool(
                    "request_human_input", {"questions": multi_q, "links": [bad_link]}
                ).is_error
            for bad in bad_asks:
                assert ctx.call_tool("request_human_input", bad).is_error
            assert ctx.call_tool(
                "request_human_code_review",
                {"question": "x", "diff": {"type": "working_tree_diff", "repo": "rel"}},
            ).is_error
        if idx < len(cases):
            assert not ctx.call_tool(cases[idx][0], cases[idx][1]).is_error
            return
        assert not ctx.call_tool("submit_work", {"value": "done"}).is_error

    al = FakeAgentLayer({"ask-waits": wf}, handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"ask-waits": wf}) as eng:
        jid = eng.start("ask-waits", {}).job_id
        for case_idx, (_tool, _args, wait_cls, good) in enumerate(cases):
            pw = eng.run(jid).pending_waits[0]
            assert isinstance(pw.wait, wait_cls)
            assert pw.session_name == "w"
            assert pw.wait.context == ("Ctx" if case_idx == 0 else None)
            if case_idx == 0:
                assert pw.wait.links == (waits.Link.model_validate(page),)
            if case_idx == 1:
                with pytest.raises(ValidationError):
                    eng.reply(jid, pw.wait_id, {"answers": [{"choice": "x"}]})
            eng.reply(jid, pw.wait_id, good)
        assert eng.run(jid).phase == "completed"
        reply_types = [
            type(e.reply) for e in eng.events(jid) if isinstance(e, events.ReplyRecordedEvent)
        ]
        assert reply_types == [
            waits.QuestionsReply,
            waits.QuestionsReply,
            waits.CodeReviewReply,
            waits.HtmlReviewReply,
        ]
    assert prompts[1] == "Human reply to your question:\n\npg"
    assert prompts[2] == (
        "Human replies to your questions:\n\n"
        "1. SQLite\n"
        "Note: WAL mode\n\n"
        "2. Other: In-memory LRU\n\n"
        "3. us-east-1"
    )
    for p, (*_, good) in zip(prompts[3:], cases[2:], strict=True):
        assert good.items() <= json.loads(p.split("\n\n", 1)[1]).items()


def test_run_feed_lifecycle_and_pagination(tmp_path: Path) -> None:
    wf = _make_workflow(workdir=tmp_path)
    asked: set[str] = set()

    def handler(ctx: FakeTurnContext) -> None:
        tool = ctx.active_turn.expects_tool
        if tool == "submit_choice":
            ctx.call_tool("submit_choice", {"go": True, "note": "ok"})
        elif tool == "submit_work":
            if ctx.handle not in asked and not ctx.is_continue:
                asked.add(ctx.handle)
                ctx.call_tool(
                    "request_human_input", {"questions": [{"prompt": f"need {ctx.prompt}?"}]}
                )
                return
            ctx.call_tool("submit_work", {"value": ctx.prompt.splitlines()[-1]})
        else:
            ctx.call_tool("submit_report", {"summary": "done"})

    al = FakeAgentLayer({"demo": wf}, handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"demo": wf}) as eng:
        with pytest.raises(JobNotFoundError):
            eng.events(uuid4())
        jid = eng.start("demo", {"items": ["x", "y"]}).job_id
        assert [e.type for e in eng.events(jid)] == ["job_created"]

        st = eng.run(jid)
        assert st.phase == "waiting" and len(st.pending_waits) == 2
        assert not (tmp_path / "st" / "events").exists()
        evs = eng.events(jid)
        assert [e.seq for e in evs] == list(range(1, len(evs) + 1))
        assert isinstance(evs[0], events.JobCreatedEvent) and evs[0].workflow == "demo"
        assert isinstance(evs[1], events.JobEvent) and evs[1].type == "job_started"
        assert [(e.type, e.node) for e in evs if isinstance(e, events.StepEvent)] == [
            ("step_started", "prep"),
            ("step_completed", "prep"),
        ]
        asks = [e for e in evs if isinstance(e, events.AgentWaitOpenedEvent)]
        assert {a.session_name for a in asks} == {"w-x", "w-y"}
        assert {a.wait_id for a in asks} == {w.wait_id for w in st.pending_waits}
        assert all(a.agent == SPEC and isinstance(a.wait, waits.QuestionsWait) for a in asks)
        assert isinstance(evs[-1], events.JobEvent) and evs[-1].type == "job_waiting"

        # Partial reply + resume does not duplicate the unanswered AgentWaitOpenedEvent.
        w1, w2 = st.pending_waits
        eng.reply(jid, w1.wait_id, {"answers": [{"text": "ans-1"}]})
        assert eng.run(jid).phase == "waiting"
        assert len([e for e in eng.events(jid) if isinstance(e, events.AgentWaitOpenedEvent)]) == 2

        eng.reply(jid, w2.wait_id, {"answers": [{"text": "ans-2"}]})
        confirm = eng.run(jid).pending_waits[0]
        eng.reply(jid, confirm.wait_id, {"answers": [{"choice": "yes"}]})
        assert eng.run(jid).phase == "completed"

        all_events = eng.events(jid)
        assert [e.seq for e in all_events] == list(range(1, len(all_events) + 1))
        assert any(
            isinstance(e, events.WaitOpenedEvent)
            and e.node == "confirm"
            and isinstance(e.wait, waits.QuestionsWait)
            for e in all_events
        )
        finish_turns = [
            e for e in all_events if isinstance(e, events.TurnCompletedEvent) and e.node == "finish"
        ]
        assert len(finish_turns) == 1
        assert (
            finish_turns[0].agent == SPEC
            and finish_turns[0].status == "completed"
            and finish_turns[0].outcome == "submission"
        )
        assert (
            isinstance(all_events[-1], events.JobEvent) and all_events[-1].type == "job_completed"
        )

        page1 = eng.events(jid, after_seq=1, limit=2)
        assert [e.seq for e in page1] == [2, 3]
        assert eng.events(jid, after_seq=all_events[-1].seq) == []
        for bad_kwargs in ({"after_seq": -1}, {"limit": 0}):
            with pytest.raises(ValueError):
                eng.events(jid, **bad_kwargs)


def test_run_feed_live_flush_pause_and_failure(tmp_path: Path) -> None:
    entered = threading.Event()
    proceed = threading.Event()

    def on_step(_info: JobInfo) -> None:
        entered.set()
        proceed.wait(timeout=5)

    wf = _make_workflow(on_step=on_step, workdir=tmp_path)
    al = FakeAgentLayer(
        {"demo": wf},
        lambda _ctx: FakeTurnOutcome(state="failed", error="boom"),
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"demo": wf}) as eng:
        jid = eng.start("demo", {"items": ["a"]}).job_id
        t = threading.Thread(target=eng.run, args=(jid,))
        t.start()
        assert entered.wait(timeout=5)
        # Events are flushed in real time before the step completes.
        assert [e.type for e in eng.events(jid)] == ["job_created", "job_started", "step_started"]
        eng.pause(jid)
        proceed.set()
        t.join(timeout=5)
        after_pause = eng.events(jid)
        assert [e.type for e in after_pause[-3:]] == [
            "job_pausing",
            "step_completed",
            "job_paused",
        ]

        eng.resume(jid)
        with pytest.raises(TurnFailedError):
            eng.run(jid)
        tail = eng.events(jid, after_seq=after_pause[-1].seq)
        assert [e.type for e in tail] == [
            "job_resumed",
            "job_started",
            "turn_started",
            "turn_completed",
            "job_failed",
        ]
        assert isinstance(tail[3], events.TurnCompletedEvent)
        assert tail[3].status == "failed" and tail[3].outcome == "failed"
        assert isinstance(tail[4], events.JobFailedEvent) and "boom" in tail[4].error


def test_check_active_jobs_flags_breaking_changes_without_false_alarms(tmp_path: Path) -> None:
    class _V1State(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        input: DemoInput
        note: str = "v1"

    class _RenamedFieldState(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        input: DemoInput
        remark: str = "v1"

    class _RetypedFieldState(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        input: DemoInput
        note: int

    def _wait_wf(node_name: str, state_cls: type[BaseModel]) -> Workflow:
        g: Graph[Any] = Graph()
        g.wait(node_name, ask=lambda _s: _q_wait("ok?"), then=lambda _s, _r: {}).entry(
            node_name
        ).edge(node_name, END)
        return Workflow(name="evol", input=DemoInput, state=state_cls, graph=g)

    st_dir = tmp_path / "st"
    with Engine(state_dir=st_dir, workflows={"evol": _wait_wf("gate_v1", _V1State)}) as eng:
        jid = eng.start("evol", {"items": ["a"]}).job_id
        assert eng.run(jid).phase == "waiting"
        assert eng.check_active_jobs().ok is True

    # Renamed wait node names the missing node.
    with Engine(
        state_dir=st_dir, workflows={"evol": _wait_wf("gate_v2", _V1State)}, create=False
    ) as eng:
        res = eng.check_active_jobs()
        assert not res.ok and res.issues[0].job_id == jid and "gate_v1" in res.issues[0].reason

    # Renamed/removed state field names the stale field.
    with Engine(
        state_dir=st_dir, workflows={"evol": _wait_wf("gate_v1", _RenamedFieldState)}, create=False
    ) as eng:
        res = eng.check_active_jobs()
        assert not res.ok and res.issues[0].job_id == jid and "note" in res.issues[0].reason

    # Changed field type fails validation and names the field.
    with Engine(
        state_dir=st_dir, workflows={"evol": _wait_wf("gate_v1", _RetypedFieldState)}, create=False
    ) as eng:
        res = eng.check_active_jobs()
        assert not res.ok and res.issues[0].job_id == jid and "note" in res.issues[0].reason

    # Renamed step node (paused before step runs) names the missing step, while a finished-but-
    # unstamped job passes cleanly because `run()` recovers it to `completed`.
    def _step_wf(step_name: str, *, fail_step: bool = False) -> Workflow:
        g: Graph[Any] = Graph()
        g.step("first", lambda _s, _j: {})
        g.step(
            step_name,
            lambda _s, _j: (_ for _ in ()).throw(RuntimeError("boom")) if fail_step else {},
        )
        g.entry("first").edge("first", step_name).edge(step_name, END)
        return Workflow(name="steps", input=DemoInput, state=_V1State, graph=g)

    step_dir = tmp_path / "steps"
    with Engine(
        state_dir=step_dir, workflows={"steps": _step_wf("step_v1", fail_step=True)}
    ) as eng:
        sjid = eng.start("steps", {"items": ["a"]}).job_id
        with pytest.raises(RuntimeError, match="boom"):
            eng.run(sjid)
    with Engine(state_dir=step_dir, workflows={"steps": _step_wf("step_v2")}, create=False) as eng:
        res = eng.check_active_jobs()
        assert not res.ok and res.issues[0].job_id == sjid and "step_v1" in res.issues[0].reason

    done_dir = tmp_path / "done"
    with Engine(state_dir=done_dir, workflows={"steps": _step_wf("step_v1")}) as eng:
        djid = eng.start("steps", {"items": ["a"]}).job_id
        assert eng.run(djid).phase == "completed"
        # Simulate crash right after final checkpoint before `ended_at` was stamped.
        with eng.store._write_session() as session:
            row = session.get(JobRecord, djid)
            assert row is not None
            row.ended_at = None
            session.commit()
        assert eng.check_active_jobs().ok is True

    # Ended job with incompatible checkpoint schema inspects via summary and degrades on backfill.
    g_v1: Graph[_V1State] = Graph()
    g_v1.step("set_note", lambda _s, _j: {"note": "not-an-int"})
    g_v1.wait("gate", ask=lambda _s: _q_wait("ok?"), then=lambda _s, _r: {})
    g_v1.entry("set_note").edge("set_note", "gate").edge("gate", END)
    g_v2: Graph[_RetypedFieldState] = Graph()
    g_v2.step("set_note", lambda _s, _j: {})
    g_v2.wait("gate", ask=lambda _s: _q_wait("ok?"), then=lambda _s, _r: {})
    g_v2.entry("set_note").edge("set_note", "gate").edge("gate", END)
    wf_v1 = Workflow(name="steps", input=DemoInput, state=_V1State, graph=g_v1)
    wf_v2 = Workflow(
        name="steps",
        input=DemoInput,
        state=_RetypedFieldState,
        graph=g_v2,
        diff=lambda _s: waits.WorkingTreeDiff(repo=tmp_path),
    )
    ended_dir = tmp_path / "ended_compat"
    with Engine(state_dir=ended_dir, workflows={"steps": wf_v1}) as eng:
        ejid = eng.start("steps", {"items": ["a"]}).job_id
        assert eng.run(ejid).phase == "waiting"
        assert eng.abandon(ejid).phase == "abandoned"
    with Engine(state_dir=ended_dir, workflows={"steps": wf_v2}, create=False) as eng:
        status = eng.inspect(ejid)
        assert status.phase == "abandoned" and status.diff is None
        assert eng.resolve_job_diff(ejid) is None


def test_quota_warnings_follow_provider_state_across_steps_and_resume(tmp_path: Path) -> None:
    unavailable = QuotaReading(status="credentials_unavailable")
    failed = QuotaReading(status="probe_failed")
    timed_out = QuotaReading(status="probe_failed", reason="timeout")
    blocked = QuotaReading(status="ok", blocked=True)
    ok = QuotaReading(status="ok")
    cases = [
        ("initial", unavailable, blocked, ("claude", "grok")),
        ("repeated", unavailable, blocked, ()),
        ("status_changed", failed, blocked, ("claude",)),
        ("after_wait", failed, blocked, ()),
        ("reason_changed", timed_out, blocked, ("claude",)),
        ("healthy", ok, ok, ()),
        ("regressed", timed_out, blocked, ("claude", "grok")),
    ]

    def probe(_state: DemoState, info: JobInfo) -> dict[str, Any]:
        info.agent_quota()
        return {}

    graph: Graph[DemoState] = Graph()
    for name, *_ in cases:
        graph.step(name, probe)
    graph.wait("gate", ask=lambda _: _q_wait("Continue?"), then=lambda _s, _r: {})
    path = [case[0] for case in cases]
    path.insert(3, "gate")
    graph.entry(path[0])
    for source, target in pairwise([*path, END]):
        graph.edge(source, target)
    workflows = {"demo": Workflow(name="demo", input=DemoInput, state=DemoState, graph=graph)}
    snapshots = iter(QuotaSnapshot(by_agent={"claude": c, "grok": g}) for _, c, g, _ in cases)
    agent_layer = FakeAgentLayer(workflows, lambda _: None, quota=lambda _: next(snapshots))

    with Engine(state_dir=tmp_path, agent_layer=agent_layer, workflows=workflows) as eng:
        jid = eng.start("demo", {"items": ["a"]}).job_id
        waiting = eng.run(jid)
        assert waiting.phase == "waiting" and waiting.warning_count == 3
        assert eng.pause(jid).phase == "paused"
    with Engine(
        state_dir=tmp_path, agent_layer=agent_layer, workflows=workflows, create=False
    ) as eng:
        assert eng.resume(jid).phase == "waiting"
        eng.reply(jid, waiting.pending_waits[0].wait_id, {"answers": [{"text": "go"}]})
        assert eng.run(jid).phase == "completed"
        assert [
            (e.node, e.provider) for e in eng.events(jid) if isinstance(e, events.JobWarningEvent)
        ] == [(node, provider) for node, _, _, providers in cases for provider in providers]


def test_structured_warnings_and_turn_errors(tmp_path: Path) -> None:
    from castle_steward_engine.events import (
        ErrorKind,
        JobFailedEvent,
        JobWarningEvent,
        TurnCompletedEvent,
    )
    from castle_steward_engine.workflow import QuotaReading, QuotaSnapshot

    def on_step(info: JobInfo) -> None:
        info.agent_quota(tmp_path)
        info.warn("custom_note", "custom step warning")

    wf = _make_workflow(on_step=on_step, workdir=tmp_path)
    calls = {"decide": 0}

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.expects_tool == "submit_choice":
            calls["decide"] += 1
            if calls["decide"] == 1:
                return FakeTurnOutcome()  # trigger missing-submission nudge warning
            if calls["decide"] == 2:
                ctx.call_tool("request_human_input", {"questions": [{"prompt": "continue?"}]})
                return FakeTurnOutcome()
            return FakeTurnOutcome(
                state="failed",
                provider_started=True,
                error="API error 429: Subscription quota exhausted.",
                failure_kind="rate_limited",
                prompt_delivery="delivered",
            )
        return FakeTurnOutcome()

    quota = QuotaSnapshot(
        by_agent={
            "claude": QuotaReading(
                status="credentials_unavailable", reason="missing_credentials", reauth_required=True
            ),
            "codex": QuotaReading(status="login_expired", blocked=True, reauth_required=True),
            "grok": QuotaReading(status="ok", blocked=True),
            "muse": QuotaReading(status="unsupported"),
            "reauth_ok": QuotaReading(status="ok", blocked=True, reauth_required=True),
        }
    )
    al = FakeAgentLayer({"demo": wf}, handler, quota=quota)
    with Engine(state_dir=tmp_path, agent_layer=al, workflows={"demo": wf}) as eng:
        jid = eng.start("demo", {"items": ["a"]}).job_id
        st_wait = eng.run(jid)
        assert st_wait.phase == "waiting" and st_wait.warning_count == 7

        # Replying replays the agent node; nudge warning must NOT duplicate on replay.
        eng.reply(jid, st_wait.pending_waits[0].wait_id, {"answers": [{"text": "go"}]})
        with pytest.raises(TurnFailedError, match="429") as failed_exc:
            eng.run(jid)
        assert failed_exc.value.failure_kind == "rate_limited"
        assert failed_exc.value.prompt_delivery == "delivered"
        assert failed_exc.value.termination_confirmed is True

        st = eng.inspect(jid)
        assert st.phase == "failed" and st.warning_count == 7
        assert eng.store.list_jobs()[0].warning_count == 7

        evs = eng.events(jid)
        warnings = [e for e in evs if isinstance(e, JobWarningEvent)]
        assert [w.code for w in warnings] == [
            "quota_unavailable",
            "quota_unavailable",
            "quota_blocked",
            "quota_unavailable",
            "quota_blocked",
            "custom_note",
            "turn_nudge",
        ]
        by_prov = {
            w.provider: w.message
            for w in warnings
            if w.code.startswith("quota_") and w.provider is not None
        }
        for agent in ("claude", "codex", "reauth_ok"):
            assert f"run `al {agent}` in {tmp_path} to sign in" in by_prov[agent]
        assert "to sign in" not in by_prov["muse"]
        assert "to sign in" not in by_prov["grok"]

        failed_turns = [
            e for e in evs if isinstance(e, TurnCompletedEvent) and e.status == "failed"
        ]
        assert len(failed_turns) == 1
        assert failed_turns[0].error_kind == ErrorKind.TURN_FAILED
        assert failed_turns[0].error is not None and "429" in failed_turns[0].error
        assert failed_turns[0].al_invocation_id is not None

        db_turn = eng.store.get_latest_turn(jid, failed_turns[0].turn_key)
        assert db_turn is not None and db_turn.status == "failed"

        job_failed = [e for e in evs if isinstance(e, JobFailedEvent)]
        assert len(job_failed) == 1
        assert job_failed[0].error_kind == ErrorKind.TURN_FAILED
        assert job_failed[0].provider == "codex"
        assert job_failed[0].al_invocation_id == failed_turns[0].al_invocation_id


def test_agent_on_failed_commits_validated_recovery_update(tmp_path: Path) -> None:
    g: Graph[DemoState] = Graph()
    g.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="go", agent=SPEC, workdir=tmp_path),
        then=lambda _s, r: {"note": r.note},
        on_failed=lambda _s, exc: {"note": f"recovered:{exc.provider}"},
    )
    g.entry("decide").edge("decide", END)
    wf = Workflow(name="recover", input=DemoInput, state=DemoState, graph=g)
    failed_usage = TurnUsage(
        model="gpt-6.2-sol",
        input_tokens=50,
        output_tokens=10,
        cost_usd=0.05,
        cost_kind=CostKind.ESTIMATED_API_EQUIVALENT,
    )
    al = FakeAgentLayer(
        {"recover": wf},
        lambda _c: FakeTurnOutcome(state="failed", error="429", usage=failed_usage),
    )
    with Engine(state_dir=tmp_path, agent_layer=al, workflows={"recover": wf}) as eng:
        jid = eng.start("recover", {"items": ["a"]}).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        assert st.state["note"] == "recovered:codex"
        assert st.cost_usd == pytest.approx(0.05)
        failed_ev = next(e for e in eng.events(jid) if isinstance(e, events.TurnCompletedEvent))
        assert failed_ev.status == "failed" and failed_ev.usage == failed_usage


def test_turn_usage_and_cost_persistence(tmp_path: Path) -> None:
    wf = _make_workflow(workdir=tmp_path)
    nudge_usage = TurnUsage(
        model="claude-opus-4-6",
        input_tokens=100,
        cached_input_tokens=0,
        output_tokens=20,
        cost_usd=0.125,
        cost_kind=CostKind.PROVIDER_REPORTED,
    )
    decide_usage = TurnUsage(
        model="gpt-6.2-sol",
        input_tokens=200,
        output_tokens=50,
        cost_usd=0.25,
        cost_kind=CostKind.ESTIMATED_API_EQUIVALENT,
    )
    tokens_only = TurnUsage(model="muse-1", input_tokens=40, output_tokens=10)
    mode = {"with_cost": True}

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        tool = ctx.active_turn.expects_tool
        if tool == "submit_choice":
            if mode["with_cost"] and not ctx.is_continue:
                return FakeTurnOutcome(usage=nudge_usage)  # missing submission -> nudge
            ctx.call_tool("submit_choice", {"go": True, "note": "ok"})
            return FakeTurnOutcome(usage=decide_usage if mode["with_cost"] else tokens_only)
        if tool == "submit_work":
            ctx.call_tool("submit_work", {"value": ctx.prompt})
            return FakeTurnOutcome(usage=tokens_only)
        ctx.call_tool("submit_report", {"summary": "done"})
        return FakeTurnOutcome()

    al = FakeAgentLayer({"demo": wf}, handler)
    with Engine(state_dir=tmp_path, agent_layer=al, workflows={"demo": wf}) as eng:
        jid_cost = eng.start("demo", {"items": ["a"], "loops": 1}).job_id
        st_wait = eng.run(jid_cost)
        eng.reply(jid_cost, st_wait.pending_waits[0].wait_id, {"answers": [{"choice": "yes"}]})
        st_done = eng.run(jid_cost)
        assert st_done.phase == "completed"
        assert st_done.cost_usd == pytest.approx(0.375)

        turn_events = [e for e in eng.events(jid_cost) if isinstance(e, events.TurnCompletedEvent)]
        assert [e.usage for e in turn_events] == [nudge_usage, decide_usage, tokens_only, None]
        # Persisted turn row retains both cost_usd and structured usage_json.
        first_row = eng.store.get_latest_turn(jid_cost, turn_events[0].turn_key)
        assert first_row is not None and first_row.status == "completed"
        assert first_row.cost_usd == pytest.approx(0.125)
        assert first_row.usage_json is not None
        assert TurnUsage.model_validate_json(first_row.usage_json) == nudge_usage

        mode["with_cost"] = False
        jid_free = eng.start("demo", {"items": ["b"], "loops": 1}).job_id
        st_wait_free = eng.run(jid_free)
        eng.reply(jid_free, st_wait_free.pending_waits[0].wait_id, {"answers": [{"choice": "yes"}]})
        st_done_free = eng.run(jid_free)
        assert st_done_free.cost_usd is None

        by_id = {j.job_id: j for j in eng.store.list_jobs()}
        assert by_id[jid_cost].cost_usd == pytest.approx(0.375)
        assert by_id[jid_free].cost_usd is None

    # Engine must reject sessions whose AgentSpec omits model.
    g_nomodel: Graph[DemoState] = Graph()
    g_nomodel.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(
            session="lead", prompt="go", agent=AgentSpec(agent="codex"), workdir=tmp_path
        ),
        then=lambda _s, r: {"note": r.note},
    ).entry("decide").edge("decide", END)
    wf_nomodel = Workflow(name="nomodel", input=DemoInput, state=DemoState, graph=g_nomodel)
    with (
        Engine(
            state_dir=tmp_path / "nomodel",
            agent_layer=FakeAgentLayer({"nomodel": wf_nomodel}, lambda _c: None),
            workflows={"nomodel": wf_nomodel},
        ) as eng,
        pytest.raises(EngineError, match=r"AgentSpec\.model"),
    ):
        eng.run(eng.start("nomodel", {"items": ["a"]}).job_id)


def test_other_version_job_ownership_gate_summary_and_tolerant_reply(tmp_path: Path) -> None:
    diff_t = waits.WorkingTreeDiff(repo=tmp_path)
    mid_seen: list[tuple[list[str], waits.CodeDiff | None]] = []
    st_dir = tmp_path / "st"

    def _ask_gate(_s: DemoState) -> waits.QuestionsWait:
        if not mid_seen:
            with Engine(state_dir=st_dir, workflows={}, create=False) as reader:
                mid_seen.append((reader.inspect(jid).next_nodes, reader.resolve_job_diff(jid)))
        return waits.QuestionsWait(questions=(waits.Question(prompt="Ok?"),))

    g: Graph[DemoState] = Graph()
    g.step("prep", lambda _s, _j: {"note": "prepped"})
    g.wait("gate", ask=_ask_gate, then=lambda _s, r: {"note": r.answers[0].text or ""})
    g.entry("prep").edge("prep", "gate").edge("gate", END)
    wf = Workflow(
        "pwf",
        DemoInput,
        DemoState,
        g,
        diff=lambda s: diff_t if s.note else None,
        stats=lambda _s: FinalReport(summary="ok"),
    )
    wfs = {"pwf": wf}

    with Engine(state_dir=st_dir, workflows=wfs, installed_version="1.0.0") as v1:
        jid = v1.start("pwf", {}).job_id
        assert v1.store.get_job(jid).engine_version == "1.0.0"
        wait_id = v1.run(jid).pending_waits[0].wait_id
    assert mid_seen == [(["gate"], diff_t)]

    with Engine(state_dir=st_dir, workflows={}, create=False, installed_version="2.0.0") as v2:
        assert v2.check_active_jobs().ok and v2.check_active_jobs().checked == 0
        st = v2.inspect(jid)
        assert (st.phase, st.diff, st.next_nodes) == ("waiting", diff_t, ["gate"])
        assert v2.resolve_job_diff(jid) == diff_t
        assert v2.stats()[0].workflow_stats == {"summary": "ok"}
        assert v2.pause(jid).phase == "paused" and v2.resume(jid).phase == "waiting"
        with pytest.raises(EngineError, match="pinned to engine version"):
            v2.run(jid)
        with pytest.raises(EngineError, match="pinned to engine version"):
            v2.read_checkpoint_state(jid)
        with pytest.raises(ValidationError):
            v2.reply(jid, wait_id, {"answers": [{"text": "ok"}], "extra_field": 1})
        v2.store.record_reply(
            jid,
            wait_id,
            '{"type":"questions","answers":[{"text":"go","future_a":1}],"future":1}',
        )
        assert v2.inspect(jid).phase == "queued"

    with Engine(state_dir=st_dir, workflows=wfs, create=False, installed_version="1.0.0") as v1:
        done = v1.run(jid)
        assert done.phase == "completed" and done.state and done.state["note"] == "go"
        jid2 = v1.start("pwf", {}).job_id
        v1.run(jid2)

    with Engine(state_dir=st_dir, workflows={}, create=False, installed_version="2.0.0") as v2:
        assert v2.run(jid).phase == "completed"
        assert v2.abandon(jid2).phase == "abandoned"


def test_node_summary_recorded_on_completion_events_and_failures_warn(tmp_path: Path) -> None:
    def boom(_state: DemoState, _update: dict[str, Any]) -> NodeSummary:
        raise RuntimeError("bad summary")

    def crash(_state: DemoState, _result: StepChoice) -> dict[str, Any]:
        raise RuntimeError("then blew up")

    full = NodeSummary(
        summary="**ok** · `hi`",
        body="Because.",
        details=DetailSection(label="Items (1)", body="- one"),
        links=(waits.Link(url=AnyHttpUrl("https://example.test/pr/1"), label="PR #1"),),
    )
    g: Graph[DemoState] = Graph()
    g.step("ok", lambda _s, _j: {"note": "hi"}, summary=lambda _s, _u: full)
    g.step("none", lambda _s, _j: {}, summary=lambda _s, _u: None)
    g.step("empty", lambda _s, _j: {}, summary=lambda _s, _u: NodeSummary())
    g.step("boom", lambda _s, _j: {}, summary=boom)
    g.step("untyped", lambda _s, _j: {}, summary=lambda _s, _u: {"summary": "x"})  # type: ignore[arg-type, return-value]
    g.agent(
        "act",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="go", agent=SPEC, workdir=tmp_path),
        then=crash,
        summary=lambda s, r: NodeSummary(summary=f"{s.note} -> {r.note}"),
    )
    g.entry("ok").edge("ok", "none").edge("none", "empty").edge("empty", "boom")
    g.edge("boom", "untyped").edge("untyped", "act").edge("act", END)
    wf = Workflow("summary", DemoInput, DemoState, g)
    usage = TurnUsage(
        model="m",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.01,
        cost_kind=CostKind.PROVIDER_REPORTED,
    )
    asked = False

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        nonlocal asked
        if not asked:
            asked = True
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "ok?"}]})
        else:
            ctx.call_tool("submit_choice", {"go": True, "note": "finish"})
        return FakeTurnOutcome(usage=usage)

    with Engine(
        state_dir=tmp_path / "st",
        agent_layer=FakeAgentLayer({"summary": wf}, handler),
        workflows={"summary": wf},
    ) as eng:
        jid = eng.start("summary", {}).job_id
        wait = eng.run(jid).pending_waits[0]
        eng.reply(jid, wait.wait_id, {"answers": [{"text": "yes"}]})
        with pytest.raises(RuntimeError, match="then blew up"):
            eng.run(jid)
        evs = eng.events(jid)

    # A step's summary round-trips; empty ones are dropped; a failing or mistyped callback warns.
    steps = {e.node: e.summary for e in evs if e.type == "step_completed"}
    assert steps == {"ok": full, "none": None, "empty": None, "boom": None, "untyped": None}
    assert all(e.summary is None for e in evs if e.type == "step_started")
    warned = {
        e.node: e.message
        for e in evs
        if isinstance(e, events.JobWarningEvent) and e.code == "node_summary_failed"
    }
    assert warned.keys() == {"boom", "untyped"} and "bad summary" in warned["boom"]
    # Only the submission carries a summary, and its cost record is written before `then` crashes.
    question, submission = (e for e in evs if isinstance(e, events.TurnCompletedEvent))
    assert (question.outcome, question.summary) == (events.TurnOutcome.QUESTION, None)
    assert (submission.outcome, submission.usage) == (events.TurnOutcome.SUBMISSION, usage)
    assert submission.summary == NodeSummary(summary="hi -> finish")

    # Records written by another engine version replay without a summary or with unknown fields.
    stored = submission.model_dump(mode="json", exclude={"summary"}) | {"future_field": 1}
    assert events.parse_run_event(json.dumps(stored)).summary is None  # type: ignore[union-attr]
    stored["summary"] = {
        "summary": "x",
        "future_field": 1,
        "links": [{"type": "file", "path": "/tmp/worktree"}],
    }
    assert events.parse_run_event(json.dumps(stored)).summary == NodeSummary(summary="x")  # type: ignore[union-attr]


def test_fan_out_on_empty_routes_to_fallback_and_persists_evaluations(tmp_path: Path) -> None:
    g: Graph[DemoState] = Graph()
    g.step("prep", lambda _s, _j: {})
    g.step("work", lambda _item, _j: {"note": "ran"})
    g.step("after", lambda _s, _j: {"note": "fallback"})
    g.entry("prep")
    g.fan_out("prep", "work", StepChoice, lambda _s: (), on_empty="after")
    g.edge("work", "after").edge("after", END)
    wf = Workflow(
        name="eval-demo",
        input=DemoInput,
        state=DemoState,
        graph=g,
        evaluations=lambda s: [
            Evaluation(
                kind="demo",
                rubric_version=1,
                rater="r1",
                agent=SPEC,
                scores={"score": 9},
                summary=s.note or "ok",
            )
        ],
    )
    al = FakeAgentLayer({"eval-demo": wf}, lambda _c: None)
    with Engine(state_dir=tmp_path / "s1", agent_layer=al, workflows={"eval-demo": wf}) as eng:
        jid = eng.start("eval-demo", {"items": []}).job_id
        st = eng.run(jid)
        assert st.phase == "completed" and st.state is not None
        assert st.state["note"] == "fallback"
        (rating,) = eng.stats()[0].evaluations
        assert (rating.kind, rating.rater, rating.summary, rating.scores) == (
            "demo",
            "r1",
            "fallback",
            {"score": 9},
        )

    with pytest.raises(ValueError, match="best_effort"):
        Graph().agent(
            "bad",
            role=LEAD,
            expects=StepChoice,
            ask=lambda _s: Turn(session="s", prompt="p", agent=SPEC, workdir=tmp_path),
            then=lambda _s, _r: {},
            on_failed=lambda _s, _e: {},
            best_effort=True,
        )


@pytest.mark.parametrize("best_effort", [False, True])
def test_wait_gatekeeper_revises_bypasses_code_review_and_isolates_counters(
    tmp_path: Path,
    best_effort: bool,
) -> None:
    gate_spec = AgentSpec(agent="antigravity", model="gemini-4-neon-high")
    patch_path = tmp_path / "p.patch"
    patch_path.write_text("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n", encoding="utf-8")

    g: Graph[DemoState] = Graph()
    g.agent(
        "work",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="start", agent=SPEC, workdir=tmp_path),
        then=lambda _s, r: {"note": r.note},
        best_effort=best_effort,
        on_failed=None if best_effort else lambda _s, _exc: {"note": "fallback"},
    )
    g.entry("work").edge("work", END)
    wf = Workflow(
        name="gate-demo",
        input=DemoInput,
        state=DemoState,
        graph=g,
        wait_gatekeeper=WaitGatekeeper(
            ask=lambda _s, w, _c, _j: Turn(
                session="gate", prompt=f"check:{w.type}", agent=gate_spec, workdir=tmp_path
            ),
            max_revisions=2,
        ),
    )

    lead_turns = 0
    gate_turns = 0

    def handler(ctx: FakeTurnContext) -> None:
        nonlocal lead_turns, gate_turns
        if ctx.role == "wait_gatekeeper":
            gate_turns += 1
            if gate_turns == 1:
                assert not ctx.call_tool(
                    "submit_wait_review", {"approved": False, "findings": ["Missing context"]}
                ).is_error
            elif gate_turns == 2:
                assert not ctx.call_tool("submit_wait_review", {"approved": True}).is_error
            else:
                assert not ctx.call_tool(
                    "submit_wait_review", {"approved": False, "findings": ["Still vague"]}
                ).is_error
            return

        lead_turns += 1
        if lead_turns == 1:
            return  # triggers caller check_done nudge (independent of gatekeeper counter)
        if lead_turns == 2:
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "Vague?"}]})
        elif lead_turns == 3:
            assert "Missing context" in ctx.prompt
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "Clear?"}]})
        elif lead_turns == 4:
            assert "yes" in ctx.prompt
            ctx.call_tool(
                "request_human_code_review",
                {"question": "Review", "diff": {"type": "patch", "path": str(patch_path)}},
            )
        elif lead_turns == 5:
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "Second ask?"}]})
        elif lead_turns == 6:
            assert "Still vague" in ctx.prompt
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "Second try?"}]})
        elif lead_turns == 7:
            assert "Still vague" in ctx.prompt
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "Third try?"}]})
        else:
            ctx.call_tool("submit_choice", {"go": True, "note": "done"})

    al = FakeAgentLayer({"gate-demo": wf}, handler)
    with Engine(state_dir=tmp_path / "s1", agent_layer=al, workflows={"gate-demo": wf}) as eng:
        jid = eng.start("gate-demo", {"items": []}).job_id
        p1 = eng.run(jid)
        assert p1.phase == "waiting" and gate_turns == 2
        assert isinstance(p1.pending_waits[0].wait, waits.QuestionsWait)
        assert p1.pending_waits[0].wait.questions[0].prompt == "Clear?"
        drafts = list((tmp_path / "s1").rglob("question.json"))
        assert len(drafts) == 2
        for draft in drafts:
            draft.unlink()
        eng.reply(jid, p1.pending_waits[0].wait_id, {"answers": [{"text": "yes"}]})

        # CodeReviewWait bypasses gatekeeper completely (gate_turns stays 2, no replay re-call).
        p2 = eng.run(jid)
        assert p2.phase == "waiting" and gate_turns == 2
        assert isinstance(p2.pending_waits[0].wait, waits.CodeReviewWait)
        eng.reply(jid, p2.pending_waits[0].wait_id, {"approved": True})

        # Second ask hits max_revisions=2 cap (2 rejections -> 3rd try opens directly).
        p3 = eng.run(jid)
        assert p3.phase == "waiting" and gate_turns == 4
        assert isinstance(p3.pending_waits[0].wait, waits.QuestionsWait)
        assert p3.pending_waits[0].wait.questions[0].prompt == "Third try?"
        eng.reply(jid, p3.pending_waits[0].wait_id, {"answers": [{"text": "ok"}]})
    assert wf.wait_gatekeeper is not None
    resumed = replace(wf, wait_gatekeeper=replace(wf.wait_gatekeeper, max_revisions=1))
    with Engine(state_dir=tmp_path / "s1", agent_layer=al, workflows={"gate-demo": resumed}) as eng:
        done = eng.run(jid)
        assert (
            sum(
                isinstance(e, events.JobWarningEvent) and e.code == "wait_gatekeeper_bypassed"
                for e in eng.events(jid)
            )
            == 1
        )
        assert done.phase == "completed" and done.state is not None and done.state["note"] == "done"
        assert gate_turns == 4  # Replays never re-executed gatekeeper.

    # Gatekeeper failure fails the job loudly (never silently bypasses).
    def fail_handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.role == "wait_gatekeeper":
            return FakeTurnOutcome(state="failed", error="provider outage")
        ctx.call_tool("request_human_input", {"questions": [{"prompt": "Hi?"}]})
        return FakeTurnOutcome()

    al_fail = FakeAgentLayer({"gate-demo": wf}, fail_handler)
    with Engine(state_dir=tmp_path / "s2", agent_layer=al_fail, workflows={"gate-demo": wf}) as eng:
        jid = eng.start("gate-demo", {"items": []}).job_id
        with pytest.raises(EngineError, match=r"Wait gatekeeper failed.*provider outage"):
            eng.run(jid)
        assert eng.inspect(jid).phase == "failed"


@pytest.mark.parametrize(
    ("delivery", "confirmed", "established", "has_fallback", "expect_reroute", "action"),
    [
        pytest.param("not_delivered", True, False, True, True, "retry", id="safe-reroute"),
        pytest.param("delivered", True, False, True, False, "retry", id="delivered-no-reroute"),
        pytest.param("unknown", True, False, True, False, "retry", id="unknown-no-reroute"),
        pytest.param("not_delivered", False, False, True, False, "retry", id="unconfirmed-wait"),
        pytest.param("not_delivered", True, True, True, False, "retry", id="established-wait"),
        pytest.param("not_delivered", True, False, False, False, "stop", id="no-fallback-stop"),
    ],
)
def test_auth_required_reroute_and_signin_wait(
    tmp_path: Path,
    delivery: str,
    confirmed: bool,
    established: bool,
    has_fallback: bool,
    expect_reroute: bool,
    action: str,
) -> None:
    alt = AgentSpec(agent="claude", model="opus-test")
    post_quota: list[QuotaSnapshot] = []

    def reroute(_s: DemoState, _failed: AgentSpec, job: JobInfo) -> RerouteResult | None:
        assert "codex" in job.auth_failed_agents()
        assert job.agent_quota(tmp_path).for_spec(SPEC).reauth_required is True
        return RerouteResult(agent=alt, state_update={"note": "rerouted"}) if has_fallback else None

    g: Graph[DemoState] = Graph()
    g.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="go", agent=SPEC, workdir=tmp_path),
        then=lambda _s, r: {"summary": r.note},
        reroute=reroute,
    )

    def _record_after(_s: DemoState, info: JobInfo) -> dict[str, Any]:
        post_quota.append(info.agent_quota(tmp_path))
        return {}

    g.step("after", _record_after)
    g.entry("decide").edge("decide", "after").edge("after", END)
    wf = Workflow(name="auth-demo", input=DemoInput, state=DemoState, graph=g)

    failed_once = False
    asked = False

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        nonlocal failed_once, asked
        if established and not ctx.is_continue and not asked:
            asked = True
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "continue?"}]})
            return FakeTurnOutcome()
        if ctx.agent.agent == "codex" and not failed_once:
            failed_once = True
            return FakeTurnOutcome(
                state="failed",
                provider_started=(delivery == "delivered"),
                error="login expired",
                failure_kind="auth_required",
                prompt_delivery=delivery,
                termination_confirmed=confirmed,
            )
        if expect_reroute and not asked:
            asked = True
            ctx.call_tool("request_human_input", {"questions": [{"prompt": "confirm?"}]})
            return FakeTurnOutcome()
        ctx.call_tool("submit_choice", {"go": True, "note": ctx.agent.agent})
        return FakeTurnOutcome()

    al = FakeAgentLayer({"auth-demo": wf}, handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"auth-demo": wf}) as eng:
        jid = eng.start("auth-demo", {"items": []}).job_id
        st = eng.run(jid)
        if established:
            assert st.phase == "waiting"
            eng.reply(jid, st.pending_waits[0].wait_id, {"answers": [{"text": "yes"}]})
            st = eng.run(jid)

        if expect_reroute:
            # Reroute survives an intervening human wait and preserves state_update + burned quota.
            assert st.phase == "waiting" and st.pending_waits[0].session_name == "lead"
            eng.reply(jid, st.pending_waits[0].wait_id, {"answers": [{"text": "ok"}]})
            done = eng.run(jid)
            assert done.phase == "completed" and done.state is not None
            assert done.state["note"] == "rerouted" and done.state["summary"] == "claude"
            assert post_quota[0].for_spec(SPEC).blocked is True
            assert any(
                isinstance(e, events.JobWarningEvent)
                and e.code == "auth_rerouted"
                and e.provider == "codex"
                for e in eng.events(jid)
            )
            return

        assert st.phase == "waiting" and len(st.pending_waits) == 1
        wait = st.pending_waits[0].wait
        assert isinstance(wait, waits.QuestionsWait) and wait.is_escalation is True
        assert wait.context is not None and f"al codex` in `{tmp_path}" in wait.context
        eng.reply(jid, st.pending_waits[0].wait_id, {"answers": [{"choice": action}]})
        final = eng.run(jid)
        if action == "stop":
            assert final.phase == "abandoned"
        else:
            assert final.phase == "completed" and final.state is not None
            assert final.state["summary"] == "codex"
            assert post_quota[0].for_spec(SPEC).blocked is False


@pytest.mark.parametrize("fail_at", ["reserve_start", "rebind"])
def test_auth_reroute_reservation_failure_does_not_leak_state_on_resume(
    tmp_path: Path, fail_at: str
) -> None:
    alt = AgentSpec(agent="claude", model="opus-test")
    g: Graph[DemoState] = Graph()
    g.agent(
        "first",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="first", agent=SPEC, workdir=tmp_path),
        then=lambda _s, r: {"summary": r.note},
        reroute=lambda _s, _f, _j: RerouteResult(agent=alt, state_update={"note": "claude"}),
    )
    g.agent(
        "second",
        role=LEAD,
        expects=StepChoice,
        ask=lambda s: Turn(
            session="lead",
            prompt="second",
            agent=alt if s.note == "claude" else SPEC,
            workdir=tmp_path,
        ),
        then=lambda _s, r: {"summary": f"done:{r.note}"},
    )
    g.entry("first").edge("first", "second").edge("second", END)
    wf = Workflow(name="reroute-fail", input=DemoInput, state=DemoState, graph=g)

    failed_auth = False

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        nonlocal failed_auth
        if ctx.prompt == "first" and not failed_auth:
            failed_auth = True
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                error="login expired",
                failure_kind="auth_required",
                prompt_delivery="not_delivered",
                termination_confirmed=True,
            )
        ctx.call_tool("submit_choice", {"go": True, "note": ctx.agent.agent})
        return FakeTurnOutcome()

    al = FakeAgentLayer({"reroute-fail": wf}, handler)
    real_reserve_start = al.reserve_start
    fail_once = True

    def flaky_reserve_start(workdir: Path) -> Any:
        nonlocal fail_once
        if fail_at == "reserve_start" and failed_auth and fail_once:
            fail_once = False
            raise AgentLayerError("reserve_start failed")
        return real_reserve_start(workdir)

    al.reserve_start = flaky_reserve_start  # type: ignore[method-assign]
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"reroute-fail": wf}) as eng:
        real_rebind = eng.store.rebind_session_for_reroute

        def flaky_rebind(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_once
            if fail_at == "rebind" and fail_once:
                fail_once = False
                raise EngineError("rebind failed")
            return real_rebind(*args, **kwargs)

        eng.store.rebind_session_for_reroute = flaky_rebind  # type: ignore[method-assign]
        jid = eng.start("reroute-fail", {"items": []}).job_id
        with pytest.raises((AgentLayerError, EngineError), match="failed"):
            eng.run(jid)
        eng.resume(jid)
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "" and done.state["summary"] == "done:codex"
