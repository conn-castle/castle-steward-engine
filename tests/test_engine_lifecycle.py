"""Behavioral tests for Job 2a engine lifecycle: waits, pause/resume, abandon, and detach."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from castle_steward_engine import (
    END,
    CostKind,
    Engine,
    Graph,
    JobStateError,
    NoProviderConversationError,
    Turn,
    TurnFailedError,
    TurnUsage,
    Workflow,
    events,
    waits,
)
from castle_steward_engine.agent_layer import DispatchResult
from castle_steward_engine.mcp_server import SessionDir
from castle_steward_engine.testing import (
    FakeAgentLayer,
    FakeTurnContext,
    FakeTurnOutcome,
    SimulatedCrash,
)
from tests.conftest import LEAD, SPEC, DemoInput, DemoState, StepChoice

# Upper bound for background worker threads in in-process lifecycle tests.
_THREAD_TIMEOUT_SECONDS = 5.0
# Short poll cadence while waiting for a concurrent thread to publish a phase transition.
_POLL_INTERVAL_SECONDS = 0.005


def _make_single_agent_workflow(workdir: Path) -> Workflow:
    graph: Graph[DemoState] = Graph()
    graph.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _state: Turn(session="lead", prompt="decide once", agent=SPEC, workdir=workdir),
        then=lambda _state, reply: {"note": reply.note},
    ).entry("decide").edge("decide", END)
    return Workflow(name="single", input=DemoInput, state=DemoState, graph=graph)


def test_wait_resume_does_not_recall_ask_and_reconciles_stale_waits(tmp_path: Path) -> None:
    wait_ask_calls = 0
    agent_ask_calls = 0

    def _ask_wait(_state: DemoState) -> waits.QuestionsWait:
        nonlocal wait_ask_calls
        wait_ask_calls += 1
        return waits.QuestionsWait(questions=(waits.Question(prompt=f"confirm #{wait_ask_calls}"),))

    def _ask_agent(_state: DemoState) -> Turn:
        nonlocal agent_ask_calls
        agent_ask_calls += 1
        return Turn(session="lead", prompt=f"turn #{agent_ask_calls}", agent=SPEC, workdir=tmp_path)

    graph: Graph[DemoState] = Graph()
    graph.wait("confirm", ask=_ask_wait, then=lambda _state, reply: {"note": reply.answers[0].text})
    graph.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=_ask_agent,
        then=lambda _state, reply: {"summary": reply.note},
    )
    graph.entry("confirm").edge("confirm", "decide").edge("decide", END)
    workflow = Workflow(name="no-recall", input=DemoInput, state=DemoState, graph=graph)

    def handler(ctx: FakeTurnContext) -> None:
        if not ctx.is_continue:
            assert not ctx.call_tool("ask", {"questions": [{"prompt": "clarify?"}]}).is_error
            return
        assert "agent-answer" in ctx.prompt
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "done"}).is_error

    fake_al = FakeAgentLayer({"no-recall": workflow}, handler)
    with Engine(
        state_dir=tmp_path / "state", agent_layer=fake_al, workflows={"no-recall": workflow}
    ) as engine:
        job_id = engine.start("no-recall", {}).job_id

        wait_status = engine.run(job_id)
        assert wait_status.phase == "waiting" and wait_ask_calls == 1
        assert wait_status.pending_waits[0].opened_at is not None
        wid = wait_status.pending_waits[0].wait_id
        engine.reply(job_id, wid, {"answers": [{"text": "wait-answer"}]})

        agent_status = engine.run(job_id)
        assert agent_status.phase == "waiting"
        assert agent_status.pending_waits[0].opened_at is not None
        assert wait_ask_calls == 1 and agent_ask_calls == 1

        # Seed a stale unanswered wait row to verify reconciliation withdraws it cleanly.
        stale = waits.QuestionsWait(questions=(waits.Question(prompt="obsolete?"),))
        engine.store.record_wait(
            job_id=job_id,
            wait_id="stale-wait",
            node="confirm",
            task_id="stale-task",
            ordinal=0,
            wait_json=stale.model_dump_json(),
        )
        aid = agent_status.pending_waits[0].wait_id
        engine.reply(job_id, aid, {"answers": [{"text": "agent-answer"}]})

        done = engine.run(job_id)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "wait-answer" and done.state["summary"] == "done"
        assert wait_ask_calls == 1 and agent_ask_calls == 1
        withdrawn = [
            ev for ev in engine.events(job_id) if isinstance(ev, events.WaitWithdrawnEvent)
        ]
        assert [ev.wait_id for ev in withdrawn] == ["stale-wait"]


def test_pause_cancels_active_turn_guards_resume_while_pausing_and_retries_attempt_plus_one(
    tmp_path: Path,
) -> None:
    workflow = _make_single_agent_workflow(tmp_path)
    wait_entered = threading.Event()
    allow_cancel_finish = threading.Event()
    cancel_unblocks_wait = threading.Event()
    cancelled_result: list[DispatchResult] = []

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return FakeTurnOutcome(state="running", provider_started=True)
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "retry-ok"}).is_error
        return FakeTurnOutcome()

    def on_wait(_invocation_id: str) -> DispatchResult | None:
        if len(fake_al.calls) != 1:
            return None
        wait_entered.set()
        assert cancel_unblocks_wait.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return cancelled_result[0]

    cancel_usage = TurnUsage(
        model="claude-opus-4-6",
        input_tokens=80,
        output_tokens=10,
        cost_usd=0.08,
        cost_kind=CostKind.PROVIDER_REPORTED,
    )

    def on_cancel(invocation_id: str) -> DispatchResult:
        # Hold cancel briefly so we can verify `resume()` raises while `phase == "pausing"`.
        assert allow_cancel_finish.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        result = DispatchResult(
            handle=fake_al.calls[0].handle,
            invocation_id=invocation_id,
            state="cancelled",
            termination_confirmed=True,
            condition_met=True,
            usage=cancel_usage,
        )
        cancelled_result.append(result)
        cancel_unblocks_wait.set()
        return result

    fake_al = FakeAgentLayer({"single": workflow}, handler, on_wait=on_wait, on_cancel=on_cancel)
    with Engine(
        state_dir=tmp_path / "state", agent_layer=fake_al, workflows={"single": workflow}
    ) as engine:
        job_id = engine.start("single", {}).job_id
        run_holder: dict[str, Any] = {}
        run_thread = threading.Thread(
            target=lambda: run_holder.setdefault("status", engine.run(job_id))
        )
        run_thread.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        pause_holder: dict[str, Any] = {}
        pause_thread = threading.Thread(
            target=lambda: pause_holder.setdefault("status", engine.pause(job_id))
        )
        pause_thread.start()

        deadline = time.monotonic() + _THREAD_TIMEOUT_SECONDS
        while engine.inspect(job_id).phase != "pausing":
            assert time.monotonic() < deadline, "job did not enter pausing phase before timeout"
            time.sleep(_POLL_INTERVAL_SECONDS)

        with pytest.raises(JobStateError, match="pausing"):
            engine.resume(job_id)

        allow_cancel_finish.set()
        pause_thread.join(timeout=_THREAD_TIMEOUT_SECONDS)
        run_thread.join(timeout=_THREAD_TIMEOUT_SECONDS)
        assert not pause_thread.is_alive() and not run_thread.is_alive()
        assert run_holder["status"].phase == "paused"
        assert run_holder["status"].last_error is None
        assert fake_al.cancelled == [fake_al.calls[0].invocation_id]

        with pytest.raises(JobStateError, match="resume first"):
            engine.run(job_id)

        resumed = engine.resume(job_id)
        assert resumed.phase == "queued"
        done = engine.run(job_id)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "retry-ok"
        assert done.cost_usd == pytest.approx(0.08)
        cancelled_ev = [
            e
            for e in engine.events(job_id)
            if isinstance(e, events.TurnCompletedEvent) and e.status == "cancelled"
        ]
        assert len(cancelled_ev) == 1 and cancelled_ev[0].usage == cancel_usage
        assert [call.attempt for call in fake_al.calls] == [1, 2]


def test_turn_completing_as_cancel_lands_stays_completed_and_emits_event(tmp_path: Path) -> None:
    workflow = _make_single_agent_workflow(tmp_path)
    wait_entered = threading.Event()
    release_wait = threading.Event()

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "raced-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    def on_wait(_invocation_id: str) -> DispatchResult | None:
        wait_entered.set()
        assert release_wait.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return None

    def on_cancel(invocation_id: str) -> DispatchResult:
        # Provider reports turn already completed just as cancel landed.
        result = DispatchResult(
            handle=fake_al.calls[0].handle,
            invocation_id=invocation_id,
            state="completed",
            termination_confirmed=True,
            condition_met=True,
        )
        release_wait.set()
        return result

    fake_al = FakeAgentLayer({"single": workflow}, handler, on_wait=on_wait, on_cancel=on_cancel)
    with Engine(
        state_dir=tmp_path / "state", agent_layer=fake_al, workflows={"single": workflow}
    ) as engine:
        job_id = engine.start("single", {}).job_id
        run_holder: dict[str, Any] = {}
        run_thread = threading.Thread(
            target=lambda: run_holder.setdefault("status", engine.run(job_id))
        )
        run_thread.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        engine.pause(job_id)
        run_thread.join(timeout=_THREAD_TIMEOUT_SECONDS)
        assert not run_thread.is_alive()
        assert run_holder["status"].phase == "completed"
        assert run_holder["status"].state is not None
        assert run_holder["status"].state["note"] == "raced-ok"

        turn_events = [
            ev for ev in engine.events(job_id) if isinstance(ev, events.TurnCompletedEvent)
        ]
        assert len(turn_events) == 1
        assert turn_events[0].status == "completed" and turn_events[0].outcome == "submission"


def test_provider_acceptance_unknown_fails_loudly_after_cancelled_or_failed_first_turn(
    tmp_path: Path,
) -> None:
    workflow = _make_single_agent_workflow(tmp_path)

    # Case 1: first turn cancelled with unknown provider acceptance -> fails loudly.
    def cancelled_first_handler(_ctx: FakeTurnContext) -> FakeTurnOutcome:
        cancel_engine.pause(cancel_job_id)
        return FakeTurnOutcome(
            state="cancelled", provider_started=False, provider_acceptance_unknown=True
        )

    cancel_al = FakeAgentLayer({"single": workflow}, cancelled_first_handler)
    with Engine(
        state_dir=tmp_path / "cancel-loud",
        agent_layer=cancel_al,
        workflows={"single": workflow},
    ) as cancel_engine:
        cancel_job_id = cancel_engine.start("single", {}).job_id
        assert cancel_engine.run(cancel_job_id).phase == "paused"
        cancel_engine.resume(cancel_job_id)
        with pytest.raises(NoProviderConversationError):
            cancel_engine.run(cancel_job_id)
        assert len(cancel_al.calls) == 1

    # Case 2: first turn failed/crashed with unknown provider acceptance -> fails loudly.
    def crashed_first_handler(_ctx: FakeTurnContext) -> FakeTurnOutcome:
        return FakeTurnOutcome(
            state="failed",
            provider_started=False,
            provider_acceptance_unknown=True,
            error="worker died mid-handshake",
        )

    crash_al = FakeAgentLayer({"single": workflow}, crashed_first_handler)
    with Engine(
        state_dir=tmp_path / "crash-loud", agent_layer=crash_al, workflows={"single": workflow}
    ) as crash_engine:
        crash_job_id = crash_engine.start("single", {}).job_id
        with pytest.raises(TurnFailedError, match="worker died mid-handshake"):
            crash_engine.run(crash_job_id)
        crash_engine.resume(crash_job_id)
        with pytest.raises(NoProviderConversationError):
            crash_engine.run(crash_job_id)


@pytest.mark.parametrize(
    ("first_outcome", "expect_fresh_start"),
    [
        pytest.param(
            FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=False,
                error="never launched",
            ),
            True,
            id="never-started-fresh-starts",
        ),
        pytest.param(
            FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error="acceptance unknown",
            ),
            False,
            id="acceptance-unknown-blocks-duplicate",
        ),
        pytest.param(
            FakeTurnOutcome(
                state="completed",
                provider_started=False,
                provider_acceptance_unknown=False,
            ),
            False,
            id="completed-turn-blocks-fresh-start",
        ),
    ],
)
def test_cross_task_session_fresh_start_respects_dispatch_safety(
    tmp_path: Path,
    first_outcome: FakeTurnOutcome,
    expect_fresh_start: bool,
) -> None:
    graph: Graph[DemoState] = Graph()
    graph.agent(
        "first",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="attempt 1", agent=SPEC, workdir=tmp_path),
        then=lambda _s, r: {"note": r.note},
        on_failed=lambda _s, exc: {"note": f"failed:{exc}"},
    )
    graph.agent(
        "second",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="attempt 2", agent=SPEC, workdir=tmp_path),
        then=lambda _s, r: {"summary": r.note},
    )
    graph.entry("first").edge("first", "second").edge("second", END)
    wf = Workflow(name="retry-session", input=DemoInput, state=DemoState, graph=graph)

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if len(al.calls) == 1:
            if first_outcome.state == "completed":
                assert not ctx.call_tool("submit_choice", {"go": True, "note": "done"}).is_error
            return first_outcome
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "recovered"}).is_error
        return FakeTurnOutcome()

    al = FakeAgentLayer({"retry-session": wf}, handler)
    with Engine(
        state_dir=tmp_path / "st", agent_layer=al, workflows={"retry-session": wf}
    ) as engine:
        jid = engine.start("retry-session", {}).job_id
        if expect_fresh_start:
            done = engine.run(jid)
            assert done.phase == "completed" and done.state is not None
            assert done.state["summary"] == "recovered"
            assert [c.is_continue for c in al.calls] == [False, False]
            assert al.calls[0].handle != al.calls[1].handle
        else:
            with pytest.raises(NoProviderConversationError):
                engine.run(jid)
            assert len(al.calls) == 1


def test_abandon_cancels_active_and_reserved_turns_and_preserves_workdir(tmp_path: Path) -> None:
    workdir = tmp_path / "repo-worktree"
    workdir.mkdir()
    sentinel = workdir / "keep.txt"
    sentinel.write_text("do not delete", encoding="utf-8")

    workflow = _make_single_agent_workflow(workdir)
    wait_entered = threading.Event()
    unblock_wait = threading.Event()
    cancelled_result: list[DispatchResult] = []

    def on_wait(_invocation_id: str) -> DispatchResult | None:
        wait_entered.set()
        assert unblock_wait.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return cancelled_result[0]

    def on_cancel(invocation_id: str) -> DispatchResult:
        result = DispatchResult(
            handle=fake_al.calls[0].handle,
            invocation_id=invocation_id,
            state="cancelled",
            termination_confirmed=True,
            condition_met=True,
        )
        cancelled_result.append(result)
        unblock_wait.set()
        return result

    fake_al = FakeAgentLayer(
        {"single": workflow},
        lambda _ctx: FakeTurnOutcome(state="running"),
        on_wait=on_wait,
        on_cancel=on_cancel,
    )
    with Engine(
        state_dir=tmp_path / "state", agent_layer=fake_al, workflows={"single": workflow}
    ) as engine:
        job_id = engine.start("single", {}).job_id
        run_holder: dict[str, Any] = {}
        run_thread = threading.Thread(
            target=lambda: run_holder.setdefault("status", engine.run(job_id))
        )
        run_thread.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        abandon_status = engine.abandon(job_id)
        run_thread.join(timeout=_THREAD_TIMEOUT_SECONDS)
        assert not run_thread.is_alive()
        assert abandon_status.phase in ("abandoning", "abandoned")
        assert run_holder["status"].phase == "abandoned"
        final_status = engine.inspect(job_id)
        assert final_status.phase == "abandoned" and final_status.ended_at is not None
        assert fake_al.cancelled == [fake_al.calls[0].invocation_id]
        assert sentinel.read_text(encoding="utf-8") == "do not delete"

        with pytest.raises(JobStateError):
            engine.resume(job_id)
        with pytest.raises(JobStateError):
            engine.run(job_id)

    # Also verify abandoning a job left with a crashed `reserved` turn cancels cleanly.
    reserved_al = FakeAgentLayer(
        {"single": workflow},
        lambda _ctx: FakeTurnOutcome(),
        crash_before_launch=lambda _inv_id, _is_cont: True,
    )
    with Engine(
        state_dir=tmp_path / "reserved-state",
        agent_layer=reserved_al,
        workflows={"single": workflow},
    ) as reserved_engine:
        reserved_job_id = reserved_engine.start("single", {}).job_id
        with pytest.raises(SimulatedCrash):
            reserved_engine.run(reserved_job_id)
        abandoned = reserved_engine.abandon(reserved_job_id)
        assert abandoned.phase == "abandoned" and abandoned.ended_at is not None
        assert len(reserved_al.cancelled) == 1


def test_detach_during_wait_leaves_turn_running_and_readopts_cleanly(tmp_path: Path) -> None:
    workflow = _make_single_agent_workflow(tmp_path)
    wait_entered = threading.Event()
    detach_triggered = threading.Event()

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "adopted-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    def on_wait(_invocation_id: str) -> DispatchResult | None:
        wait_entered.set()
        assert detach_triggered.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return None

    fake_al = FakeAgentLayer({"single": workflow}, handler, on_wait=on_wait)
    with Engine(
        state_dir=tmp_path / "state", agent_layer=fake_al, workflows={"single": workflow}
    ) as engine:
        job_id = engine.start("single", {}).job_id
        holder: dict[str, Any] = {}
        run_thread = threading.Thread(
            target=lambda: holder.setdefault("status", engine.run(job_id))
        )
        run_thread.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        engine.detach()
        detach_triggered.set()
        run_thread.join(timeout=_THREAD_TIMEOUT_SECONDS)
        assert not run_thread.is_alive()

        detached_status = holder["status"]
        assert detached_status.phase == "queued"
        assert detached_status.last_error is None
        assert len(detached_status.active_turns) == 1
        assert detached_status.active_turns[0].status == "running"

    # Next Engine process re-adopts the already-running turn without launching a second call.
    completed_result = DispatchResult(
        handle=fake_al.calls[0].handle,
        invocation_id=fake_al.calls[0].invocation_id,
        state="completed",
        termination_confirmed=True,
        condition_met=True,
    )
    readopt_al = FakeAgentLayer(
        {"single": workflow},
        handler,
        on_wait=lambda inv_id: (
            completed_result if inv_id == fake_al.calls[0].invocation_id else None
        ),
    )
    with Engine(
        state_dir=tmp_path / "state", agent_layer=readopt_al, workflows={"single": workflow}
    ) as second_engine:
        done = second_engine.run(job_id)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "adopted-ok"
        assert readopt_al.calls == []


def test_reserved_turn_launch_refreshes_mcp_config(tmp_path: Path) -> None:
    wf = _make_single_agent_workflow(tmp_path)
    crash = iter((True, False))

    def handler(ctx: FakeTurnContext) -> None:
        cfg = json.loads(SessionDir(ctx.session_dir).mcp_config_path.read_text(encoding="utf-8"))
        assert cfg["mcpServers"]["castle-steward"]["args"][0] == "-P"
        ctx.call_tool("submit_choice", {"go": True, "note": "ok"})

    al = FakeAgentLayer({"single": wf}, handler, crash_before_launch=lambda _i, _c: next(crash))
    with Engine(state_dir=tmp_path / "state", agent_layer=al, workflows={"single": wf}) as eng:
        jid = eng.start("single", {}).job_id
        with pytest.raises(SimulatedCrash):
            eng.run(jid)
        sess = eng.store.get_session(jid, "lead")
        assert sess is not None
        SessionDir(eng.store.session_dir(sess.session_id)).mcp_config_path.write_text(
            "{}", encoding="utf-8"
        )
        assert eng.run(jid).phase == "completed"
