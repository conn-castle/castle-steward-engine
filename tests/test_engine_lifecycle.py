"""Behavioral tests for Job 2a engine lifecycle: waits, pause/resume, abandon, and detach."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from castle_steward_engine import (
    END,
    Engine,
    Graph,
    JobStateError,
    NoProviderConversationError,
    Turn,
    Workflow,
    events,
    waits,
)
from castle_steward_engine.agent_layer import DispatchResult
from castle_steward_engine.testing import FakeAgentLayer, FakeTurnContext, FakeTurnOutcome
from tests.conftest import LEAD, SPEC, DemoInput, DemoState, StepChoice

_THREAD_TIMEOUT_SECONDS = 5.0


def _make_single_agent_workflow(workdir: Path) -> Workflow:
    graph: Graph[DemoState] = Graph()
    graph.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="lead", prompt="decide once", agent=SPEC, workdir=workdir),
        then=lambda _s, reply: {"note": reply.note},
    ).entry("decide").edge("decide", END)
    return Workflow(name="single", input=DemoInput, state=DemoState, graph=graph)


def test_wait_resume_does_not_recall_ask_for_wait_or_agent_nodes(tmp_path: Path) -> None:
    wait_ask_calls = 0
    agent_ask_calls = 0

    def _ask_wait(_state: DemoState) -> waits.TextWait:
        nonlocal wait_ask_calls
        wait_ask_calls += 1
        return waits.TextWait(question=f"confirm #{wait_ask_calls}")

    def _ask_agent(_state: DemoState) -> Turn:
        nonlocal agent_ask_calls
        agent_ask_calls += 1
        return Turn(session="lead", prompt=f"turn #{agent_ask_calls}", agent=SPEC, workdir=tmp_path)

    graph: Graph[DemoState] = Graph()
    graph.wait("confirm", ask=_ask_wait, then=lambda _s, r: {"note": r.text})
    graph.agent(
        "decide",
        role=LEAD,
        expects=StepChoice,
        ask=_ask_agent,
        then=lambda _s, r: {"summary": r.note},
    )
    graph.entry("confirm").edge("confirm", "decide").edge("decide", END)
    wf = Workflow(name="no-recall", input=DemoInput, state=DemoState, graph=graph)

    def handler(ctx: FakeTurnContext) -> None:
        if not ctx.is_continue:
            assert not ctx.call_tool("ask", {"question": "clarify?"}).is_error
            return
        assert "agent-answer" in ctx.prompt
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "done"}).is_error

    al = FakeAgentLayer({"no-recall": wf}, handler)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"no-recall": wf}) as eng:
        jid = eng.start("no-recall", {}).job_id

        w_status = eng.run(jid)
        assert w_status.phase == "waiting" and wait_ask_calls == 1
        eng.reply(jid, w_status.pending_waits[0].wait_id, {"text": "wait-answer"})

        a_status = eng.run(jid)
        assert a_status.phase == "waiting"
        assert wait_ask_calls == 1 and agent_ask_calls == 1
        eng.reply(jid, a_status.pending_waits[0].wait_id, {"text": "agent-answer"})

        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "wait-answer" and done.state["summary"] == "done"
        assert wait_ask_calls == 1 and agent_ask_calls == 1


def test_pause_cancels_active_turn_guards_resume_while_pausing_and_retries_attempt_plus_one(
    tmp_path: Path,
) -> None:
    wf = _make_single_agent_workflow(tmp_path)
    wait_entered = threading.Event()
    allow_cancel_finish = threading.Event()
    cancel_unblocks_wait = threading.Event()
    cancelled_result: list[DispatchResult] = []

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return FakeTurnOutcome(state="running", provider_started=True)
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "retry-ok"}).is_error
        return FakeTurnOutcome()

    def on_wait(inv_id: str) -> DispatchResult | None:
        if len(al.calls) != 1:
            return None
        wait_entered.set()
        assert cancel_unblocks_wait.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return cancelled_result[0]

    def on_cancel(inv_id: str) -> DispatchResult:
        # Hold cancel briefly so we can verify `resume()` raises while `phase == "pausing"`.
        assert allow_cancel_finish.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        result = DispatchResult(
            handle=al.calls[0].handle,
            invocation_id=inv_id,
            state="cancelled",
            termination_confirmed=True,
            condition_met=True,
        )
        cancelled_result.append(result)
        cancel_unblocks_wait.set()
        return result

    al = FakeAgentLayer({"single": wf}, handler, on_wait=on_wait, on_cancel=on_cancel)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"single": wf}) as eng:
        jid = eng.start("single", {}).job_id
        run_holder: dict[str, Any] = {}
        run_thread = threading.Thread(target=lambda: run_holder.setdefault("st", eng.run(jid)))
        run_thread.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        pause_holder: dict[str, Any] = {}
        pause_thread = threading.Thread(
            target=lambda: pause_holder.setdefault("st", eng.pause(jid))
        )
        pause_thread.start()
        # Wait until pause has written desired_state="paused" while runner still holds the lock.
        deadline = threading.Event()
        while eng.inspect(jid).phase != "pausing":
            deadline.wait(timeout=0.005)

        with pytest.raises(JobStateError, match="pausing"):
            eng.resume(jid)

        allow_cancel_finish.set()
        pause_thread.join(timeout=_THREAD_TIMEOUT_SECONDS)
        run_thread.join(timeout=_THREAD_TIMEOUT_SECONDS)
        assert run_holder["st"].phase == "paused"
        assert run_holder["st"].last_error is None
        assert al.cancelled == [al.calls[0].invocation_id]

        with pytest.raises(JobStateError, match="resume first"):
            eng.run(jid)

        resumed = eng.resume(jid)
        assert resumed.phase == "queued"
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "retry-ok"
        assert [c.attempt for c in al.calls] == [1, 2]


def test_turn_completing_as_cancel_lands_stays_completed_and_emits_event(tmp_path: Path) -> None:
    wf = _make_single_agent_workflow(tmp_path)
    wait_entered = threading.Event()
    release_wait = threading.Event()

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "raced-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    def on_wait(inv_id: str) -> DispatchResult | None:
        wait_entered.set()
        assert release_wait.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return None

    def on_cancel(inv_id: str) -> DispatchResult:
        # Provider reports turn already completed just as cancel landed.
        result = DispatchResult(
            handle=al.calls[0].handle,
            invocation_id=inv_id,
            state="completed",
            termination_confirmed=True,
            condition_met=True,
        )
        release_wait.set()
        return result

    al = FakeAgentLayer({"single": wf}, handler, on_wait=on_wait, on_cancel=on_cancel)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"single": wf}) as eng:
        jid = eng.start("single", {}).job_id
        run_holder: dict[str, Any] = {}
        t = threading.Thread(target=lambda: run_holder.setdefault("st", eng.run(jid)))
        t.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        eng.pause(jid)
        t.join(timeout=_THREAD_TIMEOUT_SECONDS)
        assert run_holder["st"].phase == "completed"
        assert run_holder["st"].state is not None
        assert run_holder["st"].state["note"] == "raced-ok"

        turn_events = [ev for ev in eng.events(jid) if isinstance(ev, events.TurnCompletedEvent)]
        assert len(turn_events) == 1
        assert turn_events[0].status == "completed" and turn_events[0].outcome == "submission"


def test_provider_acceptance_unknown_recovers_only_after_cancelled_first_turn(
    tmp_path: Path,
) -> None:
    wf = _make_single_agent_workflow(tmp_path)

    # Case 1: first turn cancelled before provider acceptance -> fresh-start handle succeeds.
    def cancelled_first_handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if len(al_cancel.calls) == 1:
            eng_cancel.pause(jid_cancel)
            return FakeTurnOutcome(
                state="cancelled", provider_started=False, provider_acceptance_unknown=True
            )
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "fresh-ok"}).is_error
        return FakeTurnOutcome()

    al_cancel = FakeAgentLayer({"single": wf}, cancelled_first_handler)
    with Engine(
        state_dir=tmp_path / "cancel-recover", agent_layer=al_cancel, workflows={"single": wf}
    ) as eng_cancel:
        jid_cancel = eng_cancel.start("single", {}).job_id
        assert eng_cancel.run(jid_cancel).phase == "paused"
        eng_cancel.resume(jid_cancel)
        done = eng_cancel.run(jid_cancel)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "fresh-ok"
        assert [c.is_continue for c in al_cancel.calls] == [False, False]
        assert al_cancel.calls[0].handle != al_cancel.calls[1].handle

    # Case 2: first turn failed/crashed with unknown provider acceptance -> fails loudly.
    def crashed_first_handler(_ctx: FakeTurnContext) -> FakeTurnOutcome:
        return FakeTurnOutcome(
            state="failed",
            provider_started=False,
            provider_acceptance_unknown=True,
            error="worker died mid-handshake",
        )

    al_crash = FakeAgentLayer({"single": wf}, crashed_first_handler)
    with Engine(
        state_dir=tmp_path / "crash-loud", agent_layer=al_crash, workflows={"single": wf}
    ) as eng_crash:
        jid_crash = eng_crash.start("single", {}).job_id
        with pytest.raises(Exception, match="worker died mid-handshake"):
            eng_crash.run(jid_crash)
        eng_crash.resume(jid_crash)
        with pytest.raises(NoProviderConversationError):
            eng_crash.run(jid_crash)


def test_abandon_cancels_active_turn_sets_ended_at_and_preserves_workdir(tmp_path: Path) -> None:
    workdir = tmp_path / "repo-worktree"
    workdir.mkdir()
    sentinel = workdir / "keep.txt"
    sentinel.write_text("do not delete", encoding="utf-8")

    wf = _make_single_agent_workflow(workdir)
    wait_entered = threading.Event()
    unblock_wait = threading.Event()
    cancelled_result: list[DispatchResult] = []

    def on_wait(_inv_id: str) -> DispatchResult | None:
        wait_entered.set()
        assert unblock_wait.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return cancelled_result[0]

    def on_cancel(inv_id: str) -> DispatchResult:
        result = DispatchResult(
            handle=al.calls[0].handle,
            invocation_id=inv_id,
            state="cancelled",
            termination_confirmed=True,
            condition_met=True,
        )
        cancelled_result.append(result)
        unblock_wait.set()
        return result

    al = FakeAgentLayer(
        {"single": wf},
        lambda _ctx: FakeTurnOutcome(state="running"),
        on_wait=on_wait,
        on_cancel=on_cancel,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"single": wf}) as eng:
        jid = eng.start("single", {}).job_id
        run_holder: dict[str, Any] = {}
        t = threading.Thread(target=lambda: run_holder.setdefault("st", eng.run(jid)))
        t.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        abandoned = eng.abandon(jid)
        t.join(timeout=_THREAD_TIMEOUT_SECONDS)
        assert abandoned.phase == "abandoned" and abandoned.ended_at is not None
        assert run_holder["st"].phase == "abandoned"
        assert al.cancelled == [al.calls[0].invocation_id]
        assert sentinel.read_text(encoding="utf-8") == "do not delete"

        with pytest.raises(JobStateError):
            eng.resume(jid)
        with pytest.raises(JobStateError):
            eng.run(jid)


def test_detach_during_wait_leaves_turn_running_and_readopts_cleanly(tmp_path: Path) -> None:
    wf = _make_single_agent_workflow(tmp_path)
    wait_entered = threading.Event()
    detach_triggered = threading.Event()

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "adopted-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    def on_wait(_inv_id: str) -> DispatchResult | None:
        wait_entered.set()
        assert detach_triggered.wait(timeout=_THREAD_TIMEOUT_SECONDS)
        return None

    al = FakeAgentLayer({"single": wf}, handler, on_wait=on_wait)
    with Engine(state_dir=tmp_path / "st", agent_layer=al, workflows={"single": wf}) as eng:
        jid = eng.start("single", {}).job_id
        holder: dict[str, Any] = {}
        t = threading.Thread(target=lambda: holder.setdefault("st", eng.run(jid)))
        t.start()
        assert wait_entered.wait(timeout=_THREAD_TIMEOUT_SECONDS)

        eng.detach()
        detach_triggered.set()
        t.join(timeout=_THREAD_TIMEOUT_SECONDS)

        detached_status = holder["st"]
        assert detached_status.phase == "queued"
        assert detached_status.last_error is None
        assert len(detached_status.active_turns) == 1
        assert detached_status.active_turns[0].status == "running"

    # Next Engine process re-adopts the already-running turn without launching a second call.
    completed_result = DispatchResult(
        handle=al.calls[0].handle,
        invocation_id=al.calls[0].invocation_id,
        state="completed",
        termination_confirmed=True,
        condition_met=True,
    )
    al_readopt = FakeAgentLayer(
        {"single": wf},
        handler,
        on_wait=lambda inv_id: completed_result if inv_id == al.calls[0].invocation_id else None,
    )
    with Engine(state_dir=tmp_path / "st", agent_layer=al_readopt, workflows={"single": wf}) as e2:
        done = e2.run(jid)
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "adopted-ok"
        assert al_readopt.calls == []
