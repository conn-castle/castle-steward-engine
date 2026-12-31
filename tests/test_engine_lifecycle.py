"""Behavioral tests for Job 2a engine lifecycle: waits, pause/resume, abandon, and detach."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any
from unittest.mock import Mock

import pytest
from langgraph.channels.delta import DeltaChannel
from pydantic import create_model
from starlette.testclient import TestClient

from castle_steward_engine import (
    AgentLayerError,
    Engine,
    EngineError,
    JobStateError,
    NoProviderConversationError,
    ServeSettings,
    Supervisor,
    TurnFailedError,
)
from castle_steward_engine.agent_layer.client import EXIT_RESERVATION_EXPIRED, DispatchResult
from castle_steward_engine.errors import ErrorKind
from castle_steward_engine.runtime.session_files import SessionDir
from castle_steward_engine.sdk import events, waits
from castle_steward_engine.sdk.events import CostKind, TurnUsage
from castle_steward_engine.sdk.graph import END, Graph
from castle_steward_engine.sdk.roles import Turn
from castle_steward_engine.sdk.workflow import Workflow
from castle_steward_engine.serve import create_app
from castle_steward_engine.status import TurnStatus
from castle_steward_engine.store import TurnRecord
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
    StepChoice,
    WorkItem,
    WorkResult,
)

# Upper bound for background worker threads in in-process lifecycle tests.
_THREAD_TIMEOUT_SECONDS = 5.0
# Short poll cadence while waiting for a concurrent thread to publish a phase transition.
_POLL_INTERVAL_SECONDS = 0.005


def _checkpoint_rows(engine: Engine, job_id: Any) -> tuple[list[Any], list[Any]]:
    query = "SELECT checkpoint_id, {} FROM {} WHERE thread_id = ?"
    with closing(sqlite3.connect(engine.store.db_path)) as conn:
        cps = conn.execute(query.format("parent_checkpoint_id", "checkpoints"), (str(job_id),))
        writes = conn.execute(query.format("channel", "writes"), (str(job_id),))
        return cps.fetchall(), writes.fetchall()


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
            assert not ctx.call_tool(
                "request_human_input", {"questions": [{"prompt": "clarify?"}]}
            ).is_error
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
            wait=stale,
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
        cps, writes = _checkpoint_rows(engine, job_id)
        assert [parent for _, parent in cps] == [None] and writes == []
        assert engine.read_checkpoint_state(job_id) == done.state

        abandoned_id = engine.start("no-recall", {}).job_id
        engine.run(abandoned_id)
        assert engine.abandon(abandoned_id).phase == "abandoned"
        cps, writes = _checkpoint_rows(engine, abandoned_id)
        assert [parent for _, parent in cps] == [None] and writes == [(cps[0][0], "__interrupt__")]


def test_ended_job_keeps_checkpoints_it_cannot_prove_obsolete(tmp_path: Path) -> None:
    def _engine(items_type: Any) -> Engine:
        state = create_model("State", input=(DemoInput, ...), items=(items_type, []))
        ask = waits.QuestionsWait(questions=(waits.Question(prompt="ok?"),))
        graph: Graph[Any] = Graph()
        graph.step("add", lambda _state, _job: {"items": ["kept-value"]})
        graph.wait("confirm", ask=lambda _state: ask, then=lambda _state, _reply: {})
        graph.entry("add").edge("add", "confirm").edge("confirm", END)
        workflow = Workflow(name="w", input=DemoInput, state=state, graph=graph)
        return Engine(state_dir=tmp_path / "state", workflows={"w": workflow})

    delta = Annotated[list[str], DeltaChannel(lambda old, new: old + [x for w in new for x in w])]
    with _engine(delta) as engine:
        job_id = engine.start("w", {}).job_id
        wait_id = engine.run(job_id).pending_waits[0].wait_id
    # The job completes under a workflow whose channels no longer need earlier checkpoints.
    with _engine(list[str]) as engine:
        engine.reply(job_id, wait_id, {"answers": [{"text": "yes"}]})
        assert engine.run(job_id).phase == "completed"

        damaged_id = engine.start("w", {}).job_id
        engine.run(damaged_id)
        rows = _checkpoint_rows(engine, damaged_id)
        with closing(sqlite3.connect(engine.store.db_path)) as conn, conn:
            conn.execute(
                "UPDATE checkpoints SET checkpoint = x'c1' WHERE checkpoint_id = ?",
                (max(rows[0])[0],),
            )
        assert engine.abandon(damaged_id).phase == "abandoned"
        assert _checkpoint_rows(engine, damaged_id) == rows
    with _engine(delta) as engine:
        state = engine.read_checkpoint_state(job_id)
        assert state is not None and state["items"] == ["kept-value"]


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


def _unknown_acceptance(error: str) -> FakeTurnOutcome:
    return FakeTurnOutcome(
        state="failed", provider_started=False, provider_acceptance_unknown=True, error=error
    )


def _submit_choice(ctx: FakeTurnContext) -> FakeTurnOutcome:
    assert not ctx.call_tool("submit_choice", {"go": True, "note": f"{ctx.prompt}-ok"}).is_error
    return FakeTurnOutcome(state="completed")


_FORGET_FAILED_INVOCATION = (
    "UPDATE events SET payload_json = json_set(payload_json, '$.error_kind', 'turn_failed', "
    "'$.al_invocation_id', NULL) WHERE type = 'job_failed'"
)


def test_confirmed_fresh_retry_recovers_exit_87_once_and_keeps_safety_guards(
    tmp_path: Path,
) -> None:
    def two_step(second_session: str) -> Workflow:
        graph: Graph[DemoState] = Graph()

        def add(node: str, session: str, field: str) -> None:
            graph.agent(
                node,
                role=LEAD,
                expects=StepChoice,
                ask=lambda _s: Turn(session=session, prompt=node, agent=SPEC, workdir=tmp_path),
                then=lambda _s, reply: {field: reply.note},
            )

        add("first", "s1", "note")
        add("second", second_session, "summary")
        graph.entry("first").edge("first", "second").edge("second", END)
        return Workflow(name="two-step", input=DemoInput, state=DemoState, graph=graph)

    def fail_first_attempt(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return _unknown_acceptance(f"{ctx.prompt} auth failed")
        return _submit_choice(ctx)

    wf = two_step("s2")
    fake_al = FakeAgentLayer({"two-step": wf}, fail_first_attempt)
    with Engine(
        state_dir=tmp_path / "fresh-retry", agent_layer=fake_al, workflows={"two-step": wf}
    ) as engine:
        job_id = engine.start("two-step", {}).job_id
        with pytest.raises(JobStateError, match="not failed or paused"):
            engine.resume(job_id, allow_fresh_retry=True)

        # The first turn of s1 fails with unknown acceptance; a normal resume hits exit 87.
        with pytest.raises(TurnFailedError, match="first auth failed"):
            engine.run(job_id)
        engine.resume(job_id)
        with pytest.raises(NoProviderConversationError):
            engine.run(job_id)
        failed = [e for e in engine.events(job_id) if isinstance(e, events.JobFailedEvent)][-1]
        assert failed.error_kind == ErrorKind.TURN_FAILED
        assert failed.provider == SPEC.agent
        assert failed.al_invocation_id == fake_al.calls[0].invocation_id
        before = engine.store.get_session(job_id, "s1")
        assert before is not None

        # Rewrite the failure to its pre-upgrade shape (no al_invocation_id).
        with engine.store._engine.begin() as conn:
            conn.exec_driver_sql(_FORGET_FAILED_INVOCATION)

        # Confirmed fresh retry reserves s1's replacement turn on a new handle without activating
        # active_turn.json before the runner adopts it, while keeping session_id immutable.
        resumed = engine.resume(job_id, allow_fresh_retry=True)
        after = engine.store.get_session(job_id, "s1")
        assert after is not None and after.session_id == before.session_id
        assert resumed.phase == "queued"
        [reserved] = resumed.active_turns
        assert (reserved.status, reserved.attempt) == ("reserved", 2)
        assert reserved.al_handle == after.al_handle != before.al_handle
        s1_dir = SessionDir(engine.store.session_dir(after.session_id))
        assert s1_dir.read_active_turn().attempt == 1

        # The confirmation does not leak: s2's own exit 87 needs its own confirmation.
        with pytest.raises(TurnFailedError, match="second auth failed"):
            engine.run(job_id)
        engine.resume(job_id)
        with pytest.raises(NoProviderConversationError):
            engine.run(job_id)
        engine.resume(job_id, allow_fresh_retry=True)
        done = engine.run(job_id)
        assert done.phase == "completed"
        assert done.state is not None
        assert (done.state["note"], done.state["summary"]) == ("first-ok", "second-ok")
        assert [call.is_continue for call in fake_al.calls] == [False] * 4

    # A session that can still be continued refuses fresh retry and resumes normally afterwards.
    def transient_first_attempt(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return FakeTurnOutcome(state="failed", provider_started=True, error="transient")
        return _submit_choice(ctx)

    single_wf = _make_single_agent_workflow(tmp_path)
    cont_al = FakeAgentLayer({"single": single_wf}, transient_first_attempt)
    with Engine(
        state_dir=tmp_path / "continuable", agent_layer=cont_al, workflows={"single": single_wf}
    ) as engine:
        job_id = engine.start("single", {}).job_id
        with pytest.raises(TurnFailedError, match="transient"):
            engine.run(job_id)
        lead = engine.store.get_session(job_id, "lead")
        with pytest.raises(JobStateError, match="can still be continued"):
            engine.resume(job_id, allow_fresh_retry=True)
        assert len(cont_al.cancelled) == 1
        assert engine.store.get_session(job_id, "lead") == lead
        assert engine.inspect(job_id).phase == "failed"
        engine.resume(job_id, auto_fresh_retry=True)
        assert engine.run(job_id).phase == "completed"
        assert cont_al.calls[1].is_continue is True

    # A session with an earlier completed turn refuses fresh retry.
    def second_turn_fails(ctx: FakeTurnContext) -> FakeTurnOutcome:
        return (
            _unknown_acceptance("second broke") if ctx.prompt == "second" else _submit_choice(ctx)
        )

    shared_wf = two_step("s1")
    shared_al = FakeAgentLayer({"two-step": shared_wf}, second_turn_fails)
    with Engine(
        state_dir=tmp_path / "multi-turn", agent_layer=shared_al, workflows={"two-step": shared_wf}
    ) as engine:
        job_id = engine.start("two-step", {}).job_id
        with pytest.raises(TurnFailedError, match="second broke"):
            engine.run(job_id)
        shared = engine.store.get_session(job_id, "s1")
        with pytest.raises(JobStateError, match="already has earlier turns"):
            engine.resume(job_id, allow_fresh_retry=True)
        assert shared is not None
        shared_al._sessions[shared.al_handle].provider_started = False  # Now exits 87.
        with pytest.raises(JobStateError, match="already has earlier turns"):
            engine.resume(job_id, auto_fresh_retry=True)
        assert engine.store.get_session(job_id, "s1") == shared
        assert engine.inspect(job_id).phase == "failed"
        engine.abandon(job_id)
        with pytest.raises(JobStateError, match="has already ended"):
            engine.resume(job_id, auto_fresh_retry=True)


def test_fresh_retry_in_fan_out_replaces_only_the_recorded_failing_branch(tmp_path: Path) -> None:
    graph: Graph[DemoState] = Graph()
    graph.step("dispatch", lambda _s, _j: {})
    graph.agent(
        "work",
        role=WORKER,
        expects=WorkResult,
        ask=lambda item: Turn(
            session=f"worker:{item.label}", prompt=item.label, agent=SPEC, workdir=tmp_path
        ),
        then=lambda _item, reply: {"results": [reply.value]},
    )
    graph.entry("dispatch").fan_out(
        "dispatch", "work", WorkItem, lambda s: [WorkItem(label=n) for n in s.input.items]
    ).edge("work", END)
    wf = Workflow(name="fan", input=DemoInput, state=DemoState, graph=graph)

    def fail_first_attempt(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return _unknown_acceptance(f"{ctx.prompt} failed")
        assert not ctx.call_tool("submit_work", {"value": ctx.prompt}).is_error
        return FakeTurnOutcome(state="completed")

    fake_al = FakeAgentLayer({"fan": wf}, fail_first_attempt)
    with Engine(state_dir=tmp_path / "fan", agent_layer=fake_al, workflows={"fan": wf}) as engine:

        def handles() -> dict[str, str]:
            return {
                name: session.al_handle
                for name in ("worker:a", "worker:b")
                if (session := engine.store.get_session(job_id, name)) is not None
            }

        job_id = engine.start("fan", {"items": ["a", "b"]}).job_id
        with pytest.raises(TurnFailedError):
            engine.run(job_id)
        original = handles()
        assert len(original) == 2

        # A failure recorded without an invocation is ambiguous across branches: fail closed.
        with engine.store._engine.begin() as conn:
            conn.exec_driver_sql(_FORGET_FAILED_INVOCATION)
        with pytest.raises(JobStateError, match=r"multiple failed.*worker:a, worker:b"):
            engine.resume(job_id, allow_fresh_retry=True)
        with pytest.raises(JobStateError, match=r"multiple failed.*worker:a, worker:b"):
            engine.resume(job_id, auto_fresh_retry=True)
        assert handles() == original

        # Even if one stopped branch is a later turn, legacy ambiguity still fails closed instead
        # of applying confirmation to the other branch, and explicit --session disambiguates while
        # still enforcing the first-turn guard on the multi-turn branch.
        engine.store.create_turn(
            TurnRecord(
                job_id=job_id,
                turn_key="earlier:0",
                attempt=1,
                turn_index=0,
                node="prior",
                session_name="worker:b",
                al_handle=original["worker:b"],
                al_invocation_id="inv-prior",
                status=TurnStatus.COMPLETED,
                prompt_path=str(tmp_path / "prior.md"),
                created_at="2026-01-01T00:00:00+00:00",
            )
        )
        with pytest.raises(JobStateError, match=r"multiple failed.*worker:a, worker:b"):
            engine.resume(job_id, allow_fresh_retry=True)
        with pytest.raises(JobStateError, match="already has earlier turns"):
            engine.resume(job_id, allow_fresh_retry=True, session_name="worker:b")
        with engine.store._engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM turns WHERE turn_key = 'earlier:0'")

        # Explicit session_name recovers one branch on a legacy/pinned ambiguous fan-out.
        engine.resume(job_id, allow_fresh_retry=True, session_name="worker:a")
        first_retry = handles()
        assert first_retry["worker:a"] != original["worker:a"]
        assert first_retry["worker:b"] == original["worker:b"]

        # The unconfirmed sibling branch still hits exit 87 and records its own invocation.
        with pytest.raises(NoProviderConversationError):
            engine.run(job_id)
        assert handles() == first_retry
        failure = engine.store.latest_job_failure(job_id)
        assert failure is not None and failure.al_invocation_id is not None
        engine.resume(job_id, allow_fresh_retry=True)
        assert all(handle != original[name] for name, handle in handles().items())
        done = engine.run(job_id)
        assert done.phase == "completed" and done.state is not None
        assert done.state["results"] in (["a", "b"], ["b", "a"])

        # Auto retry replaces only the exit-87 branch. The runner restarts an ordinary lost first
        # turn itself, even when its old invocation record is gone.
        job_id = engine.start("fan", {"items": ["a", "b"]}).job_id
        with pytest.raises(TurnFailedError):
            engine.run(job_id)
        with engine.store._engine.begin() as conn:
            conn.exec_driver_sql(_FORGET_FAILED_INVOCATION)
        original = handles()
        fake_al._sessions[original["worker:a"]].provider_acceptance_unknown = False
        [pruned] = [c.invocation_id for c in fake_al.calls if c.handle == original["worker:a"]]
        del fake_al._outcomes[pruned], fake_al._launched[pruned]
        engine.resume(job_id, auto_fresh_retry=True)
        retried = handles()
        assert retried["worker:a"] == original["worker:a"]
        assert retried["worker:b"] != original["worker:b"]
        assert engine.run(job_id).phase == "completed"


def test_fresh_retry_edge_guards_rollback_and_expired_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wf = _make_single_agent_workflow(tmp_path)

    def fail_first_unknown(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.active_turn.attempt == 1:
            return _unknown_acceptance("auth expired")
        return _submit_choice(ctx)

    # 1. Expired pre-reserved retry (exit 81 on start) finalizes and re-reserves cleanly.
    expired_once = {"done": False}

    class _ExpireOnceAL(FakeAgentLayer):
        def start(self, workdir: Path, **kw: Any) -> DispatchResult:
            if (
                first_handle
                and kw["reservation_handle"] != first_handle
                and not expired_once["done"]
            ):
                expired_once["done"] = True
                raise AgentLayerError("reservation expired", returncode=EXIT_RESERVATION_EXPIRED)
            return super().start(workdir, **kw)

    exp_al = _ExpireOnceAL({"single": wf}, fail_first_unknown)
    first_handle = ""
    with Supervisor(
        tmp_path / "expire",
        max_runners=1,
        poll_interval_seconds=60,
        agent_layer=exp_al,
        workflows={"single": wf},
        spawner=lambda _: Mock(poll=lambda: None),
    ) as sup:
        engine = sup.engine
        job_id = engine.start("single", {}).job_id
        client = TestClient(create_app(sup, settings=ServeSettings()), base_url="http://127.0.0.1")
        url, headers = f"/api/jobs/{job_id}/resume", {"content-type": "application/json"}
        with pytest.raises(TurnFailedError, match="auth expired"):
            engine.run(job_id)
        lead = engine.store.get_session(job_id, "lead")
        assert lead is not None
        first_handle = lead.al_handle

        # Busy lock on a failed job reports lock busy rather than claiming the job is running.
        with (
            engine.store.job_lock(job_id),
            pytest.raises(JobStateError, match="job lock is busy; retry"),
        ):
            engine.resume(job_id, allow_fresh_retry=True)

        # Unconfirmed prior termination blocks fresh retry before reserving a replacement handle.
        first_inv = exp_al.calls[0].invocation_id
        orig_outcome = exp_al._outcomes[first_inv]
        exp_al._outcomes[first_inv] = orig_outcome.model_copy(
            update={"termination_confirmed": False}
        )
        before_res = len(exp_al._reservations)
        with pytest.raises(JobStateError, match="has not confirmed termination"):
            engine.resume(job_id, allow_fresh_retry=True)
        rejected = client.post(url, headers=headers)
        assert rejected.status_code == 409
        assert "has not confirmed termination" in rejected.json()["message"]
        assert engine.inspect(job_id).phase == "failed"
        assert len(exp_al._reservations) == before_res
        exp_al._outcomes[first_inv] = orig_outcome

        # Missing local prompt fails before allocating a replacement reservation.
        [turn] = [t for _, t in engine.store.list_latest_session_turns(job_id)]
        saved_prompt = turn.prompt_file.read_text(encoding="utf-8")
        turn.prompt_file.unlink()
        with pytest.raises(FileNotFoundError):
            engine.resume(job_id, allow_fresh_retry=True)
        assert len(exp_al._reservations) == before_res
        turn.prompt_file.write_text(saved_prompt, encoding="utf-8")

        # DB commit failure cancels the uncommitted replacement reservation cleanly.
        orig_transition = engine.store.transition_desired_state

        def boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("db commit failed")

        monkeypatch.setattr(engine.store, "transition_desired_state", boom)
        with pytest.raises(RuntimeError, match="db commit failed"):
            engine.resume(job_id, allow_fresh_retry=True)
        assert len(exp_al.cancelled) == 1
        assert SessionDir(engine.store.session_dir(lead.session_id)).read_active_turn().attempt == 1
        monkeypatch.setattr(engine.store, "transition_desired_state", orig_transition)

        # Agent Layer failures keep their error name, and a pause during the probe wins.
        def broken_probe(*_args: Any) -> Any:
            raise AgentLayerError("al timed out")

        def pause_during_probe(workdir: Path, handle: str) -> DispatchResult:
            engine.pause(job_id)
            return FakeAgentLayer.reserve_continue(exp_al, workdir, handle)

        for probe, status, error, desired in (
            (broken_probe, 502, "AgentLayerError", "active"),
            (pause_during_probe, 409, "JobStateError", "paused"),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(exp_al, "reserve_continue", probe)
                rejected = client.post(url, headers=headers)
            assert (rejected.status_code, rejected.json()["error"]) == (status, error)
            assert engine.store.get_job(job_id).desired_state == desired
            assert engine.inspect(job_id).phase == "failed"

        # Dashboard Retry reserves attempt 2. Even if it expires, attempt 3 completes.
        assert client.post(url, headers=headers).json()["phase"] == "queued"
        done = engine.run(job_id)
        assert [call.is_continue for call in exp_al.calls] == [False, False]
        assert done.phase == "completed" and done.state is not None
        assert done.state["note"] == "decide once-ok"
        assert expired_once["done"] is True
        assert exp_al.calls[-1].attempt == 3

        # Missing session row raises EngineError rather than bare KeyError.
        with engine.store._engine.begin() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys = OFF")
            conn.exec_driver_sql("DELETE FROM sessions WHERE job_id = ?", (job_id.hex,))
        with pytest.raises(EngineError, match="Missing session row 'lead'"):
            engine.store.list_latest_session_turns(job_id)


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
