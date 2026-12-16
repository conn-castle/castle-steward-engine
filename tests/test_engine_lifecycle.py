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
from castle_steward_engine.errors import ErrorKind
from castle_steward_engine.mcp_server import SessionDir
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
        status = cancel_engine.inspect(cancel_job_id)
        assert status.phase == "failed"
        assert status.last_error_kind == ErrorKind.CONTINUATION_ACCEPTANCE_UNKNOWN
        failed_evs = [
            ev
            for ev in cancel_engine.events(cancel_job_id)
            if isinstance(ev, events.JobFailedEvent)
        ]
        assert failed_evs[-1].error_kind == ErrorKind.CONTINUATION_ACCEPTANCE_UNKNOWN
        assert failed_evs[-1].provider == SPEC.agent
        assert failed_evs[-1].al_invocation_id == cancel_al.calls[0].invocation_id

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
        assert crash_engine.inspect(crash_job_id).last_error_kind == ErrorKind.TURN_FAILED
        crash_engine.resume(crash_job_id)
        with pytest.raises(NoProviderConversationError):
            crash_engine.run(crash_job_id)
        assert (
            crash_engine.inspect(crash_job_id).last_error_kind
            == ErrorKind.CONTINUATION_ACCEPTANCE_UNKNOWN
        )


def test_confirmed_fresh_retry_recovers_exit_87_once_and_guards_multi_turn_sessions(
    tmp_path: Path,
) -> None:
    graph: Graph[DemoState] = Graph()
    graph.agent(
        "first",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="s1", prompt="step one", agent=SPEC, workdir=tmp_path),
        then=lambda _s, reply: {"note": reply.note},
    )
    graph.agent(
        "second",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="s2", prompt="step two", agent=SPEC, workdir=tmp_path),
        then=lambda _s, reply: {"summary": reply.note},
    )
    graph.entry("first").edge("first", "second").edge("second", END)
    wf = Workflow(name="two-step", input=DemoInput, state=DemoState, graph=graph)

    attempts = {"s1": 0, "s2": 0}

    def handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        key = "s1" if ctx.prompt == "step one" else "s2"
        attempts[key] += 1
        if attempts[key] == 1:
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error=f"{key} auth failed",
            )
        assert not ctx.call_tool("submit_choice", {"go": True, "note": f"{key}-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    fake_al = FakeAgentLayer({"two-step": wf}, handler)
    with Engine(
        state_dir=tmp_path / "fresh-retry", agent_layer=fake_al, workflows={"two-step": wf}
    ) as engine:
        job_id = engine.start("two-step", {}).job_id
        with pytest.raises(JobStateError, match="not failed or paused"):
            engine.resume(job_id, allow_fresh_retry=True)

        # Turn 0 on s1 fails with unknown acceptance -> normal resume deadlocks with exit 87.
        with pytest.raises(TurnFailedError, match="s1 auth failed"):
            engine.run(job_id)
        engine.resume(job_id)
        with pytest.raises(NoProviderConversationError):
            engine.run(job_id)
        assert engine.inspect(job_id).last_error_kind == ErrorKind.CONTINUATION_ACCEPTANCE_UNKNOWN
        session_before = engine.store.get_session(job_id, "s1")
        assert session_before is not None

        # Simulate a pre-upgrade failed job (error_kind="turn_failed", al_invocation_id=None).
        with engine.store._engine.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE events SET payload_json = replace(replace(payload_json, "
                "'continuation_acceptance_unknown', 'turn_failed'), "
                f"'\"{fake_al.calls[0].invocation_id}\"', 'null') WHERE type = 'job_failed'"
            )
        assert engine.inspect(job_id).last_error_kind == ErrorKind.TURN_FAILED

        # Confirmed fresh retry pre-reserves s1's replacement immediately in the control plane
        # (keeping session_id immutable), completes step1, and fails on s2's first attempt.
        resumed = engine.resume(job_id, allow_fresh_retry=True)
        assert resumed.phase == "queued" and len(resumed.active_turns) == 1
        assert resumed.active_turns[0].status == "reserved"
        assert resumed.active_turns[0].attempt == 2
        session_after = engine.store.get_session(job_id, "s1")
        assert session_after is not None
        assert session_after.session_id == session_before.session_id
        assert session_after.al_handle != session_before.al_handle
        assert session_after.al_handle == resumed.active_turns[0].al_handle

        with pytest.raises(TurnFailedError, match="s2 auth failed"):
            engine.run(job_id)
        assert [c.is_continue for c in fake_al.calls[:2]] == [False, False]

        # Normal resume on s2 MUST NOT fresh-start.
        engine.resume(job_id)
        with pytest.raises(NoProviderConversationError):
            engine.run(job_id)
        assert engine.inspect(job_id).last_error_kind == ErrorKind.CONTINUATION_ACCEPTANCE_UNKNOWN

        # Explicit confirmation recovers s2 and completes the job.
        engine.resume(job_id, allow_fresh_retry=True)
        done = engine.run(job_id)
        assert done.phase == "completed" and done.last_error_kind is None
        assert done.state is not None
        assert done.state["note"] == "s1-ok" and done.state["summary"] == "s2-ok"

    # Continuable session refuses allow_fresh_retry without replacing handle or clearing error.
    cont_calls = 0

    def cont_handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        nonlocal cont_calls
        cont_calls += 1
        if cont_calls == 1:
            return FakeTurnOutcome(state="failed", provider_started=True, error="transient")
        assert not ctx.call_tool("submit_choice", {"go": True, "note": "cont-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    single_wf = _make_single_agent_workflow(tmp_path)
    cont_al = FakeAgentLayer({"single": single_wf}, cont_handler)
    with Engine(
        state_dir=tmp_path / "continuable-refuse",
        agent_layer=cont_al,
        workflows={"single": single_wf},
    ) as engine:
        jid = engine.start("single", {}).job_id
        with pytest.raises(TurnFailedError, match="transient"):
            engine.run(jid)
        before_sess = engine.store.get_session(jid, "lead")
        with pytest.raises(JobStateError, match="can still be continued"):
            engine.resume(jid, allow_fresh_retry=True)
        assert engine.store.get_session(jid, "lead") == before_sess
        assert engine.inspect(jid).phase == "failed"
        engine.resume(jid)
        assert engine.run(jid).phase == "completed"
        assert cont_al.calls[1].is_continue is True

    # Safety guard: multi-turn session with a completed earlier turn refuses fresh retry.
    shared_graph: Graph[DemoState] = Graph()
    shared_graph.agent(
        "one",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="shared", prompt="turn 1", agent=SPEC, workdir=tmp_path),
        then=lambda _s, reply: {"note": reply.note},
    )
    shared_graph.agent(
        "two",
        role=LEAD,
        expects=StepChoice,
        ask=lambda _s: Turn(session="shared", prompt="turn 2", agent=SPEC, workdir=tmp_path),
        then=lambda _s, reply: {"summary": reply.note},
    )
    shared_graph.entry("one").edge("one", "two").edge("two", END)
    shared_wf = Workflow(name="shared", input=DemoInput, state=DemoState, graph=shared_graph)

    def shared_handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        if ctx.prompt == "turn 1":
            assert not ctx.call_tool("submit_choice", {"go": True, "note": "t1"}).is_error
            return FakeTurnOutcome(state="completed")
        return FakeTurnOutcome(
            state="failed",
            provider_started=False,
            provider_acceptance_unknown=True,
            error="turn 2 broke",
        )

    shared_al = FakeAgentLayer({"shared": shared_wf}, shared_handler)
    with Engine(
        state_dir=tmp_path / "multi-turn-guard",
        agent_layer=shared_al,
        workflows={"shared": shared_wf},
    ) as engine:
        sjid = engine.start("shared", {}).job_id
        with pytest.raises(TurnFailedError, match="turn 2 broke"):
            engine.run(sjid)
        session_row = engine.store.get_session(sjid, "shared")
        assert session_row is not None
        shared_al._sessions[session_row.al_handle].provider_started = False
        shared_al._sessions[session_row.al_handle].provider_acceptance_unknown = True

        with pytest.raises(JobStateError, match="already has earlier turns"):
            engine.resume(sjid, allow_fresh_retry=True)
        assert engine.inspect(sjid).phase == "failed"
        assert engine.store.get_session(sjid, "shared") == session_row


def test_fresh_retry_fan_out_binds_target_handle_across_reversed_order_and_legacy_ambiguity(
    tmp_path: Path,
) -> None:
    def _build_fan_workflow() -> Workflow:
        g: Graph[DemoState] = Graph()
        g.step("dispatch", lambda _s, _j: {})
        g.agent(
            "work",
            role=WORKER,
            expects=WorkResult,
            ask=lambda item: Turn(
                session=f"worker:{item.label}",
                prompt=f"work:{item.label}",
                agent=SPEC,
                workdir=tmp_path,
            ),
            then=lambda _item, reply: {"results": [reply.value]},
        )
        g.entry("dispatch").fan_out(
            "dispatch", "work", WorkItem, lambda s: [WorkItem(label=n) for n in s.input.items]
        ).edge("work", END)
        return Workflow(name="fan", input=DemoInput, state=DemoState, graph=g)

    wf = _build_fan_workflow()

    # Case 1: Both parallel branches fail with unknown acceptance. Confirming branch "a" binds
    # strictly to "a" even when branch "b" reserves first on retry; legacy untargeted failure
    # with both branches ambiguous fails closed.
    gate_a_first = threading.Event()
    gate_b_first = threading.Event()
    reverse_order = False
    both_attempts = {"a": 0, "b": 0}
    handle_a = ""
    handle_b = ""

    class _OrderedFakeAL(FakeAgentLayer):
        def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult:
            if reverse_order and handle == handle_b:
                gate_b_first.set()
            elif gate_a_first.is_set() and handle == handle_b:
                # Delay branch b slightly on the first exit-87 probe so branch a records first.
                time.sleep(0.05)
            return super().reserve_continue(workdir, handle)

        def start(self, workdir: Path, **kw: Any) -> DispatchResult:
            if reverse_order and kw["reservation_handle"] != handle_b:
                gate_b_first.wait(timeout=_THREAD_TIMEOUT_SECONDS)
            return super().start(workdir, **kw)

    def both_handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        name = ctx.prompt.split(":", 1)[1]
        both_attempts[name] += 1
        if both_attempts[name] == 1:
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error=f"{name} failed",
            )
        assert not ctx.call_tool("submit_work", {"value": f"{name}-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    al1 = _OrderedFakeAL({"fan": wf}, both_handler)
    with Engine(state_dir=tmp_path / "fan-both", agent_layer=al1, workflows={"fan": wf}) as eng:
        jid = eng.start("fan", {"items": ["a", "b"]}).job_id
        with pytest.raises(TurnFailedError):
            eng.run(jid)
        sess_a = eng.store.get_session(jid, "worker:a")
        sess_b = eng.store.get_session(jid, "worker:b")
        assert sess_a is not None and sess_b is not None
        handle_a, handle_b = sess_a.al_handle, sess_b.al_handle

        # Legacy ambiguous failure (no al_invocation_id on job_failed) MUST fail closed.
        with eng.store._engine.begin() as conn:
            conn.exec_driver_sql(
                "UPDATE events SET payload_json = json_set(payload_json, '$.al_invocation_id', "
                "NULL) WHERE type = 'job_failed'"
            )
        with pytest.raises(JobStateError, match=r"multiple failed.*worker:a, worker:b"):
            eng.resume(jid, allow_fresh_retry=True)
        assert eng.store.get_session(jid, "worker:a") == sess_a
        assert eng.store.get_session(jid, "worker:b") == sess_b

        # Normal resume hits exit 87 on branch "a" first and binds job_failed to a's invocation.
        gate_a_first.set()
        eng.resume(jid)
        with pytest.raises(NoProviderConversationError):
            eng.run(jid)
        failure = eng.store.latest_job_failure(jid)
        assert failure is not None
        assert failure.error_kind == ErrorKind.CONTINUATION_ACCEPTANCE_UNKNOWN
        turn_a = eng.store.get_turn_by_invocation_id(jid, failure.al_invocation_id or "")
        assert turn_a is not None and turn_a.session_name == "worker:a"

        # Confirming fresh retry replaces ONLY worker:a, leaving worker:b untouched.
        eng.resume(jid, allow_fresh_retry=True)
        sess_a_new = eng.store.get_session(jid, "worker:a")
        assert sess_a_new is not None and sess_a_new.al_handle != handle_a
        assert eng.store.get_session(jid, "worker:b") == sess_b

        # Reverse reservation order: worker:b hits reserve_continue first and MUST NOT steal a's
        # confirmation; it fails with its own bound invocation ID.
        reverse_order = True
        with pytest.raises(NoProviderConversationError):
            eng.run(jid)
        assert gate_b_first.is_set()
        failure_b = eng.store.latest_job_failure(jid)
        assert failure_b is not None and failure_b.al_invocation_id is not None
        turn_b = eng.store.get_turn_by_invocation_id(jid, failure_b.al_invocation_id)
        assert turn_b is not None and turn_b.session_name == "worker:b"
        assert eng.store.get_session(jid, "worker:b") == sess_b

        # Confirming worker:b now recovers the second branch and finishes both.
        reverse_order = False
        eng.resume(jid, allow_fresh_retry=True)
        done = eng.run(jid)
        assert done.phase == "completed" and done.state is not None
        results = done.state["results"]
        assert isinstance(results, list)
        assert len(results) == 2 and set(results) == {"a-ok", "b-ok"}

    # Case 2: Branch "a" has unknown acceptance (exit 87) while branch "b" is automatically
    # replaceable (exit 86). Reversing reservation order so "b" auto-replaces first must NOT
    # clear or disrupt "a"'s confirmed replacement.
    mixed_attempts = {"a": 0, "b": 0}
    mixed_b_replaced = threading.Event()
    mixed_handle_b = ""

    class _MixedOrderedAL(FakeAgentLayer):
        def reserve_continue(self, workdir: Path, handle: str) -> DispatchResult:
            try:
                return super().reserve_continue(workdir, handle)
            finally:
                if handle == mixed_handle_b:
                    mixed_b_replaced.set()

        def start(self, workdir: Path, **kw: Any) -> DispatchResult:
            if mixed_handle_b and kw["reservation_handle"] != mixed_handle_b:
                mixed_b_replaced.wait(timeout=_THREAD_TIMEOUT_SECONDS)
            return super().start(workdir, **kw)

    def mixed_handler(ctx: FakeTurnContext) -> FakeTurnOutcome:
        name = ctx.prompt.split(":", 1)[1]
        mixed_attempts[name] += 1
        if name == "a" and mixed_attempts["a"] == 1:
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=True,
                error="a failed",
            )
        if name == "b" and mixed_attempts["b"] <= 2:
            # Delay attempt 2 slightly so branch "a"'s exit 87 is recorded as the superstep error,
            # while branch "b" still ends FAILED (never committing a completed task write).
            if mixed_attempts["b"] == 2:
                time.sleep(0.05)
            return FakeTurnOutcome(
                state="failed",
                provider_started=False,
                provider_acceptance_unknown=False,
                error="b failed before provider start",
            )
        assert not ctx.call_tool("submit_work", {"value": f"{name}-ok"}).is_error
        return FakeTurnOutcome(state="completed")

    al2 = _MixedOrderedAL({"fan": wf}, mixed_handler)
    with Engine(state_dir=tmp_path / "fan-mixed", agent_layer=al2, workflows={"fan": wf}) as eng:
        jid = eng.start("fan", {"items": ["a", "b"]}).job_id
        with pytest.raises(TurnFailedError):
            eng.run(jid)
        eng.resume(jid)
        with pytest.raises(NoProviderConversationError):
            eng.run(jid)
        failure = eng.store.latest_job_failure(jid)
        assert failure is not None
        assert failure.error_kind == ErrorKind.CONTINUATION_ACCEPTANCE_UNKNOWN
        sess_b2 = eng.store.get_session(jid, "worker:b")
        assert sess_b2 is not None
        mixed_handle_b = sess_b2.al_handle

        eng.resume(jid, allow_fresh_retry=True)
        done = eng.run(jid)
        assert mixed_b_replaced.is_set()
        assert done.phase == "completed" and done.state is not None
        results = done.state["results"]
        assert isinstance(results, list)
        assert len(results) == 2 and set(results) == {"a-ok", "b-ok"}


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
