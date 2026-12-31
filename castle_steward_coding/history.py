"""Views of a job's earlier turns and answers, derived from its event log."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from castle_steward_coding.models import ReviewEscalationAction
from castle_steward_coding.state import CodeStateBase
from castle_steward_engine import JobInfo, NonBlankStr, events, waits

STUCK_REVIEW_NODE = "escalate_code_review_stuck"


class AnsweredWait(BaseModel):
    """A human reply and the request it answered."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int
    node: NonBlankStr
    wait: waits.Wait
    reply: waits.WaitReply


def failed_agents_since_resume(job: JobInfo, node: str) -> frozenset[str]:
    """Return agents whose turns on `node` failed or were cancelled since the last resume."""
    agents: set[str] = set()
    for event in job.events("job_resumed", "turn_completed"):
        if event.type == "job_resumed":
            agents.clear()
        elif (
            isinstance(event, events.TurnCompletedEvent)
            and event.node == node
            and event.outcome in (events.TurnOutcome.FAILED, events.TurnOutcome.CANCELLED)
        ):
            agents.add(event.agent.agent)
    return frozenset(agents)


def answered_waits(job: JobInfo, *workflow_nodes: str) -> tuple[AnsweredWait, ...]:
    """Agent waits and selected workflow waits, ordered by reply rather than request."""
    opened: dict[str, events.AgentWaitOpenedEvent | events.WaitOpenedEvent] = {}
    answered: list[AnsweredWait] = []
    for event in job.events("agent_wait_opened", "wait_opened", "reply_recorded"):
        if isinstance(event, events.AgentWaitOpenedEvent) or (
            isinstance(event, events.WaitOpenedEvent) and event.node in workflow_nodes
        ):
            opened[event.wait_id] = event
        elif isinstance(event, events.ReplyRecordedEvent):
            request = opened.pop(event.wait_id, None)
            if request and request.wait.type == event.reply.type:
                answered.append(
                    AnsweredWait(
                        seq=event.seq, node=request.node, wait=request.wait, reply=event.reply
                    )
                )
    return tuple(answered)


def reviewer_waits(
    job: JobInfo, state: CodeStateBase, sessions: Iterable[str]
) -> dict[str, list[AnsweredWait]]:
    """Return the applicable decisions each reviewer session has yet to see."""
    answered = answered_waits(job, "human_code_review", STUCK_REVIEW_NODE)
    if not answered:
        return {}
    prior_head = state.latest_code_review_head(exclude_head=state.head)
    # Each escalation reply appends one record with its revision and head.
    escalations = iter(state.review_escalations)
    decisions = []
    for item in answered:
        if item.node == STUCK_REVIEW_NODE:
            esc = next(escalations)
            if (
                esc.action is not ReviewEscalationAction.RETRY
                or esc.revision != state.revision
                or esc.head_sha != prior_head
            ):
                continue
        elif item.node == "human_code_review":
            assert isinstance(item.reply, waits.CodeReviewReply)
            if not (item.reply.summary or item.reply.comments):
                continue
        decisions.append(item)
    seen = {
        e.session_name: e.seq
        for e in job.events("turn_completed")
        if isinstance(e, events.TurnCompletedEvent)
        and e.node == "review_code"
        and e.outcome == events.TurnOutcome.SUBMISSION
    }
    return {
        session: [item for item in decisions if item.seq > seen.get(session, 0)]
        for session in sessions
    }
