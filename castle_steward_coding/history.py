"""Views of a job's earlier turns and answers, derived from its event log."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from castle_steward_engine import JobInfo, NonBlankStr, events, waits


class AnsweredQuestion(BaseModel):
    """Answered `request_human_input` wait from an earlier agent turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node: NonBlankStr
    wait: waits.QuestionsWait
    reply: waits.QuestionsReply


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


def answered_agent_questions(job: JobInfo) -> tuple[AnsweredQuestion, ...]:
    """Return questions agents asked and the human answered, in the order they were opened."""
    opened: dict[str, events.AgentWaitOpenedEvent] = {}
    replies: dict[str, waits.WaitReply] = {}
    for event in job.events("agent_wait_opened", "reply_recorded"):
        if isinstance(event, events.AgentWaitOpenedEvent):
            opened.pop(event.wait_id, None)  # A withdrawn wait can reopen under the same ID.
            opened[event.wait_id] = event
        elif isinstance(event, events.ReplyRecordedEvent):
            replies[event.wait_id] = event.reply
    return tuple(
        AnsweredQuestion(node=event.node, wait=event.wait, reply=reply)
        for wait_id, event in opened.items()
        if isinstance(event.wait, waits.QuestionsWait)
        and isinstance(reply := replies.get(wait_id), waits.QuestionsReply)
    )
