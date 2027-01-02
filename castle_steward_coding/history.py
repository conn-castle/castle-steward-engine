"""Views of a job's earlier turns and answers, derived from its event log."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from castle_steward_engine import JobInfo, NonBlankStr, events, waits

STUCK_REVIEW_NODE = "escalate_code_review_stuck"


class AnsweredQuestion(BaseModel):
    """Answered `request_human_input` wait from an earlier agent turn."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node: NonBlankStr
    wait: waits.QuestionsWait
    reply: waits.QuestionsReply


class AnsweredWait(BaseModel):
    """A human reply and the request it answered."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node: NonBlankStr
    wait: waits.Wait
    reply: waits.WaitReply
    agent_authored: bool = True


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


def _has_human_feedback(reply: waits.WaitReply) -> bool:
    if isinstance(reply, waits.QuestionsReply):
        return any(answer.text for answer in reply.answers)
    return bool(reply.summary or reply.comments)


def answered_waits(job: JobInfo, *workflow_nodes: str) -> tuple[AnsweredWait, ...]:
    """Return agent waits and workflow waits with human feedback, ordered by reply."""
    opened: dict[str, events.AgentWaitOpenedEvent | events.WaitOpenedEvent] = {}
    answered: list[AnsweredWait] = []
    for event in job.events("agent_wait_opened", "wait_opened", "reply_recorded"):
        if isinstance(event, events.AgentWaitOpenedEvent) or (
            isinstance(event, events.WaitOpenedEvent) and event.node in workflow_nodes
        ):
            opened[event.wait_id] = event
        elif isinstance(event, events.ReplyRecordedEvent):
            request = opened.pop(event.wait_id, None)
            if not request or request.wait.type != event.reply.type:
                continue
            agent_authored = isinstance(request, events.AgentWaitOpenedEvent)
            if agent_authored or _has_human_feedback(event.reply):
                answered.append(
                    AnsweredWait(
                        node=request.node,
                        wait=request.wait,
                        reply=event.reply,
                        agent_authored=agent_authored,
                    )
                )
    return tuple(answered)


def answered_agent_questions(job: JobInfo) -> tuple[AnsweredQuestion, ...]:
    """Return questions agents asked and the human answered, ordered by reply."""
    return tuple(
        AnsweredQuestion(node=item.node, wait=item.wait, reply=item.reply)
        for item in answered_waits(job)
        if isinstance(item.wait, waits.QuestionsWait)
        and isinstance(item.reply, waits.QuestionsReply)
    )
