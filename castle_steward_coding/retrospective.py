"""Post-merge PR retrospective stage: bundled rubric, fixed raters, tool schema, and wiring."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from castle_steward_coding import markdown as md
from castle_steward_coding import models, prompts
from castle_steward_coding.state import ShipStateBase, ShipStateUpdate, WorkflowState
from castle_steward_engine import (
    AgentLayerError,
    AgentSpec,
    Evaluation,
    JobInfo,
    NodeSummary,
    NonBlankStr,
    Role,
    Turn,
    is_usable,
    resolve_agent,
)

KIND = "pr_retrospective"
_PACKAGE_DIR = Path(__file__).resolve().parent
_SKILL_REL = Path("pr-retrospective/SKILL.md")

# Fixed cross-family raters used on every merged PR for longitudinal comparability,
# independent of who coded/reviewed or per-job routing overrides.
RATERS: tuple[tuple[str, AgentSpec], ...] = (
    ("astra_medium", AgentSpec(agent="codex", model="gpt-6.3-astra", reasoning_effort="medium")),
    ("neon_medium", AgentSpec(agent="antigravity", model="gemini-4-neon-medium")),
)

RetrospectiveScore = Annotated[StrictInt, Field(ge=1, le=10)]


class PrRetrospectiveSubmission(BaseModel):
    """Submit merged-PR retrospective scores and summary.

    Every score is an integer from 1 to 10 where higher is better and lower is worse
    (10 = exemplary / strongest outcome, 1 = severe defect / worst outcome).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: RetrospectiveScore = Field(
        description="Value score per the rubric (1-10 integer; higher is better, lower is worse)."
    )
    correctness: RetrospectiveScore = Field(
        description=(
            "Correctness score per the rubric (1-10 integer; higher is better, lower is worse)."
        )
    )
    risk_control: RetrospectiveScore = Field(
        description=(
            "Risk-control score per the rubric (1-10 integer; higher is better, lower is worse)."
        )
    )
    reversibility: RetrospectiveScore = Field(
        description=(
            "Reversibility score per the rubric (1-10 integer; higher is better, lower is worse)."
        )
    )
    code_health: RetrospectiveScore = Field(
        description=(
            "Code-health score per the rubric (1-10 integer; higher is better, lower is worse)."
        )
    )
    verification: RetrospectiveScore = Field(
        description=(
            "Verification score per the rubric (1-10 integer; higher is better, lower is worse)."
        )
    )
    strategy: RetrospectiveScore = Field(
        description=(
            "Strategy score per the rubric (1-10 integer; higher is better, lower is worse)."
        )
    )
    summary: NonBlankStr = Field(
        description="Concise one-sentence summary of the PR retrospective."
    )

    def scores_dict(self) -> dict[str, int]:
        """Return the 7 rubric axes mapped to their validated 1-10 integer scores."""
        return {
            "value": self.value,
            "correctness": self.correctness,
            "risk_control": self.risk_control,
            "reversibility": self.reversibility,
            "code_health": self.code_health,
            "verification": self.verification,
            "strategy": self.strategy,
        }


ROLE = Role(
    name="retrospective",
    tools={"submit_pr_retrospective": PrRetrospectiveSubmission},
    can_ask_human=False,
)


def _read_skill_text() -> str:
    for root in (_PACKAGE_DIR.parent / ".agent-layer/skills-imported", _PACKAGE_DIR / "_skills"):
        if (candidate := root / _SKILL_REL).is_file():
            return candidate.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Bundled skill not found: {_SKILL_REL}")


def _parse_skill(markdown: str) -> tuple[int, str]:
    lines = markdown.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("Bundled pr-retrospective skill is missing YAML frontmatter")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration as exc:
        raise ValueError(
            "Bundled pr-retrospective skill has unterminated YAML frontmatter"
        ) from exc

    in_metadata = False
    raw_version: str | None = None
    for line in lines[1:end]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            in_metadata = line.strip() == "metadata:"
            continue
        if in_metadata and ":" in line:
            key, val = line.split(":", 1)
            if key.strip() == "rubric_version":
                raw_version = val.strip().strip("\"'")
                break

    if raw_version is None or not raw_version.isdigit() or int(raw_version) < 1:
        raise ValueError(
            "Bundled pr-retrospective skill must define positive integer metadata.rubric_version"
        )
    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise ValueError("Bundled pr-retrospective skill body is empty")
    return int(raw_version), body


@lru_cache(maxsize=1)
def load_skill() -> tuple[int, str]:
    """Return `(rubric_version, rubric_body)` parsed from `pr-retrospective/SKILL.md`."""
    return _parse_skill(_read_skill_text())


def prepare(state: ShipStateBase, job: JobInfo) -> ShipStateUpdate:
    """Select usable fixed raters after merge verification."""
    pr = state.require_pr()
    merge = pr.current.merge
    if merge is None or merge.status != "merged":
        raise ValueError(
            f"Refusing to run PR retrospective before PR #{pr.number} is verified merged"
        )
    try:
        available = job.available_agents(state.workdir)
        quota = job.agent_quota(state.workdir)
    except AgentLayerError as exc:
        job.warn("pr_retrospective_skipped", f"Skipped PR retrospective: {exc}")
        return {"pr_retrospective_targets": ()}
    pr_url = (pr.current.readiness.url.strip() or None) if pr.current.readiness else None
    targets: list[models.PrRetrospectiveItem] = []
    skipped: list[str] = []
    for rater, spec in RATERS:
        if not is_usable(spec, available, quota):
            skipped.append(rater)
            continue
        try:
            agent = resolve_agent(spec, available)
        except ValueError as exc:
            skipped.append(f"{rater} ({exc})")
            continue
        targets.append(
            models.PrRetrospectiveItem(
                rater=rater,
                agent=agent,
                checkout=state.workdir,
                pr_number=pr.number,
                pr_url=pr_url,
                head_sha=merge.head_sha,
                merge_commit_sha=merge.merge_commit_sha,
                allowed_skills=() if available[spec.agent].session_skills else None,
            )
        )
    if skipped:
        job.warn(
            "pr_retrospective_skipped",
            f"Skipped PR retrospective rater(s): {', '.join(skipped)}",
        )
    return {"pr_retrospective_targets": tuple(targets)}


def make_turn(item: models.PrRetrospectiveItem) -> Turn:
    """Build the read-only retrospective turn with stripped rubric body."""
    _version, rubric = load_skill()
    return Turn(
        session=f"retrospective:{item.rater}",
        prompt=prompts.pr_retrospective_prompt(item, rubric),
        agent=item.agent,
        workdir=item.checkout,
        allowed_skills=item.allowed_skills,
    )


def on_submission(
    item: models.PrRetrospectiveItem, submission: PrRetrospectiveSubmission
) -> ShipStateUpdate:
    """Record one rater's completed rating in workflow state."""
    rubric_version, _body = load_skill()
    return {
        "pr_retrospectives": [
            models.PrRetrospectiveRating(
                rater=item.rater,
                agent=item.agent,
                rubric_version=rubric_version,
                scores=submission.scores_dict(),
                summary=submission.summary,
            )
        ]
    }


def summarize(item: models.PrRetrospectiveItem, result: PrRetrospectiveSubmission) -> NodeSummary:
    """Format one rater's completed retrospective summary for the timeline."""
    items = [f"**{axis}**: {score}/10" for axis, score in result.scores_dict().items()]
    return NodeSummary(
        summary=f"**{item.rater}**",
        body=result.summary,
        details=md.bullet_section("Scores (1-10, higher is better)", items),
    )


def coding_evaluations(state: WorkflowState) -> tuple[Evaluation, ...]:
    """Emit completed PR retrospective ratings for Engine persistence."""
    if not isinstance(state, ShipStateBase):
        return ()
    return tuple(
        Evaluation(
            kind=KIND,
            rubric_version=rating.rubric_version,
            rater=rating.rater,
            agent=rating.agent,
            scores={k: float(v) for k, v in rating.scores.items()},
            summary=rating.summary,
        )
        for rating in state.pr_retrospectives
    )
