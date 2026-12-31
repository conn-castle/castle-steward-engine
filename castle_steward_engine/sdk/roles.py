"""Agent session roles, turns, and the wait gatekeeper contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, model_validator

from castle_steward_engine.sdk.job import ProviderAccess
from castle_steward_engine.sdk.providers import AgentSpec, SandboxMode, validate_allowed_skills
from castle_steward_engine.sdk.waits import (
    CodeReviewWait,
    HtmlReviewWait,
    NonBlankStr,
    QuestionsWait,
    Wait,
)

ASK_TOOL_MODELS: Final[Mapping[str, type[QuestionsWait | CodeReviewWait | HtmlReviewWait]]] = (
    MappingProxyType(
        {
            "request_human_input": QuestionsWait,
            "request_human_code_review": CodeReviewWait,
            "request_human_html_review": HtmlReviewWait,
        }
    )
)
CHECK_DONE_TOOL_NAME: Final[str] = "check_done"
BUILTIN_TOOL_NAMES: Final[frozenset[str]] = frozenset((*ASK_TOOL_MODELS, CHECK_DONE_TOOL_NAME))


@dataclass(frozen=True)
class Role:
    """Fixed MCP tool and completion-check contract for an agent session."""

    name: str
    tools: Mapping[str, type[BaseModel]] = field(default_factory=dict)
    checks: Mapping[str, Callable[[dict[str, JsonValue]], BaseModel]] = field(default_factory=dict)
    can_ask_human: bool = True

    def _validate_tools(self) -> dict[str, type[BaseModel]]:
        seen_models: dict[type[BaseModel], str] = {}
        validated: dict[str, type[BaseModel]] = {}
        for tname, model in self.tools.items():
            if not tname or not tname.strip() or any(ch.isspace() for ch in tname):
                raise ValueError(f"Invalid tool name {tname!r} in role {self.name!r}")
            if tname in BUILTIN_TOOL_NAMES:
                raise ValueError(f"Tool name {tname!r} collides with built-in MCP tool")
            if not (isinstance(model, type) and issubclass(model, BaseModel)):
                raise TypeError(
                    f"Role tool {tname!r} must map to a BaseModel subclass, got {model!r}"
                )
            if model in seen_models:
                raise ValueError(
                    f"Model {model.__name__} mapped to multiple tools in role {self.name!r}: "
                    f"{seen_models[model]!r} and {tname!r}"
                )
            seen_models[model] = tname
            validated[tname] = model
        return validated

    def _validate_checks(self) -> dict[str, Callable[[dict[str, JsonValue]], BaseModel]]:
        validated: dict[str, Callable[[dict[str, JsonValue]], BaseModel]] = {}
        for cname, fn in self.checks.items():
            if not cname or not cname.strip() or any(ch.isspace() for ch in cname):
                raise ValueError(f"Invalid check name {cname!r} in role {self.name!r}")
            if cname in BUILTIN_TOOL_NAMES:
                raise ValueError(f"Check name {cname!r} collides with built-in MCP tool")
            if not callable(fn):
                raise TypeError(f"Role check {cname!r} must be callable, got {fn!r}")
            validated[cname] = fn
        return validated

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip() or any(ch.isspace() for ch in self.name):
            raise ValueError(f"Invalid role name: {self.name!r}")
        object.__setattr__(self, "tools", MappingProxyType(self._validate_tools()))
        object.__setattr__(self, "checks", MappingProxyType(self._validate_checks()))

    def __hash__(self) -> int:
        return hash(
            (
                self.name,
                self.can_ask_human,
                tuple(sorted(self.tools.items())),
                tuple(sorted(self.checks.items())),
            )
        )

    def tool_name(self, model: type[BaseModel]) -> str:
        """Return the registered MCP tool name for `model`."""
        for tname, registered in self.tools.items():
            if registered is model:
                return tname
        raise ValueError(f"Model {model.__name__} is not registered on role {self.name!r}")

    def check_fn(self, check_name: str) -> Callable[[dict[str, JsonValue]], BaseModel]:
        """Return the registered completion-check callback for `check_name`."""
        fn = self.checks.get(check_name)
        if fn is None:
            raise ValueError(f"Check {check_name!r} is not registered on role {self.name!r}")
        return fn


@dataclass(frozen=True)
class Turn:
    """Prompt and session parameters returned by an agent node's `ask` callback.

    `allowed_skills` uses tri-state semantics on new sessions (`None` loads all repository skills,
    `()` disables all skills via `--no-skills`, and a non-empty tuple scopes via `--allow-skill`).
    On a continuation turn, `allowed_skills=None` inherits the existing session's skill scope.

    `sandbox` is fixed when a session is created and must match on every continuation.
    """

    session: str
    prompt: str
    context: dict[str, JsonValue] = field(default_factory=dict)
    agent: AgentSpec | None = None
    workdir: Path | None = None
    allowed_skills: tuple[str, ...] | None = None
    sandbox: SandboxMode = SandboxMode.HOST

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_skills", validate_allowed_skills(self.allowed_skills))
        object.__setattr__(self, "sandbox", SandboxMode(self.sandbox))


class WaitGateVerdict(BaseModel):
    """Submit your wait-review verdict (`approved=true` with no findings, or `approved=false` with
    specific findings to fix).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    approved: StrictBool = Field(
        description="True only when the request is ready for the human without revision."
    )
    findings: tuple[NonBlankStr, ...] = Field(
        default=(),
        description=(
            "Specific, actionable issues to fix before asking the human (empty if approved)."
        ),
    )

    @model_validator(mode="after")
    def _validate_findings(self) -> WaitGateVerdict:
        if not self.approved and not self.findings:
            raise ValueError("Unapproved gatekeeper verdict requires at least one finding")
        if self.approved and self.findings:
            raise ValueError("Approved gatekeeper verdict must not include findings")
        return self


WAIT_GATEKEEPER_ROLE = Role(
    name="wait_gatekeeper",
    tools={"submit_wait_review": WaitGateVerdict},
    can_ask_human=False,
)


@dataclass(frozen=True)
class WaitGatekeeper:
    """Fresh-context gatekeeper reviewing agent-authored waits before human display."""

    ask: Callable[[Any, Wait, AgentSpec, ProviderAccess], Turn]
    max_revisions: int = 2

    def __post_init__(self) -> None:
        if self.max_revisions < 1:
            raise ValueError(f"WaitGatekeeper max_revisions must be >= 1, got {self.max_revisions}")
