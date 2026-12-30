"""Configuration, skill allowlists, derived overrides, and TOML/env policy loading."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainValidator,
    StrictStr,
    WrapValidator,
    create_model,
    field_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, SettingsConfigDict

from castle_steward_coding.github import MergeMethodPreference
from castle_steward_coding.routing import RoutingPolicy
from castle_steward_coding.worktree import github_origin, is_github_repo, repository_name
from castle_steward_engine import AgentSpec, validate_allowed_skills

_CONFIG_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")
_VALIDATOR_METADATA = (AfterValidator, BeforeValidator, PlainValidator, WrapValidator)

AllowedSkills = Annotated[tuple[StrictStr, ...] | None, AfterValidator(validate_allowed_skills)]
RoleName = Literal["orchestrator", "coder", "reviewer"]
RetrospectiveAxis = Literal[
    "value",
    "correctness",
    "risk_control",
    "reversibility",
    "code_health",
    "verification",
    "strategy",
]


class RoleSkills(BaseModel):
    """Per-role repository skill allowlists passed through to Agent Layer.

    Each role defaults to `()` (default-deny: `--no-skills`); a non-empty tuple whitelists
    skills via `--allow-skill`, and explicit `None` loads all repository skills.
    """

    model_config = _CONFIG_MODEL_CONFIG

    orchestrator: AllowedSkills = ()
    coder: AllowedSkills = ()
    reviewer: AllowedSkills = ()

    def items(self) -> tuple[tuple[str, tuple[str, ...] | None], ...]:
        """Return `(role_name, allowed_skills)` pairs for every configured role."""
        return tuple((name, getattr(self, name)) for name in type(self).model_fields)


def _validate_relative_mirror_dir(value: Path) -> Path:
    if value.is_absolute():
        raise ValueError(f"artifact_mirror_dir must be a relative path, got {str(value)!r}")
    if not value.parts:
        raise ValueError(f"artifact_mirror_dir must not be empty or '.', got {str(value)!r}")
    if ".." in value.parts:
        raise ValueError(f"artifact_mirror_dir must not contain '..' segments, got {str(value)!r}")
    return value


RelativeMirrorDir = Annotated[Path, AfterValidator(_validate_relative_mirror_dir)]


class CodingConfig(BaseModel):
    """Plain frozen runtime configuration persisted inside workflow checkpoints."""

    model_config = _CONFIG_MODEL_CONFIG

    orchestrator: AgentSpec | None = None
    simplify_min_lines: int = Field(default=50, ge=0)
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)
    allowed_skills: RoleSkills = Field(default_factory=RoleSkills)
    artifact_mirror_dir: RelativeMirrorDir = Path(".agent-layer/cache/steward-engine")
    allow_unattended_merge: bool = False
    require_human_code_review: bool = False
    max_code_review_rounds: int = Field(default=3, ge=1)
    max_follow_up_review_rounds: int = Field(default=2, ge=1)
    max_auto_resolutions: int = Field(default=3, ge=0)
    max_readiness_retries: int = Field(default=3, ge=0)
    triage_score_axes: tuple[RetrospectiveAxis, ...] = (
        "correctness",
        "risk_control",
        "verification",
    )
    triage_score_threshold: int = Field(default=5, ge=0, le=10)
    triage_mega_diff_lines: int = Field(default=2500, ge=1)
    triage_mega_diff_files: int = Field(default=50, ge=1)
    merge_method: MergeMethodPreference = "auto"
    readiness_poll_seconds: float = Field(default=5.0, ge=0.0)
    readiness_timeout_seconds: float = Field(default=3600.0, ge=0.0)


def _optional(info: FieldInfo) -> Any:
    """Make a field's type optional: validators stay on the value, constraints wrap the result."""
    validators = [item for item in info.metadata if isinstance(item, _VALIDATOR_METADATA)]
    constraints = [item for item in info.metadata if not isinstance(item, _VALIDATOR_METADATA)]
    value: Any = Annotated[(info.annotation, *validators)] if validators else info.annotation
    return Annotated[(value | None, *constraints)] if constraints else value | None


def _derive_from_config[M: BaseModel](cls: type[M]) -> type[M]:
    """Add each `CodingConfig` field that `cls` does not declare as an optional override."""
    fields: dict[str, Any] = {
        name: (_optional(info), None)
        for name, info in CodingConfig.model_fields.items()
        if name not in cls.model_fields
    }
    return create_model(
        cls.__name__, __base__=cls, __module__=cls.__module__, __doc__=cls.__doc__, **fields
    )


@_derive_from_config
class CodingConfigOverrides(BaseModel):
    """Partial policy or per-job overrides applied during setup."""

    model_config = _CONFIG_MODEL_CONFIG

    allowed_skills: dict[RoleName, AllowedSkills] | None = None  # Merged per role by `apply_to`

    def specified_fields(self) -> dict[str, Any]:
        """Return all override fields set to non-None values."""
        return {
            name: value
            for name in type(self).model_fields
            if (value := getattr(self, name)) is not None
        }

    def apply_to(self, base: CodingConfig) -> CodingConfig:
        """Overlay non-None fields onto `base` and return a validated `CodingConfig`.

        `allowed_skills` merges per role so scoping one role preserves other roles'
        allowlists from `base` (explicit `None` for a role loads all repository skills for it).
        """
        updates = self.specified_fields()
        if not updates:
            return base
        if "allowed_skills" in updates:
            updates["allowed_skills"] = base.allowed_skills.model_copy(
                update=updates["allowed_skills"]
            )
        merged = {name: getattr(base, name) for name in CodingConfig.model_fields} | updates
        return CodingConfig.model_validate(merged)


def _validate_repo_key(key: str) -> str:
    if "/" in key:
        if not is_github_repo(key):
            raise ValueError("Use a GitHub owner/repo without the .git suffix")
    elif not key or key != key.strip():
        raise ValueError("Use a nonempty directory name without surrounding whitespace")
    return key


_RepoKey = Annotated[str, AfterValidator(_validate_repo_key)]


class _CodingPolicies(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG

    defaults: CodingConfigOverrides = Field(default_factory=CodingConfigOverrides)
    repos: dict[_RepoKey, CodingConfigOverrides] = Field(default_factory=dict)

    @field_validator("repos")
    @classmethod
    def _unique_github_keys(
        cls, repos: dict[str, CodingConfigOverrides]
    ) -> dict[str, CodingConfigOverrides]:
        seen: set[str] = set()
        for key in repos:
            if "/" in key:
                if key.casefold() in seen:
                    raise ValueError(f"Duplicate GitHub repository {key!r} (case-insensitive)")
                seen.add(key.casefold())
        return repos

    def apply_to(self, checkout: Path, base: CodingConfig) -> CodingConfig:
        config = self.defaults.apply_to(base)
        if not self.repos:
            return config
        name = repository_name(checkout)
        origin = github_origin(checkout)
        matches = [key for key in self.repos if key == name or key.casefold() == origin]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous repository policies for {checkout}: {matches}")
        return self.repos[matches[0]].apply_to(config) if matches else config


class CodingSettings(BaseSettings, CodingConfig):
    """Environment-backed loader (`STEW_ENGINE_CODING_*`) for default `CodingConfig`.

    Never stored in workflow input or state; call `to_config()` once in
    setup so resumed jobs keep their checkpointed configuration.
    """

    model_config = SettingsConfigDict(env_prefix="STEW_ENGINE_CODING_", extra="forbid", frozen=True)

    policy_file: Path | None = Field(default=None, exclude=True)

    @field_validator("policy_file", mode="before")
    @classmethod
    def _empty_policy_file(cls, value: object) -> object:
        return None if value == "" else value

    def to_config(self, checkout: Path | None = None) -> CodingConfig:
        """Resolve settings and, for repository jobs, user policy defaults."""
        base = CodingConfig.model_validate(self.model_dump())
        if checkout is None:
            return base
        path = self.policy_file
        if path is None:
            root = Path(os.environ.get("XDG_CONFIG_HOME", ""))
            if not root.is_absolute():
                root = Path.home() / ".config"
            path = root / "castle-steward-engine" / "coding-policies.toml"
        try:
            with path.expanduser().open("rb") as source:
                policies = _CodingPolicies.model_validate(tomllib.load(source))
            return policies.apply_to(checkout, base)
        except FileNotFoundError:
            if self.policy_file is None:
                return base
            raise
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid coding policy {path}: {exc}") from exc
