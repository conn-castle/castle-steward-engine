"""Session files shared by the engine and the per-session MCP server process."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from castle_steward_engine.fsutil import atomic_write_text
from castle_steward_engine.sdk.roles import CHECK_DONE_TOOL_NAME
from castle_steward_engine.sdk.waits import NonBlankStr, Wait, parse_wait

_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]

_SESSION_META_FILENAME = "session.json"
_MCP_CONFIG_FILENAME = "mcp-config.json"
_ACTIVE_TURN_FILENAME = "active_turn.json"
_TURNS_DIRNAME = "turns"
_PROMPT_FILENAME = "prompt.md"
_CONTEXT_FILENAME = "context.json"
QUESTION_FILENAME = "question.json"
SUBMISSION_FILENAME = "submission.json"
INVALID_OUTCOME_FILENAME = "invalid_outcome.txt"
MISSING_OUTCOME_FILENAME = "missing_outcome.txt"
MCP_SERVER_NAME = "castle-steward"


class SessionMeta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow: NonBlankStr
    role: NonBlankStr


class ActiveTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_key: NonBlankStr
    attempt: int = Field(ge=1)
    expects_tool: NonBlankStr | None = None
    expects_check: NonBlankStr | None = None
    context: dict[str, JsonValue]
    turn_dir: _NonEmptyStr

    @model_validator(mode="after")
    def _require_exactly_one_expectation(self) -> ActiveTurn:
        if (self.expects_tool is None) == (self.expects_check is None):
            raise ValueError("ActiveTurn must set exactly one of expects_tool or expects_check")
        return self


_CONTEXT_ADAPTER: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


def _safe_turn_dirname(turn_key: str, attempt: int) -> str:
    return f"{re.sub(r'[^A-Za-z0-9_.-]', '_', turn_key)}_a{attempt}"


class SessionDir:
    """Stateless filesystem protocol for one agent session directory.

    Holds only `self.path` and caches no mutable turn state in RAM because the engine
    process and the child stdio MCP server process communicate strictly through atomic
    disk files (`session.json`, `mcp-config.json`, `active_turn.json`, and turn files).
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    @property
    def meta_path(self) -> Path:
        return self.path / _SESSION_META_FILENAME

    @property
    def mcp_config_path(self) -> Path:
        return self.path / _MCP_CONFIG_FILENAME

    @property
    def active_turn_path(self) -> Path:
        return self.path / _ACTIVE_TURN_FILENAME

    def write_mcp_config(self) -> Path:
        """Atomically write `mcp-config.json` for this session directory."""
        mcp_env = {"PATH": os.environ.get("PATH", "")}
        if pythonpath := os.environ.get("PYTHONPATH"):
            mcp_env["PYTHONPATH"] = pythonpath
        mcp_config = {
            "mcpServers": {
                MCP_SERVER_NAME: {
                    "command": sys.executable,
                    "args": [
                        "-P",
                        "-m",
                        "castle_steward_engine",
                        "mcp",
                        "--session-dir",
                        str(self.path),
                    ],
                    "env": mcp_env,
                }
            }
        }
        atomic_write_text(self.mcp_config_path, json.dumps(mcp_config, indent=2))
        return self.mcp_config_path

    def init(self, *, workflow: str, role: str) -> Path:
        """Create `session.json` and `mcp-config.json` inside `self.path`."""
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / _TURNS_DIRNAME).mkdir(exist_ok=True)
        meta = SessionMeta(workflow=workflow, role=role)
        atomic_write_text(self.meta_path, meta.model_dump_json(indent=2))
        return self.write_mcp_config()

    def prepare_turn(
        self,
        *,
        turn_key: str,
        attempt: int,
        expects_tool: str | None = None,
        expects_check: str | None = None,
        context: dict[str, JsonValue],
        prompt: str,
        activate: bool = True,
    ) -> tuple[Path, Path]:
        """Create turn directory, write `prompt.md` + `context.json`, and optionally activate."""
        turn_dir = self.path / _TURNS_DIRNAME / _safe_turn_dirname(turn_key, attempt)
        turn_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = turn_dir / _PROMPT_FILENAME
        atomic_write_text(prompt_path, prompt)
        atomic_write_text(
            turn_dir / _CONTEXT_FILENAME,
            _CONTEXT_ADAPTER.dump_json(context).decode("utf-8"),
        )
        if activate:
            self.activate_turn(
                turn_key=turn_key,
                attempt=attempt,
                expects_tool=expects_tool,
                expects_check=expects_check,
                context=context,
                turn_dir=turn_dir,
            )
        return turn_dir, prompt_path

    def activate_turn(
        self,
        *,
        turn_key: str,
        attempt: int,
        expects_tool: str | None = None,
        expects_check: str | None = None,
        context: dict[str, JsonValue],
        turn_dir: Path,
    ) -> None:
        """Atomically replace `active_turn.json` pointing at `turn_dir`."""
        active = ActiveTurn(
            turn_key=turn_key,
            attempt=attempt,
            expects_tool=expects_tool,
            expects_check=expects_check,
            context=context,
            turn_dir=str(turn_dir),
        )
        atomic_write_text(self.active_turn_path, active.model_dump_json(indent=2))

    def read_meta(self) -> SessionMeta:
        """Read and validate `session.json`."""
        return SessionMeta.model_validate_json(self.meta_path.read_text(encoding="utf-8"))

    def read_active_turn(self) -> ActiveTurn:
        """Read and validate `active_turn.json`."""
        return ActiveTurn.model_validate_json(self.active_turn_path.read_text(encoding="utf-8"))

    @staticmethod
    def read_turn_context(turn_dir: Path) -> dict[str, JsonValue]:
        """Read and validate the immutable `context.json` written for `turn_dir`."""
        return _CONTEXT_ADAPTER.validate_json(
            (turn_dir / _CONTEXT_FILENAME).read_text(encoding="utf-8")
        )

    @staticmethod
    def read_outcome[R: BaseModel](
        turn_dir: Path,
        *,
        expects: type[R],
        context: dict[str, JsonValue],
        check_fn: Callable[[dict[str, JsonValue]], BaseModel] | None = None,
    ) -> (
        tuple[Literal["question"], Wait]
        | tuple[Literal["submission"], R]
        | tuple[Literal["missing"], None]
    ):
        """Read and validate the outcome artifacts recorded in `turn_dir`."""
        q_path = turn_dir / QUESTION_FILENAME
        if q_path.exists():
            asked = parse_wait(q_path.read_text(encoding="utf-8"))
            return ("question", asked)
        inv_path = turn_dir / INVALID_OUTCOME_FILENAME
        if inv_path.exists():
            raise ValueError(inv_path.read_text(encoding="utf-8"))
        s_path = turn_dir / SUBMISSION_FILENAME
        if not s_path.exists():
            return ("missing", None)
        raw = json.loads(s_path.read_text(encoding="utf-8"))
        if check_fn is None:
            result = expects.model_validate(raw, context=context)
            return ("submission", result)
        recorded = expects.model_validate(raw)
        live_raw = check_fn(context)
        live = expects.model_validate(live_raw.model_dump())
        if live != recorded:
            raise ValueError(
                f"Live state changed after {CHECK_DONE_TOOL_NAME}: "
                f"recorded {recorded.model_dump()}, live {live.model_dump()}"
            )
        return ("submission", live)


def format_validation_error(exc: ValidationError) -> str:
    """Render concise, actionable field-level Pydantic validation feedback."""
    lines = [
        f"- {'.'.join(str(part) for part in err['loc']) or '(root)'}: {err['msg']}"
        for err in exc.errors()
    ]
    return "\n".join(lines)
