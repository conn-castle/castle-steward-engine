"""Per-session stdio MCP server (session files + completion checks; never touches SQLite)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from mcp import types as mcp_types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    create_model,
    model_validator,
)

from castle_steward_engine.fsutil import atomic_write_text
from castle_steward_engine.sdk.roles import ASK_TOOL_MODELS, CHECK_DONE_TOOL_NAME, Role
from castle_steward_engine.sdk.waits import (
    File,
    HtmlReviewWait,
    Link,
    NonBlankStr,
    Question,
    QuestionsWait,
    Wait,
    parse_wait,
)
from castle_steward_engine.sdk.workflow import load_workflow

_NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]

_SESSION_META_FILENAME = "session.json"
_MCP_CONFIG_FILENAME = "mcp-config.json"
_ACTIVE_TURN_FILENAME = "active_turn.json"
_TURNS_DIRNAME = "turns"
_PROMPT_FILENAME = "prompt.md"
_CONTEXT_FILENAME = "context.json"
QUESTION_FILENAME = "question.json"
_HISTORY_FILENAME = "history.jsonl"
SUBMISSION_FILENAME = "submission.json"
INVALID_OUTCOME_FILENAME = "invalid_outcome.txt"
MISSING_OUTCOME_FILENAME = "missing_outcome.txt"
_MCP_SERVER_NAME = "castle-steward"

_BUILTIN_TOOL_TITLES: Final[dict[str, str]] = {
    "request_human_input": "Request Human Input",
    "request_human_code_review": "Request Code Review",
    "request_human_html_review": "Request HTML Review",
    CHECK_DONE_TOOL_NAME: "Check Turn Completion",
}
# Every session tool is needed to finish a turn, so harnesses must not defer loading any of them.
_TOOL_META: Final[dict[str, Any]] = {
    "anthropic/alwaysLoad": True,
    "antigravity/alwaysLoad": True,
}
# These tools only write, replace, or clear uncommitted drafts in the local turn directory, so
# they are marked non-destructive to avoid needless approval prompts.
_DRAFT_ANNOTATIONS: Final = mcp_types.ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
)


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
_AGENT_FORBIDDEN_ASK_FIELDS: Final[frozenset[str]] = frozenset(
    {"is_escalation", "version", "badge", "subject", "stats", "meta", "details"}
)


class _AgentLink(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    url: AnyHttpUrl
    label: NonBlankStr = Field(description="Human-readable link text.")


class _AskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    links: tuple[_AgentLink, ...] = Field(
        default=(), description="HTTP(S) URLs relevant to the request."
    )


def _validate_agent_question(question: Question) -> Question:
    if len(question.options) > 1 and (
        question.recommendation is None
        or any(not opt.pros or not opt.cons for opt in question.options)
    ):
        raise ValueError("Multiple options require pros and cons for each and a recommendation")
    return question


def _ask_args_model(model: type[BaseModel]) -> type[_AskArgs]:
    """Expose only agent-supplied wait fields, with URL-only links."""
    fields: dict[str, Any] = {
        name: (field.annotation, field)
        for name, field in model.model_fields.items()
        if name not in _AGENT_FORBIDDEN_ASK_FIELDS and name != "links"
    }
    if model is QuestionsWait:
        # Only workflow-built questions may attach review targets.
        del fields["diff"], fields["alternate_diff"]
        agent_question = Annotated[Question, AfterValidator(_validate_agent_question)]
        fields["questions"] = (tuple[agent_question, ...], model.model_fields["questions"])
    return create_model(model.__name__, __base__=_AskArgs, **fields)


_ASK_ARGS = {name: _ask_args_model(model) for name, model in ASK_TOOL_MODELS.items()}


class _EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolCallResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    is_error: bool = False


def _submission_title(tool_name: str) -> str:
    return " ".join(
        "PR" if word == "pr" else word.capitalize() for word in tool_name.split("_") if word
    )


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
                _MCP_SERVER_NAME: {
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


class SessionToolHost:
    """Fixed per-session MCP tool registry reading `active_turn.json` on every call."""

    def __init__(self, session_dir: Path, role: Role) -> None:
        self._session = SessionDir(session_dir)
        self.role = role
        self._models_by_tool = dict(role.tools)
        self._tools = self._build_tools()

    @classmethod
    def from_session_dir(cls, session_dir: Path) -> SessionToolHost:
        meta = SessionDir(session_dir).read_meta()
        workflow = load_workflow(meta.workflow)
        if meta.role not in workflow.roles:
            raise KeyError(f"Role {meta.role!r} not found in workflow {meta.workflow!r}")
        return cls(session_dir, workflow.roles[meta.role])

    def _build_tools(self) -> list[mcp_types.Tool]:
        tools = [
            mcp_types.Tool(
                name=tool_name,
                title=_submission_title(tool_name),
                description=(model.__doc__ or f"Submit {model.__name__} result.").strip(),
                input_schema=model.model_json_schema(),
                annotations=_DRAFT_ANNOTATIONS,
                _meta=_TOOL_META,
            )
            for tool_name, model in self._models_by_tool.items()
        ]
        if self.role.can_ask_human:
            tools.extend(
                mcp_types.Tool(
                    name=tool_name,
                    title=_BUILTIN_TOOL_TITLES[tool_name],
                    description=(
                        "Pause the turn and request human input. "
                        f"{' '.join((model.__doc__ or '').split())} "
                        "The human sees only this request — keep it self-contained and concise in "
                        "plain language with the minimum context needed to act (no assumed prior "
                        "context, unexplained internal identifiers, or walls of text). "
                        "If the call is rejected, fix the arguments and call it again. "
                        "Blocking: once the request is recorded, do no further work — call "
                        f"{CHECK_DONE_TOOL_NAME} and end your turn to pause until the human "
                        "replies; the reply arrives in your next turn. "
                        "Replaces any earlier submission in this turn; complete the turn again "
                        "after the reply."
                    ),
                    input_schema=_ASK_ARGS[tool_name].model_json_schema(),
                    annotations=_DRAFT_ANNOTATIONS,
                    _meta=_TOOL_META,
                )
                for tool_name, model in ASK_TOOL_MODELS.items()
            )
        # The tool list is fixed per session, so these hints cover the role's worst case: a check
        # turn clears the recorded submission and may query external services (e.g. GitHub).
        has_checks = bool(self.role.checks)
        tools.append(
            mcp_types.Tool(
                name=CHECK_DONE_TOOL_NAME,
                title=_BUILTIN_TOOL_TITLES[CHECK_DONE_TOOL_NAME],
                description=(
                    "Verify whether this turn is complete (valid submission, passing completion "
                    "check, or pending question)."
                ),
                input_schema=_EmptyArgs.model_json_schema(),
                # Never read-only or idempotent: harnesses could then run it in parallel with
                # a submission, and failures append to the turn history.
                annotations=mcp_types.ToolAnnotations(
                    read_only_hint=False,
                    destructive_hint=has_checks,
                    idempotent_hint=False,
                    open_world_hint=has_checks,
                ),
                _meta=_TOOL_META,
            )
        )
        return tools

    def list_tools(self) -> list[mcp_types.Tool]:
        return list(self._tools)

    def _append_history(self, turn_dir: Path, *, tool: str, ok: bool, detail: str) -> None:
        entry = {"ts": datetime.now(UTC).isoformat(), "tool": tool, "ok": ok, "detail": detail}
        with (turn_dir / _HISTORY_FILENAME).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def _fail(self, turn_dir: Path, *, tool: str, msg: str) -> ToolCallResult:
        self._append_history(turn_dir, tool=tool, ok=False, detail=msg)
        return ToolCallResult(text=msg, is_error=True)

    def _ok(self, turn_dir: Path, *, tool: str, detail: str, text: str) -> ToolCallResult:
        self._append_history(turn_dir, tool=tool, ok=True, detail=detail)
        return ToolCallResult(text=text)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolCallResult:
        args = {} if arguments is None else arguments
        turn = self._session.read_active_turn()
        turn_dir = Path(turn.turn_dir)

        if name == CHECK_DONE_TOOL_NAME:
            return self._handle_check_done(turn, turn_dir, args)
        if name in ASK_TOOL_MODELS:
            return self._handle_ask(turn, turn_dir, name, args)
        if name in self._models_by_tool:
            return self._handle_submission(turn, turn_dir, name, args)
        valid = ", ".join(tool.name for tool in self._tools)
        return self._fail(
            turn_dir, tool=name, msg=f"Unknown tool '{name}'. Available tools: {valid}."
        )

    def _handle_ask(
        self, turn: ActiveTurn, turn_dir: Path, name: str, args: dict[str, Any]
    ) -> ToolCallResult:
        if not self.role.can_ask_human:
            return self._fail(
                turn_dir,
                tool=name,
                msg=f"Tool '{name}' is not enabled for role '{self.role.name}'.",
            )
        try:
            request = _ASK_ARGS[name].model_validate(args)
            asked = ASK_TOOL_MODELS[name].model_validate(
                {
                    **request.model_dump(exclude={"links"}),
                    "links": tuple(Link(url=item.url, label=item.label) for item in request.links),
                }
            )
        except ValidationError as exc:
            return self._fail(
                turn_dir,
                tool=name,
                msg=f"Invalid '{name}' arguments:\n{format_validation_error(exc)}",
            )
        if isinstance(asked, HtmlReviewWait) and isinstance(asked.page, File):
            # Match the launcher's path.resolve: collapse ".." without following symlinks.
            path = Path(os.path.normpath(asked.page.path))
            try:
                regular = stat.S_ISREG(path.stat().st_mode)
            except FileNotFoundError, NotADirectoryError:
                regular = False
            except (OSError, ValueError) as exc:
                reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
                return self._fail(turn_dir, tool=name, msg=f"Cannot inspect {path}: {reason}")
            if not regular:
                return self._fail(turn_dir, tool=name, msg=f"No regular file at {path}")
            if path.suffix.lower() not in (".html", ".htm"):
                return self._fail(turn_dir, tool=name, msg=f"Not an .html or .htm file: {path}")
            asked = asked.model_copy(update={"page": asked.page.model_copy(update={"path": path})})
        submission_path = turn_dir / SUBMISSION_FILENAME
        cleared_submission = submission_path.exists()
        # Write the question first: outcome readers prefer it, so no crash window loses both.
        atomic_write_text(turn_dir / QUESTION_FILENAME, asked.model_dump_json(indent=2))
        submission_path.unlink(missing_ok=True)
        summary = asked.questions[0].prompt if isinstance(asked, QuestionsWait) else asked.question
        detail = f"{asked.type}: {summary}"
        text = (
            f"Question recorded. Call {CHECK_DONE_TOOL_NAME} and end your turn to wait for a reply."
        )
        if cleared_submission:
            detail += " (cleared prior submission)"
            redo = turn.expects_tool or CHECK_DONE_TOOL_NAME
            text = (
                "Cleared your previous uncommitted submission for this turn. "
                f"{text} After you receive the reply, call '{redo}' again."
            )
        return self._ok(turn_dir, tool=name, detail=detail, text=text)

    def _handle_submission(
        self, turn: ActiveTurn, turn_dir: Path, name: str, args: dict[str, Any]
    ) -> ToolCallResult:
        if name != turn.expects_tool:
            ask_hint = " or a request_human_* tool" if self.role.can_ask_human else ""
            if turn.expects_tool is not None:
                msg = (
                    f"Tool '{name}' is not active for this turn. "
                    f"Call '{turn.expects_tool}'{ask_hint} instead."
                )
            else:
                msg = (
                    f"Tool '{name}' is not active for this turn. "
                    f"Call '{CHECK_DONE_TOOL_NAME}'{ask_hint} when finished."
                )
            return self._fail(turn_dir, tool=name, msg=msg)
        if (turn_dir / QUESTION_FILENAME).exists():
            return self._fail(
                turn_dir,
                tool=name,
                msg=(
                    "A question is already recorded for this turn; "
                    "end your turn to wait for a reply instead of submitting."
                ),
            )
        model = self._models_by_tool[name]
        try:
            validated = model.model_validate(args, context=turn.context)
        except ValidationError as exc:
            return self._fail(
                turn_dir,
                tool=name,
                msg=f"Validation failed for '{name}':\n{format_validation_error(exc)}",
            )
        atomic_write_text(turn_dir / SUBMISSION_FILENAME, validated.model_dump_json(indent=2))
        return self._ok(
            turn_dir,
            tool=name,
            detail="accepted",
            text=f"Accepted '{name}'. Call {CHECK_DONE_TOOL_NAME} before ending your turn.",
        )

    def _handle_check_only_done(self, turn: ActiveTurn, turn_dir: Path) -> ToolCallResult:
        assert turn.expects_check is not None
        if (turn_dir / QUESTION_FILENAME).exists():
            return ToolCallResult(
                text="Waiting for human input (question recorded). You may end your turn now."
            )
        check_fn = self.role.checks.get(turn.expects_check)
        if check_fn is None:
            return self._fail(
                turn_dir,
                tool=CHECK_DONE_TOOL_NAME,
                msg=f"Expected check '{turn.expects_check}' is not registered on this role.",
            )
        (turn_dir / SUBMISSION_FILENAME).unlink(missing_ok=True)
        try:
            raw_result = check_fn(turn.context)
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            return self._fail(
                turn_dir,
                tool=CHECK_DONE_TOOL_NAME,
                msg=f"Incomplete: {detail}\nFix this, then call '{CHECK_DONE_TOOL_NAME}' again.",
            )
        atomic_write_text(turn_dir / SUBMISSION_FILENAME, raw_result.model_dump_json(indent=2))
        return self._ok(
            turn_dir,
            tool=CHECK_DONE_TOOL_NAME,
            detail=f"check:{turn.expects_check}",
            text=f"Complete: '{turn.expects_check}' check passed. You may end your turn now.",
        )

    def _handle_tool_check_done(self, turn: ActiveTurn, turn_dir: Path) -> ToolCallResult:
        assert turn.expects_tool is not None
        model = self._models_by_tool.get(turn.expects_tool)
        if model is None:
            return self._fail(
                turn_dir,
                tool=CHECK_DONE_TOOL_NAME,
                msg=f"Expected tool '{turn.expects_tool}' is not registered on this role.",
            )
        try:
            kind, _payload = self._session.read_outcome(
                turn_dir, expects=model, context=turn.context
            )
        except (ValueError, ValidationError) as exc:
            detail = format_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
            return self._fail(
                turn_dir,
                tool=CHECK_DONE_TOOL_NAME,
                msg=(
                    f"Incomplete: your submission is no longer valid:\n{detail}\n"
                    f"Fix this, then call '{turn.expects_tool}' again."
                ),
            )
        if kind == "question":
            return ToolCallResult(
                text="Waiting for human input (question recorded). You may end your turn now."
            )
        if kind == "submission":
            return ToolCallResult(
                text=(
                    f"Complete: '{turn.expects_tool}' submission is valid. "
                    "You may end your turn now."
                )
            )
        ask_hint = " or a request_human_* tool" if self.role.can_ask_human else ""
        return ToolCallResult(
            text=f"Incomplete: call '{turn.expects_tool}'{ask_hint} before ending your turn."
        )

    def _handle_check_done(
        self, turn: ActiveTurn, turn_dir: Path, args: dict[str, Any]
    ) -> ToolCallResult:
        try:
            _EmptyArgs.model_validate(args)
        except ValidationError as exc:
            return self._fail(
                turn_dir,
                tool=CHECK_DONE_TOOL_NAME,
                msg=f"Invalid '{CHECK_DONE_TOOL_NAME}' arguments:\n{format_validation_error(exc)}",
            )
        if turn.expects_check is not None:
            return self._handle_check_only_done(turn, turn_dir)
        return self._handle_tool_check_done(turn, turn_dir)

    async def handle_list_tools(
        self, _ctx: Any, _params: mcp_types.PaginatedRequestParams | None
    ) -> mcp_types.ListToolsResult:
        return mcp_types.ListToolsResult(tools=self.list_tools())

    async def handle_call_tool(
        self, _ctx: Any, params: mcp_types.CallToolRequestParams
    ) -> mcp_types.CallToolResult:
        result = self.call_tool(params.name, params.arguments)
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=result.text)],
            is_error=result.is_error,
        )


def serve_stdio(session_dir: Path) -> None:
    """Run the per-session MCP stdio server until stdin closes."""

    async def _run() -> None:
        host = SessionToolHost.from_session_dir(session_dir)
        server = Server(
            _MCP_SERVER_NAME,
            on_list_tools=host.handle_list_tools,
            on_call_tool=host.handle_call_tool,
        )
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    asyncio.run(_run())
