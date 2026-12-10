"""Typed Input -> Output human wait models and reply validation (stdlib + pydantic only)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, TypeIs, assert_never

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    TypeAdapter,
    ValidationInfo,
    model_validator,
)

NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _validate_absolute_path(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        raise ValueError("Path must not be empty or blank")
    if isinstance(value, (str, Path)) and not Path(value).is_absolute():
        raise ValueError(f"Path must be absolute: {value}")
    return value


_NonBlankPath = Annotated[Path, BeforeValidator(_validate_absolute_path)]
_WAIT_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    frozen=True,
    revalidate_instances="always",
    json_schema_serialization_defaults_required=True,
)


# --- Shared references & review targets ---


class Link(BaseModel):
    """Web or loopback URL reference."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["link"] = "link"
    url: AnyHttpUrl
    label: NonBlankStr | None = None


class File(BaseModel):
    """Local file reference."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["file"] = "file"
    path: _NonBlankPath = Field(description="Absolute path to the file.")
    label: NonBlankStr | None = None


def is_safe_artifact_name(name: str) -> bool:
    """Return True iff `name` is a single plain filename without path separators or NUL bytes."""
    return (
        bool(name)
        and "\x00" not in name
        and "/" not in name
        and "\\" not in name
        and name not in (".", "..")
        and Path(name).name == name
    )


class Artifact(BaseModel):
    """Job-scoped artifact file stored under the job's artifacts directory."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["artifact"] = "artifact"
    name: NonBlankStr = Field(description="Plain filename within the job's artifacts directory.")
    label: NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_filename(self) -> Artifact:
        if not is_safe_artifact_name(self.name):
            raise ValueError(f"Artifact name must be a plain filename, got {self.name!r}")
        return self


class CommitDiff(BaseModel):
    """Git commit-range comparison between `base` and `head`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["commit_diff"] = "commit_diff"
    repo: _NonBlankPath = Field(description="Absolute path to the Git checkout.")
    base: NonBlankStr
    head: NonBlankStr
    merge_base: bool = Field(
        default=False,
        description=(
            "If true, diff `head` from where it branched off `base` "
            "(PR-style, ignoring newer commits on `base`)."
        ),
    )
    label: NonBlankStr | None = None


class WorkingTreeDiff(BaseModel):
    """Uncommitted working-tree changes in a Git checkout compared against `base`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["working_tree_diff"] = "working_tree_diff"
    repo: _NonBlankPath = Field(description="Absolute path to the Git checkout.")
    base: NonBlankStr = "HEAD"
    label: NonBlankStr | None = None


class PatchFile(BaseModel):
    """Standalone unified diff or Git patch file."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["patch"] = "patch"
    path: _NonBlankPath = Field(description="Absolute path to the patch file.")
    label: NonBlankStr | None = None


type Reference = Annotated[
    Link | File | Artifact | CommitDiff | WorkingTreeDiff | PatchFile,
    Field(discriminator="type"),
]
type CodeDiff = Annotated[CommitDiff | WorkingTreeDiff | PatchFile, Field(discriminator="type")]
type HtmlTarget = Annotated[File | Link, Field(discriminator="type")]


# --- Choice & review supporting types ---


class NotePolicy(StrEnum):
    """Whether a choice option forbids, allows, or requires a free-text note."""

    NONE = "none"
    OPTIONAL = "optional"
    REQUIRED = "required"


class Option(BaseModel):
    """Single selectable option within a `ChoiceWait`."""

    model_config = _WAIT_MODEL_CONFIG

    id: NonBlankStr
    label: NonBlankStr
    note: NotePolicy = Field(
        default=NotePolicy.NONE,
        description="Whether the human can attach a free-text note when choosing this option.",
    )


class DiffSide(StrEnum):
    """Side of a unified diff targeted by an inline code review comment."""

    OLD = "old"
    NEW = "new"


class CodeComment(BaseModel):
    """Single code review comment: general (`path=None`), file-level, or inline."""

    model_config = _WAIT_MODEL_CONFIG

    body: NonBlankStr
    path: NonBlankStr | None = None
    side: DiffSide | None = None
    start_line: StrictInt | None = Field(default=None, ge=1)
    end_line: StrictInt | None = Field(default=None, ge=1)
    selected_text: NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_anchor(self) -> CodeComment:
        if self.path is None:
            if (
                self.side is not None
                or self.start_line is not None
                or self.end_line is not None
                or self.selected_text is not None
            ):
                raise ValueError(
                    "General comment (path=None) cannot set side, line numbers, or selected_text"
                )
            return self
        if self.end_line is not None:
            if self.start_line is None:
                raise ValueError("end_line requires start_line")
            if self.end_line < self.start_line:
                raise ValueError(
                    f"end_line ({self.end_line}) must be >= start_line ({self.start_line})"
                )
        if (self.side is None) != (self.start_line is None):
            raise ValueError("Inline comments require both side and start_line")
        if self.selected_text is not None and self.start_line is None:
            raise ValueError("selected_text requires an inline comment with start_line and side")
        return self


class HtmlComment(BaseModel):
    """Single review comment on a rendered HTML file or web page."""

    model_config = _WAIT_MODEL_CONFIG

    body: NonBlankStr
    page_url: AnyHttpUrl | None = None
    selector: NonBlankStr | None = None
    iframe_path: tuple[NonBlankStr, ...] = ()
    selected_text: NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_iframe_path(self) -> HtmlComment:
        if self.iframe_path and self.selector is None and self.selected_text is None:
            raise ValueError("iframe_path requires selector or selected_text")
        return self


# --- Concrete human wait inputs (shared header + exact per-type input) ---


class _WaitBase(BaseModel):
    """Shared display header common to every human wait."""

    model_config = _WAIT_MODEL_CONFIG

    question: NonBlankStr = Field(
        description=(
            "Short question or headline shown at the top of the prompt. "
            "Put background details, tradeoffs, and code snippets in `context`."
        )
    )
    context: NonBlankStr | None = Field(
        default=None,
        description="Optional Markdown background details, tradeoffs, or code snippets.",
    )
    links: tuple[Reference, ...] = Field(
        default=(),
        description="Optional URLs, local files, or Git diffs relevant to the ask.",
    )
    is_escalation: bool = False
    version: NonBlankStr | None = None


class TextWait(_WaitBase):
    """Wait expecting a free-form `TextReply`."""

    type: Literal["text"] = "text"


class ChoiceWait(_WaitBase):
    """Wait expecting a `ChoiceReply` selecting one declared option."""

    type: Literal["choice"] = "choice"
    options: tuple[Option, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_option_ids(self) -> ChoiceWait:
        seen: set[str] = set()
        dups: list[str] = []
        for opt in self.options:
            if opt.id in seen and opt.id not in dups:
                dups.append(opt.id)
            seen.add(opt.id)
        if dups:
            raise ValueError(f"Duplicate option id(s): {', '.join(dups)}")
        return self


class CodeReviewWait(_WaitBase):
    """Wait expecting a structured `CodeReviewReply` for a Git diff or patch file."""

    type: Literal["code_review"] = "code_review"
    diff: CodeDiff


class HtmlReviewWait(_WaitBase):
    """Wait expecting a structured `HtmlReviewReply` for a local HTML file or URL."""

    type: Literal["html_review"] = "html_review"
    page: HtmlTarget


type Wait = Annotated[
    TextWait | ChoiceWait | CodeReviewWait | HtmlReviewWait,
    Field(discriminator="type"),
]
_WAIT_TYPES = (TextWait, ChoiceWait, CodeReviewWait, HtmlReviewWait)
_CODE_DIFF_TYPES = (CommitDiff, WorkingTreeDiff, PatchFile)
_WAIT_ADAPTER: TypeAdapter[Wait] = TypeAdapter(Wait)


# --- Concrete human reply outputs ---


class TextReply(BaseModel):
    """Human reply to a `TextWait`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["text"] = "text"
    text: NonBlankStr


class ChoiceReply(BaseModel):
    """Human reply to a `ChoiceWait`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["choice"] = "choice"
    choice: NonBlankStr
    note: NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_against_options(self, info: ValidationInfo) -> ChoiceReply:
        if not isinstance(info.context, Mapping):
            return self
        options = info.context.get("options")
        if options is None:
            return self
        if not isinstance(options, tuple) or not all(isinstance(o, Option) for o in options):
            raise TypeError(
                f"Validation context 'options' must be tuple[Option, ...], got {options!r}"
            )
        by_id = {opt.id: opt for opt in options}
        opt = by_id.get(self.choice)
        if opt is None:
            valid = ", ".join(o.id for o in options)
            raise ValueError(f"Unknown choice {self.choice!r}; valid options: {valid}")
        if opt.note is NotePolicy.NONE and self.note is not None:
            raise ValueError(f"Choice {self.choice!r} does not accept a note")
        if opt.note is NotePolicy.REQUIRED and self.note is None:
            raise ValueError(f"Choice {self.choice!r} requires a note")
        return self


class CodeReviewReply(BaseModel):
    """Human reply to a `CodeReviewWait`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["code_review"] = "code_review"
    approved: StrictBool
    summary: NonBlankStr | None = None
    comments: tuple[CodeComment, ...] = ()

    @model_validator(mode="after")
    def _require_feedback_when_unapproved(self) -> CodeReviewReply:
        if not self.approved and self.summary is None and not self.comments:
            raise ValueError("Unapproved code review requires a summary or at least one comment")
        return self


class HtmlReviewReply(BaseModel):
    """Human reply to an `HtmlReviewWait`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["html_review"] = "html_review"
    approved: StrictBool
    summary: NonBlankStr | None = None
    comments: tuple[HtmlComment, ...] = ()

    @model_validator(mode="after")
    def _require_feedback_when_unapproved(self) -> HtmlReviewReply:
        if not self.approved and self.summary is None and not self.comments:
            raise ValueError("Unapproved HTML review requires a summary or at least one comment")
        return self


type WaitReply = Annotated[
    TextReply | ChoiceReply | CodeReviewReply | HtmlReviewReply,
    Field(discriminator="type"),
]


def is_wait(value: Any) -> TypeIs[Wait]:
    """Return True iff `value` is an exact instance of a supported `Wait` variant."""
    return type(value) in _WAIT_TYPES


def is_code_diff(value: Any) -> TypeIs[CodeDiff]:
    """Return True iff `value` is an exact instance of a supported `CodeDiff` variant."""
    return type(value) in _CODE_DIFF_TYPES


def parse_wait(raw_json: str) -> Wait:
    """Validate and deserialize a JSON-encoded `Wait` payload."""
    return _WAIT_ADAPTER.validate_json(raw_json)


def validate_wait_reply(wait: Wait, value: Any) -> WaitReply:
    """Validate raw reply `value` against the concrete reply type for `wait`."""
    match wait:
        case TextWait():
            return TextReply.model_validate(value)
        case ChoiceWait():
            return ChoiceReply.model_validate(value, context={"options": wait.options})
        case CodeReviewWait():
            return CodeReviewReply.model_validate(value)
        case HtmlReviewWait():
            return HtmlReviewReply.model_validate(value)
        case _:
            assert_never(wait)


__all__ = [
    "Artifact",
    "ChoiceReply",
    "ChoiceWait",
    "CodeComment",
    "CodeDiff",
    "CodeReviewReply",
    "CodeReviewWait",
    "CommitDiff",
    "DiffSide",
    "File",
    "HtmlComment",
    "HtmlReviewReply",
    "HtmlReviewWait",
    "HtmlTarget",
    "Link",
    "NonBlankStr",
    "NotePolicy",
    "Option",
    "PatchFile",
    "Reference",
    "TextReply",
    "TextWait",
    "Wait",
    "WaitReply",
    "WorkingTreeDiff",
    "is_code_diff",
    "parse_wait",
]
