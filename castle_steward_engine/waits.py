"""Typed Input -> Output human wait models and reply validation (stdlib + pydantic only)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, TypeIs, assert_never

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
_WAIT_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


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


_CommitId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}([0-9a-f]{24})?$")]


class CommitDiff(BaseModel):
    """Git commit-range comparison between `base` and `head`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["commit_diff"] = "commit_diff"
    repo: _NonBlankPath = Field(description="Absolute path to the Git checkout.")
    base: NonBlankStr
    head: NonBlankStr
    base_parents: tuple[_CommitId, _CommitId] | None = Field(
        default=None,
        description="Reviewed and upstream commits to recreate a temporary comparison base.",
    )
    review_base: NonBlankStr | None = Field(
        default=None,
        description="Original full review base for sharing file marks as the PR base moves.",
    )
    merge_base: bool = Field(
        default=False,
        description=(
            "If true, diff `head` from where it branched off `base` "
            "(PR-style, ignoring newer commits on `base`)."
        ),
    )
    label: NonBlankStr | None = None

    @model_validator(mode="after")
    def _validate_review_base(self) -> CommitDiff:
        if self.review_base is not None and not self.merge_base:
            raise ValueError("review_base requires a merge-base comparison")
        return self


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


type WaitLink = Annotated[Link | Artifact, Field(discriminator="type")]


def _read_links(value: Any, info: ValidationInfo) -> Any:
    # Older waits and node summaries also stored review targets in their links.
    if info.context and info.context.get("stored") and isinstance(value, list):
        return [
            item
            for item in value
            if not isinstance(item, dict)
            or item.get("type") not in ("file", "commit_diff", "working_tree_diff", "patch")
        ]
    return value


WaitLinks = Annotated[tuple[WaitLink, ...], BeforeValidator(_read_links)]
type CodeDiff = Annotated[CommitDiff | WorkingTreeDiff | PatchFile, Field(discriminator="type")]
type HtmlTarget = Annotated[File | Link, Field(discriminator="type")]


# --- Choice & review supporting types ---


class NotePolicy(StrEnum):
    """Whether a choice option forbids, allows, or requires a free-text note."""

    NONE = "none"
    OPTIONAL = "optional"
    REQUIRED = "required"


class Option(BaseModel):
    """Single selectable option within a `Question`."""

    model_config = _WAIT_MODEL_CONFIG

    id: NonBlankStr = Field(description="Short stable identifier returned when selected.")
    label: NonBlankStr = Field(description="Human-readable option label shown in the UI.")
    pros: tuple[NonBlankStr, ...] = Field(
        default=(), description="Concise benefits, one per bullet."
    )
    cons: tuple[NonBlankStr, ...] = Field(
        default=(), description="Concise drawbacks, one per bullet."
    )
    note: NotePolicy = Field(
        default=NotePolicy.OPTIONAL,
        description="Whether the human can attach a free-text note when choosing this option.",
    )
    confirm: NonBlankStr | None = Field(
        default=None, description="Markdown warning the human must confirm before submitting."
    )


class Recommendation(BaseModel):
    model_config = _WAIT_MODEL_CONFIG

    option_id: NonBlankStr = Field(description="ID of the recommended option.")
    rationale: NonBlankStr = Field(description="Brief reason to prefer this option.")


def _duplicates(values: Iterable[str], *, key: Callable[[str], str] | None = None) -> list[str]:
    seen: dict[str, str] = {}
    dups: dict[str, str] = {}
    for value in values:
        k = value if key is None else key(value)
        if k in seen:
            dups.setdefault(k, seen[k])
        else:
            seen[k] = value
    return list(dups.values())


class Question(BaseModel):
    """One question in a `QuestionsWait` (choice when `options` is non-empty, else free text)."""

    model_config = _WAIT_MODEL_CONFIG

    prompt: NonBlankStr = Field(description="Concise question shown directly to the human.")
    context: NonBlankStr | None = Field(
        default=None,
        description="Optional background for this question in Markdown.",
    )
    recommendation: Recommendation | None = Field(
        default=None,
        description="Required with pros and cons per option for multi-option decisions.",
    )
    options: tuple[Option, ...] = Field(
        default=(),
        description=(
            "Selectable options whenever the answer is a pick between alternatives "
            "(present genuine alternatives fairly, without strawman options); leave empty "
            "for a free-text question."
        ),
    )
    allow_other: StrictBool = Field(
        default=True,
        description=(
            "When options are provided, whether the human may answer in free text instead of "
            "picking an option."
        ),
    )

    @model_validator(mode="after")
    def _validate_options(self) -> Question:
        if self.recommendation and not any(
            opt.id == self.recommendation.option_id for opt in self.options
        ):
            raise ValueError("recommendation.option_id must reference an option in this question")
        if not self.options:
            if not self.allow_other:
                raise ValueError("allow_other=False requires at least one option")
            return self
        if dup_ids := _duplicates(opt.id for opt in self.options):
            raise ValueError(f"Duplicate option id(s): {', '.join(dup_ids)}")
        if dup_labels := _duplicates((opt.label for opt in self.options), key=str.casefold):
            raise ValueError(f"Duplicate option label(s): {', '.join(dup_labels)}")
        if self.allow_other and any(opt.label.casefold() == "other" for opt in self.options):
            raise ValueError(
                'Do not include an "Other" option when allow_other=True; '
                "the UI already provides one"
            )
        return self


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


# --- Shared wait presentation types ---


WaitTone = Literal["ready", "input", "warning", "blocked"]
WaitStatTone = Literal["neutral", "ok", "info", "warning", "blocked"]


class DetailSection(BaseModel):
    """Collapsible Markdown section."""

    model_config = _WAIT_MODEL_CONFIG

    label: NonBlankStr
    body: NonBlankStr


class WaitBadge(BaseModel):
    """Primary status flag and semantic color tone for a human wait."""

    model_config = _WAIT_MODEL_CONFIG

    label: NonBlankStr
    tone: WaitTone


class WaitStat(BaseModel):
    """Compact status counter shown beside the primary wait badge."""

    model_config = _WAIT_MODEL_CONFIG

    label: NonBlankStr
    tone: WaitStatTone = "neutral"


# --- Concrete human wait inputs (shared header + exact per-type input) ---


class _WaitBase(BaseModel):
    """Shared display fields common to every human wait."""

    model_config = _WAIT_MODEL_CONFIG

    # Whether agent-authored waits of this type require fresh-eyes gatekeeper review before display.
    review_before_human: ClassVar[bool] = False

    context: NonBlankStr | None = Field(
        default=None,
        description="Optional shared background details, tradeoffs, or code snippets in Markdown.",
    )
    links: WaitLinks = ()
    is_escalation: bool = False
    version: NonBlankStr | None = None
    badge: WaitBadge | None = None
    subject: Link | None = None
    stats: tuple[WaitStat, ...] = ()
    meta: tuple[NonBlankStr, ...] = ()
    details: tuple[DetailSection, ...] = ()


class _ReviewWaitBase(_WaitBase):
    """Shared prompt field for structured code and HTML review waits."""

    question: NonBlankStr = Field(
        description=(
            "Short prompt shown at the top of the review request. "
            "Put background details, tradeoffs, and code snippets in `context`."
        )
    )


class QuestionsWait(_WaitBase):
    """Ask the human a question, answer one they asked (put your answer in `context`, then ask
    the confirmation or follow-up in `questions`), get confirmation, or get a decision.

    Use structured `options` when choosing between alternatives.
    """

    review_before_human: ClassVar[bool] = True

    type: Literal["questions"] = "questions"
    diff: CommitDiff | None = None
    alternate_diff: CommitDiff | None = None
    questions: tuple[Question, ...] = Field(
        min_length=1,
        description=(
            "One or more focused questions or confirmation prompts for the human; "
            "raise substantive tradeoffs one at a time rather than bundling them."
        ),
    )

    @model_validator(mode="after")
    def _validate_alternate_diff(self) -> QuestionsWait:
        if self.alternate_diff is not None and self.diff is None:
            raise ValueError("QuestionsWait alternate_diff requires a primary diff")
        return self


class CodeReviewWait(_ReviewWaitBase):
    """Ask the human to review a Git diff or patch file and return approval plus comments."""

    review_before_human: ClassVar[bool] = False

    type: Literal["code_review"] = "code_review"
    diff: CodeDiff
    alternate_diff: CodeDiff | None = Field(
        default=None,
        description=(
            "Optional second diff target the human may open alongside `diff`; "
            "submitting either review answers the wait and closes the other."
        ),
    )

    @model_validator(mode="after")
    def _validate_alternate_diff(self) -> CodeReviewWait:
        if self.alternate_diff is None:
            return self
        if self.diff.label is None or self.alternate_diff.label is None:
            raise ValueError("CodeReviewWait with alternate_diff requires labels on both diffs")
        if self.diff.label.casefold() == self.alternate_diff.label.casefold():
            raise ValueError("CodeReviewWait diff and alternate_diff labels must be distinct")
        if self.alternate_diff.model_copy(update={"label": None}) == self.diff.model_copy(
            update={"label": None}
        ):
            raise ValueError("CodeReviewWait alternate_diff must differ from diff")
        return self


class HtmlReviewWait(_ReviewWaitBase):
    """Ask the human to review a rendered local HTML file or a web page and return approval plus
    comments. Local reviews serve the entire directory tree containing the HTML file,
    including sibling assets.

    Ensure the HTML page and any referenced local images exist under that directory tree with valid
    relative paths, show what the human needs to judge the change (e.g., before/after and
    desktop/mobile views for responsive UI changes), and state concisely what changed and what to
    evaluate.

    For UI reviews, render the UI as HTML so the human can comment on individual elements.
    Screenshots may supplement the rendered UI.
    """

    review_before_human: ClassVar[bool] = True

    type: Literal["html_review"] = "html_review"
    page: HtmlTarget


type Wait = Annotated[
    QuestionsWait | CodeReviewWait | HtmlReviewWait,
    Field(discriminator="type"),
]
_WAIT_TYPES = (QuestionsWait, CodeReviewWait, HtmlReviewWait)
_CODE_DIFF_TYPES = (CommitDiff, WorkingTreeDiff, PatchFile)
_WAIT_ADAPTER: TypeAdapter[Wait] = TypeAdapter(Wait)


# --- Concrete human reply outputs ---


class Answer(BaseModel):
    """Human answer to one `Question` (selected option id and/or free-text reply or note)."""

    model_config = _WAIT_MODEL_CONFIG

    choice: NonBlankStr | None = None
    text: NonBlankStr | None = None

    @model_validator(mode="after")
    def _require_choice_or_text(self) -> Answer:
        if self.choice is None and self.text is None:
            raise ValueError("Answer must provide choice, text, or both")
        return self


def _validate_question_answer(idx: int, question: Question, answer: Answer) -> None:
    if not question.options:
        if answer.choice is not None:
            raise ValueError(f"Question {idx} does not accept a choice")
        return

    if answer.choice is None:
        if not question.allow_other:
            raise ValueError(f"Question {idx} requires selecting one of the declared options")
        return

    opt = next((o for o in question.options if o.id == answer.choice), None)
    if opt is None:
        valid = ", ".join(o.id for o in question.options)
        raise ValueError(
            f"Question {idx}: unknown choice {answer.choice!r}; valid options: {valid}"
        )
    if opt.note is NotePolicy.NONE and answer.text is not None:
        raise ValueError(f"Question {idx}: choice {answer.choice!r} does not accept a note")
    if opt.note is NotePolicy.REQUIRED and answer.text is None:
        raise ValueError(f"Question {idx}: choice {answer.choice!r} requires a note")


class QuestionsReply(BaseModel):
    """Human reply to a `QuestionsWait`."""

    model_config = _WAIT_MODEL_CONFIG

    type: Literal["questions"] = "questions"
    answers: tuple[Answer, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_against_questions(self, info: ValidationInfo) -> QuestionsReply:
        if not isinstance(info.context, Mapping):
            return self
        questions = info.context.get("questions")
        if questions is None:
            return self
        if not isinstance(questions, tuple) or not all(isinstance(q, Question) for q in questions):
            raise TypeError(
                f"Validation context 'questions' must be tuple[Question, ...], got {questions!r}"
            )
        if len(self.answers) != len(questions):
            raise ValueError(f"Expected {len(questions)} answer(s), got {len(self.answers)}")
        for idx, (question, answer) in enumerate(zip(questions, self.answers, strict=True), 1):
            _validate_question_answer(idx, question, answer)
        return self


class _ReviewReplyBase(BaseModel):
    """Shared approval and feedback fields for structured code and HTML review replies."""

    model_config = _WAIT_MODEL_CONFIG

    approved: StrictBool
    summary: NonBlankStr | None = None
    comments: tuple[Any, ...] = ()

    @model_validator(mode="after")
    def _require_feedback_when_unapproved(self) -> Self:
        if not self.approved and self.summary is None and not self.comments:
            raise ValueError("Unapproved review requires a summary or at least one comment")
        return self


class CodeReviewReply(_ReviewReplyBase):
    """Human reply to a `CodeReviewWait`."""

    type: Literal["code_review"] = "code_review"
    comments: tuple[CodeComment, ...] = ()


class HtmlReviewReply(_ReviewReplyBase):
    """Human reply to an `HtmlReviewWait`."""

    type: Literal["html_review"] = "html_review"
    comments: tuple[HtmlComment, ...] = ()


type WaitReply = Annotated[
    QuestionsReply | CodeReviewReply | HtmlReviewReply,
    Field(discriminator="type"),
]


def format_answer(question: Question, answer: Answer) -> str:
    """Format one human answer against its question options."""
    if answer.choice is not None:
        label = next((o.label for o in question.options if o.id == answer.choice), answer.choice)
        return f"{label}\nNote: {answer.text}" if answer.text is not None else label
    assert answer.text is not None
    return f"Other: {answer.text}" if question.options else answer.text


def is_wait(value: Any) -> TypeIs[Wait]:
    """Return True iff `value` is an exact instance of a supported `Wait` variant."""
    return type(value) in _WAIT_TYPES


def is_code_diff(value: Any) -> TypeIs[CodeDiff]:
    """Return True iff `value` is an exact instance of a supported `CodeDiff` variant."""
    return type(value) in _CODE_DIFF_TYPES


def parse_wait(raw_json: str) -> Wait:
    """Validate and deserialize a stored JSON-encoded `Wait` payload (ignoring unknown fields)."""
    return _WAIT_ADAPTER.validate_json(raw_json, extra="ignore", context={"stored": True})


def validate_wait_reply(wait: Wait, value: Any, *, tolerant: bool = False) -> WaitReply:
    """Validate raw reply `value` against the concrete reply type for `wait`."""
    extra: Literal["ignore", "forbid"] = "ignore" if tolerant else "forbid"
    match wait:
        case QuestionsWait():
            return QuestionsReply.model_validate(
                value, context={"questions": wait.questions}, extra=extra
            )
        case CodeReviewWait():
            return CodeReviewReply.model_validate(value, extra=extra)
        case HtmlReviewWait():
            return HtmlReviewReply.model_validate(value, extra=extra)
        case _:
            assert_never(wait)


__all__ = [
    "Answer",
    "Artifact",
    "CodeComment",
    "CodeDiff",
    "CodeReviewReply",
    "CodeReviewWait",
    "CommitDiff",
    "DetailSection",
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
    "Question",
    "QuestionsReply",
    "QuestionsWait",
    "Recommendation",
    "Wait",
    "WaitBadge",
    "WaitLink",
    "WaitLinks",
    "WaitReply",
    "WaitStat",
    "WaitStatTone",
    "WaitTone",
    "WorkingTreeDiff",
    "format_answer",
    "is_code_diff",
    "parse_wait",
]
