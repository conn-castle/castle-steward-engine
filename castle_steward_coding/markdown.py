"""Shared pure Markdown and wait/summary/prompt formatting helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import AnyHttpUrl

from castle_steward_coding.github import PrCheck, PrComment
from castle_steward_coding.models import FindingStatus, PrCommentStatus, RepairCause
from castle_steward_engine import DetailSection, waits

SHORT_SHA_LENGTH = 12
SUMMARY_SHA_LENGTH = 7

_REPAIR_CAUSE_PREFIXES: dict[str, str] = {
    "readiness_changed": "PR readiness changed: ",
    "pr_not_ready": "PR not ready: ",
    "pr_comments": "Open PR comments: ",
}


def short_sha(sha: str, *, length: int = SHORT_SHA_LENGTH) -> str:
    """Return a shortened Git commit SHA prefix for human-facing display."""
    return sha[:length]


def plural(count: int, noun: str) -> str:
    """Format an integer count with a regular English singular/plural noun."""
    return f"{count} {noun}{'' if abs(count) == 1 else 's'}"


def http_link(url: str | None, label: str) -> waits.Link | None:
    """Build a `Link` for an HTTP(S) URL, or `None` when empty or non-HTTP."""
    clean = (url or "").strip()
    if not clean.startswith(("http://", "https://")):
        return None
    return waits.Link(url=AnyHttpUrl(clean), label=label)


def merge_gate_context_artifact(context_ref: str | None) -> waits.Artifact | None:
    """Return the merge-gate context `Artifact` reference when present."""
    if not context_ref:
        return None
    return waits.Artifact(name=Path(context_ref).name, label="Merge gate context")


def bullet(item: str) -> str:
    """Format one Markdown bullet item, indenting continuation lines by two spaces."""
    lines = item.splitlines()
    if len(lines) <= 1:
        return f"- {item}"
    return "- " + "\n  ".join(lines)


def bullets(items: Iterable[str]) -> str:
    """Format items as a Markdown bullet list."""
    return "\n".join(bullet(item) for item in items)


def detail_section(
    label: str, lines: Sequence[str], *, count: int | None = None
) -> DetailSection | None:
    """Build a collapsible Markdown section from preformatted lines, or `None` if empty."""
    if not lines:
        return None
    full_label = f"{label} ({count})" if count is not None else label
    return DetailSection(label=full_label, body="\n".join(lines))


def bullet_section(
    label: str, items: Sequence[str], *, count: int | None = None
) -> DetailSection | None:
    """Build a collapsible Markdown bullet-list section, or `None` if `items` is empty."""
    if not items:
        return None
    return detail_section(label, [bullet(item) for item in items], count=count)


def format_code_list(names: Sequence[str], *, limit: int = 3) -> str:
    """Format up to `limit` backticked names as an English list (`a`, `b`, and `c`)."""
    shown = [f"`{name}`" for name in names[:limit]]
    if len(names) > limit:
        shown.append(f"{len(names) - limit} more")
    if len(shown) == 1:
        return shown[0]
    if len(shown) == 2:
        return f"{shown[0]} and {shown[1]}"
    return ", ".join(shown[:-1]) + f", and {shown[-1]}"


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as plain English (`1 hour`, `5 minutes`, `30 seconds`)."""
    total = round(seconds)
    if total <= 0:
        return f"{seconds:g}s"
    if total % 3600 == 0:
        return plural(total // 3600, "hour")
    if total % 60 == 0:
        return plural(total // 60, "minute")
    return plural(total, "second")


def format_check(check: PrCheck) -> str:
    """Format one PR check entry (without leading bullet)."""
    return f"`{check.name}` — {check.detail or check.status}" + (
        "" if check.required else " (optional)"
    )


def format_commit_bullets(commits: Sequence[tuple[str, str]], *, total: int) -> list[str]:
    """Format commit `(sha, subject)` bullets with an optional overflow line."""
    lines = [bullet(f"`{sha}` — {subject}") for sha, subject in commits]
    if total > len(commits):
        lines.append(bullet(f"… and {total - len(commits)} more"))
    return lines


def format_repair_cause(cause: RepairCause) -> str:
    """Format a structured `RepairCause` as a concise plain-English line."""
    return f"{_REPAIR_CAUSE_PREFIXES.get(cause.kind, '')}{'; '.join(cause.details)}"


def _disposition_suffix(disposition: str | None, reason: str | None) -> str:
    if disposition is None:
        return ""
    return f" — {disposition}" + (f": {reason}" if reason else "")


def format_finding_detail(item: FindingStatus) -> str:
    """Format a code-review finding for wait detail lists (without leading bullet)."""
    return f"**`{item.id}`** {item.text}{_disposition_suffix(item.disposition, item.reason)}"


def format_finding_prompt_line(item: FindingStatus) -> str:
    """Format a code-review finding for agent prompt and merge-context templates."""
    return f"  * [{item.id}] {item.text}{_disposition_suffix(item.disposition, item.reason)}"


def format_pr_comment_status(item: PrCommentStatus) -> str:
    """Format a disposed PR comment for wait detail lists (without leading bullet)."""
    loc = f", `{item.comment.location}`" if item.comment.location else ""
    suffix = f" — {item.reason}" if item.reason is not None else ""
    return f"**{item.comment.id}** ({item.comment.author}{loc}){suffix}"


def format_open_pr_comment(comment: PrComment) -> str:
    """Format an open PR comment for wait detail lists (without leading bullet)."""
    loc = f", `{comment.location}`" if comment.location else ""
    url = comment.url.strip()
    label = f"[{comment.id}]({url})" if url else f"**{comment.id}**"
    return f"{label} ({comment.author}{loc})"
