"""Formatting helpers shared by waits, summaries, and prompts."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic import AnyHttpUrl, ValidationError

from castle_steward_coding.github import MergeResult
from castle_steward_coding.tools import MergeGateDecision
from castle_steward_engine import waits


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if abs(count) == 1 else 's'}"


def bullets(items: Iterable[str]) -> str:
    """Format a Markdown bullet list, indenting continuation lines under their bullet."""
    return "\n".join("- " + "\n  ".join(item.splitlines()) for item in items)


def gate_reason(verdict: MergeGateDecision | None, failed_admin: MergeResult | None) -> str:
    """A gate recommendation cannot renew the human's admin confirmation."""
    if not verdict or (failed_admin and verdict.decision == "merge"):
        return ""
    return f"**Merge gate assessment:** {verdict.reason}" if failed_admin else verdict.reason


def admin_merge_notice(merge: MergeResult | None) -> str:
    if not merge:
        return ""
    return (
        f"{bullets(merge.reasons)}\n\nYour admin confirmation won't be reused. "
        "To retry, review the current PR and confirm **Admin merge** again if offered."
    )


def http_link(url: str | None, label: str) -> waits.Link | None:
    """Return a link to `url`, or `None` unless it is HTTP(S): `Link.url` accepts nothing else."""
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return None
    try:
        parsed = AnyHttpUrl(url)
    except ValidationError:
        return None
    return waits.Link(url=parsed, label=label)


def merge_gate_context(context_ref: str | None) -> waits.Artifact | None:
    if not context_ref:
        return None
    return waits.Artifact(name=Path(context_ref).name, label="Merge gate context")
