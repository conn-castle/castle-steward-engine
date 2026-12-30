"""Formatting helpers shared by waits, summaries, and prompts."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import AnyHttpUrl, ValidationError

from castle_steward_engine import waits


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if abs(count) == 1 else 's'}"


def bullets(items: Iterable[str]) -> str:
    """Format a Markdown bullet list, indenting continuation lines under their bullet."""
    return "\n".join("- " + "\n  ".join(item.splitlines()) for item in items)


def failed_admin_merge(reasons: Sequence[str], next_step: str) -> str:
    """Explain why an admin merge failed, what became of the confirmation, and what comes next."""
    cause, *details = reasons
    confirmation = f"Your confirmation covered only that attempt and won't be reused. {next_step}"
    return "\n\n".join(filter(None, (cause, bullets(details), confirmation)))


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
