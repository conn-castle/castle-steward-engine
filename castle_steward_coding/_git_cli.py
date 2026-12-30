"""Shared subprocess handling for Git and GitHub CLI commands."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Literal

from castle_steward_engine import EngineError, TransientExternalError, retry

COMMAND_TIMEOUT_SECONDS = 60.0
_REPO_LOCAL_GIT_ENV = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_PREFIX",
        "GIT_SUPER_PREFIX",
        "GIT_QUARANTINE_PATH",
    }
)
_HTTP_STATUS = re.compile(
    r"(?:\bHTTP(?:/[\d.]+)?[ :]+|\breturned error: |\bstatus code: )([45]\d\d)\b",
    re.IGNORECASE,
)
_GRAPHQL_PREFIX = re.compile(r"\b(?:GraphQL|gh): ", re.IGNORECASE)
_GRAPHQL_INTERNAL_ERROR = re.compile(
    r"Something went wrong while executing your query(?:\.| on )", re.IGNORECASE
)
_NETWORK_ERROR = re.compile(
    r"\b(?:could not resolve (?:host(?:name)?|proxy)|no such host|"
    r"temporary failure in name resolution|"
    r"failed to connect|couldn't connect to server|connection (?:reset|refused|timed out|closed)|"
    r"connection to [^\n]* timed out|network is unreachable|no route to host|"
    r"i/o timeout|operation timed out|context deadline exceeded|tls handshake timeout|"
    r"tls connection was non-properly terminated|tls: bad record mac|"
    r"unexpected disconnect|remote end hung up unexpectedly|early EOF|unexpected EOF|"
    r"broken pipe|curl (?:5|6|7|18|28|52|55|56|92)\b|"
    r"http/2 stream .* was not closed cleanly)\b",
    re.IGNORECASE,
)


class GitError(EngineError):
    """Raised when a `git` CLI operation fails unexpectedly."""


class TransientGitError(GitError, TransientExternalError):
    """A temporary failure contacting a Git remote."""


class GitHubError(RuntimeError):
    """Raised when a `gh` CLI or GitHub API operation fails unexpectedly."""


class TransientGitHubError(GitHubError, TransientExternalError):
    """A temporary failure contacting GitHub."""


def _transient_graphql_message(message: str) -> bool:
    return _GRAPHQL_INTERNAL_ERROR.match(message) is not None or retry.is_rate_limit(message)


def _transient_graphql_error(error: object) -> bool:
    match error:
        case {"type": str(code)} | {"extensions": {"code": str(code)}}:
            return code in ("INTERNAL", "INTERNAL_SERVER_ERROR", "RATE_LIMITED")
        case {"message": str(message)}:
            return _transient_graphql_message(message)
        case _:
            return False


def _graphql_retry(stdout: str) -> bool | None:
    """Inspect errors across gh api graphql --slurp pages, if present."""
    try:
        pages = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    found = False
    for page in pages if isinstance(pages, list) else [pages]:
        if isinstance(page, dict) and (errors := page.get("errors")):
            if not isinstance(errors, list) or not all(map(_transient_graphql_error, errors)):
                return False
            found = True
    return True if found else None


def _is_transient_cli_failure(detail: str, graphql_stdout: str = "") -> bool:
    # Git and gh report transport failures in their diagnostics, including HTTP status codes.
    if match := _HTTP_STATUS.search(detail):
        return retry.is_transient_http(int(match[1]), rate_limited=retry.is_rate_limit(detail))
    if graphql_stdout and (decision := _graphql_retry(graphql_stdout)) is not None:
        return decision
    # gh pr joins errors with commas. gh api prints one per line. The timeout
    # explanation contains a comma, so split only after a completed message or path.
    if prefix := _GRAPHQL_PREFIX.search(detail):
        messages = re.split(r"(?<=[.)]), |\n", detail[prefix.end() :])
        if any(_GRAPHQL_INTERNAL_ERROR.match(m) for m in messages):
            return all(map(_transient_graphql_message, messages))
    return (
        retry.is_rate_limit(detail)
        or detail.lower().endswith((": eof", "\neof"))
        or detail.lower() == "eof"
        or _NETWORK_ERROR.search(detail) is not None
    )


def cli_label(program: Literal["git", "gh"], *args: str) -> str:
    """Return a concise operation label without remote arguments or request bodies."""
    count = 2 if program == "gh" and args[:1] != ("api",) else 1
    return " ".join((program, *args[:count]))


def run_once(
    checkout: Path,
    program: Literal["git", "gh"],
    *args: str,
    check: bool = True,
    external: bool = True,
) -> subprocess.CompletedProcess[str]:
    # Keep remote arguments and request bodies out of operation labels.
    label = cli_label(program, *args)
    failure: type[RuntimeError]
    temporary: type[TransientExternalError]
    if program == "git":
        command = ["git", "-C", str(checkout), *args]
        failure, temporary = GitError, TransientGitError
    else:
        command = ["gh", *args]
        failure, temporary = GitHubError, TransientGitHubError
    timeout = (
        retry.remaining_seconds(COMMAND_TIMEOUT_SECONDS) if external else COMMAND_TIMEOUT_SECONDS
    )
    env = {k: v for k, v in os.environ.items() if k not in _REPO_LOCAL_GIT_ENV}
    if program == "git" and args[:1] == ("rev-parse",):
        # Older Git ignores GIT_NO_LAZY_FETCH. Block transport there too.
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    try:
        proc = subprocess.run(
            command,
            cwd=str(checkout) if program == "gh" else None,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise failure(f"{program} executable or working directory missing for {label}") from exc
    except subprocess.TimeoutExpired as exc:
        error = temporary if external else failure
        raise error(f"{label} timed out in {checkout} after {timeout:g}s") from exc
    if proc.returncode:
        # Other commands can return unrelated JSON on stdout even on failure.
        graphql = program == "gh" and args[:1] == ("api",) and "graphql" in args
        transient = external and _is_transient_cli_failure(
            proc.stderr.strip(), proc.stdout if graphql else ""
        )
        if check or transient:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            error = temporary if transient else failure
            raise error(f"{label} failed in {checkout}: {detail}")
    return proc
