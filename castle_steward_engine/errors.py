"""Centralized engine exception hierarchy (stdlib only)."""

from __future__ import annotations


class EngineError(RuntimeError):
    """Base error for workflow execution issues."""


class TurnFailedError(EngineError):
    """Raised when an agent turn terminates with status other than 'completed'."""


class IncompleteWorkError(EngineError):
    """Raised when an agent finishes without calling its expected submission tool after a nudge."""


class UnknownWaitError(EngineError):
    """Raised when replying to a wait ID that is not currently pending."""


class StaleWaitError(EngineError):
    """Raised when a reply's expected version does not match the current pending wait."""


class JobBusyError(EngineError):
    """Raised when another runner already holds the exclusive lock for a job."""


class JobNotFoundError(EngineError):
    """Raised when a job ID does not exist in the store."""


class JobStateError(EngineError):
    """Raised when an operation is invalid for the job's current lifecycle state."""


class SchemaVersionError(EngineError):
    """Raised when an engine DB has an unknown or newer Alembic schema revision."""


class WorkflowNotFoundError(EngineError):
    """Raised when a requested workflow entry point is not installed."""


class AgentLayerError(EngineError):
    """Raised when an `al dispatch` subprocess fails."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class NoProviderConversationError(AgentLayerError):
    """Raised when `reserve_continue` fails because no provider conversation exists."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
        provider_acceptance_unknown: bool = False,
    ) -> None:
        super().__init__(message, returncode=returncode, stdout=stdout, stderr=stderr)
        self.provider_acceptance_unknown = provider_acceptance_unknown


class WaitDetachedError(EngineError):
    """Raised when `detach()` terminates local wait subprocesses during shutdown."""


class ReleaseError(EngineError):
    """Base error for immutable release build, lookup, GC, or invocation failures."""


class ReleaseNotFoundError(ReleaseError):
    """Raised when a requested release directory or manifest does not exist."""


class ReleaseCommandError(ReleaseError):
    """Raised when a pinned release subprocess returns an error or malformed output."""

    def __init__(self, message: str, *, error_type: str | None = None) -> None:
        super().__init__(message)
        self.error_type = error_type
