"""Centralized engine exception hierarchy and stdlib enums (stdlib only)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

FAILURE_KIND_AUTH_REQUIRED = "auth_required"
PROMPT_DELIVERY_NOT_DELIVERED = "not_delivered"


class ErrorKind(StrEnum):
    TURN_FAILED = "turn_failed"
    INCOMPLETE = "incomplete"
    CANCELLED = "cancelled"
    WORKFLOW_ERROR = "workflow_error"


class TurnTerminalStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EngineError(RuntimeError):
    """Base error for workflow execution issues."""


class TransientExternalError(EngineError):
    """An external operation failed in a way that may clear on retry."""

    def __init__(self, message: str, *, retry_after: float = 0.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class TurnFailedError(EngineError):
    """Raised when an agent turn terminates with status other than 'completed'."""

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        al_invocation_id: str | None = None,
        error_kind: ErrorKind | None = None,
        failure_kind: str | None = None,
        prompt_delivery: str | None = None,
        termination_confirmed: bool = False,
        workdir: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.al_invocation_id = al_invocation_id
        self.error_kind = error_kind
        self.failure_kind = failure_kind
        self.prompt_delivery = prompt_delivery
        self.termination_confirmed = termination_confirmed
        self.workdir = workdir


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
        # Set by turn reservation to bind the failure to the turn that could not be continued.
        self.provider: str | None = None
        self.al_invocation_id: str | None = None


class WaitDetachedError(EngineError):
    """Raised when `detach()` terminates local wait subprocesses during shutdown."""


class SupervisorBusyError(EngineError):
    """Raised when another `stew-engine serve` supervisor already holds `supervisor.lock`."""


class EngineDrainingError(EngineError):
    """Raised when job submission is rejected because the daemon is draining for an upgrade."""


class DuplicateDeviceError(EngineError):
    """Raised when adding a remote device whose normalized URL is already registered."""


class InvalidDeviceError(EngineError):
    """Raised when a remote device name or origin URL is invalid."""


class ReviewUnavailableError(EngineError):
    """Raised when a required external review tool or runtime (e.g. Node.js) is unavailable."""


class ReviewRequestError(EngineError):
    """Raised when a review or diff request is invalid for the target job or wait."""


class ReviewLaunchError(EngineError):
    """Raised when launching or coordinating an external review session fails."""
