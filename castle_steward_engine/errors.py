"""Workflow execution exception hierarchy."""

from __future__ import annotations


class EngineError(RuntimeError):
    """Base error for workflow execution issues."""


class WorkflowVersionMismatchError(EngineError):
    """Raised when a job's recorded workflow version differs from the installed workflow."""


class TurnFailedError(EngineError):
    """Raised when an agent turn terminates with status other than 'completed'."""


class IncompleteWorkError(EngineError):
    """Raised when an agent finishes without calling its expected submission tool after a nudge."""


class UnknownWaitError(EngineError):
    """Raised when replying to a wait ID that is not currently pending."""


class StaleWaitError(EngineError):
    """Raised when a reply's expected version does not match the current pending wait."""
