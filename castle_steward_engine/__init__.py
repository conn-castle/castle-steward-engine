"""Public SDK surface (eagerly loads only stdlib + pydantic workflow primitives).

Runtime symbols (`Engine`, `AgentLayer`, `EngineSettings`, exceptions, etc.) are exposed via
PEP 562 `__getattr__` lazy loading so stdio MCP server startup (`stew-engine mcp`) never imports
LangGraph or SQLite when loading workflow definitions.
"""

# `__all__` is derived, so ruff cannot see that the typed imports below are re-exports.
# ruff: noqa: F401

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any

# Opt into LangGraph's built-in strict msgpack auto-allowlist before langgraph is imported.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from castle_steward_engine import sdk
from castle_steward_engine.sdk import *  # noqa: F403

if TYPE_CHECKING:
    from castle_steward_engine.agent_layer import AgentLayer
    from castle_steward_engine.cli import EngineSettings
    from castle_steward_engine.engine import Engine
    from castle_steward_engine.errors import (
        AgentLayerError,
        DuplicateDeviceError,
        EngineDrainingError,
        EngineError,
        IncompleteWorkError,
        JobBusyError,
        JobNotFoundError,
        JobStateError,
        NoProviderConversationError,
        SchemaVersionError,
        StaleWaitError,
        StartRejectedError,
        SupervisorBusyError,
        TransientExternalError,
        TurnFailedError,
        UnknownWaitError,
        WaitDetachedError,
        WorkflowNotFoundError,
    )
    from castle_steward_engine.fsutil import atomic_write_text, hold_flock
    from castle_steward_engine.job_dir import JobDir
    from castle_steward_engine.review_git import merge_review_base
    from castle_steward_engine.serve import ServeSettings
    from castle_steward_engine.stats import JobStats
    from castle_steward_engine.status import (
        ActiveTurnInfo,
        CheckResult,
        CompatibilityIssue,
        JobStatus,
        JobSummary,
        OpenWait,
        PendingWait,
        Phase,
        RunResult,
        StartResult,
    )
    from castle_steward_engine.supervisor import Supervisor

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ActiveTurnInfo": ("castle_steward_engine.status", "ActiveTurnInfo"),
    "AgentLayer": ("castle_steward_engine.agent_layer", "AgentLayer"),
    "AgentLayerError": ("castle_steward_engine.errors", "AgentLayerError"),
    "CheckResult": ("castle_steward_engine.status", "CheckResult"),
    "CompatibilityIssue": ("castle_steward_engine.status", "CompatibilityIssue"),
    "DuplicateDeviceError": ("castle_steward_engine.errors", "DuplicateDeviceError"),
    "Engine": ("castle_steward_engine.engine", "Engine"),
    "EngineDrainingError": ("castle_steward_engine.errors", "EngineDrainingError"),
    "EngineError": ("castle_steward_engine.errors", "EngineError"),
    "EngineSettings": ("castle_steward_engine.cli", "EngineSettings"),
    "IncompleteWorkError": ("castle_steward_engine.errors", "IncompleteWorkError"),
    "JobBusyError": ("castle_steward_engine.errors", "JobBusyError"),
    "JobDir": ("castle_steward_engine.job_dir", "JobDir"),
    "JobNotFoundError": ("castle_steward_engine.errors", "JobNotFoundError"),
    "JobStateError": ("castle_steward_engine.errors", "JobStateError"),
    "JobStats": ("castle_steward_engine.stats", "JobStats"),
    "JobStatus": ("castle_steward_engine.status", "JobStatus"),
    "JobSummary": ("castle_steward_engine.status", "JobSummary"),
    "NoProviderConversationError": (
        "castle_steward_engine.errors",
        "NoProviderConversationError",
    ),
    "OpenWait": ("castle_steward_engine.status", "OpenWait"),
    "PendingWait": ("castle_steward_engine.status", "PendingWait"),
    "Phase": ("castle_steward_engine.status", "Phase"),
    "RunResult": ("castle_steward_engine.status", "RunResult"),
    "SchemaVersionError": ("castle_steward_engine.errors", "SchemaVersionError"),
    "ServeSettings": ("castle_steward_engine.serve", "ServeSettings"),
    "StaleWaitError": ("castle_steward_engine.errors", "StaleWaitError"),
    "StartRejectedError": ("castle_steward_engine.errors", "StartRejectedError"),
    "StartResult": ("castle_steward_engine.status", "StartResult"),
    "Supervisor": ("castle_steward_engine.supervisor", "Supervisor"),
    "SupervisorBusyError": ("castle_steward_engine.errors", "SupervisorBusyError"),
    "TransientExternalError": ("castle_steward_engine.errors", "TransientExternalError"),
    "TurnFailedError": ("castle_steward_engine.errors", "TurnFailedError"),
    "UnknownWaitError": ("castle_steward_engine.errors", "UnknownWaitError"),
    "WaitDetachedError": ("castle_steward_engine.errors", "WaitDetachedError"),
    "WorkflowNotFoundError": ("castle_steward_engine.errors", "WorkflowNotFoundError"),
    "merge_review_base": ("castle_steward_engine.review_git", "merge_review_base"),
    "atomic_write_text": ("castle_steward_engine.fsutil", "atomic_write_text"),
    "hold_flock": ("castle_steward_engine.fsutil", "hold_flock"),
}

__all__ = [*sdk.__all__, *_LAZY_EXPORTS]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
