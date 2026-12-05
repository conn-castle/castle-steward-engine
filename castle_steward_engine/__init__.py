"""Public SDK surface (eagerly loads only stdlib + pydantic workflow primitives).

Runtime symbols (`Engine`, `AgentLayer`, `EngineSettings`, exceptions, etc.) are exposed via
PEP 562 `__getattr__` lazy loading so stdio MCP server startup (`stew-engine mcp`) never imports
LangGraph or SQLite when loading workflow definitions.
"""

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any

# Opt into LangGraph's built-in strict msgpack auto-allowlist before langgraph is imported.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from castle_steward_engine import events, waits
from castle_steward_engine.errors import WorkflowNotFoundError
from castle_steward_engine.events import RunEvent
from castle_steward_engine.waits import NonBlankStr, Wait
from castle_steward_engine.workflow import (
    END,
    AgentSpec,
    AppendList,
    AvailableAgent,
    BranchDescription,
    FanOutDescription,
    Graph,
    JobInfo,
    JobLabel,
    NodeDescription,
    QuotaReading,
    QuotaSnapshot,
    Role,
    Turn,
    Workflow,
    WorkflowDescription,
    load_workflow,
    load_workflows,
    validate_allowed_skills,
)

if TYPE_CHECKING:
    from castle_steward_engine.agent_layer import AgentLayer
    from castle_steward_engine.cli import EngineSettings
    from castle_steward_engine.engine import Engine
    from castle_steward_engine.errors import (
        AgentLayerError,
        EngineError,
        IncompleteWorkError,
        JobBusyError,
        JobNotFoundError,
        JobStateError,
        NoProviderConversationError,
        ReleaseCommandError,
        ReleaseError,
        ReleaseNotFoundError,
        SchemaVersionError,
        StaleWaitError,
        TurnFailedError,
        UnknownWaitError,
        WaitDetachedError,
    )
    from castle_steward_engine.job_dir import JobDir, JobManifest
    from castle_steward_engine.jobs import JobSummary
    from castle_steward_engine.releases import (
        GcResult,
        ReleaseInfo,
        ReleaseRecord,
        ReleaseSource,
    )
    from castle_steward_engine.status import (
        ActiveTurnInfo,
        JobStatus,
        PendingWait,
        StartResult,
    )
    from castle_steward_engine.waiters import WaiterGroup

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ActiveTurnInfo": ("castle_steward_engine.status", "ActiveTurnInfo"),
    "AgentLayer": ("castle_steward_engine.agent_layer", "AgentLayer"),
    "AgentLayerError": ("castle_steward_engine.errors", "AgentLayerError"),
    "Engine": ("castle_steward_engine.engine", "Engine"),
    "EngineError": ("castle_steward_engine.errors", "EngineError"),
    "EngineSettings": ("castle_steward_engine.cli", "EngineSettings"),
    "GcResult": ("castle_steward_engine.releases", "GcResult"),
    "IncompleteWorkError": ("castle_steward_engine.errors", "IncompleteWorkError"),
    "JobBusyError": ("castle_steward_engine.errors", "JobBusyError"),
    "JobDir": ("castle_steward_engine.job_dir", "JobDir"),
    "JobManifest": ("castle_steward_engine.job_dir", "JobManifest"),
    "JobNotFoundError": ("castle_steward_engine.errors", "JobNotFoundError"),
    "JobStateError": ("castle_steward_engine.errors", "JobStateError"),
    "JobStatus": ("castle_steward_engine.status", "JobStatus"),
    "JobSummary": ("castle_steward_engine.jobs", "JobSummary"),
    "NoProviderConversationError": (
        "castle_steward_engine.errors",
        "NoProviderConversationError",
    ),
    "PendingWait": ("castle_steward_engine.status", "PendingWait"),
    "ReleaseCommandError": ("castle_steward_engine.errors", "ReleaseCommandError"),
    "ReleaseError": ("castle_steward_engine.errors", "ReleaseError"),
    "ReleaseInfo": ("castle_steward_engine.releases", "ReleaseInfo"),
    "ReleaseNotFoundError": ("castle_steward_engine.errors", "ReleaseNotFoundError"),
    "ReleaseRecord": ("castle_steward_engine.releases", "ReleaseRecord"),
    "ReleaseSource": ("castle_steward_engine.releases", "ReleaseSource"),
    "SchemaVersionError": ("castle_steward_engine.errors", "SchemaVersionError"),
    "StaleWaitError": ("castle_steward_engine.errors", "StaleWaitError"),
    "StartResult": ("castle_steward_engine.status", "StartResult"),
    "TurnFailedError": ("castle_steward_engine.errors", "TurnFailedError"),
    "UnknownWaitError": ("castle_steward_engine.errors", "UnknownWaitError"),
    "WaitDetachedError": ("castle_steward_engine.errors", "WaitDetachedError"),
    "WaiterGroup": ("castle_steward_engine.waiters", "WaiterGroup"),
}

__all__ = [
    "END",
    "ActiveTurnInfo",
    "AgentLayer",
    "AgentLayerError",
    "AgentSpec",
    "AppendList",
    "AvailableAgent",
    "BranchDescription",
    "Engine",
    "EngineError",
    "EngineSettings",
    "FanOutDescription",
    "GcResult",
    "Graph",
    "IncompleteWorkError",
    "JobBusyError",
    "JobDir",
    "JobInfo",
    "JobLabel",
    "JobManifest",
    "JobNotFoundError",
    "JobStateError",
    "JobStatus",
    "JobSummary",
    "NoProviderConversationError",
    "NodeDescription",
    "NonBlankStr",
    "PendingWait",
    "QuotaReading",
    "QuotaSnapshot",
    "ReleaseCommandError",
    "ReleaseError",
    "ReleaseInfo",
    "ReleaseNotFoundError",
    "ReleaseRecord",
    "ReleaseSource",
    "Role",
    "RunEvent",
    "SchemaVersionError",
    "StaleWaitError",
    "StartResult",
    "Turn",
    "TurnFailedError",
    "UnknownWaitError",
    "Wait",
    "WaitDetachedError",
    "WaiterGroup",
    "Workflow",
    "WorkflowDescription",
    "WorkflowNotFoundError",
    "events",
    "load_workflow",
    "load_workflows",
    "validate_allowed_skills",
    "waits",
]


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
