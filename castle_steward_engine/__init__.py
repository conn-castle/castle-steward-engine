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
from castle_steward_engine.events import RunEvent
from castle_steward_engine.waits import NonBlankStr, Wait
from castle_steward_engine.workflow import (
    END,
    AgentSpec,
    AppendList,
    AvailableAgent,
    Graph,
    JobInfo,
    QuotaReading,
    QuotaSnapshot,
    Role,
    Turn,
    Workflow,
    WorkflowNotFoundError,
    load_workflow,
    load_workflows,
    validate_allowed_skills,
)

if TYPE_CHECKING:
    from castle_steward_engine.agent_layer import (
        AgentLayer,
        AgentLayerError,
        NoProviderConversationError,
    )
    from castle_steward_engine.cli import EngineSettings
    from castle_steward_engine.engine import Engine
    from castle_steward_engine.errors import (
        EngineError,
        IncompleteWorkError,
        StaleWaitError,
        TurnFailedError,
        UnknownWaitError,
        WorkflowVersionMismatchError,
    )
    from castle_steward_engine.status import (
        ActiveTurnInfo,
        JobStatus,
        PendingWait,
    )
    from castle_steward_engine.store import JobBusyError, JobNotFoundError

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ActiveTurnInfo": ("castle_steward_engine.status", "ActiveTurnInfo"),
    "AgentLayer": ("castle_steward_engine.agent_layer", "AgentLayer"),
    "AgentLayerError": ("castle_steward_engine.agent_layer", "AgentLayerError"),
    "Engine": ("castle_steward_engine.engine", "Engine"),
    "EngineError": ("castle_steward_engine.errors", "EngineError"),
    "EngineSettings": ("castle_steward_engine.cli", "EngineSettings"),
    "IncompleteWorkError": ("castle_steward_engine.errors", "IncompleteWorkError"),
    "JobBusyError": ("castle_steward_engine.store", "JobBusyError"),
    "JobNotFoundError": ("castle_steward_engine.store", "JobNotFoundError"),
    "JobStatus": ("castle_steward_engine.status", "JobStatus"),
    "NoProviderConversationError": (
        "castle_steward_engine.agent_layer",
        "NoProviderConversationError",
    ),
    "PendingWait": ("castle_steward_engine.status", "PendingWait"),
    "StaleWaitError": ("castle_steward_engine.errors", "StaleWaitError"),
    "TurnFailedError": ("castle_steward_engine.errors", "TurnFailedError"),
    "UnknownWaitError": ("castle_steward_engine.errors", "UnknownWaitError"),
    "WorkflowVersionMismatchError": (
        "castle_steward_engine.errors",
        "WorkflowVersionMismatchError",
    ),
}

__all__ = [
    "END",
    "ActiveTurnInfo",
    "AgentLayer",
    "AgentLayerError",
    "AgentSpec",
    "AppendList",
    "AvailableAgent",
    "Engine",
    "EngineError",
    "EngineSettings",
    "Graph",
    "IncompleteWorkError",
    "JobBusyError",
    "JobInfo",
    "JobNotFoundError",
    "JobStatus",
    "NoProviderConversationError",
    "NonBlankStr",
    "PendingWait",
    "QuotaReading",
    "QuotaSnapshot",
    "Role",
    "RunEvent",
    "StaleWaitError",
    "Turn",
    "TurnFailedError",
    "UnknownWaitError",
    "Wait",
    "Workflow",
    "WorkflowNotFoundError",
    "WorkflowVersionMismatchError",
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
