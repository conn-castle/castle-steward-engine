"""Agent Layer access given to workflow callbacks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from castle_steward_engine.agent_layer.client import AgentLayerClient
from castle_steward_engine.agent_layer.workspace import agent_layer_lock
from castle_steward_engine.sdk.providers import (
    AgentDiscovery,
    AgentLayerInspect,
    AvailableAgent,
    QuotaSnapshot,
)


@dataclass(frozen=True)
class AgentLayerAdapter:
    """`AgentLayerAccess` over a client. The defaults suit admission, before a job can stop."""

    client: AgentLayerClient
    check_stop: Callable[[], None] = lambda: None
    on_quota: Callable[[QuotaSnapshot, Path | None], None] = lambda _snapshot, _workdir: None

    def inspect(self, workdir: Path) -> AgentLayerInspect:
        with agent_layer_lock(workdir, self.check_stop, inspect=True):
            return self.client.inspect_config(workdir)

    def discover(self, workdir: Path | None = None) -> AgentDiscovery:
        return self.client.discover(workdir)

    def available_agents(self, workdir: Path | None = None) -> dict[str, AvailableAgent]:
        return self.discover(workdir).agents

    def quota(self, workdir: Path | None = None) -> QuotaSnapshot:
        snapshot = self.client.quota(workdir)
        self.on_quota(snapshot, workdir)
        return snapshot

    def sync(self, workdir: Path) -> None:
        with agent_layer_lock(workdir, self.check_stop):
            self.client.sync_if_unsynced(workdir)
