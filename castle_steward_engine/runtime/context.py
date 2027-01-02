"""Per-run context and the host capabilities bound to each running node."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, JsonValue

from castle_steward_engine.agent_layer import AgentLayerAdapter, AgentLayerClient
from castle_steward_engine.agent_layer.workspace import QuotaWarnings
from castle_steward_engine.sdk.events import (
    JobWarningEvent,
    NodeSummary,
    RunEvent,
    parse_run_event,
)
from castle_steward_engine.sdk.job import JobInfo
from castle_steward_engine.sdk.providers import QuotaSnapshot
from castle_steward_engine.sdk.workflow import Workflow
from castle_steward_engine.store import JobRecord, Store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunContext:
    store: Store
    agent_layer: AgentLayerClient
    default_workdir: Path | None
    workflow: Workflow
    job_id: UUID
    artifacts_dir: Path
    new_job: Callable[[UUID, str, BaseModel | dict[str, Any]], JobRecord]
    quota_warnings: QuotaWarnings = field(default_factory=QuotaWarnings, repr=False, compare=False)

    def job_warnings(self) -> Iterator[JobWarningEvent]:
        for row in self.store.list_job_events(self.job_id, types=("job_warning",)):
            yield JobWarningEvent.model_validate_json(row.payload_json)

    def emit(self, event_cls: type[Any], **fields: Any) -> None:
        self.store.append_event(self.job_id, event_cls, **fields)


def emit_job_warning(
    context: RunContext,
    *,
    code: str,
    message: str,
    node: str | None = None,
    provider: str | None = None,
    details: Mapping[str, JsonValue] | None = None,
) -> None:
    context.emit(
        JobWarningEvent,
        code=code,
        message=message,
        node=node,
        provider=provider,
        details=dict(details) if details else {},
    )
    logger.warning(
        "Job %s warning [%s] node=%s provider=%s: %s",
        context.job_id,
        code,
        node or "-",
        provider or "-",
        message,
    )


def node_summary(
    context: RunContext,
    node_name: str,
    summary_fn: Callable[[Any, Any], NodeSummary | None] | None,
    state: Any,
    result: Any,
) -> NodeSummary | None:
    """Resolve a node's event summary; a failing callback warns instead of failing the run."""
    if summary_fn is None:
        return None
    try:
        summary = summary_fn(state, result)
        if summary is not None and not isinstance(summary, NodeSummary):
            raise TypeError(f"expected NodeSummary or None, got {type(summary).__name__}")
    except Exception as exc:
        logger.exception("Node %r summary omitted for job %s", node_name, context.job_id)
        emit_job_warning(
            context,
            code="node_summary_failed",
            message=f"Summary omitted for {node_name}: {str(exc).strip() or type(exc).__name__}",
            node=node_name,
        )
        return None
    return summary if summary != NodeSummary() else None


@dataclass(frozen=True)
class _StoreTargetClaim:
    """`TargetClaim` recorded on the job's row."""

    _context: RunContext

    def claim(self, path: Path) -> None:
        self._context.store.claim_target_path(self._context.job_id, path)

    def release(self, display_path: Path) -> None:
        self._context.store.claim_target_path(self._context.job_id, display_path, exclusive=False)

    def claimed(self) -> Path | None:
        return self._context.store.claimed_target_path(self._context.job_id)


@dataclass(frozen=True)
class NodeServices:
    """Execution control and job callbacks bound to one running node."""

    context: RunContext
    node: str
    check_stop: Callable[[], None]

    def agent_layer(self) -> AgentLayerAdapter:
        return AgentLayerAdapter(
            self.context.agent_layer, self.check_stop, on_quota=self._warn_quota
        )

    def _warn_quota(self, snapshot: QuotaSnapshot, workdir: Path | None) -> None:
        context = self.context
        context.quota_warnings.emit(
            snapshot, self, workdir or context.default_workdir, context.job_warnings()
        )

    def warn(
        self,
        code: str,
        message: str,
        *,
        provider: str | None = None,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None:
        emit_job_warning(
            self.context,
            code=code,
            message=message,
            node=self.node,
            provider=provider,
            details=details,
        )

    def events(self, *types: str) -> tuple[RunEvent, ...]:
        rows = self.context.store.list_job_events(self.context.job_id, types=types or None)
        return tuple(parse_run_event(row.payload_json) for row in rows)

    def job_info(self) -> JobInfo:
        return JobInfo(
            job_id=self.context.job_id,
            agent_layer=self.agent_layer(),
            artifacts_dir=self.context.artifacts_dir,
            target=_StoreTargetClaim(self.context),
            _control=self,
            events=self.events,
        )
