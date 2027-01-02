"""SQLModel job/session/turn/wait store delegating per-job paths and locks to `JobDir`."""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from itertools import batched, groupby
from pathlib import Path
from typing import Any, Literal, Unpack, cast
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import (
    Column,
    ColumnElement,
    Connection,
    Engine,
    ForeignKey,
    Index,
    Integer,
    UniqueConstraint,
    and_,
    case,
    delete,
    event,
    func,
    text,
    true,
    type_coerce,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased, defer, load_only
from sqlalchemy.sql.expression import SQLColumnExpression
from sqlmodel import Field, Session, col, create_engine, or_, select, update
from sqlmodel.sql.expression import SelectOfScalar
from sqlmodel.sql.sqltypes import AutoString

from castle_steward_engine.db import StoreBase, all_metadata, utc_now
from castle_steward_engine.errors import (
    EngineError,
    JobNotFoundError,
    JobStateError,
    SchemaVersionError,
    TurnTerminalStatus,
)
from castle_steward_engine.job_dir import (
    DEFAULT_JOB_LOCK_RETRY_ATTEMPTS,
    JobDir,
    default_state_dir,
)
from castle_steward_engine.sdk.events import (
    AgentWaitOpenedEvent,
    EventBase,
    JobCreatedEvent,
    JobFailedEvent,
    JobTitleChangedEvent,
    ReplyRecordedEvent,
    TurnUsage,
    WaitOpenedEvent,
    parse_run_event,
)
from castle_steward_engine.sdk.job import Evaluation
from castle_steward_engine.sdk.providers import AgentSpec, SandboxMode, validate_allowed_skills
from castle_steward_engine.sdk.waits import Wait, WaitReply, parse_wait
from castle_steward_engine.stats import EvaluationAverage, PhaseStats, StatsSummary
from castle_steward_engine.status import (
    CheckpointSummary,
    DesiredState,
    EvaluationStats,
    GroupSummary,
    JobActivity,
    JobFilters,
    JobSort,
    JobSummary,
    OpenWait,
    Phase,
    TurnStatus,
    derive_phase,
    ended_phase,
)
from castle_steward_engine.version import SCHEMA_EPOCH

logger = logging.getLogger(__name__)

# Allow concurrent readers/writers to wait up to 30s on SQLite WAL busy contention.
SQLITE_BUSY_TIMEOUT_SECONDS = 30.0
SQLITE_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA foreign_keys=ON",
)

# Shared SQLModel metadata; use `db.all_metadata()` when reflecting every engine table.
METADATA = StoreBase.metadata

# Stay below SQLite's default 999 host-parameter limit when batching IN (...) queries.
_SQLITE_IN_BATCH = 900
_SQLITE_MAX_INT = (1 << 63) - 1
_EXACT_SQL_PHASES = frozenset({Phase.COMPLETED, Phase.ABANDONED, Phase.ABANDONING})


class StepQueueEntry(StoreBase, table=True):
    """SQLite assigns IDs in insertion order, independent of the wall clock."""

    __tablename__ = "step_queue"
    __table_args__ = (
        Index(
            "uq_step_queue_running",
            "queue",
            unique=True,
            sqlite_where=text("started_at IS NOT NULL"),
        ),
    )
    id: int | None = Field(default=None, primary_key=True)
    job_id: UUID = Field(unique=True)
    task_id: str
    queue: str
    started_at: str | None = None


class JobRecord(StoreBase, table=True):
    __tablename__ = "jobs"
    __table_args__ = (
        Index(
            "uq_jobs_active_lock_path",
            "lock_path",
            unique=True,
            sqlite_where=text("ended_at IS NULL AND lock_path IS NOT NULL"),
        ),
        Index("ix_jobs_parent", "parent_job_id", "parent_task_id"),
        # `ended_at` lets deep history pages skip earlier rows without reading each job.
        Index("ix_jobs_created_at", "created_at", "job_id", "ended_at"),
        Index("ix_jobs_open", "created_at", "job_id", sqlite_where=text("ended_at IS NULL")),
        Index(
            "ix_jobs_ended",
            "updated_at",
            "job_id",
            "ended_at",
            sqlite_where=text("ended_at IS NOT NULL"),
        ),
        # Covers search, statistics and group counts, which would otherwise read every wide job row.
        Index(
            "ix_jobs_group",
            "group_name",
            "created_at",
            "job_id",
            "workflow",
            "desired_state",
            "ended_at",
            "title",
        ),
    )

    job_id: UUID = Field(primary_key=True)
    workflow: str
    group_name: str = ""
    title: str | None = None
    target_path: str | None = None
    lock_path: str | None = None
    input_json: str
    desired_state: DesiredState = Field(default=DesiredState.ACTIVE, sa_type=AutoString)
    last_error: str | None = None
    created_at: str
    updated_at: str
    ended_at: str | None = None
    engine_version: str | None = None
    checkpoint_summary_json: str | None = None
    # Set on child jobs: `parent_task_id` is set only by blocking `jobs` nodes.
    parent_job_id: UUID | None = None
    parent_task_id: str | None = None
    child_index: int | None = None


def validate_job_replyable(job: JobRecord) -> None:
    """Raise `JobStateError` if `job` is ended, abandoning, or failed."""
    if job.ended_at is not None:
        raise JobStateError(f"Cannot reply to ended job {job.job_id}")
    if job.desired_state == DesiredState.ABANDONED:
        raise JobStateError(f"Cannot reply to job {job.job_id} while it is being abandoned")
    if job.last_error is not None:
        raise JobStateError(f"Cannot reply to failed job {job.job_id}. Resume the job first.")


class EventRecord(StoreBase, table=True):
    __tablename__ = "events"
    __table_args__ = (
        UniqueConstraint("job_id", "seq", name="uq_events_job_seq"),
        Index("ix_events_type_job_id", "type", "job_id"),
        {"sqlite_autoincrement": True},
    )

    id: int | None = Field(default=None, primary_key=True)
    job_id: UUID
    seq: int
    ts: str
    type: str
    payload_json: str


def _event_record(event: EventBase) -> EventRecord:
    return EventRecord(
        job_id=event.job_id,
        seq=event.seq,
        ts=event.ts.isoformat(),
        type=event.type,
        payload_json=event.model_dump_json(),
    )


class WaitRecord(StoreBase, table=True):
    __tablename__ = "waits"
    __table_args__ = (
        UniqueConstraint("job_id", "task_id", "ordinal", name="uq_waits_job_task_ordinal"),
        Index("ix_waits_unanswered", "job_id", sqlite_where=text("answered_at IS NULL")),
    )

    job_id: UUID = Field(primary_key=True)
    wait_id: str = Field(primary_key=True)
    node: str
    session_name: str | None = None
    task_id: str
    turn_key: str | None = None
    ordinal: int
    wait_json: str
    opened_at: str
    reply_json: str | None = None
    answered_at: str | None = None


class _StoredSessionConfig(AgentSpec):
    """Persisted `sessions.agent_json` payload.

    Host sessions stay plain `AgentSpec` JSON; isolated sessions add `sandbox`, which pre-sandbox
    engines reject via `AgentSpec`'s `extra="forbid"` instead of launching on the host.
    """

    sandbox: SandboxMode = SandboxMode.HOST


class SessionRecord(StoreBase, table=True):
    __tablename__ = "sessions"

    job_id: UUID = Field(primary_key=True)
    session_name: str = Field(primary_key=True)
    session_id: str
    role_name: str
    al_handle: str
    agent_json: str
    workdir: str
    allowed_skills_json: str | None = None
    created_at: str

    @staticmethod
    def encode_agent(agent: AgentSpec, sandbox: SandboxMode = SandboxMode.HOST) -> str:
        mode = SandboxMode(sandbox)
        if mode == SandboxMode.HOST:
            return agent.model_dump_json()
        return _StoredSessionConfig(**agent.model_dump(), sandbox=mode).model_dump_json()

    def _stored_config(self) -> _StoredSessionConfig:
        return _StoredSessionConfig.model_validate_json(self.agent_json)

    @property
    def agent(self) -> AgentSpec:
        return AgentSpec.model_validate(self._stored_config().model_dump(exclude={"sandbox"}))

    @property
    def sandbox(self) -> SandboxMode:
        return self._stored_config().sandbox

    @property
    def workdir_path(self) -> Path:
        return Path(self.workdir)

    @staticmethod
    def encode_allowed_skills(skills: tuple[str, ...] | None) -> str | None:
        return json.dumps(list(skills)) if skills is not None else None

    @property
    def allowed_skills(self) -> tuple[str, ...] | None:
        if self.allowed_skills_json is None:
            return None
        return validate_allowed_skills(json.loads(self.allowed_skills_json))


class TurnRecord(StoreBase, table=True):
    __tablename__ = "turns"
    __table_args__ = (Index("ix_turns_job_cost", "job_id", "cost_usd"),)

    job_id: UUID = Field(primary_key=True)
    turn_key: str = Field(primary_key=True)
    attempt: int = Field(primary_key=True)
    turn_index: int
    node: str
    session_name: str
    al_handle: str
    al_invocation_id: str
    status: TurnStatus = Field(sa_type=AutoString)
    prompt_path: str
    created_at: str
    completed_at: str | None = None
    cost_usd: float | None = None
    usage_json: str | None = None

    @property
    def prompt_file(self) -> Path:
        return Path(self.prompt_path)


class EvaluationRecord(StoreBase, table=True):
    __tablename__ = "evaluations"
    __table_args__ = (
        UniqueConstraint("job_id", "kind", "rater", name="uq_evaluations_job_kind_rater"),
        {"sqlite_autoincrement": True},
    )

    id: int | None = Field(default=None, primary_key=True)
    job_id: UUID = Field(foreign_key="jobs.job_id")
    kind: str
    rubric_version: int
    rater: str
    agent: str
    model: str
    reasoning_effort: str | None = None
    summary: str
    created_at: str


class EvaluationScoreRecord(StoreBase, table=True):
    __tablename__ = "evaluation_scores"

    evaluation_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("evaluations.id"),
            primary_key=True,
            nullable=False,
        )
    )
    category: str = Field(primary_key=True)
    score: float


class JobActivityRecord(StoreBase, table=True):
    """An ended job's final `JobActivity`, saved so statistics do not replay its events again."""

    __tablename__ = "job_activity"

    job_id: UUID = Field(primary_key=True)
    engine_seconds: float
    human_wait_seconds: float
    planned_wait_count: int
    escalation_wait_count: int


@dataclass(frozen=True)
class StateTransition:
    """Result of an atomic `jobs.desired_state` update."""

    previous_state: DesiredState
    had_error: bool
    job: JobRecord


@dataclass(frozen=True)
class EndResult:
    """Result of an atomic `jobs.ended_at` stamp."""

    newly_ended: bool
    ended_at: str | None


@dataclass(frozen=True)
class LaunchClaim:
    """Result of atomically fencing a reserved turn before launch."""

    can_launch: bool
    turn: TurnRecord
    desired_state: DesiredState
    cancelled_now: bool


@dataclass(frozen=True)
class RunningTransition:
    """Result of atomically promoting a reserved turn to running."""

    transitioned: bool
    turn: TurnRecord
    desired_state: DesiredState


def include_name(name: str | None, type_: str, parent_names: Mapping[Any, str | None]) -> bool:
    """Filter Alembic reflection strictly to engine-owned tables (ignoring LangGraph tables)."""
    del parent_names
    return type_ != "table" or name in all_metadata().tables


def _migrations_dir() -> Path:
    return Path(__file__).resolve().parent / "migrations"


@lru_cache(maxsize=1)
def _migration_script_info() -> tuple[str, frozenset[str]]:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config()
    config.set_main_option("script_location", str(_migrations_dir()))
    script = ScriptDirectory.from_config(config)
    head = script.get_current_head()
    if head is None:
        raise RuntimeError("Alembic migrations directory has no head revision")
    known = frozenset(revision.revision for revision in script.walk_revisions())
    return head, known


def create_sqlite_engine(url: URL) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite WAL, NORMAL sync, and BEGIN IMMEDIATE."""
    engine = create_engine(url, connect_args={"timeout": SQLITE_BUSY_TIMEOUT_SECONDS})

    @event.listens_for(engine, "connect")
    def _on_sqlite_connect(dbapi_connection: Any, _connection_record: Any) -> None:
        dbapi_connection.isolation_level = None
        # The built-in `lower` only handles ASCII, but the dashboard searches open jobs in Unicode.
        dbapi_connection.create_function(
            "lower", 1, lambda text: text and text.lower(), deterministic=True
        )
        cursor = dbapi_connection.cursor()
        for pragma in SQLITE_PRAGMAS:
            cursor.execute(pragma)
        cursor.close()

    @event.listens_for(engine, "begin")
    def _on_sqlite_begin(conn: Connection) -> None:
        if conn.get_execution_options().get("isolation_level") == "AUTOCOMMIT":
            return
        conn.exec_driver_sql("BEGIN IMMEDIATE")

    return engine


def _read_schema(conn: Connection) -> tuple[int, str | None]:
    from alembic.runtime.migration import MigrationContext

    epoch = int(conn.exec_driver_sql("PRAGMA user_version").scalar_one())
    revision = MigrationContext.configure(conn).get_current_revision()
    return epoch, revision


def _compare_schema(
    epoch: int,
    revision: str | None,
    script_head: str,
    known_revisions: frozenset[str],
) -> Literal["current", "newer", "older", "older_epoch"]:
    if epoch > SCHEMA_EPOCH:
        raise SchemaVersionError(
            f"Database schema epoch {epoch} is newer than code epoch {SCHEMA_EPOCH} "
            f"(revision {revision!r}). Use a matching engine release."
        )
    if epoch < SCHEMA_EPOCH:
        if revision is not None and revision not in known_revisions:
            raise SchemaVersionError(
                f"Database schema revision {revision!r} is unknown (schema epoch {epoch}, "
                f"head {script_head!r}). Use a matching or newer engine release."
            )
        return "older" if epoch == 0 else "older_epoch"
    if revision == script_head:
        return "current"
    if revision is not None and revision not in known_revisions:
        return "newer"
    return "older"


class Store:
    """Owns SQLModel engine metadata (separate from SqliteSaver) and delegates layout to JobDir."""

    def __init__(self, state_dir: Path | None = None, *, create: bool = True) -> None:
        self.job_dir = JobDir(state_dir or default_state_dir())
        self.state_dir = self.job_dir.root
        self.db_path = self.job_dir.db_path
        if not create and not self.db_path.is_file():
            raise JobNotFoundError(f"Engine database not found at {self.db_path}")
        if create:
            self.job_dir.ensure_runtime_dirs()
        self._engine = create_sqlite_engine(URL.create("sqlite", database=str(self.db_path)))
        self._read_engine = self._engine.execution_options(isolation_level="AUTOCOMMIT")
        try:
            if create:
                self._migrate()
            else:
                self._check_schema()
        except BaseException:
            self._engine.dispose()
            raise

    @property
    def db_engine(self) -> Engine:
        """Share the migrated database and connection pool with other repositories."""
        return self._engine

    def session_dir(self, session_id: str) -> Path:
        return self.job_dir.session_dir(session_id)

    def artifacts_dir(self, job_id: UUID) -> Path:
        return self.job_dir.artifacts_dir(job_id)

    def close(self) -> None:
        self._engine.dispose()

    def _write_session(self) -> Session:
        return Session(self._engine, expire_on_commit=False)

    def _read_session(self) -> Session:
        return Session(self._read_engine)

    def _check_schema(self) -> None:
        script_head, known_revisions = _migration_script_info()
        with self._read_engine.connect() as conn:
            epoch, revision = _read_schema(conn)
        if _compare_schema(epoch, revision, script_head, known_revisions) in (
            "older",
            "older_epoch",
        ):
            raise SchemaVersionError(
                f"Database schema (epoch {epoch}, revision {revision!r}) requires migration to "
                f"epoch {SCHEMA_EPOCH}, head {script_head!r}; start or restart "
                "`stew-engine serve` to migrate."
            )

    def _migrate(self) -> None:
        from alembic import command
        from alembic.config import Config

        script_head, known_revisions = _migration_script_info()
        with self._read_engine.connect() as read_conn:
            if _compare_schema(*_read_schema(read_conn), script_head, known_revisions) == "current":
                return

        with self._engine.connect() as conn:
            cursor = conn.connection.cursor()
            cursor.execute("PRAGMA foreign_keys=OFF")
            cursor.close()
            try:
                with conn.begin():
                    epoch, revision = _read_schema(conn)
                    state = _compare_schema(epoch, revision, script_head, known_revisions)
                    if state == "current":
                        return
                    if state == "newer":
                        logger.warning(
                            "Database schema revision %r is ahead of installed code (head %r) "
                            "within schema epoch %d; opening without migrating",
                            revision,
                            script_head,
                            SCHEMA_EPOCH,
                        )
                        return
                    if state == "older_epoch":
                        open_jobs = int(
                            conn.exec_driver_sql(
                                "SELECT COUNT(*) FROM jobs WHERE ended_at IS NULL"
                            ).scalar_one()
                        )
                        if open_jobs > 0:
                            raise SchemaVersionError(
                                f"Cannot migrate database from schema epoch {epoch} to "
                                f"{SCHEMA_EPOCH}: {open_jobs} open job(s) remain. Finish or "
                                "abandon open jobs on the previous engine version before upgrading."
                            )
                    config = Config()
                    config.set_main_option("script_location", str(_migrations_dir()))
                    config.attributes["connection"] = conn
                    command.upgrade(config, "head")
                    if violations := conn.exec_driver_sql("PRAGMA foreign_key_check").all():
                        raise EngineError(
                            f"Database migration left foreign key violations: {violations[:5]!r}"
                        )
                    after_epoch, after_rev = _read_schema(conn)
                    if (
                        _compare_schema(after_epoch, after_rev, script_head, known_revisions)
                        != "current"
                    ):
                        raise SchemaVersionError(
                            f"Database migration left schema at epoch {after_epoch}, revision "
                            f"{after_rev!r} (expected epoch {SCHEMA_EPOCH}, head {script_head!r})"
                        )
            finally:
                cursor = conn.connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

    @contextmanager
    def job_lock(
        self,
        job_id: UUID,
        *,
        retry_attempts: int = DEFAULT_JOB_LOCK_RETRY_ATTEMPTS,
    ) -> Iterator[None]:
        """Acquire a non-blocking exclusive flock for `job_id`, raising JobBusyError if held."""
        with self.job_dir.job_lock(job_id, retry_attempts=retry_attempts):
            yield

    def is_running(self, job_id: UUID) -> bool:
        """Non-blocking probe to check if a runner currently holds the exclusive lock."""
        return self.job_dir.is_running(job_id)

    @staticmethod
    def _flush_job(session: Session, job: JobRecord, *, conflict: str) -> None:
        """Flush `job`, turning a unique-index violation into `JobStateError`.

        `uq_jobs_active_lock_path` is what enforces checkout exclusivity; this only names the
        active job that holds `job.lock_path`, falling back to `conflict` when none does.
        """
        job_id, lock_path = job.job_id, job.lock_path
        try:
            session.flush()
        except IntegrityError as exc:
            session.rollback()
            if lock_path is not None:
                holder = session.exec(
                    select(JobRecord.job_id).where(
                        col(JobRecord.ended_at).is_(None),
                        col(JobRecord.lock_path) == lock_path,
                        col(JobRecord.job_id) != job_id,
                    )
                ).first()
                if holder is not None:
                    conflict = f"Checkout {lock_path} is already locked by active job {holder}"
            raise JobStateError(conflict) from exc

    def create_jobs(self, jobs: Sequence[JobRecord], *, spawn_node: str | None = None) -> None:
        """Insert every job and its `job_created` event in one transaction."""
        with self._write_session() as session:
            for job in jobs:
                created = JobCreatedEvent(
                    seq=1,
                    ts=datetime.now(UTC),
                    job_id=job.job_id,
                    workflow=job.workflow,
                    spawn_node=spawn_node,
                    group=job.group_name,
                    title=job.title,
                )
                session.add_all((job, _event_record(created)))
                self._flush_job(
                    session, job, conflict=f"Job {job.job_id} already exists or shares a lock path"
                )
            session.commit()

    def spawned_jobs(self, parent_ids: Collection[UUID], node: str) -> dict[UUID, list[UUID]]:
        """Creation events are inserted in submission order within each atomic batch."""
        result: dict[UUID, list[UUID]] = {}
        if not parent_ids:
            return result
        with self._read_session() as session:
            for batch in batched(dict.fromkeys(parent_ids), _SQLITE_IN_BATCH, strict=False):
                stmt = (
                    select(JobRecord.parent_job_id, JobRecord.job_id)
                    .join(EventRecord, col(EventRecord.job_id) == JobRecord.job_id)
                    .where(
                        col(JobRecord.parent_job_id).in_(batch),
                        EventRecord.type == "job_created",
                        func.json_extract(EventRecord.payload_json, "$.spawn_node") == node,
                    )
                    .order_by(col(EventRecord.id))
                )
                for parent_id, child_id in session.exec(stmt):
                    assert parent_id is not None
                    result.setdefault(parent_id, []).append(child_id)
        return result

    def list_child_jobs(self, job_id: UUID, task_id: str) -> list[JobRecord]:
        """Return one task's children in request order."""
        stmt = (
            select(JobRecord)
            .where(JobRecord.parent_job_id == job_id, JobRecord.parent_task_id == task_id)
            .order_by(col(JobRecord.child_index))
        )
        with self._read_session() as session:
            return list(session.exec(stmt))

    def get_jobs_by_ids(self, job_ids: Sequence[UUID]) -> dict[UUID, JobRecord]:
        if not job_ids:
            return {}
        stmt = select(JobRecord).where(col(JobRecord.job_id).in_(job_ids))
        with self._read_session() as session:
            return {row.job_id: row for row in session.exec(stmt)}

    def has_open_child_jobs(self, job_id: UUID) -> bool:
        children = select(JobRecord.job_id).where(
            JobRecord.parent_job_id == job_id,
            col(JobRecord.parent_task_id).is_not(None),
            col(JobRecord.ended_at).is_(None),
        )
        with self._read_session() as session:
            return session.exec(select(children.exists())).one()

    def save_checkpoint_summary(self, job_id: UUID, summary: CheckpointSummary) -> None:
        """Persist the runner-owned `CheckpointSummary` for `job_id`."""
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            job.checkpoint_summary_json = summary.model_dump_json()
            session.commit()

    def release_completed_step(self, job_id: UUID, pending_task_ids: Collection[str]) -> None:
        """Under the job lock, release only when the durable checkpoint has advanced."""
        with self._read_session() as session:
            entry = self._queue_entry(session, job_id)
            if entry is None or entry.task_id in pending_task_ids:
                return
        with self._write_session() as session:
            session.exec(delete(StepQueueEntry).where(col(StepQueueEntry.id) == entry.id))
            session.commit()

    @staticmethod
    def _queue_entry(session: Session, job_id: UUID) -> StepQueueEntry | None:
        return session.exec(
            select(StepQueueEntry).where(StepQueueEntry.job_id == job_id)
        ).one_or_none()

    @staticmethod
    def _has_predecessor(session: Session, job_id: UUID) -> bool:
        earlier = aliased(StepQueueEntry)
        return (
            session.exec(
                select(StepQueueEntry.id)
                .join(earlier, col(earlier.queue) == StepQueueEntry.queue)
                .where(StepQueueEntry.job_id == job_id, col(earlier.id) < col(StepQueueEntry.id))
                .limit(1)
            ).first()
            is not None
        )

    def start_queue_turn(self, job_id: UUID, task_id: str, queue: str) -> datetime | None:
        """Join the queue and start only if first, in one SQLite write transaction."""
        with self._write_session() as session:
            self._remove_stopped(session)
            row = self._queue_entry(session, job_id)
            if row is None:
                row = StepQueueEntry(job_id=job_id, task_id=task_id, queue=queue)
                session.add(row)
                session.flush()
            elif row.queue != queue or row.task_id != task_id:
                raise JobStateError(f"Job {job_id} already in queue {row.queue}")
            if row.started_at is None and not self._has_predecessor(session, job_id):
                row.started_at = utc_now()
            session.commit()
            return datetime.fromisoformat(row.started_at) if row.started_at else None

    def waiting_in_queue(self, job_id: UUID) -> bool:
        with self._read_session() as session:
            return self._has_predecessor(session, job_id)

    @staticmethod
    def _stopped_entries() -> SelectOfScalar[StepQueueEntry]:
        return (
            select(StepQueueEntry)
            .join(JobRecord, col(JobRecord.job_id) == StepQueueEntry.job_id)
            .where(
                or_(
                    JobRecord.desired_state != DesiredState.ACTIVE,
                    col(JobRecord.ended_at).is_not(None),
                    col(JobRecord.last_error).is_not(None),
                )
            )
        )

    def _remove_stopped(self, session: Session) -> bool:
        removed = False
        for row in session.exec(self._stopped_entries()).all():
            if not self.is_running(row.job_id):
                session.delete(row)
                removed = True
        return removed

    def advance_queues(self) -> bool:
        """Release stopped jobs after runner exit and recover missed wakeups on any key."""
        idle = (
            select(StepQueueEntry.queue)
            .group_by(StepQueueEntry.queue)
            .having(func.count(col(StepQueueEntry.started_at)) == 0)
        )
        with self._read_session() as session:
            wake = session.exec(idle.limit(1)).first() is not None
            if session.exec(self._stopped_entries().limit(1)).first() is None:
                return wake
        with self._write_session() as session:
            removed = self._remove_stopped(session)
            session.commit()
        return removed or wake

    def set_job_title(self, job_id: UUID, title: str) -> None:
        """Record the accepted title once, including on replay after a pause."""
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            if job.title == title:
                return
            event = self._add_event(session, job_id, JobTitleChangedEvent, title=title)
            job.title = event.title
            job.updated_at = event.ts.isoformat()
            session.commit()

    def claim_target_path(self, job_id: UUID, path: Path) -> None:
        """Atomically update `target_path` and exclusively claim `lock_path` for `job_id`."""
        resolved = str(path.resolve())
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            if job.ended_at is not None:
                raise JobStateError(f"Job {job_id} has already ended")
            job.target_path = resolved
            job.lock_path = resolved
            job.updated_at = utc_now()
            self._flush_job(
                session, job, conflict=f"Checkout {resolved} is already locked by another job"
            )
            session.commit()

    def get_job(self, job_id: UUID) -> JobRecord:
        with self._read_session() as session:
            job = session.get(JobRecord, job_id)
        if job is None:
            raise JobNotFoundError(f"Unknown job: {job_id}")
        return job

    def claimed_target_path(self, job_id: UUID) -> Path | None:
        """Return the path held by the job's active checkout lock, if any."""
        job = self.get_job(job_id)
        return Path(job.lock_path) if job.lock_path is not None and job.ended_at is None else None

    def list_active_jobs(self) -> list[JobRecord]:
        """Return all non-ended jobs ordered FIFO by `(created_at, job_id)`."""
        with self._read_session() as session:
            return list(
                session.exec(
                    select(JobRecord)
                    .where(col(JobRecord.ended_at).is_(None))
                    .order_by(col(JobRecord.created_at).asc(), col(JobRecord.job_id).asc())
                ).all()
            )

    @staticmethod
    def _phase_candidates(phase: Phase) -> tuple[ColumnElement[bool], ...]:
        """Filter persisted state in SQL. Only the runner lock remains to be checked."""
        ended = col(JobRecord.ended_at).is_not(None)
        abandoned = col(JobRecord.desired_state) == DesiredState.ABANDONED
        active = col(JobRecord.desired_state) == DesiredState.ACTIVE
        paused = col(JobRecord.desired_state) == DesiredState.PAUSED
        failed = col(JobRecord.last_error).is_not(None)
        waiting = (
            select(WaitRecord.job_id)
            .where(
                col(WaitRecord.job_id) == col(JobRecord.job_id),
                col(WaitRecord.answered_at).is_(None),
            )
            .exists()
        )
        return {
            Phase.COMPLETED: (ended, ~abandoned),
            Phase.ABANDONED: (ended, abandoned),
            Phase.ABANDONING: (~ended, abandoned),
            Phase.RUNNING: (~ended, active),
            Phase.PAUSING: (~ended, paused),
            Phase.FAILED: (~ended, ~abandoned, failed),
            Phase.PAUSED: (~ended, paused, ~failed),
            Phase.WAITING: (~ended, active, ~failed, waiting),
            Phase.QUEUED: (~ended, active, ~failed, ~waiting),
        }[phase]

    def _job_page(
        self,
        session: Session,
        stmt: SelectOfScalar[JobRecord],
        phase: Phase | None,
        limit: int | None,
        offset: int,
    ) -> list[tuple[JobRecord, Phase]]:
        if offset > _SQLITE_MAX_INT:
            return []
        if phase is not None:
            stmt = stmt.where(*self._phase_candidates(phase))
        if phase is not None and phase not in _EXACT_SQL_PHASES:
            # Locks can change the phase, so count only matches toward the requested page.
            running = phase in (Phase.RUNNING, Phase.PAUSING)
            page = []
            with closing(session.exec(stmt.execution_options(yield_per=100))) as result:
                for row in result:
                    if self.is_running(row.job_id) != running:
                        continue
                    if offset:
                        offset -= 1
                        continue
                    page.append((row, phase))
                    if len(page) == limit:
                        break
            return page

        if limit is not None:
            # Choosing the page's IDs first keeps SQLite from sorting every wide job row.
            page_ids = (
                stmt.with_only_columns(col(JobRecord.job_id))
                .limit(min(limit, _SQLITE_MAX_INT))
                .offset(offset)
                .correlate(None)
            )
            stmt = stmt.where(col(JobRecord.job_id).in_(page_ids))
        else:
            stmt = stmt.offset(offset)
        rows = session.exec(stmt).all()
        if phase is not None:
            return [(row, phase) for row in rows]

        open_ids = (row.job_id for row in rows if row.ended_at is None)
        unanswered = {
            job_id
            for batch in batched(open_ids, _SQLITE_IN_BATCH, strict=False)
            for job_id in session.exec(
                select(WaitRecord.job_id)
                .where(col(WaitRecord.job_id).in_(batch), col(WaitRecord.answered_at).is_(None))
                .distinct()
            )
        }
        return [
            (
                row,
                derive_phase(
                    ended_at=row.ended_at,
                    desired_state=row.desired_state,
                    running=row.ended_at is None and self.is_running(row.job_id),
                    last_error=row.last_error,
                    has_unanswered_waits=row.job_id in unanswered,
                ),
            )
            for row in rows
        ]

    @staticmethod
    def _before(column: str | None, *bounds: datetime | None) -> list[ColumnElement[bool]]:
        return [col(column) < bound.astimezone(UTC).isoformat() for bound in bounds if bound]

    @staticmethod
    def _job_conditions(**filters: Unpack[JobFilters]) -> list[ColumnElement[bool]]:
        conditions: list[ColumnElement[bool]] = []
        job_id = col(JobRecord.job_id)
        if (group := filters.get("group")) is not None:
            conditions.append(col(JobRecord.group_name) == group)
        if (workflow := filters.get("workflow")) is not None:
            conditions.append(col(JobRecord.workflow) == workflow)
        if (job_ids := filters.get("job_ids")) is not None:
            conditions.append(job_id.in_(job_ids))
        # `created_at` is always written by `utc_now()`, so UTC ISO-8601 strings sort by time.
        since, until, as_of = filters.get("since"), filters.get("until"), filters.get("as_of")
        for name, bound in (("since", since), ("until", until), ("as_of", as_of)):
            if bound is not None and (bound.tzinfo is None or bound.utcoffset() is None):
                raise ValueError(f"{name} must be timezone-aware")
        if since is not None:
            conditions.append(col(JobRecord.created_at) >= since.astimezone(UTC).isoformat())
        conditions += Store._before(JobRecord.created_at, until)
        conditions += Store._as_of_conditions(filters.get("ended"), as_of)
        for word in (filters.get("search") or "").split():
            matches = [
                col(column).icontains(word, autoescape=True)
                for column in (JobRecord.title, JobRecord.group_name, JobRecord.workflow)
            ]
            # IDs are stored as hex without dashes.
            if id_prefix := word.replace("-", ""):
                matches.append(
                    type_coerce(job_id, AutoString).istartswith(id_prefix, autoescape=True)
                )
            conditions.append(or_(*matches))
        if (related_to := filters.get("related_to")) is not None:
            parent = select(JobRecord.parent_job_id).where(job_id == related_to)
            conditions.append(
                or_(
                    col(JobRecord.parent_job_id) == related_to,
                    job_id == parent.correlate(None).scalar_subquery(),
                )
            )
        return conditions

    @staticmethod
    def _as_of_conditions(ended: bool | None, as_of: datetime | None) -> list[ColumnElement[bool]]:
        """Match jobs created before `as_of` whose `ended` was this at that time."""
        created = Store._before(JobRecord.created_at, as_of)
        ended_at = col(JobRecord.ended_at)
        if ended is None:
            return created
        if ended:
            return [*created, ended_at.is_not(None), *Store._before(JobRecord.ended_at, as_of)]
        still_open = and_(ended_at.is_(None), *created)
        if as_of is None:
            return [still_open]
        # Stating every bound in each half lets SQLite count with `ix_jobs_open` and
        # `ix_jobs_ended` instead of reading all history. `updated_at` is never before `ended_at`.
        bound = as_of.astimezone(UTC).isoformat()
        ended_since = and_(ended_at >= bound, col(JobRecord.updated_at) >= bound, *created)
        return [or_(still_open, ended_since)]

    @staticmethod
    def _job_sort_key(sort: JobSort, rating_kind: str | None) -> SQLColumnExpression[Any]:
        job_id = col(JobRecord.job_id)
        if sort == JobSort.CREATED:
            return col(JobRecord.created_at)
        if sort == JobSort.UPDATED:
            return col(JobRecord.updated_at)
        if sort == JobSort.COST:
            cost = select(func.sum(TurnRecord.cost_usd)).where(col(TurnRecord.job_id) == job_id)
            return cost.scalar_subquery()
        if sort == JobSort.RATING:
            rating = select(Store._rating()).where(col(EvaluationRecord.job_id) == job_id)
            if rating_kind is not None:
                rating = rating.where(col(EvaluationRecord.kind) == rating_kind)
            return rating.scalar_subquery()
        saved = select(
            JobActivityRecord.engine_seconds
            if sort == JobSort.ENGINE_TIME
            else JobActivityRecord.human_wait_seconds
        ).where(col(JobActivityRecord.job_id) == job_id)
        return saved.scalar_subquery()

    def count_jobs(self, **filters: Unpack[JobFilters]) -> int:
        """Count the jobs that `list_jobs` would return with these filters and no limit."""
        stmt = select(func.count()).select_from(JobRecord).where(*self._job_conditions(**filters))
        with self._read_session() as session:
            return session.exec(stmt).one()

    def job_phases(self, job_ids: Sequence[UUID]) -> dict[UUID, Phase]:
        """Probe phases without loading checkpoints, inputs or aggregate statistics."""
        stmt = select(JobRecord).options(
            load_only(
                cast(Any, JobRecord.job_id),
                cast(Any, JobRecord.ended_at),
                cast(Any, JobRecord.desired_state),
                cast(Any, JobRecord.last_error),
                raiseload=True,
            )
        )
        phases = {}
        with self._read_session() as session:
            for batch in batched(job_ids, _SQLITE_IN_BATCH, strict=False):
                query = stmt.where(col(JobRecord.job_id).in_(batch))
                for row, phase in self._job_page(session, query, None, None, 0):
                    phases[row.job_id] = phase
        for job_id in job_ids:
            if job_id not in phases:
                raise JobNotFoundError(f"Unknown job: {job_id}")
        return phases

    def list_job_snapshots(
        self,
        *,
        phase: Phase | None = None,
        sort: JobSort = JobSort.CREATED,
        descending: bool = True,
        rating_kind: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        **filters: Unpack[JobFilters],
    ) -> list[tuple[JobSummary, JobRecord]]:
        """Pair each summary with the job row already read for its checkpoint data.

        Sorting by rating averages only evaluations of `rating_kind`, if given. Sorting by engine
        time or human wait uses `saved_activity`, and puts jobs without it last.
        The rows omit `input_json`, which can be large.
        """
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        job_id = col(JobRecord.job_id)
        key = self._job_sort_key(sort, rating_kind)
        stmt = (
            select(JobRecord)
            .options(defer(cast(Any, JobRecord.input_json), raiseload=True))
            .where(*self._job_conditions(**filters))
            .order_by(
                (key.desc() if descending else key.asc()).nulls_last(),
                job_id.desc() if descending else job_id.asc(),
            )
        )
        warning_counts: dict[UUID, int] = {}
        cost_totals: dict[UUID, float | None] = {}
        with self._read_session() as session:
            page = self._job_page(session, stmt, phase, limit, offset)
            for batch in batched((row.job_id for row, _ in page), _SQLITE_IN_BATCH, strict=False):
                warning_counts.update(
                    session.exec(
                        select(EventRecord.job_id, func.count())
                        .where(
                            col(EventRecord.job_id).in_(batch),
                            col(EventRecord.type) == "job_warning",
                        )
                        .group_by(col(EventRecord.job_id))
                    ).all()
                )
                cost_totals.update(
                    session.exec(
                        select(TurnRecord.job_id, func.sum(TurnRecord.cost_usd))
                        .where(col(TurnRecord.job_id).in_(batch))
                        .group_by(col(TurnRecord.job_id))
                    ).all()
                )
        return [
            (
                JobSummary(
                    job_id=row.job_id,
                    workflow=row.workflow,
                    group=row.group_name,
                    title=row.title,
                    parent_job_id=row.parent_job_id,
                    phase=derived,
                    desired_state=row.desired_state,
                    last_error=row.last_error,
                    warning_count=warning_counts.get(row.job_id, 0),
                    cost_usd=cost_totals.get(row.job_id),
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                    ended_at=row.ended_at,
                ),
                row,
            )
            for row, derived in page
        ]

    def list_jobs(
        self,
        *,
        phase: Phase | None = None,
        sort: JobSort = JobSort.CREATED,
        descending: bool = True,
        limit: int | None = None,
        offset: int = 0,
        **filters: Unpack[JobFilters],
    ) -> list[JobSummary]:
        """List jobs with canonical phases derived directly from SQLite and per-job locks."""
        snapshots = self.list_job_snapshots(
            phase=phase, sort=sort, descending=descending, limit=limit, offset=offset, **filters
        )
        return [summary for summary, _ in snapshots]

    def list_groups(self) -> list[GroupSummary]:
        """Return every job group by name with its ended job count."""
        name = col(JobRecord.group_name)
        stmt = select(name, func.count(col(JobRecord.ended_at))).group_by(name).order_by(name)
        with self._read_session() as session:
            return [GroupSummary(name=name, ended_jobs=n) for name, n in session.exec(stmt)]

    def list_open_waits(
        self, *, group: str | None = None, workflow: str | None = None
    ) -> list[OpenWait]:
        """Return unanswered waits on jobs that can accept replies."""
        stmt = (
            select(WaitRecord, JobRecord)
            .join(JobRecord, col(JobRecord.job_id) == col(WaitRecord.job_id))
            .where(
                col(WaitRecord.answered_at).is_(None),
                col(JobRecord.ended_at).is_(None),
                col(JobRecord.desired_state) != DesiredState.ABANDONED,
                col(JobRecord.last_error).is_(None),
            )
        )
        if group is not None:
            stmt = stmt.where(col(JobRecord.group_name) == group)
        if workflow is not None:
            stmt = stmt.where(col(JobRecord.workflow) == workflow)
        stmt = stmt.order_by(
            col(WaitRecord.opened_at).asc(),
            col(WaitRecord.job_id).asc(),
            col(WaitRecord.wait_id).asc(),
        )
        with self._read_session() as session:
            rows = session.exec(stmt).all()
        result: list[OpenWait] = []
        for wait, job in rows:
            try:
                parsed = parse_wait(wait.wait_json)
            except ValidationError as exc:
                raise EngineError(
                    f"Corrupt stored wait {wait.wait_id!r} on job {job.job_id}: {exc}"
                ) from exc
            result.append(
                OpenWait(
                    job_id=job.job_id,
                    workflow=job.workflow,
                    group=job.group_name,
                    title=job.title,
                    wait_id=wait.wait_id,
                    node=wait.node,
                    session_name=wait.session_name,
                    opened_at=wait.opened_at,
                    wait=parsed,
                )
            )
        return result

    @staticmethod
    def _add_event[E: EventBase](
        session: Session, job_id: UUID, event_cls: type[E], **fields: Any
    ) -> E:
        """Add the job's next validated event to the open write transaction."""
        latest = session.exec(
            select(func.max(EventRecord.seq)).where(col(EventRecord.job_id) == job_id)
        ).one()
        seq = int(latest or 0) + 1
        event = event_cls(seq=seq, ts=datetime.now(UTC), job_id=job_id, **fields)
        session.add(_event_record(event))
        return event

    def append_event[E: EventBase](self, job_id: UUID, event_cls: type[E], **fields: Any) -> E:
        """Atomically allocate the next per-job `seq` and insert a validated event record."""
        with self._write_session() as session:
            event = self._add_event(session, job_id, event_cls, **fields)
            session.commit()
        return event

    def has_turn_completed_event(self, turn: TurnRecord) -> bool:
        """Check for the terminal event for this specific attempt."""
        stmt = (
            select(EventRecord.id)
            .where(
                EventRecord.job_id == turn.job_id,
                EventRecord.type == "turn_completed",
                func.json_extract(EventRecord.payload_json, "$.turn_key") == turn.turn_key,
                func.json_extract(EventRecord.payload_json, "$.attempt") == turn.attempt,
            )
            .limit(1)
        )
        with self._read_session() as session:
            return session.exec(stmt).first() is not None

    def list_job_events(
        self,
        job_id: UUID,
        *,
        after_seq: int = 0,
        limit: int | None = None,
        types: Collection[str] | None = None,
    ) -> list[EventRecord]:
        """Return persisted event rows for `job_id` with `seq > after_seq`, optionally by type."""
        if after_seq < 0:
            raise ValueError(f"after_seq must be >= 0, got {after_seq}")
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        stmt = (
            select(EventRecord)
            .where(col(EventRecord.job_id) == job_id, col(EventRecord.seq) > after_seq)
            .order_by(col(EventRecord.seq).asc())
        )
        if types is not None:
            stmt = stmt.where(col(EventRecord.type).in_(types))
        if limit is not None:
            stmt = stmt.limit(limit)
        with self._read_session() as session:
            return list(session.exec(stmt).all())

    def event_payloads_for_jobs(
        self, job_ids: Sequence[UUID], *, types: Collection[str]
    ) -> dict[UUID, list[str]]:
        """Batch event payloads by job, preserving each job's sequence order."""
        result: dict[UUID, list[str]] = {}
        type_filter = tuple(dict.fromkeys(types))
        if not type_filter:
            return result
        batch_size = max(1, _SQLITE_IN_BATCH - len(type_filter))
        with self._read_session() as session:
            for batch in batched(dict.fromkeys(job_ids), batch_size, strict=False):
                stmt = (
                    select(EventRecord.job_id, EventRecord.payload_json)
                    .where(
                        col(EventRecord.job_id).in_(batch),
                        col(EventRecord.type).in_(type_filter),
                    )
                    .order_by(col(EventRecord.job_id), col(EventRecord.seq))
                )
                for job_id, payload in session.exec(stmt):
                    result.setdefault(job_id, []).append(payload)
        return result

    def list_events_after(self, *, after_id: int = 0, limit: int = 500) -> list[EventRecord]:
        """Return persisted event rows across all jobs with `id > after_id`."""
        if after_id < 0:
            raise ValueError(f"after_id must be >= 0, got {after_id}")
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        stmt = (
            select(EventRecord)
            .where(col(EventRecord.id) > after_id)
            .order_by(col(EventRecord.id).asc())
            .limit(limit)
        )
        with self._read_session() as session:
            return list(session.exec(stmt).all())

    def count_job_warnings(self, job_id: UUID) -> int:
        """Return total `job_warning` events persisted for `job_id`."""
        with self._read_session() as session:
            total = session.exec(
                select(func.count()).where(
                    col(EventRecord.job_id) == job_id,
                    col(EventRecord.type) == "job_warning",
                )
            ).one()
            return int(total or 0)

    def sum_job_cost_usd(self, job_id: UUID) -> float | None:
        """Return summed USD cost across turns with reported cost for `job_id`, or `None`."""
        with self._read_session() as session:
            total = session.exec(
                select(func.sum(TurnRecord.cost_usd)).where(col(TurnRecord.job_id) == job_id)
            ).one()
            return float(total) if total is not None else None

    def latest_event_id(self) -> int:
        """Return the highest global `events.id` persisted in `engine.db` (or `0`)."""
        with self._read_session() as session:
            latest = session.exec(select(func.max(EventRecord.id))).one()
            return int(latest or 0)

    def latest_job_failure(self, job_id: UUID) -> JobFailedEvent | None:
        """Return the latest `job_failed` event unless a later start/resume superseded it."""
        stmt = (
            select(EventRecord.payload_json)
            .where(
                col(EventRecord.job_id) == job_id,
                col(EventRecord.type).in_(("job_failed", "job_resumed", "job_started")),
            )
            .order_by(col(EventRecord.seq).desc())
            .limit(1)
        )
        with self._read_session() as session:
            payload = session.exec(stmt).first()
        event = parse_run_event(payload) if payload is not None else None
        return event if isinstance(event, JobFailedEvent) else None

    def transition_desired_state(
        self,
        job_id: UUID,
        desired_state: DesiredState,
        *,
        allowed_from: tuple[DesiredState, ...],
        clear_last_error: bool = False,
        fresh_retry_turn: TurnRecord | None = None,
    ) -> StateTransition:
        """Atomically validate and update `desired_state` inside a single write transaction.

        `fresh_retry_turn` also rebinds its session to that reserved turn's replacement handle.
        """
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            if job.ended_at is not None:
                raise JobStateError(f"Job {job_id} has already ended")
            if job.desired_state not in allowed_from:
                raise JobStateError(
                    f"Cannot transition job {job_id} from {str(job.desired_state)!r} "
                    f"to {str(desired_state)!r}"
                )
            previous_state = job.desired_state
            had_error = job.last_error is not None
            job.desired_state = desired_state
            if clear_last_error:
                # Resume can arrive before the supervisor removes the old queue entry.
                if previous_state != DesiredState.ACTIVE or had_error:
                    session.exec(delete(StepQueueEntry).where(col(StepQueueEntry.job_id) == job_id))
                job.last_error = None
            if fresh_retry_turn is not None:
                record = session.get(SessionRecord, (job_id, fresh_retry_turn.session_name))
                if record is None:
                    raise EngineError(
                        f"Missing session row {fresh_retry_turn.session_name!r} for job {job_id}"
                    )
                record.al_handle = fresh_retry_turn.al_handle
                session.add(fresh_retry_turn)
            job.updated_at = utc_now()
            session.commit()
            return StateTransition(previous_state=previous_state, had_error=had_error, job=job)

    def mark_ended(
        self,
        job_id: UUID,
        *,
        expected_desired_states: tuple[DesiredState, ...] = (
            DesiredState.ACTIVE,
            DesiredState.PAUSED,
        ),
    ) -> EndResult:
        """Atomically stamp `ended_at` iff unset and `desired_state` matches expected states."""
        now = utc_now()
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            if job.ended_at is not None:
                return EndResult(newly_ended=False, ended_at=job.ended_at)
            if job.desired_state not in expected_desired_states:
                return EndResult(newly_ended=False, ended_at=None)
            job.ended_at = now
            job.updated_at = now
            session.commit()
            return EndResult(newly_ended=True, ended_at=now)

    def set_last_error(self, job_id: UUID, error: str) -> None:
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            job.last_error = error
            job.updated_at = utc_now()
            session.commit()

    def record_wait(
        self,
        *,
        job_id: UUID,
        wait_id: str,
        node: str,
        task_id: str,
        ordinal: int,
        wait: Wait,
        turn_key: str | None = None,
        agent_session: SessionRecord | None = None,
    ) -> None:
        """Insert a wait and its opened event in one transaction, unless already recorded."""
        with self._write_session() as session:
            inserted = session.exec(
                sqlite_insert(WaitRecord)
                .values(
                    job_id=job_id,
                    wait_id=wait_id,
                    node=node,
                    session_name=agent_session.session_name if agent_session is not None else None,
                    task_id=task_id,
                    ordinal=ordinal,
                    wait_json=wait.model_dump_json(),
                    turn_key=turn_key,
                    opened_at=utc_now(),
                )
                .on_conflict_do_nothing()
            )
            if not inserted.rowcount:
                return
            fields = {"wait_id": wait_id, "node": node, "wait": wait}
            if agent_session is None:
                self._add_event(session, job_id, WaitOpenedEvent, **fields)
            else:
                self._add_event(
                    session,
                    job_id,
                    AgentWaitOpenedEvent,
                    session_name=agent_session.session_name,
                    agent=agent_session.agent,
                    **fields,
                )
            session.commit()

    def get_wait(self, job_id: UUID, wait_id: str) -> WaitRecord | None:
        with self._read_session() as session:
            return session.get(WaitRecord, (job_id, wait_id))

    def get_wait_by_task(self, job_id: UUID, task_id: str, ordinal: int) -> WaitRecord | None:
        with self._read_session() as session:
            return session.exec(
                select(WaitRecord).where(
                    col(WaitRecord.job_id) == job_id,
                    col(WaitRecord.task_id) == task_id,
                    col(WaitRecord.ordinal) == ordinal,
                )
            ).one_or_none()

    def list_waits(self, job_id: UUID) -> list[WaitRecord]:
        with self._read_session() as session:
            return list(
                session.exec(
                    select(WaitRecord)
                    .where(col(WaitRecord.job_id) == job_id)
                    .order_by(col(WaitRecord.opened_at).asc(), col(WaitRecord.ordinal).asc())
                ).all()
            )

    def list_unanswered_waits(self, job_id: UUID) -> list[WaitRecord]:
        with self._read_session() as session:
            return list(
                session.exec(
                    select(WaitRecord)
                    .where(
                        col(WaitRecord.job_id) == job_id,
                        col(WaitRecord.answered_at).is_(None),
                    )
                    .order_by(col(WaitRecord.opened_at).asc(), col(WaitRecord.ordinal).asc())
                ).all()
            )

    def record_reply(self, job_id: UUID, wait_id: str, reply: WaitReply) -> bool:
        """Answer a replyable wait and append its event in one transaction; True iff updated."""
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            validate_job_replyable(job)
            result = session.exec(
                update(WaitRecord)
                .where(
                    col(WaitRecord.job_id) == job_id,
                    col(WaitRecord.wait_id) == wait_id,
                    col(WaitRecord.answered_at).is_(None),
                )
                .values(reply_json=reply.model_dump_json(), answered_at=utc_now())
                .returning(col(WaitRecord.node))
            )
            node = result.scalar_one_or_none()
            if node is None:
                return False
            self._add_event(
                session, job_id, ReplyRecordedEvent, wait_id=wait_id, node=node, reply=reply
            )
            session.commit()
            return True

    def delete_unanswered_wait(self, job_id: UUID, wait_id: str) -> bool:
        """Delete a stale unanswered wait row; return True iff deleted."""
        with self._write_session() as session:
            result = session.exec(
                delete(WaitRecord).where(
                    col(WaitRecord.job_id) == job_id,
                    col(WaitRecord.wait_id) == wait_id,
                    col(WaitRecord.answered_at).is_(None),
                )
            )
            session.commit()
            return bool(result.rowcount)

    def get_replies(self, job_id: UUID, wait_ids: Sequence[str]) -> dict[str, str]:
        if not wait_ids:
            return {}
        with self._read_session() as session:
            rows = session.exec(
                select(WaitRecord.wait_id, WaitRecord.reply_json).where(
                    col(WaitRecord.job_id) == job_id,
                    col(WaitRecord.wait_id).in_(wait_ids),
                    col(WaitRecord.reply_json).is_not(None),
                )
            ).all()
        return {wait_id: raw for wait_id, raw in rows if raw is not None}

    def get_session(self, job_id: UUID, session_name: str) -> SessionRecord | None:
        with self._read_session() as session:
            return session.get(SessionRecord, (job_id, session_name))

    def get_latest_turn(self, job_id: UUID, turn_key: str) -> TurnRecord | None:
        with self._read_session() as session:
            return session.exec(
                select(TurnRecord)
                .where(col(TurnRecord.job_id) == job_id, col(TurnRecord.turn_key) == turn_key)
                .order_by(col(TurnRecord.attempt).desc())
                .limit(1)
            ).one_or_none()

    def list_latest_session_turns(self, job_id: UUID) -> list[tuple[SessionRecord, TurnRecord]]:
        """Return `(session, turn)` for the latest attempt of each turn_key on `job_id`."""
        with self._read_session() as session:
            sessions = {
                row.session_name: row
                for row in session.exec(
                    select(SessionRecord).where(col(SessionRecord.job_id) == job_id)
                ).all()
            }
            turns = session.exec(
                select(TurnRecord)
                .where(col(TurnRecord.job_id) == job_id)
                .order_by(col(TurnRecord.attempt).asc())
            ).all()
        latest = {turn.turn_key: turn for turn in turns}
        result: list[tuple[SessionRecord, TurnRecord]] = []
        for turn in latest.values():
            record = sessions.get(turn.session_name)
            if record is None:
                raise EngineError(
                    f"Missing session row {turn.session_name!r} for turn {turn.turn_key!r} "
                    f"on job {job_id}"
                )
            result.append((record, turn))
        return result

    def list_active_turns(self, job_id: UUID) -> list[TurnRecord]:
        with self._read_session() as session:
            return list(
                session.exec(
                    select(TurnRecord)
                    .where(
                        col(TurnRecord.job_id) == job_id,
                        col(TurnRecord.status).in_((TurnStatus.RESERVED, TurnStatus.RUNNING)),
                    )
                    .order_by(col(TurnRecord.created_at).asc(), col(TurnRecord.attempt).asc())
                ).all()
            )

    def is_initial_session_turn(
        self, job_id: UUID, al_handle: str, turn_key: str, attempt: int
    ) -> bool:
        """True iff no other turn row shares this Agent Layer handle."""
        stmt = (
            select(TurnRecord.job_id)
            .where(
                col(TurnRecord.job_id) == job_id,
                col(TurnRecord.al_handle) == al_handle,
                or_(col(TurnRecord.turn_key) != turn_key, col(TurnRecord.attempt) != attempt),
            )
            .limit(1)
        )
        with self._read_session() as session:
            return session.exec(stmt).first() is None

    def is_first_turn_of_session(self, job_id: UUID, session_name: str, turn_key: str) -> bool:
        """True iff this session has no completed turns and no other turn_key."""
        stmt = (
            select(TurnRecord.job_id)
            .where(
                col(TurnRecord.job_id) == job_id,
                col(TurnRecord.session_name) == session_name,
                or_(
                    col(TurnRecord.turn_key) != turn_key,
                    col(TurnRecord.status) == TurnStatus.COMPLETED,
                ),
            )
            .limit(1)
        )
        with self._read_session() as session:
            return session.exec(stmt).first() is None

    def create_session_and_turn(self, session_record: SessionRecord, turn: TurnRecord) -> None:
        """Atomically record a newly reserved session and its first turn."""
        with self._write_session() as session:
            session.add_all((session_record, turn))
            session.commit()

    def update_session_handle_and_create_turn(
        self, job_id: UUID, session_name: str, al_handle: str, turn: TurnRecord
    ) -> SessionRecord:
        """Atomically replace a dead initial handle (keeping session_id immutable) and add turn."""
        with self._write_session() as session:
            record = session.get(SessionRecord, (job_id, session_name))
            if record is None:
                raise EngineError(f"Unknown session {session_name!r} for job {job_id}")
            record.al_handle = al_handle
            session.add(turn)
            session.commit()
            return record

    def create_turn(self, turn: TurnRecord) -> None:
        with self._write_session() as session:
            session.add(turn)
            session.commit()

    def finalize_turn(
        self,
        job_id: UUID,
        turn_key: str,
        attempt: int,
        status: TurnTerminalStatus,
        *,
        usage: TurnUsage | None = None,
    ) -> bool:
        """Atomically transition an active (`reserved`/`running`) turn to a terminal status."""
        values: dict[str, Any] = {"status": status, "completed_at": utc_now()}
        if usage is not None:
            values["cost_usd"] = usage.cost_usd
            values["usage_json"] = usage.model_dump_json(exclude_none=True)
        with self._write_session() as session:
            result = session.exec(
                update(TurnRecord)
                .where(
                    col(TurnRecord.job_id) == job_id,
                    col(TurnRecord.turn_key) == turn_key,
                    col(TurnRecord.attempt) == attempt,
                    col(TurnRecord.status).in_((TurnStatus.RESERVED, TurnStatus.RUNNING)),
                )
                .values(**values)
            )
            session.commit()
            return bool(result.rowcount)

    def claim_turn_for_launch(
        self,
        job_id: UUID,
        turn_key: str,
        attempt: int,
        *,
        cancel_if_inactive: bool,
    ) -> LaunchClaim:
        """Atomically verify job is active and turn is `reserved` before launching."""
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            turn = session.get(TurnRecord, (job_id, turn_key, attempt))
            if turn is None:
                raise EngineError(f"Unknown turn {turn_key!r} (attempt {attempt}) for job {job_id}")
            if job.ended_at is not None or job.desired_state != DesiredState.ACTIVE:
                cancelled_now = False
                if cancel_if_inactive and turn.status == TurnStatus.RESERVED:
                    turn.status = TurnStatus.CANCELLED
                    turn.completed_at = utc_now()
                    session.commit()
                    cancelled_now = True
                return LaunchClaim(
                    can_launch=False,
                    turn=turn,
                    desired_state=job.desired_state,
                    cancelled_now=cancelled_now,
                )
            return LaunchClaim(
                can_launch=turn.status == TurnStatus.RESERVED,
                turn=turn,
                desired_state=job.desired_state,
                cancelled_now=False,
            )

    def mark_turn_running(
        self,
        job_id: UUID,
        turn_key: str,
        attempt: int,
        *,
        al_handle: str,
        al_invocation_id: str,
    ) -> RunningTransition:
        """Atomically promote a `reserved` turn to `running` without overwriting terminal states."""
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            turn = session.get(TurnRecord, (job_id, turn_key, attempt))
            if turn is None:
                raise EngineError(f"Unknown turn {turn_key!r} (attempt {attempt}) for job {job_id}")
            if turn.status != TurnStatus.RESERVED:
                return RunningTransition(
                    transitioned=False,
                    turn=turn,
                    desired_state=job.desired_state,
                )
            turn.status = TurnStatus.RUNNING
            turn.al_handle = al_handle
            turn.al_invocation_id = al_invocation_id
            session.commit()
            return RunningTransition(
                transitioned=True,
                turn=turn,
                desired_state=job.desired_state,
            )

    def mark_turn_failed(self, job_id: UUID, turn_key: str, attempt: int) -> TurnRecord:
        """Mark a completed turn failed after post-turn validation rejects its outcome."""
        with self._write_session() as session:
            turn = session.get(TurnRecord, (job_id, turn_key, attempt))
            if turn is None:
                raise EngineError(f"Unknown turn {turn_key!r} (attempt {attempt}) for job {job_id}")
            turn.status = TurnStatus.FAILED
            if turn.completed_at is None:
                turn.completed_at = utc_now()
            session.commit()
            return turn

    def sync_evaluations(self, job_id: UUID, evaluations: Sequence[Evaluation]) -> None:
        """Insert any completed evaluations not yet persisted for `job_id`."""
        if not evaluations:
            return
        with self._write_session() as session:
            existing = set(
                session.exec(
                    select(EvaluationRecord.kind, EvaluationRecord.rater).where(
                        col(EvaluationRecord.job_id) == job_id
                    )
                ).all()
            )
            now = utc_now()
            added = False
            for item in evaluations:
                key = (item.kind, item.rater)
                if key in existing:
                    continue
                assert item.agent.model is not None
                record = EvaluationRecord(
                    job_id=job_id,
                    kind=item.kind,
                    rubric_version=item.rubric_version,
                    rater=item.rater,
                    agent=item.agent.agent,
                    model=item.agent.model,
                    reasoning_effort=item.agent.reasoning_effort,
                    summary=item.summary,
                    created_at=now,
                )
                session.add(record)
                session.flush()
                assert record.id is not None
                for category, score in sorted(item.scores.items()):
                    session.add(
                        EvaluationScoreRecord(
                            evaluation_id=record.id,
                            category=category,
                            score=float(score),
                        )
                    )
                existing.add(key)
                added = True
            if added:
                session.commit()

    def missing_activity(self, **filters: Unpack[JobFilters]) -> list[tuple[UUID, Phase, str]]:
        """Catch-up needs only the end of each timeline, not summaries, warnings or costs."""
        filters["ended"] = True
        stmt = select(JobRecord.job_id, JobRecord.desired_state, JobRecord.ended_at).where(
            *self._job_conditions(**filters),
            col(JobRecord.job_id).not_in(select(JobActivityRecord.job_id)),
        )
        with self._read_session() as session:
            return [
                (jid, ended_phase(DesiredState(state)), end)
                for jid, state, end in session.exec(stmt)
                if end is not None
            ]

    def saved_activity(self, job_ids: Sequence[UUID]) -> dict[UUID, JobActivity]:
        """Return the saved activity of ended jobs, omitting jobs that have none yet."""
        result: dict[UUID, JobActivity] = {}
        with self._read_session() as session:
            for batch in batched(job_ids, _SQLITE_IN_BATCH, strict=False):
                stmt = select(JobActivityRecord).where(col(JobActivityRecord.job_id).in_(batch))
                for row in session.exec(stmt):
                    result[row.job_id] = JobActivity(**row.model_dump(exclude={"job_id"}))
        return result

    def save_activity(self, activity: Mapping[UUID, JobActivity]) -> None:
        """Save the final activity of ended jobs. It never changes, so existing rows are kept."""
        if not activity:
            return
        rows = [{"job_id": job_id, **item.model_dump()} for job_id, item in activity.items()]
        with self._write_session() as session:
            session.connection().execute(
                sqlite_insert(JobActivityRecord).on_conflict_do_nothing(), rows
            )
            session.commit()

    def ended_stats_summary(self, **filters: Unpack[JobFilters]) -> StatsSummary:
        """Total the matching ended jobs in SQL, taking their times from `saved_activity`."""
        filters["ended"] = True
        scope = self._job_conditions(**filters)
        job_id = col(JobRecord.job_id)
        abandoned = col(JobRecord.desired_state) == DesiredState.ABANDONED
        ended_stmt = (
            select(
                abandoned,
                func.count(),
                func.sum(JobActivityRecord.engine_seconds),
                func.sum(JobActivityRecord.human_wait_seconds),
            )
            .outerjoin(JobActivityRecord, col(JobActivityRecord.job_id) == job_id)
            .where(*scope)
            .group_by(abandoned)
        )
        # Selecting IDs first lets SQLite use an index instead of reading every wide job row.
        in_scope = select(job_id).where(*scope).correlate(None)
        # An unreadable summary loses only its own job's flags.
        summary = col(JobRecord.checkpoint_summary_json)
        stat = func.json_each(
            case((func.json_valid(summary) == 1, summary)), "$.workflow_stats"
        ).table_valued("key", "type")
        flags_stmt = (
            select(stat.c.key, func.count())
            .select_from(JobRecord)
            .join(stat, true())
            .where(
                job_id.in_(in_scope.where(abandoned)),
                stat.c.type == "true",
                func.typeof(stat.c.key) == "text",  # a list's keys are numbers
            )
            .group_by(stat.c.key)
        )
        # A join would let SQLite read every turn and rating before checking its job.
        cost_stmt = select(func.sum(TurnRecord.cost_usd)).where(
            col(TurnRecord.job_id).in_(in_scope)
        )
        jobs = (
            select(EvaluationRecord.kind, self._rating().label("score"))
            .where(col(EvaluationRecord.job_id).in_(in_scope))
            .group_by(col(EvaluationRecord.job_id), col(EvaluationRecord.kind))
            .subquery()
        )
        average_stmt = select(jobs.c.kind, func.avg(jobs.c.score), func.count()).group_by(
            jobs.c.kind
        )
        with self._read_session() as session:
            ended = session.exec(ended_stmt).all()
            flags = {key: int(count) for key, count in session.exec(flags_stmt)}
            return StatsSummary(
                cost_usd=session.exec(cost_stmt).one(),
                engine_seconds=sum(row[2] or 0 for row in ended),
                human_wait_seconds=sum(row[3] or 0 for row in ended),
                phases=[
                    PhaseStats(phase=Phase.ABANDONED, jobs=count, flags=flags)
                    if is_abandoned
                    else PhaseStats(phase=Phase.COMPLETED, jobs=count, flags={})
                    for is_abandoned, count, _, _ in ended
                ],
                evaluations=[
                    EvaluationAverage(kind=name, average=average, jobs=count)
                    for name, average, count in session.exec(average_stmt)
                ],
            )

    @staticmethod
    def _rating() -> ColumnElement[float]:
        """Average each evaluation's scores first so each rater has equal weight."""
        score = select(func.avg(EvaluationScoreRecord.score)).where(
            col(EvaluationScoreRecord.evaluation_id) == col(EvaluationRecord.id)
        )
        return func.avg(score.scalar_subquery())

    def average_ratings(self, kind: str, **filters: Unpack[JobFilters]) -> dict[UUID, float]:
        """Average the `kind` ratings that each matching job had by `as_of`."""
        job_id = col(EvaluationRecord.job_id)
        stmt = (
            select(job_id, self._rating())
            .where(
                col(EvaluationRecord.kind) == kind,
                job_id.in_(select(JobRecord.job_id).where(*self._job_conditions(**filters))),
                *self._before(EvaluationRecord.created_at, filters.get("as_of")),
            )
            .group_by(job_id)
        )
        with self._read_session() as session:
            return dict(session.exec(stmt).all())

    def list_evaluations(
        self, job_ids: Sequence[UUID], *, as_of: datetime | None = None
    ) -> dict[UUID, list[EvaluationStats]]:
        """Load ratings and scores together, below SQLite's host parameter limit."""
        if not job_ids:
            return {}
        result: dict[UUID, list[EvaluationStats]] = {}
        score = EvaluationScoreRecord
        with self._read_session() as session:
            for batch in batched(dict.fromkeys(job_ids), _SQLITE_IN_BATCH, strict=False):
                # Evaluation requires scores and sync_evaluations commits them with the rating.
                rows = session.exec(
                    select(EvaluationRecord, score.category, score.score)
                    .join(score)
                    .where(
                        col(EvaluationRecord.job_id).in_(batch),
                        *self._before(EvaluationRecord.created_at, as_of),
                    )
                    .order_by(col(EvaluationRecord.id), col(score.category))
                )
                for _, group in groupby(rows, key=lambda row: row[0].id):
                    ratings = list(group)
                    record = ratings[0][0]
                    result.setdefault(record.job_id, []).append(
                        EvaluationStats(
                            **record.model_dump(exclude={"id", "job_id"}),
                            scores={category: score for _, category, score in ratings},
                        )
                    )
        return result
