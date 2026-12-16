"""SQLModel job/session/turn/wait store delegating per-job paths and locks to `JobDir`."""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from itertools import batched, groupby
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import (
    Column,
    Connection,
    Engine,
    ForeignKey,
    Index,
    Integer,
    UniqueConstraint,
    delete,
    event,
    func,
    text,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased, registry
from sqlmodel import Field, MetaData, Session, SQLModel, col, create_engine, or_, select, update
from sqlmodel.sql.expression import SelectOfScalar
from sqlmodel.sql.sqltypes import AutoString

from castle_steward_engine.errors import (
    DuplicateDeviceError,
    EngineError,
    ErrorKind,
    InvalidDeviceError,
    JobNotFoundError,
    JobStateError,
    SchemaVersionError,
    TurnTerminalStatus,
)
from castle_steward_engine.events import EventBase, TurnUsage
from castle_steward_engine.job_dir import (
    DEFAULT_JOB_LOCK_RETRY_ATTEMPTS,
    JobDir,
    default_state_dir,
)
from castle_steward_engine.status import (
    CheckpointSummary,
    DesiredState,
    EvaluationStats,
    JobSummary,
    OpenWait,
    Phase,
    TurnStatus,
    derive_phase,
)
from castle_steward_engine.urls import normalize_device_url
from castle_steward_engine.version import SCHEMA_EPOCH
from castle_steward_engine.waits import parse_wait
from castle_steward_engine.workflow import AgentSpec, Evaluation, validate_allowed_skills

logger = logging.getLogger(__name__)

# Allow concurrent readers/writers to wait up to 30s on SQLite WAL busy contention.
SQLITE_BUSY_TIMEOUT_SECONDS = 30.0
SQLITE_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA foreign_keys=ON",
)

_NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class _StoreBase(
    SQLModel,
    registry=registry(metadata=MetaData(naming_convention=_NAMING_CONVENTION)),
):
    pass


METADATA = _StoreBase.metadata


class DeviceRecord(_StoreBase, table=True):
    __tablename__ = "devices"
    __table_args__ = (UniqueConstraint("url", name="uq_devices_url"),)

    device_id: UUID = Field(primary_key=True)
    name: str
    url: str
    created_at: str
    updated_at: str


class StepQueueEntry(_StoreBase, table=True):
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


class JobRecord(_StoreBase, table=True):
    __tablename__ = "jobs"
    __table_args__ = (
        Index(
            "uq_jobs_active_lock_path",
            "lock_path",
            unique=True,
            sqlite_where=text("ended_at IS NULL AND lock_path IS NOT NULL"),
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


def validate_job_replyable(job: JobRecord) -> None:
    """Raise `JobStateError` if `job` is ended, abandoning, or failed."""
    if job.ended_at is not None:
        raise JobStateError(f"Cannot reply to ended job {job.job_id}")
    if job.desired_state == DesiredState.ABANDONED:
        raise JobStateError(f"Cannot reply to job {job.job_id} while it is being abandoned")
    if job.last_error is not None:
        raise JobStateError(f"Cannot reply to failed job {job.job_id}. Resume the job first.")


class EventRecord(_StoreBase, table=True):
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


class WaitRecord(_StoreBase, table=True):
    __tablename__ = "waits"
    __table_args__ = (
        UniqueConstraint("job_id", "task_id", "ordinal", name="uq_waits_job_task_ordinal"),
    )

    job_id: UUID = Field(primary_key=True)
    wait_id: str = Field(primary_key=True)
    node: str
    session_name: str | None = None
    task_id: str
    ordinal: int
    wait_json: str
    opened_at: str
    reply_json: str | None = None
    answered_at: str | None = None


class SessionRecord(_StoreBase, table=True):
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

    @property
    def agent(self) -> AgentSpec:
        return AgentSpec.model_validate_json(self.agent_json)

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


class TurnRecord(_StoreBase, table=True):
    __tablename__ = "turns"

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


class EvaluationRecord(_StoreBase, table=True):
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


class EvaluationScoreRecord(_StoreBase, table=True):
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


@dataclass(frozen=True)
class StateTransition:
    """Result of an atomic `jobs.desired_state` update."""

    previous_state: DesiredState
    had_error: bool
    job: JobRecord


@dataclass(frozen=True)
class JobFailureInfo:
    """Structured metadata from the latest `job_failed` event since last start/resume."""

    error_kind: ErrorKind | None
    al_invocation_id: str | None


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


INCLUDE_TABLES: frozenset[str] = frozenset(METADATA.tables)


def include_name(name: str | None, type_: str, parent_names: Mapping[Any, str | None]) -> bool:
    """Filter Alembic reflection strictly to engine-owned tables (ignoring LangGraph tables)."""
    del parent_names
    return type_ != "table" or name in INCLUDE_TABLES


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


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
    def _commit_job(session: Session, job: JobRecord, *, conflict: str) -> None:
        """Commit `job`, turning a unique-index violation into `JobStateError`.

        `uq_jobs_active_lock_path` is what enforces checkout exclusivity; this only names the
        active job that holds `job.lock_path`, falling back to `conflict` when none does.
        """
        job_id, lock_path = job.job_id, job.lock_path
        try:
            session.commit()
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

    def create_job(
        self,
        job_id: UUID,
        *,
        workflow: str,
        input_json: str,
        group: str = "",
        title: str | None = None,
        target_path: str | None = None,
        lock_path: str | None = None,
        engine_version: str | None = None,
    ) -> JobRecord:
        now = utc_now()
        job = JobRecord(
            job_id=job_id,
            workflow=workflow,
            group_name=group,
            title=title,
            target_path=target_path,
            lock_path=lock_path,
            input_json=input_json,
            desired_state=DesiredState.ACTIVE,
            created_at=now,
            updated_at=now,
            engine_version=engine_version,
        )
        with self._write_session() as session:
            session.add(job)
            self._commit_job(session, job, conflict=f"Job {job_id} already exists")
        return job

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
            self._commit_job(
                session, job, conflict=f"Checkout {resolved} is already locked by another job"
            )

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

    def list_jobs(
        self,
        *,
        phase: Phase | None = None,
        group: str | None = None,
        workflow: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[JobSummary]:
        """List jobs with canonical phases derived directly from SQLite and per-job locks.

        `since` (inclusive) and `until` (exclusive) bound `created_at`.
        """
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        stmt = select(JobRecord)
        if group is not None:
            stmt = stmt.where(col(JobRecord.group_name) == group)
        if workflow is not None:
            stmt = stmt.where(col(JobRecord.workflow) == workflow)
        # `created_at` is always written by `utc_now()`, so UTC ISO-8601 strings sort by time.
        for name, bound in (("since", since), ("until", until)):
            if bound is not None and (bound.tzinfo is None or bound.utcoffset() is None):
                raise ValueError(f"{name} must be timezone-aware")
        if since is not None:
            stmt = stmt.where(col(JobRecord.created_at) >= since.astimezone(UTC).isoformat())
        if until is not None:
            stmt = stmt.where(col(JobRecord.created_at) < until.astimezone(UTC).isoformat())
        stmt = stmt.order_by(col(JobRecord.created_at).desc(), col(JobRecord.job_id).desc())
        with self._read_session() as session:
            rows = list(session.exec(stmt).all())
            unanswered_ids = set(
                session.exec(
                    select(WaitRecord.job_id)
                    .where(col(WaitRecord.answered_at).is_(None))
                    .distinct()
                ).all()
            )
            warning_counts = dict(
                session.exec(
                    select(EventRecord.job_id, func.count())
                    .where(col(EventRecord.type) == "job_warning")
                    .group_by(col(EventRecord.job_id))
                ).all()
            )
            cost_totals = dict(
                session.exec(
                    select(TurnRecord.job_id, func.sum(TurnRecord.cost_usd)).group_by(
                        col(TurnRecord.job_id)
                    )
                ).all()
            )
        summaries: list[JobSummary] = []
        for row in rows:
            derived = derive_phase(
                ended_at=row.ended_at,
                desired_state=row.desired_state,
                running=False if row.ended_at is not None else self.is_running(row.job_id),
                last_error=row.last_error,
                has_unanswered_waits=row.job_id in unanswered_ids,
            )
            if phase is not None and derived != phase:
                continue
            raw_cost = cost_totals.get(row.job_id)
            summaries.append(
                JobSummary(
                    job_id=row.job_id,
                    workflow=row.workflow,
                    group=row.group_name,
                    title=row.title,
                    phase=derived,
                    desired_state=row.desired_state,
                    last_error=row.last_error,
                    warning_count=int(warning_counts.get(row.job_id, 0)),
                    cost_usd=float(raw_cost) if raw_cost is not None else None,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                    ended_at=row.ended_at,
                )
            )
        sliced = summaries[offset:]
        return sliced[:limit] if limit is not None else sliced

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

    def append_event[E: EventBase](self, job_id: UUID, event_cls: type[E], **fields: Any) -> E:
        """Atomically allocate the next per-job `seq` and insert a validated event record."""
        with self._write_session() as session:
            latest = session.exec(
                select(func.max(EventRecord.seq)).where(col(EventRecord.job_id) == job_id)
            ).one()
            seq = int(latest or 0) + 1
            event = event_cls(seq=seq, ts=datetime.now(UTC), job_id=job_id, **fields)
            session.add(
                EventRecord(
                    job_id=job_id,
                    seq=seq,
                    ts=event.ts.isoformat(),
                    type=event.type,
                    payload_json=event.model_dump_json(),
                )
            )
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

    def latest_job_failure(self, job_id: UUID) -> JobFailureInfo | None:
        """Return structured metadata for the latest `job_failed` event since last start/resume."""
        stmt = (
            select(EventRecord.type, EventRecord.payload_json)
            .where(
                col(EventRecord.job_id) == job_id,
                col(EventRecord.type).in_(("job_failed", "job_resumed", "job_started")),
            )
            .order_by(col(EventRecord.seq).desc())
            .limit(1)
        )
        with self._read_session() as session:
            row = session.exec(stmt).first()
        if row is None or row[0] != "job_failed":
            return None
        try:
            payload = json.loads(row[1])
        except ValueError:
            return JobFailureInfo(error_kind=None, al_invocation_id=None)
        if not isinstance(payload, dict):
            return JobFailureInfo(error_kind=None, al_invocation_id=None)
        raw_kind = payload.get("error_kind")
        error_kind: ErrorKind | None = None
        if isinstance(raw_kind, str):
            try:
                error_kind = ErrorKind(raw_kind)
            except ValueError:
                error_kind = None
        raw_inv = payload.get("al_invocation_id")
        al_invocation_id = raw_inv if isinstance(raw_inv, str) and raw_inv.strip() else None
        return JobFailureInfo(error_kind=error_kind, al_invocation_id=al_invocation_id)

    def latest_job_error_kind(self, job_id: UUID) -> ErrorKind | None:
        """Return the structured `ErrorKind` of the latest failure since last start/resume."""
        failure = self.latest_job_failure(job_id)
        return failure.error_kind if failure is not None else None

    def transition_desired_state(
        self,
        job_id: UUID,
        desired_state: DesiredState,
        *,
        allowed_from: tuple[DesiredState, ...],
        clear_last_error: bool = False,
    ) -> StateTransition:
        """Atomically validate and update `desired_state` inside a single write transaction."""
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
        wait_json: str,
        session_name: str | None = None,
    ) -> bool:
        """Insert a wait row with `ON CONFLICT DO NOTHING`; return True iff newly inserted."""
        with self._engine.begin() as conn:
            stmt = (
                sqlite_insert(WaitRecord)
                .values(
                    job_id=job_id,
                    wait_id=wait_id,
                    node=node,
                    session_name=session_name,
                    task_id=task_id,
                    ordinal=ordinal,
                    wait_json=wait_json,
                    opened_at=utc_now(),
                )
                .on_conflict_do_nothing()
            )
            result = conn.execute(stmt)
            return bool(result.rowcount)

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

    def record_reply(self, job_id: UUID, wait_id: str, reply_json: str) -> bool:
        """Atomically answer a replyable wait; return True iff updated."""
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
                .values(reply_json=reply_json, answered_at=utc_now())
            )
            session.commit()
            return bool(result.rowcount)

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

    def get_turn_by_invocation_id(self, job_id: UUID, al_invocation_id: str) -> TurnRecord | None:
        """Return the turn row matching `(job_id, al_invocation_id)`, if any."""
        stmt = (
            select(TurnRecord)
            .where(
                col(TurnRecord.job_id) == job_id,
                col(TurnRecord.al_invocation_id) == al_invocation_id,
            )
            .limit(1)
        )
        with self._read_session() as session:
            return session.exec(stmt).first()

    def list_latest_session_turns(self, job_id: UUID) -> list[tuple[SessionRecord, TurnRecord]]:
        """Return `(session, latest_turn)` for the latest attempt of each turn_key on `job_id`."""
        with self._read_session() as session:
            sessions_by_name = {
                row.session_name: row
                for row in session.exec(
                    select(SessionRecord).where(col(SessionRecord.job_id) == job_id)
                ).all()
            }
            turns = list(
                session.exec(
                    select(TurnRecord)
                    .where(col(TurnRecord.job_id) == job_id)
                    .order_by(col(TurnRecord.turn_key).asc(), col(TurnRecord.attempt).desc())
                ).all()
            )
        latest_by_key: dict[str, TurnRecord] = {}
        for turn in turns:
            latest_by_key.setdefault(turn.turn_key, turn)
        return [
            (sess, turn)
            for turn in latest_by_key.values()
            if (sess := sessions_by_name.get(turn.session_name)) is not None
        ]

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
                raise LookupError(f"Unknown session {session_name!r} for job {job_id}")
            record.al_handle = al_handle
            session.add(turn)
            session.commit()
            return record

    def resume_with_fresh_retry(
        self,
        job_id: UUID,
        *,
        session_name: str,
        expected_al_handle: str,
        expected_turn_key: str,
        expected_attempt: int,
        turn: TurnRecord,
    ) -> StateTransition:
        """Atomically replace one bound initial handle, reserve its fresh retry turn, and resume."""
        with self._write_session() as session:
            job = session.get(JobRecord, job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job: {job_id}")
            if job.ended_at is not None:
                raise JobStateError(f"Job {job_id} has already ended")
            if job.desired_state not in (DesiredState.ACTIVE, DesiredState.PAUSED):
                raise JobStateError(
                    f"Cannot transition job {job_id} from {str(job.desired_state)!r} to 'active'"
                )
            previous_state = job.desired_state
            had_error = job.last_error is not None
            if previous_state != DesiredState.PAUSED and not had_error:
                raise JobStateError(
                    f"Cannot enable fresh retry for job {job_id}: job is not failed or paused"
                )
            record = session.get(SessionRecord, (job_id, session_name))
            if record is None or record.al_handle != expected_al_handle:
                raise JobStateError(
                    f"Session {session_name!r} handle changed before fresh retry could be recorded"
                )
            latest = session.exec(
                select(TurnRecord)
                .where(
                    col(TurnRecord.job_id) == job_id,
                    col(TurnRecord.turn_key) == expected_turn_key,
                )
                .order_by(col(TurnRecord.attempt).desc())
                .limit(1)
            ).one_or_none()
            if (
                latest is None
                or latest.attempt != expected_attempt
                or latest.session_name != session_name
                or latest.al_handle != expected_al_handle
                or latest.status not in (TurnStatus.FAILED, TurnStatus.CANCELLED)
            ):
                raise JobStateError(
                    f"Turn {expected_turn_key!r} is no longer eligible for fresh retry on job "
                    f"{job_id}"
                )
            has_earlier = (
                session.exec(
                    select(TurnRecord.job_id)
                    .where(
                        col(TurnRecord.job_id) == job_id,
                        col(TurnRecord.session_name) == session_name,
                        or_(
                            col(TurnRecord.turn_key) != expected_turn_key,
                            col(TurnRecord.status) == TurnStatus.COMPLETED,
                        ),
                    )
                    .limit(1)
                ).first()
                is not None
            )
            if has_earlier:
                raise JobStateError(
                    f"Cannot fresh-retry job {job_id}: fresh retry is only allowed on the first "
                    f"turn of a session (session {session_name!r} already has earlier turns)"
                )
            record.al_handle = turn.al_handle
            session.add(turn)
            session.exec(delete(StepQueueEntry).where(col(StepQueueEntry.job_id) == job_id))
            job.desired_state = DesiredState.ACTIVE
            job.last_error = None
            job.updated_at = utc_now()
            session.commit()
            return StateTransition(previous_state=previous_state, had_error=had_error, job=job)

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
                raise LookupError(f"Unknown turn {turn_key!r} (attempt {attempt}) for job {job_id}")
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
                raise LookupError(f"Unknown turn {turn_key!r} (attempt {attempt}) for job {job_id}")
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
                raise LookupError(f"Unknown turn {turn_key!r} (attempt {attempt}) for job {job_id}")
            turn.status = TurnStatus.FAILED
            if turn.completed_at is None:
                turn.completed_at = utc_now()
            session.commit()
            return turn

    def list_devices(self) -> list[DeviceRecord]:
        """Return configured remote devices ordered by display name."""
        with self._read_session() as session:
            stmt = select(DeviceRecord).order_by(
                col(DeviceRecord.name).asc(), col(DeviceRecord.created_at).asc()
            )
            return list(session.exec(stmt).all())

    def add_device(self, name: str, url: str) -> DeviceRecord:
        """Persist a new remote device origin (`DuplicateDeviceError` on duplicate URL)."""
        clean_name = name.strip()
        if not clean_name:
            raise InvalidDeviceError("Device name cannot be blank")
        clean_url = normalize_device_url(url)
        now = utc_now()
        record = DeviceRecord(
            device_id=uuid4(), name=clean_name, url=clean_url, created_at=now, updated_at=now
        )
        with self._write_session() as session:
            session.add(record)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise DuplicateDeviceError(
                    f"Device URL {clean_url!r} is already registered"
                ) from exc
            session.refresh(record)
            return record

    def remove_device(self, device_id: UUID) -> bool:
        """Delete a remote device by ID, returning True iff a row was removed."""
        with self._write_session() as session:
            record = session.get(DeviceRecord, device_id)
            if record is None:
                return False
            session.delete(record)
            session.commit()
            return True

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

    def list_evaluations(self, job_ids: Sequence[UUID]) -> dict[UUID, list[EvaluationStats]]:
        """Load ratings and scores together, below SQLite's host parameter limit."""
        if not job_ids:
            return {}
        result: dict[UUID, list[EvaluationStats]] = {}
        with self._read_session() as session:
            for batch in batched(dict.fromkeys(job_ids), 900, strict=False):
                # Evaluation requires scores and sync_evaluations commits them with the rating.
                rows = session.exec(
                    select(EvaluationRecord, EvaluationScoreRecord)
                    .join(EvaluationScoreRecord)
                    .where(col(EvaluationRecord.job_id).in_(batch))
                    .order_by(col(EvaluationRecord.id), col(EvaluationScoreRecord.category))
                )
                for _, group in groupby(rows, key=lambda row: row[0].id):
                    scores = list(group)
                    record = scores[0][0]
                    result.setdefault(record.job_id, []).append(
                        EvaluationStats(
                            **record.model_dump(exclude={"id", "job_id"}),
                            scores={score.category: score.score for _, score in scores},
                        )
                    )
        return result
