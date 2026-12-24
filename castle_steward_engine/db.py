"""Shared SQLite/SQLModel metadata and engine setup for `engine.db`."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Connection, Engine, MetaData, event
from sqlalchemy.engine import URL
from sqlalchemy.orm import registry
from sqlalchemy.pool import Pool
from sqlmodel import SQLModel, create_engine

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


class StoreBase(
    SQLModel,
    registry=registry(metadata=MetaData(naming_convention=_NAMING_CONVENTION)),
):
    pass


METADATA = StoreBase.metadata


def all_metadata() -> MetaData:
    """Ensure all engine ORM table modules are imported and return the full `MetaData`."""
    importlib.import_module("castle_steward_engine.devices")
    importlib.import_module("castle_steward_engine.store")
    return METADATA


def include_name(name: str | None, type_: str, parent_names: Mapping[Any, str | None]) -> bool:
    """Filter Alembic reflection strictly to engine-owned tables (ignoring LangGraph tables)."""
    del parent_names
    return type_ != "table" or name in all_metadata().tables


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def create_sqlite_engine(url: URL, *, poolclass: type[Pool] | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite WAL, NORMAL sync, and BEGIN IMMEDIATE."""
    kwargs: dict[str, Any] = {"connect_args": {"timeout": SQLITE_BUSY_TIMEOUT_SECONDS}}
    if poolclass is not None:
        kwargs["poolclass"] = poolclass
    engine = create_engine(url, **kwargs)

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
