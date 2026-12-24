"""Shared SQLModel metadata and timestamp format for `engine.db`."""

from __future__ import annotations

import importlib
from datetime import UTC, datetime

from sqlalchemy.orm import registry
from sqlmodel import MetaData, SQLModel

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


def all_metadata() -> MetaData:
    """Import all engine ORM table modules and return the complete `engine.db` MetaData."""
    importlib.import_module("castle_steward_engine.devices")
    importlib.import_module("castle_steward_engine.store")
    return StoreBase.metadata


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()
