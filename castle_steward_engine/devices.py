"""SQLite repository for remote dashboard devices (`devices` table in `engine.db`)."""

from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import Engine, UniqueConstraint
from sqlalchemy.exc import IntegrityError
from sqlmodel import Field, Session, col, select

from castle_steward_engine.db import StoreBase, utc_now
from castle_steward_engine.errors import DuplicateDeviceError, InvalidDeviceError
from castle_steward_engine.urls import normalize_device_url


class DeviceRecord(StoreBase, table=True):
    __tablename__ = "devices"
    __table_args__ = (UniqueConstraint("url", name="uq_devices_url"),)

    device_id: UUID = Field(primary_key=True)
    name: str
    url: str
    created_at: str
    updated_at: str


class DeviceStore:
    """Dedicated CRUD repository for dashboard remote devices in `engine.db`."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._read_engine = engine.execution_options(isolation_level="AUTOCOMMIT")

    def list_devices(self) -> list[DeviceRecord]:
        """Return configured remote devices ordered by display name."""
        with Session(self._read_engine) as session:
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
        with Session(self._engine, expire_on_commit=False) as session:
            session.add(record)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise DuplicateDeviceError(
                    f"Device URL {clean_url!r} is already registered"
                ) from exc
            return record

    def remove_device(self, device_id: UUID) -> bool:
        """Delete a remote device by ID, returning True iff a row was removed."""
        with Session(self._engine, expire_on_commit=False) as session:
            record = session.get(DeviceRecord, device_id)
            if record is None:
                return False
            session.delete(record)
            session.commit()
            return True
