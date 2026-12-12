"""add_job_version_and_checkpoint_summary

Revision ID: b8c9d0e1f2a3
Revises: a7b8c9d0e1f2
Create Date: 2026-12-11 22:30:00.000000

Intentional persistence deviation: stores `SCHEMA_EPOCH` in SQLite's built-in
`PRAGMA user_version` (unused by SQLAlchemy, Alembic, and LangGraph) instead of a
dedicated metadata table so schema-epoch checks require zero extra models or seeding.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b8c9d0e1f2a3"
down_revision: str | Sequence[str] | None = "a7b8c9d0e1f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable `jobs.engine_version` & `jobs.checkpoint_summary_json` and set user_version."""
    op.add_column(
        "jobs", sa.Column("engine_version", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
    )
    op.add_column(
        "jobs",
        sa.Column("checkpoint_summary_json", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
    )
    op.execute("PRAGMA user_version = 1")


def downgrade() -> None:
    """Drop `jobs.checkpoint_summary_json` & `jobs.engine_version` and clear user_version."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_column("checkpoint_summary_json")
        batch_op.drop_column("engine_version")
    op.execute("PRAGMA user_version = 0")
