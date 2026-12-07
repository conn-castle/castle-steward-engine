"""add_turn_error_columns

Revision ID: a3b4c5d6e7f8
Revises: f2a3b4c5d6e7
Create Date: 2026-12-07 09:20:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a3b4c5d6e7f8"
down_revision: str | Sequence[str] | None = "f2a3b4c5d6e7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable `error` and `error_kind` columns to `turns` and events warning index."""
    with op.batch_alter_table("turns") as batch_op:
        batch_op.add_column(sa.Column("error", sqlmodel.sql.sqltypes.AutoString(), nullable=True))
        batch_op.add_column(
            sa.Column("error_kind", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )
    op.create_index("ix_events_type_job_id", "events", ["type", "job_id"], unique=False)


def downgrade() -> None:
    """Drop events warning index and `error`/`error_kind` columns from `turns`."""
    op.drop_index("ix_events_type_job_id", table_name="events")
    with op.batch_alter_table("turns") as batch_op:
        batch_op.drop_column("error_kind")
        batch_op.drop_column("error")
