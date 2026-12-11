"""add_job_lock_path

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-12-11 09:30:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f6a7b8c9d0e1"
down_revision: str | Sequence[str] | None = "e5f6a7b8c9d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add `jobs.lock_path` and a partial unique index across active jobs."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.add_column(
            sa.Column("lock_path", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )
        batch_op.create_index(
            "uq_jobs_active_lock_path",
            ["lock_path"],
            unique=True,
            sqlite_where=sa.text("ended_at IS NULL AND lock_path IS NOT NULL"),
        )


def downgrade() -> None:
    """Drop the active lock_path index and `jobs.lock_path` column."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_index("uq_jobs_active_lock_path")
        batch_op.drop_column("lock_path")
