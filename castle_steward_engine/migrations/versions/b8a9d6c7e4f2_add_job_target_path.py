"""add_job_target_path

Revision ID: b8a9d6c7e4f2
Revises: a3b4c5d6e7f8
Create Date: 2026-12-08

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

revision: str = "b8a9d6c7e4f2"
down_revision: str | Sequence[str] | None = "a3b4c5d6e7f8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the workflow-provided display target_path column."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.add_column(
            sa.Column("target_path", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )


def downgrade() -> None:
    """Drop the display target_path column."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_column("target_path")
