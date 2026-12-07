"""add_job_location

Revision ID: b8a9d6c7e4f2
Revises: a3b4c5d6e7f8
Create Date: 2026-12-07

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
    """Add the workflow-provided display location and backfill coding jobs."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.add_column(
            sa.Column("location", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )

    # These built-in workflows stored the validated checkout path in their original input.
    op.execute(
        """
        UPDATE jobs
        SET location = json_extract(input_json, '$.checkout')
        WHERE workflow IN ('code', 'code-and-ship', 'ship', 'single-agent-code')
          AND json_type(input_json, '$.checkout') = 'text'
        """
    )


def downgrade() -> None:
    """Drop the display location column."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_column("location")
