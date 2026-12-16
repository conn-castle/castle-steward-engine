"""add_job_allow_fresh_retry

Revision ID: d0e1f2a3b4c5
Revises: c9d0e1f2a3b4
Create Date: 2026-12-16 17:45:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d0e1f2a3b4c5"
down_revision: str | Sequence[str] | None = "c9d0e1f2a3b4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add non-breaking `jobs.allow_fresh_retry` one-shot recovery column."""
    op.add_column(
        "jobs",
        sa.Column("allow_fresh_retry", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    """Drop `jobs.allow_fresh_retry` column."""
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_column("allow_fresh_retry")
