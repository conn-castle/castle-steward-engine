"""structured_turns_and_waits

Revision ID: d4e5f6a7b8c9
Revises: b8a9d6c7e4f2
Create Date: 2026-12-08 19:50:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: str | Sequence[str] | None = "b8a9d6c7e4f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add `turns.turn_index` and `waits.session_name`, and drop unused turn error columns."""
    with op.batch_alter_table("turns") as batch_op:
        batch_op.add_column(
            sa.Column("turn_index", sa.Integer(), nullable=False, server_default="0")
        )
        batch_op.drop_column("error_kind")
        batch_op.drop_column("error")

    with op.batch_alter_table("waits") as batch_op:
        batch_op.add_column(
            sa.Column("session_name", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )


def downgrade() -> None:
    """Restore turn error columns and drop `waits.session_name` and `turns.turn_index`."""
    with op.batch_alter_table("waits") as batch_op:
        batch_op.drop_column("session_name")

    with op.batch_alter_table("turns") as batch_op:
        batch_op.add_column(sa.Column("error", sqlmodel.sql.sqltypes.AutoString(), nullable=True))
        batch_op.add_column(
            sa.Column("error_kind", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )
        batch_op.drop_column("turn_index")
