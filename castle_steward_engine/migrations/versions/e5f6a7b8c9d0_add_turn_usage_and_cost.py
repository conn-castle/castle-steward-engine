"""add_turn_usage_and_cost

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-12-10 18:10:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e5f6a7b8c9d0"
down_revision: str | Sequence[str] | None = "d4e5f6a7b8c9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add `turns.cost_usd` and `turns.usage_json` columns for per-turn cost/token tracking."""
    with op.batch_alter_table("turns") as batch_op:
        batch_op.add_column(sa.Column("cost_usd", sa.Float(), nullable=True))
        batch_op.add_column(
            sa.Column("usage_json", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )


def downgrade() -> None:
    """Drop `turns.usage_json` and `turns.cost_usd` columns."""
    with op.batch_alter_table("turns") as batch_op:
        batch_op.drop_column("usage_json")
        batch_op.drop_column("cost_usd")
