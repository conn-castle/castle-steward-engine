"""Bind agent waits to their originating turn."""

import sqlalchemy as sa
from alembic import op

revision = "fe1c0986ab12"
down_revision = "c9d0e1f2a3b4"


def upgrade() -> None:
    op.add_column("waits", sa.Column("turn_key", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("waits", "turn_key")
