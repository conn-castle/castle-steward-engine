"""Persist per-session sandbox mode (`host` or `isolated`)."""

import sqlalchemy as sa
from alembic import op

revision = "a8d1f3e5c7b9"
down_revision = "fe1c0986ab12"


def upgrade() -> None:
    op.add_column(
        "sessions",
        sa.Column("sandbox", sa.String(), nullable=False, server_default="host"),
    )


def downgrade() -> None:
    op.drop_column("sessions", "sandbox")
