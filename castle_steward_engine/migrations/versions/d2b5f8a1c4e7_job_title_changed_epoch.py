"""Move to schema epoch 2: older engines cannot read stored `job_title_changed` events."""

from alembic import op

revision = "d2b5f8a1c4e7"
down_revision = "a1c4e7f0b3d6"


def upgrade() -> None:
    op.execute("PRAGMA user_version = 2")


def downgrade() -> None:
    op.execute("PRAGMA user_version = 1")
