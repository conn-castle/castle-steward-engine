"""Keep waiting and running steps in arrival order per key."""

import sqlalchemy as sa
from alembic import op

revision = "c423ef382b57"
down_revision = "b8c9d0e1f2a3"


def upgrade() -> None:
    op.create_table(
        "step_queue",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("job_id", sa.Uuid(), unique=True, nullable=False),
        sa.Column("task_id", sa.String(), nullable=False),
        sa.Column("queue", sa.String(), nullable=False),
        sa.Column("started_at", sa.String()),
    )
    op.create_index(
        "uq_step_queue_running",
        "step_queue",
        ["queue"],
        unique=True,
        sqlite_where=sa.text("started_at IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_table("step_queue")
