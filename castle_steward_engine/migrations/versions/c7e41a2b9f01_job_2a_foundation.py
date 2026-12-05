"""job_2a_foundation

Revision ID: c7e41a2b9f01
Revises: 49ded16b5c4b
Create Date: 2026-12-05 09:30:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel.sql.sqltypes
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c7e41a2b9f01"
down_revision: str | Sequence[str] | None = "49ded16b5c4b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema for Job 2a foundation."""
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.drop_column("workflow_version")
        batch_op.drop_column("stop_seq")
        batch_op.drop_column("ack_seq")
        batch_op.add_column(
            sa.Column(
                "desired_state",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default="active",
            )
        )
        batch_op.add_column(
            sa.Column("ended_at", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )

    op.drop_table("replies")
    op.create_table(
        "waits",
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("wait_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("node", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("task_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("wait_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("opened_at", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("reply_json", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("answered_at", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.PrimaryKeyConstraint("job_id", "wait_id", name=op.f("pk_waits")),
        sa.UniqueConstraint("job_id", "task_id", "ordinal", name="uq_waits_job_task_ordinal"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("waits")
    op.create_table(
        "replies",
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("wait_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("reply_json", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("answered_at", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.PrimaryKeyConstraint("job_id", "wait_id", name=op.f("pk_replies")),
    )
    with op.batch_alter_table("jobs", schema=None) as batch_op:
        batch_op.drop_column("ended_at")
        batch_op.drop_column("desired_state")
        batch_op.add_column(sa.Column("ack_seq", sa.Integer(), nullable=False, server_default="0"))
        batch_op.add_column(sa.Column("stop_seq", sa.Integer(), nullable=False, server_default="0"))
        batch_op.add_column(
            sa.Column(
                "workflow_version",
                sqlmodel.sql.sqltypes.AutoString(),
                nullable=False,
                server_default="",
            )
        )
