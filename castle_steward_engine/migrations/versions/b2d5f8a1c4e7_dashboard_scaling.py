"""Index dashboard queries and save ended jobs' activity totals."""

import sqlalchemy as sa
from alembic import op

revision = "b2d5f8a1c4e7"
down_revision = "a1c4e7f0b3d6"


def upgrade() -> None:
    op.create_table(
        "job_activity",
        sa.Column("job_id", sa.Uuid(), primary_key=True),
        sa.Column("engine_seconds", sa.Float(), nullable=False),
        sa.Column("human_wait_seconds", sa.Float(), nullable=False),
        sa.Column("planned_wait_count", sa.Integer(), nullable=False),
        sa.Column("escalation_wait_count", sa.Integer(), nullable=False),
    )
    op.create_index("ix_jobs_created_at", "jobs", ["created_at", "job_id", "ended_at"])
    op.create_index(
        "ix_jobs_open", "jobs", ["created_at", "job_id"], sqlite_where=sa.text("ended_at IS NULL")
    )
    op.create_index(
        "ix_jobs_ended",
        "jobs",
        ["updated_at", "job_id", "ended_at"],
        sqlite_where=sa.text("ended_at IS NOT NULL"),
    )
    op.create_index(
        "ix_jobs_group",
        "jobs",
        [
            "group_name",
            "created_at",
            "job_id",
            "workflow",
            "desired_state",
            "ended_at",
            "title",
        ],
    )
    op.create_index(
        "ix_waits_unanswered", "waits", ["job_id"], sqlite_where=sa.text("answered_at IS NULL")
    )
    op.create_index("ix_turns_job_cost", "turns", ["job_id", "cost_usd", "completed_at"])


def downgrade() -> None:
    op.drop_index("ix_turns_job_cost", "turns")
    op.drop_index("ix_waits_unanswered", "waits")
    for name in ("ix_jobs_group", "ix_jobs_ended", "ix_jobs_open", "ix_jobs_created_at"):
        op.drop_index(name, "jobs")
    op.drop_table("job_activity")
