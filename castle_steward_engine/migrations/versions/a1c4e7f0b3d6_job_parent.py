"""Link jobs created by a `jobs` node to the task that created them."""

import sqlalchemy as sa
from alembic import op

revision = "a1c4e7f0b3d6"
down_revision = "fe1c0986ab12"


def upgrade() -> None:
    op.add_column("jobs", sa.Column("parent_job_id", sa.Uuid(), nullable=True))
    op.add_column("jobs", sa.Column("parent_task_id", sa.String(), nullable=True))
    op.add_column("jobs", sa.Column("child_index", sa.Integer(), nullable=True))
    op.create_index("ix_jobs_parent", "jobs", ["parent_job_id", "parent_task_id"])


def downgrade() -> None:
    op.drop_index("ix_jobs_parent", "jobs")
    op.drop_column("jobs", "child_index")
    op.drop_column("jobs", "parent_task_id")
    op.drop_column("jobs", "parent_job_id")
