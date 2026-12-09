"""Add a distinct resolution timestamp to security alerts.

Revision ID: b3c2d1f6a804
Revises: 4d669ca25225
Create Date: 2026-12-08 00:04:00

"""
from alembic import op
import sqlalchemy as sa


revision = "b3c2d1f6a804"
down_revision = "4d669ca25225"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("security_alerts", schema=None) as batch_op:
        batch_op.add_column(sa.Column("resolved_at", sa.DateTime(), nullable=True))

    op.execute(
        sa.text(
            "UPDATE ai_analysis_logs "
            "SET risk_score = risk_score * 100 "
            "WHERE risk_score >= 0 AND risk_score <= 1"
        )
    )
    op.execute(
        sa.text(
            "UPDATE security_alerts "
            "SET resolved_at = acknowledged_at "
            "WHERE status = 'RESOLVED' AND acknowledged_at IS NOT NULL"
        )
    )


def downgrade():
    op.execute(
        sa.text(
            "UPDATE ai_analysis_logs "
            "SET risk_score = risk_score / 100 "
            "WHERE risk_score >= 0 AND risk_score <= 100"
        )
    )
    with op.batch_alter_table("security_alerts", schema=None) as batch_op:
        batch_op.drop_column("resolved_at")
