"""Link AI analysis rows to their source audit events when available.

Revision ID: 6a2c91f8e043
Revises: b3c2d1f6a804
Create Date: 2026-12-08 00:18:00

"""
from alembic import op
import sqlalchemy as sa


revision = "6a2c91f8e043"
down_revision = "b3c2d1f6a804"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("ai_analysis_logs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("audit_log_id", sa.Integer(), nullable=True))
        batch_op.create_unique_constraint(
            "uq_ai_analysis_logs_audit_log_id", ["audit_log_id"]
        )
        batch_op.create_foreign_key(
            "fk_ai_analysis_logs_audit_log_id_audit_logs",
            "audit_logs",
            ["audit_log_id"],
            ["id"],
            ondelete="SET NULL",
        )
    with op.batch_alter_table("security_alerts", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("contributing_indicators", sa.JSON(), nullable=True)
        )


def downgrade():
    with op.batch_alter_table("ai_analysis_logs", schema=None) as batch_op:
        batch_op.drop_constraint(
            "fk_ai_analysis_logs_audit_log_id_audit_logs", type_="foreignkey"
        )
        batch_op.drop_constraint(
            "uq_ai_analysis_logs_audit_log_id", type_="unique"
        )
        batch_op.drop_column("audit_log_id")
    with op.batch_alter_table("security_alerts", schema=None) as batch_op:
        batch_op.drop_column("contributing_indicators")
