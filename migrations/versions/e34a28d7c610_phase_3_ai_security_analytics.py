"""Add metadata-only anomaly analysis, alerts, and model releases.

Revision ID: e34a28d7c610
Revises: c2a61e9b4f10
Create Date: 2026-12-07 20:30:00
"""

from alembic import op
import sqlalchemy as sa


revision = "e34a28d7c610"
down_revision = "c2a61e9b4f10"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "ai_analysis_logs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("event_id", sa.String(64), nullable=False, unique=True),
        sa.Column("pseudonymous_user_ref", sa.String(64), nullable=False),
        sa.Column("user_role", sa.String(20), nullable=False),
        sa.Column("action_type", sa.String(80), nullable=False),
        sa.Column("anomaly_score", sa.Float(), nullable=True),
        sa.Column("risk_score", sa.Float(), nullable=False),
        sa.Column("prediction", sa.String(32), nullable=False),
        sa.Column("risk_level", sa.String(20), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("top_features", sa.JSON(), nullable=False),
        sa.Column("model_version", sa.String(100), nullable=False),
        sa.Column("analysis_status", sa.String(30), nullable=False),
        sa.Column("analysis_timestamp", sa.DateTime(), nullable=False),
    )
    op.create_index(
        "ix_ai_analysis_logs_pseudonymous_user_ref",
        "ai_analysis_logs",
        ["pseudonymous_user_ref"],
    )
    op.create_index(
        "ix_ai_analysis_logs_risk_level",
        "ai_analysis_logs",
        ["risk_level"],
    )
    op.create_index(
        "ix_ai_analysis_risk_timestamp",
        "ai_analysis_logs",
        ["risk_level", "analysis_timestamp"],
    )
    op.create_index(
        "ix_ai_analysis_role_timestamp",
        "ai_analysis_logs",
        ["user_role", "analysis_timestamp"],
    )

    op.create_table(
        "security_alerts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("analysis_id", sa.Integer(), nullable=False, unique=True),
        sa.Column("pseudonymous_user_ref", sa.String(64), nullable=False),
        sa.Column("user_role", sa.String(20), nullable=False),
        sa.Column("risk_level", sa.String(20), nullable=False),
        sa.Column("summary", sa.String(500), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["analysis_id"], ["ai_analysis_logs.id"], ondelete="CASCADE"
        ),
    )
    op.create_index(
        "ix_security_alert_status_created",
        "security_alerts",
        ["status", "created_at"],
    )
    op.create_index(
        "ix_security_alert_risk_created",
        "security_alerts",
        ["risk_level", "created_at"],
    )

    op.create_table(
        "model_metadata",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model_version", sa.String(100), nullable=False, unique=True),
        sa.Column("model_type", sa.String(80), nullable=False),
        sa.Column("training_data_hash", sa.String(64), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("artifact_manifest", sa.JSON(), nullable=False),
        sa.Column("data_source", sa.String(40), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )


def downgrade():
    op.drop_table("model_metadata")
    op.drop_index(
        "ix_security_alert_risk_created", table_name="security_alerts"
    )
    op.drop_index(
        "ix_security_alert_status_created", table_name="security_alerts"
    )
    op.drop_table("security_alerts")
    op.drop_index(
        "ix_ai_analysis_role_timestamp", table_name="ai_analysis_logs"
    )
    op.drop_index(
        "ix_ai_analysis_risk_timestamp", table_name="ai_analysis_logs"
    )
    op.drop_index(
        "ix_ai_analysis_logs_risk_level", table_name="ai_analysis_logs"
    )
    op.drop_index(
        "ix_ai_analysis_logs_pseudonymous_user_ref",
        table_name="ai_analysis_logs",
    )
    op.drop_table("ai_analysis_logs")
