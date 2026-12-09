"""Add cryptographic metadata, key envelopes, keys, and signatures.

Revision ID: c2a61e9b4f10
Revises: 7896f4449073
Create Date: 2026-12-07 20:05:00
"""

from alembic import op
import sqlalchemy as sa


revision = "c2a61e9b4f10"
down_revision = "7896f4449073"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("medical_records") as batch_op:
        batch_op.add_column(sa.Column("encryption_algorithm", sa.String(40), nullable=True))
        batch_op.add_column(sa.Column("encrypted_file_path", sa.String(500), nullable=True))
        batch_op.add_column(sa.Column("encrypted_aes_key", sa.LargeBinary(), nullable=True))
        batch_op.add_column(sa.Column("wrapped_key_version", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("nonce", sa.LargeBinary(12), nullable=True))
        batch_op.add_column(sa.Column("authentication_tag", sa.LargeBinary(16), nullable=True))
        batch_op.add_column(sa.Column("aad_version", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("document_hash", sa.String(64), nullable=True))
        batch_op.add_column(sa.Column("hash_algorithm", sa.String(20), nullable=True))
        batch_op.add_column(sa.Column("encryption_timestamp", sa.DateTime(), nullable=True))

    op.create_table(
        "crypto_keys",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("key_id", sa.String(120), nullable=False),
        sa.Column("key_type", sa.String(40), nullable=False),
        sa.Column("algorithm", sa.String(40), nullable=False),
        sa.Column("key_version", sa.Integer(), nullable=False),
        sa.Column("public_key", sa.LargeBinary(), nullable=False),
        sa.Column("key_status", sa.String(20), nullable=False),
        sa.Column("owner_user_id", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("rotated_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["owner_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.UniqueConstraint("key_id", "key_version", name="uq_crypto_key_version"),
    )
    op.create_index("ix_crypto_keys_key_id", "crypto_keys", ["key_id"])

    op.create_table(
        "medical_record_key_envelopes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("medical_record_id", sa.Integer(), nullable=False),
        sa.Column("recipient_user_id", sa.Integer(), nullable=False),
        sa.Column("key_id", sa.String(120), nullable=False),
        sa.Column("key_version", sa.Integer(), nullable=False),
        sa.Column("wrapped_aes_key", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["medical_record_id"], ["medical_records.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["recipient_user_id"], ["users.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "medical_record_id", "recipient_user_id",
            name="uq_record_envelope_recipient",
        ),
    )
    op.create_index(
        "ix_medical_record_key_envelopes_medical_record_id",
        "medical_record_key_envelopes",
        ["medical_record_id"],
    )
    op.create_index(
        "ix_medical_record_key_envelopes_recipient_user_id",
        "medical_record_key_envelopes",
        ["recipient_user_id"],
    )

    op.create_table(
        "medical_record_signatures",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("medical_record_id", sa.Integer(), nullable=False),
        sa.Column("signer_id", sa.Integer(), nullable=True),
        sa.Column("signer_identity", sa.String(120), nullable=False),
        sa.Column("signature_data", sa.LargeBinary(), nullable=False),
        sa.Column("signature_algorithm", sa.String(40), nullable=False),
        sa.Column("key_id", sa.String(120), nullable=False),
        sa.Column("public_key_version", sa.Integer(), nullable=False),
        sa.Column("signed_at", sa.DateTime(), nullable=False),
        sa.Column("verification_status", sa.String(20), nullable=False),
        sa.ForeignKeyConstraint(
            ["medical_record_id"], ["medical_records.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["signer_id"], ["users.id"], ondelete="SET NULL"),
    )
    op.create_index(
        "ix_medical_record_signatures_medical_record_id",
        "medical_record_signatures",
        ["medical_record_id"],
    )
    op.create_index(
        "ix_medical_record_signatures_signer_id",
        "medical_record_signatures",
        ["signer_id"],
    )


def downgrade():
    op.drop_index(
        "ix_medical_record_signatures_signer_id",
        table_name="medical_record_signatures",
    )
    op.drop_index(
        "ix_medical_record_signatures_medical_record_id",
        table_name="medical_record_signatures",
    )
    op.drop_table("medical_record_signatures")
    op.drop_index(
        "ix_medical_record_key_envelopes_recipient_user_id",
        table_name="medical_record_key_envelopes",
    )
    op.drop_index(
        "ix_medical_record_key_envelopes_medical_record_id",
        table_name="medical_record_key_envelopes",
    )
    op.drop_table("medical_record_key_envelopes")
    op.drop_index("ix_crypto_keys_key_id", table_name="crypto_keys")
    op.drop_table("crypto_keys")
    with op.batch_alter_table("medical_records") as batch_op:
        batch_op.drop_column("encryption_timestamp")
        batch_op.drop_column("hash_algorithm")
        batch_op.drop_column("document_hash")
        batch_op.drop_column("aad_version")
        batch_op.drop_column("authentication_tag")
        batch_op.drop_column("nonce")
        batch_op.drop_column("wrapped_key_version")
        batch_op.drop_column("encrypted_aes_key")
        batch_op.drop_column("encrypted_file_path")
        batch_op.drop_column("encryption_algorithm")
