from datetime import datetime, timedelta, timezone
from flask_login import UserMixin
from app.extensions import db


class TimestampMixin:
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
    )


class User(UserMixin, TimestampMixin, db.Model):
    __tablename__ = "users"
    __table_args__ = (
        db.Index("ix_users_role", "role"),
        db.Index("ix_users_email_role", "email", "role"),
    )

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False)
    phone = db.Column(db.String(30), nullable=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    last_login = db.Column(db.DateTime, nullable=True)

    patient = db.relationship("Patient", back_populates="user", uselist=False, cascade="all, delete-orphan")
    doctor = db.relationship("Doctor", back_populates="user", uselist=False, cascade="all, delete-orphan")
    audit_logs = db.relationship("AuditLog", back_populates="user", passive_deletes=True)


class Patient(TimestampMixin, db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    date_of_birth = db.Column(db.Date, nullable=True)
    gender = db.Column(db.String(20), nullable=True)
    address = db.Column(db.String(500), nullable=True)
    blood_group = db.Column(db.String(10), nullable=True)

    user = db.relationship("User", back_populates="patient")
    medical_records = db.relationship("MedicalRecord", back_populates="patient", cascade="all, delete-orphan")
    permissions = db.relationship("AccessPermission", foreign_keys="AccessPermission.patient_id", back_populates="patient", cascade="all, delete-orphan")
    consents = db.relationship("ConsentRecord", foreign_keys="ConsentRecord.patient_id", back_populates="patient", cascade="all, delete-orphan")


class Doctor(TimestampMixin, db.Model):
    __tablename__ = "doctors"
    __table_args__ = (
        db.Index("ix_doctors_specialization", "specialization"),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    specialization = db.Column(db.String(120), nullable=False)
    qualification = db.Column(db.String(200), nullable=False)
    license_number = db.Column(db.String(80), unique=True, nullable=False, index=True)
    department = db.Column(db.String(120), nullable=False)
    experience_years = db.Column(db.Integer, nullable=False, default=0)

    user = db.relationship("User", back_populates="doctor")
    medical_records = db.relationship("MedicalRecord", back_populates="doctor")
    permissions = db.relationship("AccessPermission", foreign_keys="AccessPermission.doctor_id", back_populates="doctor")
    consents = db.relationship("ConsentRecord", foreign_keys="ConsentRecord.doctor_id", back_populates="doctor")


class MedicalRecord(TimestampMixin, db.Model):
    __tablename__ = "medical_records"
    __table_args__ = (
        db.Index("ix_medical_records_patient_doctor", "patient_id", "doctor_id"),
        db.Index("ix_medical_records_type", "record_type"),
    )

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False)
    doctor_id = db.Column(db.Integer, db.ForeignKey("doctors.id", ondelete="SET NULL"), nullable=True)
    title = db.Column(db.String(200), nullable=False)
    record_type = db.Column(db.String(50), nullable=False)
    description = db.Column(db.Text, nullable=True)
    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), nullable=False, unique=True)
    file_path = db.Column(db.String(500), nullable=False)
    mime_type = db.Column(db.String(100), nullable=False)
    file_size = db.Column(db.Integer, nullable=False)
    encryption_algorithm = db.Column(db.String(40), nullable=True)
    encrypted_file_path = db.Column(db.String(500), nullable=True)
    encrypted_aes_key = db.Column(db.LargeBinary, nullable=True)
    wrapped_key_version = db.Column(db.Integer, nullable=True)
    nonce = db.Column(db.LargeBinary(12), nullable=True)
    authentication_tag = db.Column(db.LargeBinary(16), nullable=True)
    aad_version = db.Column(db.Integer, nullable=True)
    document_hash = db.Column(db.String(64), nullable=True)
    hash_algorithm = db.Column(db.String(20), nullable=True)
    encryption_timestamp = db.Column(db.DateTime, nullable=True)

    patient = db.relationship("Patient", back_populates="medical_records")
    doctor = db.relationship("Doctor", back_populates="medical_records")
    key_envelopes = db.relationship(
        "MedicalRecordKeyEnvelope", back_populates="medical_record",
        cascade="all, delete-orphan",
    )
    signatures = db.relationship(
        "MedicalRecordSignature", back_populates="medical_record",
        cascade="all, delete-orphan",
    )


class CryptoKey(db.Model):
    """Public key metadata; private key material remains outside the database."""

    __tablename__ = "crypto_keys"
    __table_args__ = (
        db.UniqueConstraint("key_id", "key_version", name="uq_crypto_key_version"),
    )

    id = db.Column(db.Integer, primary_key=True)
    key_id = db.Column(db.String(120), nullable=False, index=True)
    key_type = db.Column(db.String(40), nullable=False)
    algorithm = db.Column(db.String(40), nullable=False)
    key_version = db.Column(db.Integer, nullable=False)
    public_key = db.Column(db.LargeBinary, nullable=False)
    key_status = db.Column(db.String(20), nullable=False, default="ACTIVE")
    owner_user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    rotated_at = db.Column(db.DateTime, nullable=True)


class MedicalRecordKeyEnvelope(db.Model):
    """A document AES key wrapped for one permitted recipient."""

    __tablename__ = "medical_record_key_envelopes"
    __table_args__ = (
        db.UniqueConstraint(
            "medical_record_id", "recipient_user_id",
            name="uq_record_envelope_recipient",
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    medical_record_id = db.Column(
        db.Integer, db.ForeignKey("medical_records.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    recipient_user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    key_id = db.Column(db.String(120), nullable=False)
    key_version = db.Column(db.Integer, nullable=False)
    wrapped_aes_key = db.Column(db.LargeBinary, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    medical_record = db.relationship(
        "MedicalRecord", back_populates="key_envelopes"
    )


class MedicalRecordSignature(db.Model):
    """RSA-PSS signature over immutable document and cryptographic metadata."""

    __tablename__ = "medical_record_signatures"

    id = db.Column(db.Integer, primary_key=True)
    medical_record_id = db.Column(
        db.Integer, db.ForeignKey("medical_records.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    signer_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True,
        index=True,
    )
    signer_identity = db.Column(db.String(120), nullable=False)
    signature_data = db.Column(db.LargeBinary, nullable=False)
    signature_algorithm = db.Column(db.String(40), nullable=False)
    key_id = db.Column(db.String(120), nullable=False)
    public_key_version = db.Column(db.Integer, nullable=False)
    signed_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    verification_status = db.Column(db.String(20), nullable=False, default="PENDING")

    medical_record = db.relationship(
        "MedicalRecord", back_populates="signatures"
    )


class AccessPermission(TimestampMixin, db.Model):
    __tablename__ = "access_permissions"
    __table_args__ = (
        db.UniqueConstraint("patient_id", "doctor_id", name="uq_patient_doctor_permission"),
        db.Index("ix_permissions_active_expiry", "is_active", "expires_at"),
    )

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False)
    doctor_id = db.Column(db.Integer, db.ForeignKey("doctors.id", ondelete="CASCADE"), nullable=False)
    granted_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime, nullable=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    revoked_at = db.Column(db.DateTime, nullable=True)

    patient = db.relationship("Patient", foreign_keys=[patient_id], back_populates="permissions")
    doctor = db.relationship("Doctor", foreign_keys=[doctor_id], back_populates="permissions")

    def is_valid(self):
        if not self.is_active:
            return False
        if self.expires_at:
            expiry = self.expires_at
            if expiry.tzinfo is not None:
                expiry = expiry.replace(tzinfo=None)
            if expiry <= datetime.utcnow():
                return False
        return True


class ConsentRecord(db.Model):
    __tablename__ = "consent_records"
    __table_args__ = (
        db.Index("ix_consent_patient_action", "patient_id", "action"),
    )

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False)
    doctor_id = db.Column(db.Integer, db.ForeignKey("doctors.id", ondelete="CASCADE"), nullable=False)
    action = db.Column(db.String(30), nullable=False)
    details = db.Column(db.String(500), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    patient = db.relationship("Patient", foreign_keys=[patient_id], back_populates="consents")
    doctor = db.relationship("Doctor", foreign_keys=[doctor_id], back_populates="consents")


class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    __table_args__ = (
        db.Index("ix_audit_action_timestamp", "action", "timestamp"),
        db.Index("ix_audit_status_timestamp", "status", "timestamp"),
    )

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    action = db.Column(db.String(100), nullable=False)
    resource_type = db.Column(db.String(100), nullable=True)
    resource_id = db.Column(db.Integer, nullable=True)
    ip_address = db.Column(db.String(45), nullable=True)
    user_agent = db.Column(db.String(255), nullable=True)
    status = db.Column(db.String(20), nullable=False)
    duration_ms = db.Column(db.Float, nullable=True)
    timestamp = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    user = db.relationship("User", back_populates="audit_logs")
    ai_analysis = db.relationship(
        "AIAnalysisLog", back_populates="audit_log", uselist=False
    )


class AIAnalysisLog(db.Model):
    """Metadata-only model assessment linked to an audit event."""

    __tablename__ = "ai_analysis_logs"
    __table_args__ = (
        db.Index("ix_ai_analysis_risk_timestamp", "risk_level", "analysis_timestamp"),
        db.Index("ix_ai_analysis_role_timestamp", "user_role", "analysis_timestamp"),
        db.UniqueConstraint(
            "audit_log_id", name="uq_ai_analysis_logs_audit_log_id"
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    audit_log_id = db.Column(
        db.Integer,
        db.ForeignKey("audit_logs.id", ondelete="SET NULL"),
        nullable=True,
    )
    event_id = db.Column(db.String(64), nullable=False, unique=True)
    pseudonymous_user_ref = db.Column(db.String(64), nullable=False, index=True)
    user_role = db.Column(db.String(20), nullable=False)
    action_type = db.Column(db.String(80), nullable=False)
    anomaly_score = db.Column(db.Float, nullable=True)
    risk_score = db.Column(db.Float, nullable=False)
    prediction = db.Column(db.String(32), nullable=False)
    risk_level = db.Column(db.String(20), nullable=False, index=True)
    explanation = db.Column(db.Text, nullable=False)
    top_features = db.Column(db.JSON, nullable=False)
    model_version = db.Column(db.String(100), nullable=False)
    analysis_status = db.Column(db.String(30), nullable=False)
    analysis_timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

    audit_log = db.relationship("AuditLog", back_populates="ai_analysis")
    alert = db.relationship(
        "SecurityAlert", back_populates="analysis", uselist=False,
        cascade="all, delete-orphan",
    )


class SecurityAlert(db.Model):
    """Administrator-visible alert without patient or raw user identifiers."""

    __tablename__ = "security_alerts"
    __table_args__ = (
        db.Index("ix_security_alert_status_created", "status", "created_at"),
        db.Index("ix_security_alert_risk_created", "risk_level", "created_at"),
    )

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(
        db.Integer, db.ForeignKey("ai_analysis_logs.id", ondelete="CASCADE"),
        nullable=False, unique=True,
    )
    pseudonymous_user_ref = db.Column(db.String(64), nullable=False)
    user_role = db.Column(db.String(20), nullable=False)
    risk_level = db.Column(db.String(20), nullable=False)
    summary = db.Column(db.String(500), nullable=False)
    contributing_indicators = db.Column(db.JSON, nullable=True)
    status = db.Column(db.String(20), nullable=False, default="OPEN")
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    acknowledged_at = db.Column(db.DateTime, nullable=True)
    resolved_at = db.Column(db.DateTime, nullable=True)

    analysis = db.relationship("AIAnalysisLog", back_populates="alert")


class ModelMetadata(db.Model):
    """Trusted model release metadata; contains no event or document contents."""

    __tablename__ = "model_metadata"

    id = db.Column(db.Integer, primary_key=True)
    model_version = db.Column(db.String(100), nullable=False, unique=True)
    model_type = db.Column(db.String(80), nullable=False)
    training_data_hash = db.Column(db.String(64), nullable=False)
    metrics = db.Column(db.JSON, nullable=False)
    artifact_manifest = db.Column(db.JSON, nullable=False)
    data_source = db.Column(db.String(40), nullable=False, default="synthetic")
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
