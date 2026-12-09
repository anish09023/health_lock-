import io
import os
import pytest
import time
from datetime import datetime, timedelta, timezone
from app import create_app
from app.extensions import bcrypt, db
from app.models import (
    AccessPermission,
    AuditLog,
    CryptoKey,
    MedicalRecord,
    Patient,
    User,
)
from config import ProductionConfig, TestingConfig


def test_production_requires_redis_rate_limit_storage():
    class ProductionWithoutRedis(ProductionConfig):
        RATELIMIT_STORAGE_URI = "memory://"

    with pytest.raises(RuntimeError, match="RATELIMIT_STORAGE_URI"):
        ProductionWithoutRedis.validate()


def test_production_accepts_redis_rate_limit_storage(monkeypatch):
    class ProductionWithRedis(ProductionConfig):
        RATELIMIT_STORAGE_URI = "rediss://redis.example.test:6380/0"
        CRYPTO_KEY_PROVIDER = object()
        AI_MODEL_SIGNING_KEY = "test-signing-key"
        AI_PSEUDONYM_KEY = "test-pseudonym-key"

    monkeypatch.setattr(ProductionWithRedis, "SECRET_KEY", "test-secret")
    monkeypatch.setenv("DB_USER", "test-user")
    monkeypatch.setenv("DB_PASSWORD", "test-password")
    monkeypatch.setenv("DB_NAME", "test-db")

    ProductionWithRedis.validate()
from tests.conftest import login


def test_patient_registration(client):
    response = client.post("/auth/register", data={
        "full_name": "Test Patient",
        "email": "patient@example.com",
        "password": "ValidPassword123!",
        "confirm_password": "ValidPassword123!",
        "phone": "5551234567",
        "gender": "Female",
        "address": "1 Test Street",
        "blood_group": "O+",
        "role": "ADMIN",
    }, follow_redirects=True)
    assert response.status_code == 200
    assert b"Registration successful" in response.data
    assert User.query.filter_by(email="patient@example.com").one().role == "PATIENT"


def test_duplicate_email(client, make_user):
    make_user("Existing Patient", "patient@example.com")
    response = client.post("/auth/register", data={
        "full_name": "Another Patient",
        "email": "patient@example.com",
        "password": "ValidPassword123!",
        "confirm_password": "ValidPassword123!",
    }, follow_redirects=True)
    assert b"already exists" in response.data


def test_valid_login_logout(client, make_user):
    make_user("Test Patient", "patient@example.com")
    response = login(client, "patient@example.com")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/patient")
    response = client.post("/auth/logout", follow_redirects=True)
    assert response.status_code == 200
    after_logout = client.get("/dashboard/patient")
    assert after_logout.status_code == 302
    assert after_logout.headers["Location"].split("?")[0].endswith("/auth/login")


def test_unknown_email_login_is_rejected(client):
    response = login(client, "unknown@example.com")
    assert response.status_code == 200
    assert b"Invalid email or password" in response.data


def test_authenticated_session_expires_after_configured_lifetime():
    class ShortSessionConfig(TestingConfig):
        SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
        PERMANENT_SESSION_LIFETIME = timedelta(seconds=1)
        AI_AUTO_ANALYZE = False

    isolated_app = create_app(ShortSessionConfig)
    with isolated_app.app_context():
        db.create_all()
        user = User(
            full_name="Session Test Patient",
            email="session-expiry@example.com",
            password_hash=bcrypt.generate_password_hash(
                "ValidPassword123!"
            ).decode("utf-8"),
            role="PATIENT",
            is_active=True,
        )
        db.session.add(user)
        db.session.flush()
        db.session.add(Patient(user_id=user.id))
        db.session.commit()

    try:
        client = isolated_app.test_client()
        response = client.post(
            "/auth/login",
            data={
                "email": "session-expiry@example.com",
                "password": "ValidPassword123!",
            },
        )
        assert response.status_code == 302

        time.sleep(2)
        expired = client.get("/dashboard/patient")

        assert expired.status_code == 302
        assert expired.headers["Location"].split("?")[0].endswith("/auth/login")
    finally:
        with isolated_app.app_context():
            db.session.remove()
            db.drop_all()


def test_csrf_rejects_login_post_without_token(app, client):
    app.config["WTF_CSRF_ENABLED"] = True

    response = client.post(
        "/auth/login",
        data={"email": "synthetic@example.com", "password": "NotARealPassword123!"},
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "path",
    ["/dashboard/admin", "/doctors/", "/patients/", "/records/", "/audit/"],
)
def test_unauthenticated_direct_admin_routes_require_login(client, path):
    response = client.get(path)
    assert response.status_code == 302
    assert response.headers["Location"].split("?")[0].endswith("/auth/login")


def test_doctor_login_redirects_to_doctor_dashboard(client, make_user):
    make_user("Test Doctor", "doctor@example.com", role="DOCTOR")
    response = login(client, "doctor@example.com")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/doctor")
    assert client.get(response.headers["Location"]).status_code == 200


def test_invalid_password_recorded(client, make_user):
    make_user("Test Patient", "patient@example.com")
    login(client, "patient@example.com", "WrongPassword123!")
    assert AuditLog.query.filter_by(action="LOGIN_FAILED").first() is not None


def test_inactive_account(client, make_user):
    make_user("Inactive Patient", "inactive@example.com", active=False)
    response = login(client, "inactive@example.com")
    assert b"This account is inactive" in response.data


def test_patient_cannot_view_admin_dashboard(client, make_user):
    make_user("Test Patient", "patient@example.com")
    login(client, "patient@example.com")
    response = client.get("/dashboard/admin")
    assert response.status_code == 403


def test_admin_login_redirects_to_admin_dashboard(client, make_user):
    admin = make_user("Admin User", "admin@example.com", role="ADMIN")
    response = login(client, "admin@example.com")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/admin")

    dashboard = client.get(response.headers["Location"])
    assert dashboard.status_code == 200
    assert b"Administration" in dashboard.data
    assert admin.role == "ADMIN"


def test_promote_admin_cli_changes_only_role_and_login_redirects(
    app, client, make_user
):
    target = make_user("Existing Patient", "promote@example.com")
    other = make_user("Other Patient", "keep-patient@example.com")
    original_hash = target.password_hash
    original_email = target.email
    runner = app.test_cli_runner()

    result = runner.invoke(
        args=["promote-admin", "PROMOTE@example.com"],
        input="y\n",
    )

    assert result.exit_code == 0, result.output
    assert "Verified promote@example.com now has role ADMIN." in result.output
    db.session.expire_all()
    promoted = User.query.filter_by(email=original_email).one()
    assert promoted.role == "ADMIN"
    assert promoted.password_hash == original_hash
    assert promoted.email == original_email
    assert other.role == "PATIENT"

    response = login(client, original_email)
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/admin")
    assert client.get(response.headers["Location"]).status_code == 200


def test_promote_admin_cli_requires_confirmation_and_rejects_unknown_email(
    app, make_user
):
    user = make_user("Existing Patient", "confirm-promotion@example.com")
    runner = app.test_cli_runner()

    declined = runner.invoke(
        args=["promote-admin", user.email],
        input="n\n",
    )
    assert declined.exit_code != 0
    db.session.refresh(user)
    assert user.role == "PATIENT"

    missing = runner.invoke(
        args=["promote-admin", "missing@example.com"],
        input="y\n",
    )
    assert missing.exit_code != 0
    assert "No account matches that email." in missing.output


def test_admin_navigation_includes_management_and_security_links(
    client, make_user
):
    make_user("Admin User", "admin-navigation@example.com", role="ADMIN")
    login(client, "admin-navigation@example.com")

    response = client.get("/dashboard/admin")

    assert response.status_code == 200
    for label in (
        b"Manage Doctors",
        b"Manage Patients",
        b"Medical Records",
        b"Audit Logs",
        b"AI Security Overview",
        b"AI Analysis",
        b"Security Alerts",
        b"Model Performance",
    ):
        assert label in response.data
    assert client.get("/records/").status_code == 200


@pytest.mark.parametrize("role", ["PATIENT", "DOCTOR"])
@pytest.mark.parametrize(
    "path",
    [
        "/dashboard/admin",
        "/doctors/",
        "/patients/",
        "/records/",
        "/audit/",
        "/dashboard/security",
    ],
)
def test_non_admin_roles_are_denied_admin_routes(
    client, make_user, role, path
):
    email = f"{role.lower()}-restricted@example.com"
    make_user(f"{role.title()} User", email, role=role)
    login(client, email)

    response = client.get(path)

    assert response.status_code == 403


def test_admin_can_manage_and_create_doctors(client, make_user, app):
    make_user("Admin User", "admin@example.com", role="ADMIN")
    login(client, "admin@example.com")

    doctor_list = client.get("/doctors/")
    assert doctor_list.status_code == 200
    assert b"Add doctor" in doctor_list.data

    add_page = client.get("/doctors/add")
    assert add_page.status_code == 200
    response = client.post("/doctors/add", data={
        "full_name": "New Doctor",
        "email": "newdoctor@example.com",
        "password": "TemporaryDoctorPass123!",
        "specialization": "Cardiology",
        "qualification": "MD",
        "license_number": "LIC-NEW-DOCTOR",
        "department": "Cardiology",
        "experience_years": "7",
    })
    assert response.status_code == 302

    from app.models import Doctor, User
    created_user = User.query.filter_by(email="newdoctor@example.com").one()
    assert created_user.role == "DOCTOR"
    assert created_user.password_hash != "TemporaryDoctorPass123!"
    assert Doctor.query.filter_by(user_id=created_user.id).count() == 1


def test_patient_cannot_view_another_patient(app, client, make_user):
    first = make_user("First Patient", "first@example.com")
    second = make_user("Second Patient", "second@example.com")
    login(client, "first@example.com")
    response = client.get(f"/patients/{second.patient.id}")
    assert response.status_code == 403


def test_permission_prevents_record_access(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    record = MedicalRecord(
        patient_id=patient.patient.id,
        doctor_id=doctor.doctor.id,
        title="Lab",
        record_type="Laboratory Report",
        original_filename="lab.pdf",
        stored_filename="lab.pdf",
        file_path="encrypted_storage/lab.pdf",
        mime_type="application/pdf",
        file_size=100,
    )
    db.session.add(record)
    db.session.commit()
    login(client, "doctor@example.com")
    response = client.get(f"/records/{record.id}")
    assert response.status_code == 403


def test_grant_then_download(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    permission = AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id)
    db.session.add(permission)
    db.session.commit()
    login(client, "doctor@example.com")
    upload_response = client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Test",
        "record_type": "Prescription",
        "file": (io.BytesIO(b"%PDF-1.4 test"), "test.pdf"),
    }, content_type="multipart/form-data")
    record = MedicalRecord.query.one()
    assert upload_response.status_code == 302
    response = client.get(f"/records/{record.id}/download")
    assert response.status_code == 200
    assert response.data == b"%PDF-1.4 test"


def test_revoked_permission_blocks_download(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    permission = AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id, is_active=False)
    db.session.add(permission)
    record = MedicalRecord(patient_id=patient.patient.id, doctor_id=doctor.doctor.id, title="Test", record_type="Prescription", original_filename="test.pdf", stored_filename="test.pdf", file_path="test.pdf", mime_type="application/pdf", file_size=10)
    db.session.add(record)
    db.session.commit()
    login(client, "doctor@example.com")
    response = client.get(f"/records/{record.id}/download")
    assert response.status_code == 403


def test_successful_upload(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    from app.models import AccessPermission
    db.session.add(AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id))
    db.session.commit()
    login(client, "doctor@example.com")
    response = client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Lab result",
        "record_type": "Laboratory Report",
        "description": "Synthetic",
        "file": (io.BytesIO(b"%PDF-1.4 synthetic"), "lab.pdf"),
    }, content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200
    assert MedicalRecord.query.count() == 1
    record = MedicalRecord.query.one()
    with open(record.encrypted_file_path, "rb") as encrypted_file:
        assert b"%PDF-1.4 synthetic" not in encrypted_file.read()
    assert record.encryption_algorithm == "AES-256-GCM"
    assert record.document_hash


def test_legacy_record_migration_encrypts_then_removes_plaintext(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    legacy_path = os.path.join(app.config["UPLOAD_FOLDER"], "legacy.pdf")
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    with open(legacy_path, "wb") as legacy_file:
        legacy_file.write(b"%PDF-1.4 legacy")
    record = MedicalRecord(
        patient_id=patient.patient.id,
        title="Legacy",
        record_type="Other",
        original_filename="legacy.pdf",
        stored_filename="legacy.pdf",
        file_path=legacy_path,
        mime_type="application/pdf",
        file_size=14,
    )
    db.session.add(record)
    db.session.commit()

    from app.medical_records.services import MedicalRecordService
    MedicalRecordService.migrate_legacy_record(record)

    assert not os.path.exists(legacy_path)
    with open(record.encrypted_file_path, "rb") as encrypted_file:
        assert b"%PDF-1.4 legacy" not in encrypted_file.read()
    client.post("/auth/logout")
    login(client, "patient@example.com")
    response = client.get(f"/records/{record.id}/download")
    assert response.status_code == 200
    assert response.data == b"%PDF-1.4 legacy"


def test_doctor_cannot_view_admin_dashboard(client, make_user):
    make_user("Doctor", "doctor@example.com", role="DOCTOR")
    login(client, "doctor@example.com")
    response = client.get("/dashboard/admin")
    assert response.status_code == 403


@pytest.mark.parametrize("role,email", [
    ("PATIENT", "patient-admin-page@example.com"),
    ("DOCTOR", "doctor-admin-page@example.com"),
])
def test_non_admin_cannot_access_admin_doctor_management(client, make_user, role, email):
    make_user("Non Admin", email, role=role)
    login(client, email)
    assert client.get("/doctors/").status_code == 403
    assert client.get("/doctors/add").status_code == 403


def test_deactivated_doctor_session_is_invalidated(app, client, make_user):
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    login(client, "doctor@example.com")
    doctor.is_active = False
    db.session.commit()
    response = client.get("/dashboard/doctor")
    assert response.status_code == 302


def test_expired_permission_blocks_record_access(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    permission = AccessPermission(
        patient_id=patient.patient.id,
        doctor_id=doctor.doctor.id,
        expires_at=datetime.utcnow() - timedelta(minutes=1),
    )
    db.session.add(permission)
    record = MedicalRecord(
        patient_id=patient.patient.id,
        doctor_id=doctor.doctor.id,
        title="Test",
        record_type="Prescription",
        original_filename="test.pdf",
        stored_filename="test.pdf",
        file_path="test.pdf",
        mime_type="application/pdf",
        file_size=10,
    )
    db.session.add(record)
    db.session.commit()
    login(client, "doctor@example.com")
    response = client.get(f"/records/{record.id}")
    assert response.status_code == 403


def test_patient_cannot_edit_record_metadata(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    record = MedicalRecord(
        patient_id=patient.patient.id,
        title="Test",
        record_type="Prescription",
        original_filename="test.pdf",
        stored_filename="test.pdf",
        file_path="test.pdf",
        mime_type="application/pdf",
        file_size=10,
    )
    db.session.add(record)
    db.session.commit()
    login(client, "patient@example.com")
    response = client.post(
        f"/records/{record.id}/edit",
        data={"title": "Changed", "record_type": "Other", "description": "No"},
    )
    assert response.status_code == 403


def test_invalid_pdf_upload_rejected(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    db.session.add(AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id))
    db.session.commit()
    login(client, "doctor@example.com")
    response = client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Invalid file",
        "record_type": "Laboratory Report",
        "description": "Synthetic",
        "file": (io.BytesIO(b"not a pdf"), "lab.pdf"),
    }, content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200
    assert MedicalRecord.query.count() == 0
    assert AuditLog.query.filter_by(action="MEDICAL_RECORD_UPLOAD", status="FAILURE").first() is not None


def test_create_admin_cli(app):
    runner = app.test_cli_runner()
    result = runner.invoke(args=["create-admin"], input=(
        "Primary Admin\n"
        "admin@example.com\n"
        "StrongAdminPass123!\n"
        "StrongAdminPass123!\n"
    ))
    assert result.exit_code == 0
    assert "Administrator account created successfully." in result.output
    assert "StrongAdminPass123!" not in result.output

    from app.models import User
    admin = User.query.filter_by(email="admin@example.com").first()
    assert admin is not None
    assert admin.role == "ADMIN"
    assert admin.password_hash != "StrongAdminPass123!"


def test_create_admin_cli_rejects_duplicate(app, make_user):
    make_user("Existing Admin", "admin@example.com", role="ADMIN")
    runner = app.test_cli_runner()
    result = runner.invoke(args=["create-admin"], input=(
        "Second Admin\n"
        "admin@example.com\n"
        "StrongAdminPass123!\n"
        "StrongAdminPass123!\n"
    ))
    assert result.exit_code != 0
    assert "already exists" in result.output


def test_unauthorized_doctor_upload_is_rejected(client, make_user):
    patient = make_user("Patient", "patient@example.com")
    make_user("Doctor", "doctor@example.com", role="DOCTOR")
    login(client, "doctor@example.com")

    response = client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Forbidden",
        "record_type": "Other",
        "file": (io.BytesIO(b"%PDF-1.4 forbidden"), "forbidden.pdf"),
    }, content_type="multipart/form-data")

    assert response.status_code == 403
    assert MedicalRecord.query.count() == 0


def test_patient_can_download_own_encrypted_record(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    db.session.add(AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id))
    db.session.commit()
    login(client, "doctor@example.com")
    client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Patient copy",
        "record_type": "Laboratory Report",
        "file": (io.BytesIO(b"%PDF-1.4 patient"), "patient.pdf"),
    }, content_type="multipart/form-data")
    record = MedicalRecord.query.one()

    client.post("/auth/logout")
    login(client, "patient@example.com")
    response = client.get(f"/records/{record.id}/download")

    assert response.status_code == 200
    assert response.data == b"%PDF-1.4 patient"
    assert AuditLog.query.filter_by(
        action="HASH_VERIFICATION_SUCCESS", status="SUCCESS"
    ).first() is not None


def test_patient_grant_creates_envelope_for_second_doctor(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    uploader = make_user("Uploader", "uploader@example.com", role="DOCTOR")
    recipient = make_user("Recipient", "recipient@example.com", role="DOCTOR")
    db.session.add(AccessPermission(patient_id=patient.patient.id, doctor_id=uploader.doctor.id))
    db.session.commit()
    login(client, "uploader@example.com")
    client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Shareable record",
        "record_type": "Other",
        "file": (io.BytesIO(b"%PDF-1.4 shared"), "shared.pdf"),
    }, content_type="multipart/form-data")
    record = MedicalRecord.query.one()

    client.post("/auth/logout")
    login(client, "patient@example.com")
    grant_response = client.post(
        f"/patients/permissions/{recipient.doctor.id}/grant",
        follow_redirects=True,
    )
    assert grant_response.status_code == 200

    client.post("/auth/logout")
    login(client, "recipient@example.com")
    response = client.get(f"/records/{record.id}/download")
    assert response.status_code == 200
    assert response.data == b"%PDF-1.4 shared"


def test_revoked_doctor_cannot_download_even_with_old_envelope(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    db.session.add(AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id))
    db.session.commit()
    login(client, "doctor@example.com")
    client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Revoked record",
        "record_type": "Other",
        "file": (io.BytesIO(b"%PDF-1.4 revoked"), "revoked.pdf"),
    }, content_type="multipart/form-data")
    record = MedicalRecord.query.one()

    client.post("/auth/logout")
    login(client, "patient@example.com")
    client.post(f"/patients/permissions/{doctor.doctor.id}/revoke")
    client.post("/auth/logout")
    login(client, "doctor@example.com")
    response = client.get(f"/records/{record.id}/download")

    assert response.status_code == 403


def test_tampered_encrypted_record_is_rejected_and_audited(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    db.session.add(AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id))
    db.session.commit()
    login(client, "doctor@example.com")
    client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Tamper test",
        "record_type": "Other",
        "file": (io.BytesIO(b"%PDF-1.4 tamper"), "tamper.pdf"),
    }, content_type="multipart/form-data")
    record = MedicalRecord.query.one()
    with open(record.encrypted_file_path, "r+b") as encrypted_file:
        encrypted_file.seek(0)
        first_byte = encrypted_file.read(1)
        encrypted_file.seek(0)
        encrypted_file.write(bytes([first_byte[0] ^ 1]))

    response = client.get(f"/records/{record.id}/download")

    assert response.status_code == 400
    assert AuditLog.query.filter_by(
        action="SIGNATURE_VERIFICATION_FAILED", status="FAILURE"
    ).first() is not None


def test_untrusted_database_signing_key_is_rejected(app, client, make_user):
    patient = make_user("Patient", "patient@example.com")
    doctor = make_user("Doctor", "doctor@example.com", role="DOCTOR")
    db.session.add(AccessPermission(patient_id=patient.patient.id, doctor_id=doctor.doctor.id))
    db.session.commit()
    login(client, "doctor@example.com")
    client.post("/records/upload", data={
        "patient_id": patient.patient.id,
        "title": "Key trust test",
        "record_type": "Other",
        "file": (io.BytesIO(b"%PDF-1.4 trusted"), "trusted.pdf"),
    }, content_type="multipart/form-data")
    record = MedicalRecord.query.one()
    signature = record.signatures[0]
    key_record = CryptoKey.query.filter_by(
        key_id=signature.key_id, key_version=signature.public_key_version
    ).one()
    key_record.public_key = b"untrusted database replacement"
    db.session.commit()

    response = client.get(f"/records/{record.id}/download")

    assert response.status_code == 400


def test_key_rotation_creates_new_version_and_retains_old_key(app):
    from app.security.runtime import get_key_manager

    with app.app_context():
        manager = get_key_manager()
        original, original_private = manager.ensure_key(
            "rotation-test", "KEY_ENCRYPTION", "RSA-3072-OAEP-SHA256"
        )
        rotated, rotated_private = manager.rotate(original)
        db.session.commit()

        assert rotated.key_version == 2
        assert original.key_status == "ROTATED"
        assert manager.load_private_key(original).private_numbers() == original_private.private_numbers()
        assert manager.load_private_key(rotated).private_numbers() == rotated_private.private_numbers()
