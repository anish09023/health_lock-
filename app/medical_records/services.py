"""Encrypted medical-record storage, authorization, and verification workflows."""

from datetime import datetime, timezone
from io import BytesIO
import json
import os
import uuid
from typing import BinaryIO

from flask import current_app
from werkzeug.utils import secure_filename

from app.audit.logger import log_activity
from app.authorization import doctor_can_access_patient
from app.extensions import db
from app.models import (
    AccessPermission,
    CryptoKey,
    MedicalRecord,
    MedicalRecordKeyEnvelope,
    MedicalRecordSignature,
    Patient,
    User,
)
from app.security.decryption import DecryptionError, decrypt_document
from app.security.digital_signature import (
    SIGNATURE_ALGORITHM,
    sign_data,
    verify_signature,
)
from app.security.encryption import encrypt_document, generate_aes_key
from app.security.hashing import sha256_hex, verify_hash_hex
from app.security.key_management import (
    KeyManagementError,
    load_public_key,
    unwrap_aes_key,
    wrap_aes_key,
)
from app.security.runtime import (
    DatabaseKeyManager,
    get_key_manager,
    server_encryption_key_id,
    user_encryption_key_id,
    user_signing_key_id,
)


class RecordSecurityError(RuntimeError):
    """Raised when a record cannot safely be encrypted or verified."""


class MedicalStorageService:
    """File operations constrained to the configured encrypted-storage directory."""

    def __init__(self, root_folder: str):
        self.root_folder = os.path.abspath(root_folder)
        os.makedirs(self.root_folder, exist_ok=True)

    def validate_record(self, file: BinaryIO, max_size: int) -> str | None:
        if not file or not getattr(file, "filename", None):
            return "A PDF file is required."
        if not file.filename.lower().endswith(".pdf"):
            return "Only PDF files are allowed."
        stream = file.stream if hasattr(file, "stream") else file
        header = stream.read(5)
        stream.seek(0)
        if header != b"%PDF-":
            return "The uploaded file is not a valid PDF."
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(0)
        if size > max_size:
            return f"File exceeds the {max_size // 1048576} MB limit."
        if size == 0:
            return "The uploaded file is empty."
        return None

    def save_encrypted_record(self, ciphertext: bytes, stored_name: str) -> str:
        if not stored_name.endswith(".enc") or os.path.basename(stored_name) != stored_name:
            raise ValueError("Invalid encrypted storage filename.")
        path = os.path.join(self.root_folder, stored_name)
        with open(path, "xb") as stream:
            stream.write(ciphertext)
        return path

    def get_encrypted_record(self, file_path: str) -> bytes:
        absolute = os.path.abspath(file_path)
        if os.path.commonpath([absolute, self.root_folder]) != self.root_folder:
            raise ValueError("Invalid storage path.")
        if not os.path.isfile(absolute):
            raise FileNotFoundError("Encrypted record not found.")
        with open(absolute, "rb") as stream:
            return stream.read()

    def delete_record(self, file_path: str) -> None:
        absolute = os.path.abspath(file_path)
        if os.path.commonpath([absolute, self.root_folder]) != self.root_folder:
            raise ValueError("Invalid storage path.")
        if os.path.isfile(absolute):
            os.remove(absolute)


def _storage() -> MedicalStorageService:
    return MedicalStorageService(current_app.config["UPLOAD_FOLDER"])


def _aad(record_id: int, patient_id: int, version: int) -> bytes:
    return f"healthlock-record:{record_id}:{patient_id}:aad-v{version}".encode("ascii")


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _signature_manifest(
    record: MedicalRecord,
    signature: MedicalRecordSignature,
    ciphertext_hash: str,
) -> bytes:
    manifest = {
        "version": 1,
        "document_id": record.id,
        "patient_id": record.patient_id,
        "signer_identity": signature.signer_identity,
        "signed_at": signature.signed_at.isoformat(timespec="microseconds"),
        "title": record.title,
        "record_type": record.record_type,
        "description": record.description,
        "original_filename": record.original_filename,
        "document_hash": record.document_hash,
        "ciphertext_hash": ciphertext_hash,
        "encrypted_aes_key_hash": sha256_hex(record.encrypted_aes_key),
        "nonce": record.nonce.hex(),
        "authentication_tag": record.authentication_tag.hex(),
        "aad_version": record.aad_version,
        "wrapped_key_version": record.wrapped_key_version,
        "encryption_algorithm": record.encryption_algorithm,
        "hash_algorithm": record.hash_algorithm,
    }
    return json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _key_record(key_id: str, version: int) -> CryptoKey:
    record = CryptoKey.query.filter_by(key_id=key_id, key_version=version).first()
    if record is None:
        raise RecordSecurityError("Required cryptographic key version is unavailable.")
    return record


def _authorize_record_access(user: User, record: MedicalRecord) -> bool:
    if not user.is_active:
        return False
    if user.role == "PATIENT":
        return bool(user.patient and user.patient.id == record.patient_id)
    if user.role == "DOCTOR":
        return bool(
            user.doctor
            and doctor_can_access_patient(user.doctor.id, record.patient_id)
        )
    return False


def _active_doctor_users(patient_id: int) -> list[User]:
    permissions = AccessPermission.query.filter_by(
        patient_id=patient_id, is_active=True
    ).all()
    users = []
    for permission in permissions:
        if permission.is_valid() and permission.doctor and permission.doctor.user:
            if permission.doctor.user.is_active:
                users.append(permission.doctor.user)
    return users


def _create_recipient_envelopes(
    record: MedicalRecord,
    recipient_ids: set[int],
    aes_key: bytes,
    manager: DatabaseKeyManager,
) -> None:
    for recipient_id in recipient_ids:
        recipient_key, _ = manager.ensure_key(
            user_encryption_key_id(recipient_id),
            "RECIPIENT_ENCRYPTION",
            "RSA-3072-OAEP-SHA256",
            owner_user_id=recipient_id,
        )
        db.session.add(
            MedicalRecordKeyEnvelope(
                medical_record_id=record.id,
                recipient_user_id=recipient_id,
                key_id=recipient_key.key_id,
                key_version=recipient_key.key_version,
                wrapped_aes_key=wrap_aes_key(
                    load_public_key(recipient_key.public_key), aes_key
                ),
            )
        )


def _sign_record(
    record: MedicalRecord,
    signer_id: int | None,
    signer_identity: str,
    key_id: str,
    owner_user_id: int | None,
    ciphertext: bytes,
    manager: DatabaseKeyManager,
) -> None:
    signing_key, signing_private = manager.ensure_key(
        key_id,
        "DIGITAL_SIGNING",
        "RSA-3072-PSS-SHA256",
        owner_user_id=owner_user_id,
    )
    signature = MedicalRecordSignature(
        medical_record_id=record.id,
        signer_id=signer_id,
        signer_identity=signer_identity,
        signature_algorithm=SIGNATURE_ALGORITHM,
        key_id=signing_key.key_id,
        public_key_version=signing_key.key_version,
        signed_at=_utcnow_naive(),
        verification_status="PENDING",
        signature_data=b"",
    )
    db.session.add(signature)
    db.session.flush()
    signature.signature_data = sign_data(
        signing_private,
        _signature_manifest(record, signature, sha256_hex(ciphertext)),
    )


class MedicalRecordService:
    """Coordinates crypto primitives with authorization, persistence, and auditing."""

    @staticmethod
    def upload(
        actor: User,
        patient: Patient,
        uploaded_file: BinaryIO,
        title: str,
        record_type: str,
        description: str | None,
    ) -> MedicalRecord:
        if not actor.is_active or actor.role not in {"DOCTOR", "ADMIN"}:
            log_activity(actor.id, "UNAUTHORIZED_DECRYPTION_ATTEMPT", "Patient", patient.id, "FAILURE")
            raise RecordSecurityError("The user is not authorized to upload records.")
        if actor.role == "DOCTOR" and (
            not actor.doctor
            or not doctor_can_access_patient(actor.doctor.id, patient.id)
        ):
            log_activity(actor.id, "UNAUTHORIZED_ACCESS_ATTEMPT", "Patient", patient.id, "FAILURE")
            raise RecordSecurityError("The doctor does not have patient access.")

        storage = _storage()
        validation_error = storage.validate_record(
            uploaded_file, current_app.config["MAX_CONTENT_LENGTH"]
        )
        if validation_error:
            log_activity(actor.id, "MEDICAL_RECORD_UPLOAD", "Patient", patient.id, "FAILURE")
            raise RecordSecurityError(validation_error)

        stream = uploaded_file.stream if hasattr(uploaded_file, "stream") else uploaded_file
        plaintext = stream.read()
        original_filename = secure_filename(uploaded_file.filename)
        stored_filename = f"{uuid.uuid4().hex}.enc"
        manager = get_key_manager()
        ciphertext_path = None
        try:
            record = MedicalRecord(
                patient_id=patient.id,
                doctor_id=actor.doctor.id if actor.role == "DOCTOR" else None,
                title=title,
                record_type=record_type,
                description=description,
                original_filename=original_filename,
                stored_filename=stored_filename,
                file_path="pending",
                encrypted_file_path="pending",
                mime_type="application/pdf",
                file_size=len(plaintext),
                aad_version=1,
                hash_algorithm="SHA-256",
                encryption_algorithm="AES-256-GCM",
            )
            db.session.add(record)
            db.session.flush()

            key_id = server_encryption_key_id()
            server_key, _ = manager.ensure_key(
                key_id, "KEY_ENCRYPTION", "RSA-3072-OAEP-SHA256"
            )
            aes_key = generate_aes_key()
            digest = sha256_hex(plaintext)
            encrypted = encrypt_document(
                plaintext, aes_key, _aad(record.id, patient.id, record.aad_version)
            )
            record.nonce = encrypted.nonce
            record.authentication_tag = encrypted.tag
            record.document_hash = digest
            record.wrapped_key_version = server_key.key_version
            record.encryption_timestamp = _utcnow_naive()
            record.encrypted_aes_key = wrap_aes_key(
                load_public_key(server_key.public_key), aes_key
            )

            ciphertext_path = storage.save_encrypted_record(
                encrypted.ciphertext, stored_filename
            )
            record.file_path = ciphertext_path
            record.encrypted_file_path = ciphertext_path

            recipients = {patient.user_id, actor.id}
            recipients.update(user.id for user in _active_doctor_users(patient.id))
            _create_recipient_envelopes(record, recipients, aes_key, manager)
            _sign_record(
                record,
                actor.id,
                f"user:{actor.id}",
                user_signing_key_id(actor.id),
                actor.id,
                encrypted.ciphertext,
                manager,
            )
            db.session.commit()
        except Exception:
            db.session.rollback()
            if ciphertext_path:
                storage.delete_record(ciphertext_path)
            log_activity(
                actor.id, "DOCUMENT_ENCRYPTION_FAILED", "Patient", patient.id, "FAILURE"
            )
            raise

        log_activity(actor.id, "DOCUMENT_ENCRYPTED", "MedicalRecord", record.id, "SUCCESS")
        log_activity(actor.id, "SIGNATURE_GENERATED", "MedicalRecord", record.id, "SUCCESS")
        log_activity(actor.id, "MEDICAL_RECORD_UPLOAD", "MedicalRecord", record.id, "SUCCESS")
        return record

    @staticmethod
    def migrate_legacy_record(record: MedicalRecord) -> None:
        """Encrypt one Phase 1 plaintext file and sign it as a migration import."""
        storage = _storage()
        old_path = record.file_path
        plaintext = storage.get_encrypted_record(old_path)
        if not plaintext.startswith(b"%PDF-") or not plaintext:
            raise RecordSecurityError(
                f"Legacy record {record.id} is not a valid PDF."
            )
        if len(plaintext) > current_app.config["MAX_CONTENT_LENGTH"]:
            raise RecordSecurityError(
                f"Legacy record {record.id} exceeds the configured size limit."
            )
        manager = get_key_manager()
        ciphertext_path = None
        try:
            server_key, _ = manager.ensure_key(
                server_encryption_key_id(),
                "KEY_ENCRYPTION",
                "RSA-3072-OAEP-SHA256",
            )
            aes_key = generate_aes_key()
            encrypted = encrypt_document(
                plaintext, aes_key, _aad(record.id, record.patient_id, 1)
            )
            record.encryption_algorithm = "AES-256-GCM"
            record.aad_version = 1
            record.hash_algorithm = "SHA-256"
            record.document_hash = sha256_hex(plaintext)
            record.nonce = encrypted.nonce
            record.authentication_tag = encrypted.tag
            record.wrapped_key_version = server_key.key_version
            record.encrypted_aes_key = wrap_aes_key(
                load_public_key(server_key.public_key), aes_key
            )
            record.encryption_timestamp = _utcnow_naive()
            record.stored_filename = f"{uuid.uuid4().hex}.enc"
            ciphertext_path = storage.save_encrypted_record(
                encrypted.ciphertext, record.stored_filename
            )
            record.file_path = ciphertext_path
            record.encrypted_file_path = ciphertext_path
            recipients = {record.patient.user_id}
            recipients.update(
                user.id for user in _active_doctor_users(record.patient_id)
            )
            _create_recipient_envelopes(record, recipients, aes_key, manager)
            _sign_record(
                record,
                None,
                "system:legacy-migration",
                "healthlock-system-migration-signing",
                None,
                encrypted.ciphertext,
                manager,
            )
            db.session.commit()
        except Exception:
            db.session.rollback()
            if ciphertext_path:
                storage.delete_record(ciphertext_path)
            log_activity(
                None, "LEGACY_RECORD_ENCRYPTION_FAILED",
                "MedicalRecord", record.id, "FAILURE",
            )
            raise

        if os.path.abspath(old_path) != os.path.abspath(ciphertext_path):
            storage.delete_record(old_path)
        log_activity(None, "DOCUMENT_ENCRYPTED", "MedicalRecord", record.id, "SUCCESS")
        log_activity(None, "SIGNATURE_GENERATED", "MedicalRecord", record.id, "SUCCESS")
        log_activity(None, "LEGACY_RECORD_ENCRYPTED", "MedicalRecord", record.id, "SUCCESS")

    @staticmethod
    def retrieve(user: User, record: MedicalRecord) -> BytesIO:
        if not _authorize_record_access(user, record):
            log_activity(user.id, "UNAUTHORIZED_DECRYPTION_ATTEMPT", "MedicalRecord", record.id, "FAILURE")
            raise PermissionError("You do not have permission to decrypt this record.")
        envelope = MedicalRecordKeyEnvelope.query.filter_by(
            medical_record_id=record.id, recipient_user_id=user.id
        ).first()
        if envelope is None:
            log_activity(user.id, "UNAUTHORIZED_DECRYPTION_ATTEMPT", "MedicalRecord", record.id, "FAILURE")
            raise PermissionError("No recipient key envelope exists for this user.")
        if not all(
            (
                record.encrypted_file_path,
                record.encrypted_aes_key,
                record.wrapped_key_version,
                record.nonce,
                record.authentication_tag,
                record.document_hash,
                record.aad_version,
            )
        ):
            raise RecordSecurityError("The record is missing required encryption metadata.")

        try:
            ciphertext = _storage().get_encrypted_record(record.encrypted_file_path)
            signature = MedicalRecordSignature.query.filter_by(
                medical_record_id=record.id
            ).order_by(MedicalRecordSignature.signed_at.desc()).first()
            if signature is None:
                raise RecordSecurityError("The document has no digital signature.")
            signer_key = _key_record(signature.key_id, signature.public_key_version)
            manager = get_key_manager()
            trusted_signer_public_key = manager.load_private_key(
                signer_key
            ).public_key()
            signature_valid = verify_signature(
                trusted_signer_public_key,
                _signature_manifest(record, signature, sha256_hex(ciphertext)),
                signature.signature_data,
            )
            if not signature_valid:
                signature.verification_status = "INVALID"
                db.session.commit()
                log_activity(user.id, "SIGNATURE_VERIFICATION_FAILED", "MedicalRecord", record.id, "FAILURE")
                raise RecordSecurityError("The document signature is invalid.")
            signature.verification_status = "VALID"
            db.session.commit()

            recipient_key = _key_record(envelope.key_id, envelope.key_version)
            aes_key = unwrap_aes_key(
                manager.load_private_key(recipient_key), envelope.wrapped_aes_key
            )
            plaintext = decrypt_document(
                ciphertext,
                aes_key,
                record.nonce,
                record.authentication_tag,
                _aad(record.id, record.patient_id, record.aad_version),
            )
            if not verify_hash_hex(plaintext, record.document_hash):
                log_activity(user.id, "HASH_VERIFICATION_FAILED", "MedicalRecord", record.id, "FAILURE")
                raise RecordSecurityError("The document integrity check failed.")
        except (DecryptionError, KeyManagementError, FileNotFoundError, ValueError) as exc:
            if isinstance(exc, DecryptionError):
                log_activity(user.id, "AES_AUTHENTICATION_FAILURE", "MedicalRecord", record.id, "FAILURE")
            elif isinstance(exc, KeyManagementError):
                log_activity(user.id, "UNAUTHORIZED_DECRYPTION_ATTEMPT", "MedicalRecord", record.id, "FAILURE")
            else:
                log_activity(user.id, "CRYPTOGRAPHIC_VERIFICATION_FAILED", "MedicalRecord", record.id, "FAILURE")
            raise RecordSecurityError("The document could not be securely verified.") from exc

        log_activity(user.id, "HASH_VERIFICATION_SUCCESS", "MedicalRecord", record.id, "SUCCESS")
        log_activity(user.id, "DOCUMENT_DECRYPTED", "MedicalRecord", record.id, "SUCCESS")
        log_activity(user.id, "MEDICAL_RECORD_DOWNLOAD", "MedicalRecord", record.id, "SUCCESS")
        return BytesIO(plaintext)

    @staticmethod
    def grant_recipient_access(patient_id: int, recipient: User) -> None:
        """Create recipient-specific envelopes after the patient grants permission."""
        manager = get_key_manager()
        records = MedicalRecord.query.filter_by(patient_id=patient_id).all()
        for record in records:
            if not record.encrypted_aes_key or not record.wrapped_key_version:
                continue
            recipient_key, _ = manager.ensure_key(
                user_encryption_key_id(recipient.id),
                "RECIPIENT_ENCRYPTION",
                "RSA-3072-OAEP-SHA256",
                owner_user_id=recipient.id,
            )
            server_key = _key_record(
                server_encryption_key_id(), record.wrapped_key_version
            )
            server_private = manager.load_private_key(server_key)
            aes_key = unwrap_aes_key(server_private, record.encrypted_aes_key)
            envelope = MedicalRecordKeyEnvelope.query.filter_by(
                medical_record_id=record.id, recipient_user_id=recipient.id
            ).first()
            wrapped = wrap_aes_key(
                load_public_key(recipient_key.public_key), aes_key
            )
            if envelope:
                envelope.key_id = recipient_key.key_id
                envelope.key_version = recipient_key.key_version
                envelope.wrapped_aes_key = wrapped
            else:
                db.session.add(
                    MedicalRecordKeyEnvelope(
                        medical_record_id=record.id,
                        recipient_user_id=recipient.id,
                        key_id=recipient_key.key_id,
                        key_version=recipient_key.key_version,
                        wrapped_aes_key=wrapped,
                    )
                )


def initialize_user_keys(user_id: int) -> None:
    """Provision recipient and signing identities during explicit key setup."""
    manager = get_key_manager()
    manager.ensure_key(
        user_encryption_key_id(user_id),
        "RECIPIENT_ENCRYPTION",
        "RSA-3072-OAEP-SHA256",
        owner_user_id=user_id,
    )
    manager.ensure_key(
        user_signing_key_id(user_id),
        "DIGITAL_SIGNING",
        "RSA-3072-PSS-SHA256",
        owner_user_id=user_id,
    )
