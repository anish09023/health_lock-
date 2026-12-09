from flask import Blueprint, render_template, request, redirect, url_for, flash, abort, send_file
from flask_login import login_required, current_user
from app.extensions import db
from app.models import Patient, MedicalRecord
from app.forms import RecordUploadForm
from app.authorization import roles_required, doctor_can_access_patient
from app.audit.logger import log_activity
from app.medical_records.services import (
    MedicalRecordService,
    MedicalStorageService,
    RecordSecurityError,
)
from app.security.key_management import KeyManagementError

medical_records_bp = Blueprint("medical_records", __name__, url_prefix="/records")


def storage_service():
    from flask import current_app
    return MedicalStorageService(current_app.config["UPLOAD_FOLDER"])


def can_view_record(record):
    if current_user.role == "ADMIN":
        return True
    if current_user.role == "PATIENT":
        return record.patient.user_id == current_user.id
    if current_user.role == "DOCTOR":
        return doctor_can_access_patient(current_user.doctor.id, record.patient_id)
    return False


@medical_records_bp.route("/upload", methods=["GET", "POST"])
@login_required
@roles_required("DOCTOR", "ADMIN")
def upload():
    form = RecordUploadForm()
    if form.validate_on_submit():
        patient = db.session.get(Patient, form.patient_id.data)
        if not patient:
            abort(404)
        if current_user.role == "DOCTOR" and not doctor_can_access_patient(current_user.doctor.id, patient.id):
            log_activity(current_user.id, "UNAUTHORIZED_ACCESS_ATTEMPT", "Patient", patient.id, "FAILURE")
            abort(403)
        file = request.files.get("file")
        service = storage_service()
        from flask import current_app
        error = service.validate_record(file, current_app.config["MAX_CONTENT_LENGTH"])
        if error:
            log_activity(current_user.id, "MEDICAL_RECORD_UPLOAD", "Patient", patient.id, "FAILURE")
            flash(error, "danger")
            return render_template("medical_records/upload.html", form=form)
        try:
            record = MedicalRecordService.upload(
                current_user,
                patient,
                file,
                form.title.data.strip(),
                form.record_type.data,
                form.description.data.strip() if form.description.data else None,
            )
        except (RecordSecurityError, KeyManagementError) as exc:
            db.session.rollback()
            flash(str(exc), "danger")
            return render_template("medical_records/upload.html", form=form), 400
        flash("Medical record uploaded.", "success")
        return redirect(url_for("medical_records.detail", record_id=record.id))
    return render_template("medical_records/upload.html", form=form)


@medical_records_bp.route("/")
@login_required
@roles_required("ADMIN")
def admin_list():
    records = MedicalRecord.query.order_by(
        MedicalRecord.created_at.desc()
    ).limit(500).all()
    return render_template("admin/medical_records.html", records=records)


@medical_records_bp.route("/<int:record_id>")
@login_required
def detail(record_id):
    record = db.session.get(MedicalRecord, record_id)
    if not record:
        abort(404)
    if not can_view_record(record):
        log_activity(current_user.id, "UNAUTHORIZED_ACCESS_ATTEMPT", "MedicalRecord", record_id, "FAILURE")
        abort(403)
    log_activity(current_user.id, "MEDICAL_RECORD_VIEW", "MedicalRecord", record.id, "SUCCESS")
    return render_template("medical_records/details.html", record=record)


@medical_records_bp.route("/<int:record_id>/download")
@login_required
def download(record_id):
    record = db.session.get(MedicalRecord, record_id)
    if not record:
        abort(404)
    try:
        data = MedicalRecordService.retrieve(current_user, record)
    except PermissionError:
        abort(403)
    except (RecordSecurityError, KeyManagementError):
        log_activity(current_user.id, "CRYPTOGRAPHIC_VERIFICATION_FAILED", "MedicalRecord", record.id, "FAILURE")
        abort(400)
    return send_file(data, mimetype="application/pdf", as_attachment=True, download_name=record.original_filename)


@medical_records_bp.route("/<int:record_id>/delete", methods=["POST"])
@login_required
@roles_required("ADMIN")
def delete(record_id):
    record = db.session.get(MedicalRecord, record_id)
    if not record:
        abort(404)
    patient_id = record.patient_id
    storage_service().delete_record(record.encrypted_file_path or record.file_path)
    db.session.delete(record)
    db.session.commit()
    log_activity(current_user.id, "MEDICAL_RECORD_DELETED", "MedicalRecord", record_id, "SUCCESS")
    flash("Medical record deleted.", "success")
    return redirect(url_for("patients.detail", patient_id=patient_id))


@medical_records_bp.route("/<int:record_id>/edit", methods=["POST"])
@login_required
def edit(record_id):
    record = db.session.get(MedicalRecord, record_id)
    if not record:
        abort(404)
    if not can_view_record(record):
        log_activity(current_user.id, "UNAUTHORIZED_ACCESS_ATTEMPT", "MedicalRecord", record_id, "FAILURE")
        abort(403)
    if current_user.role == "PATIENT":
        log_activity(current_user.id, "UNAUTHORIZED_ACCESS_ATTEMPT", "MedicalRecord", record_id, "FAILURE")
        abort(403)
    if record.encryption_algorithm:
        flash("Encrypted record metadata is signed and cannot be edited.", "warning")
        return redirect(url_for("medical_records.detail", record_id=record.id))
    allowed_types = {"Prescription", "Laboratory Report", "Diagnosis Report", "Medical History", "Scan Report", "Other"}
    title = request.form.get("title", "").strip()
    record_type = request.form.get("record_type", "").strip()
    description = request.form.get("description", "").strip()
    if len(title) < 2 or len(title) > 200 or record_type not in allowed_types:
        flash("Invalid record metadata.", "danger")
        return redirect(url_for("medical_records.detail", record_id=record.id))
    record.title = title
    record.record_type = record_type
    record.description = description or None
    db.session.commit()
    log_activity(current_user.id, "MEDICAL_RECORD_METADATA_UPDATED", "MedicalRecord", record.id, "SUCCESS")
    flash("Medical record metadata updated.", "success")
    return redirect(url_for("medical_records.detail", record_id=record.id))
