from flask import Blueprint, render_template, redirect, url_for, flash, abort, request
from flask_login import login_required, current_user
from sqlalchemy import or_
from app.extensions import db
from app.models import Patient, User, Doctor, AccessPermission, ConsentRecord, MedicalRecord
from app.forms import ProfileForm
from app.authorization import roles_required
from app.audit.logger import log_activity
from app.medical_records.services import MedicalRecordService, RecordSecurityError
from app.security.key_management import KeyManagementError

patients_bp = Blueprint("patients", __name__, url_prefix="/patients")


@patients_bp.route("/")
@login_required
@roles_required("ADMIN")
def admin_list():
    search = request.args.get("search", "").strip()
    query = Patient.query.join(User)
    if search:
        like = f"%{search}%"
        if search.isdigit():
            query = query.filter(or_(User.full_name.ilike(like), Patient.id == int(search)))
        else:
            query = query.filter(User.full_name.ilike(like))
    patients = query.order_by(User.full_name).all()
    return render_template("admin/patients.html", patients=patients, search=search)


@patients_bp.route("/profile")
@login_required
@roles_required("PATIENT")
def profile():
    return render_template("patient/profile.html", profile=current_user.patient)


@patients_bp.route("/profile/edit", methods=["GET", "POST"])
@login_required
@roles_required("PATIENT")
def edit_profile():
    form = ProfileForm(obj=current_user)
    if form.validate_on_submit():
        current_user.full_name = form.full_name.data.strip()
        current_user.phone = form.phone.data.strip() if form.phone.data else None
        current_user.patient.address = form.address.data.strip() if form.address.data else None
        db.session.commit()
        log_activity(current_user.id, "PATIENT_PROFILE_UPDATED", "Patient", current_user.patient.id, "SUCCESS")
        flash("Profile updated.", "success")
        return redirect(url_for("patients.profile"))
    if request.method == "GET":
        form.address.data = current_user.patient.address
    return render_template("patient/edit_profile.html", form=form)


@patients_bp.route("/<int:patient_id>")
@login_required
def detail(patient_id):
    patient = db.session.get(Patient, patient_id)
    if not patient:
        abort(404)
    if current_user.role == "PATIENT" and patient.user_id != current_user.id:
        log_activity(current_user.id, "UNAUTHORIZED_ACCESS_ATTEMPT", "Patient", patient_id, "FAILURE")
        abort(403)
    if current_user.role == "DOCTOR":
        from app.authorization import doctor_can_access_patient
        if not doctor_can_access_patient(current_user.doctor.id, patient.id):
            log_activity(current_user.id, "UNAUTHORIZED_ACCESS_ATTEMPT", "Patient", patient_id, "FAILURE")
            abort(403)
    if current_user.role not in ("ADMIN", "DOCTOR", "PATIENT"):
        abort(403)
    records = MedicalRecord.query.filter_by(patient_id=patient.id).order_by(MedicalRecord.created_at.desc()).all()
    permissions = AccessPermission.query.filter_by(patient_id=patient.id).all()
    return render_template("medical_records/list.html", patient=patient, records=records, permissions=permissions)


@patients_bp.route("/doctors")
@login_required
@roles_required("PATIENT")
def doctors():
    doctors = Doctor.query.join(User).filter(User.is_active == True, Doctor.id.isnot(None)).order_by(User.full_name).all()
    permissions = AccessPermission.query.filter_by(patient_id=current_user.patient.id).all()
    active_ids = {permission.doctor_id for permission in permissions if permission.is_valid()}
    return render_template("patient/doctors.html", doctors=doctors, active_ids=active_ids, permissions=permissions)


@patients_bp.route("/permissions/<int:doctor_id>/grant", methods=["POST"])
@login_required
@roles_required("PATIENT")
def grant_permission(doctor_id):
    doctor = db.session.get(Doctor, doctor_id)
    if not doctor or not doctor.user.is_active:
        abort(404)
    permission = AccessPermission.query.filter_by(patient_id=current_user.patient.id, doctor_id=doctor_id).first()
    if permission:
        permission.is_active = True
        from datetime import datetime, timezone
        permission.granted_at = datetime.now(timezone.utc)
        permission.revoked_at = None
    else:
        permission = AccessPermission(patient_id=current_user.patient.id, doctor_id=doctor_id)
        db.session.add(permission)
    consent = ConsentRecord(patient_id=current_user.patient.id, doctor_id=doctor_id, action="GRANT", details="Doctor access granted")
    db.session.add(consent)
    try:
        MedicalRecordService.grant_recipient_access(current_user.patient.id, doctor.user)
        db.session.commit()
    except (RecordSecurityError, KeyManagementError, OSError) as exc:
        db.session.rollback()
        log_activity(current_user.id, "CRYPTO_KEY_ENVELOPE_CREATION", "Doctor", doctor_id, "FAILURE")
        flash(f"Access could not be activated securely: {exc}", "danger")
        return redirect(url_for("patients.doctors"))
    log_activity(current_user.id, "PERMISSION_GRANTED", "AccessPermission", permission.id, "SUCCESS")
    flash("Doctor access granted.", "success")
    return redirect(url_for("patients.doctors"))


@patients_bp.route("/permissions/<int:doctor_id>/revoke", methods=["POST"])
@login_required
@roles_required("PATIENT")
def revoke_permission(doctor_id):
    permission = AccessPermission.query.filter_by(patient_id=current_user.patient.id, doctor_id=doctor_id).first()
    if not permission:
        abort(404)
    permission.is_active = False
    from datetime import datetime, timezone
    permission.revoked_at = datetime.now(timezone.utc)
    consent = ConsentRecord(patient_id=current_user.patient.id, doctor_id=doctor_id, action="REVOKE", details="Doctor access revoked")
    db.session.add(consent)
    db.session.commit()
    log_activity(current_user.id, "PERMISSION_REVOKED", "AccessPermission", permission.id, "SUCCESS")
    flash("Doctor access revoked.", "success")
    return redirect(url_for("patients.doctors"))
