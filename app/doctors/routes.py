from flask import Blueprint, render_template, redirect, url_for, flash, request, abort
from flask_login import login_required, current_user
from sqlalchemy import or_
from app.extensions import db
from app.models import User, Doctor, Patient, AccessPermission, ConsentRecord
from app.forms import DoctorForm
from app.authorization import roles_required
from app.authentication.services import hash_password
from app.audit.logger import log_activity

doctors_bp = Blueprint("doctors", __name__, url_prefix="/doctors")


@doctors_bp.route("/")
@login_required
@roles_required("ADMIN")
def admin_list():
    search = request.args.get("search", "").strip()
    query = Doctor.query.join(User)
    if search:
        like = f"%{search}%"
        query = query.filter(or_(User.full_name.ilike(like), User.email.ilike(like), Doctor.license_number.ilike(like)))
    doctors = query.order_by(User.full_name).all()
    return render_template("admin/doctors.html", doctors=doctors, search=search)


@doctors_bp.route("/add", methods=["GET", "POST"])
@login_required
@roles_required("ADMIN")
def add():
    form = DoctorForm()
    if form.validate_on_submit():
        if not form.password.data:
            flash("A temporary password is required.", "danger")
            return render_template("admin/add_doctor.html", form=form)
        email = form.email.data.strip().lower()
        if User.query.filter_by(email=email).first():
            flash("An account already exists for this email.", "danger")
            return render_template("admin/add_doctor.html", form=form)
        if Doctor.query.filter_by(license_number=form.license_number.data.strip()).first():
            flash("This medical license number is already registered.", "danger")
            return render_template("admin/add_doctor.html", form=form)
        password = form.password.data
        user = User(
            full_name=form.full_name.data.strip(),
            email=email,
            password_hash=hash_password(password),
            role="DOCTOR",
            phone=form.phone.data.strip() if form.phone.data else None,
            is_active=True,
        )
        doctor = Doctor(
            user=user,
            specialization=form.specialization.data.strip(),
            qualification=form.qualification.data.strip(),
            license_number=form.license_number.data.strip(),
            department=form.department.data.strip(),
            experience_years=form.experience_years.data,
        )
        db.session.add(doctor)
        db.session.commit()
        log_activity(current_user.id, "DOCTOR_REGISTERED", "Doctor", doctor.id, "SUCCESS")
        flash("Doctor account created.", "success")
        return redirect(url_for("doctors.admin_list"))
    return render_template("admin/add_doctor.html", form=form)


@doctors_bp.route("/<int:doctor_id>/edit", methods=["GET", "POST"])
@login_required
@roles_required("ADMIN")
def edit(doctor_id):
    doctor = db.session.get(Doctor, doctor_id)
    if not doctor:
        abort(404)
    form = DoctorForm(obj=doctor)
    if request.method == "GET":
        form.full_name.data = doctor.user.full_name
        form.email.data = doctor.user.email
        form.phone.data = doctor.user.phone
    if form.validate_on_submit():
        existing = User.query.filter(User.email == form.email.data.strip().lower(), User.id != doctor.user_id).first()
        if existing:
            flash("Email is already in use.", "danger")
            return render_template("admin/edit_doctor.html", form=form, doctor=doctor)
        existing_license = Doctor.query.filter(Doctor.license_number == form.license_number.data.strip(), Doctor.id != doctor.id).first()
        if existing_license:
            flash("License number is already in use.", "danger")
            return render_template("admin/edit_doctor.html", form=form, doctor=doctor)
        doctor.user.full_name = form.full_name.data.strip()
        doctor.user.email = form.email.data.strip().lower()
        doctor.user.phone = form.phone.data.strip() if form.phone.data else None
        doctor.specialization = form.specialization.data.strip()
        doctor.qualification = form.qualification.data.strip()
        doctor.license_number = form.license_number.data.strip()
        doctor.department = form.department.data.strip()
        doctor.experience_years = form.experience_years.data
        db.session.commit()
        flash("Doctor updated.", "success")
        return redirect(url_for("doctors.admin_list"))
    return render_template("admin/edit_doctor.html", form=form, doctor=doctor)


@doctors_bp.route("/<int:doctor_id>/status", methods=["POST"])
@login_required
@roles_required("ADMIN")
def change_status(doctor_id):
    doctor = db.session.get(Doctor, doctor_id)
    if not doctor:
        abort(404)
    doctor.user.is_active = not doctor.user.is_active
    db.session.commit()
    log_activity(current_user.id, "DOCTOR_STATUS_CHANGED", "Doctor", doctor.id, "SUCCESS")
    flash("Doctor account status updated.", "success")
    return redirect(url_for("doctors.admin_list"))


@doctors_bp.route("/profile")
@login_required
@roles_required("DOCTOR")
def profile():
    return render_template("doctor/profile.html", profile=current_user.doctor)


@doctors_bp.route("/patients")
@login_required
@roles_required("DOCTOR")
def patients():
    search = request.args.get("search", "").strip()
    patient_ids = [
        permission.patient_id
        for permission in AccessPermission.query.filter_by(doctor_id=current_user.doctor.id, is_active=True).all()
        if permission.is_valid()
    ]
    query = Patient.query.filter(Patient.id.in_(patient_ids)) if patient_ids else Patient.query.filter(False)
    if search:
        like = f"%{search}%"
        if search.isdigit():
            query = query.join(User).filter(or_(User.full_name.ilike(like), Patient.id == int(search)))
        else:
            query = query.join(User).filter(User.full_name.ilike(like))
    patients = query.join(User).order_by(User.full_name).all()
    return render_template("doctor/patients.html", patients=patients, search=search)


@doctors_bp.route("/patients/<int:patient_id>/request-access", methods=["POST"])
@login_required
@roles_required("DOCTOR")
def request_access(patient_id):
    patient = db.session.get(Patient, patient_id)
    if not patient:
        abort(404)
    existing = AccessPermission.query.filter_by(patient_id=patient_id, doctor_id=current_user.doctor.id).first()
    if existing and existing.is_valid():
        flash("You already have access to this patient.", "info")
        return redirect(url_for("patients.detail", patient_id=patient_id))
    db.session.add(ConsentRecord(
        patient_id=patient_id,
        doctor_id=current_user.doctor.id,
        action="REQUEST",
        details="Doctor requested patient access",
    ))
    db.session.commit()
    log_activity(current_user.id, "ACCESS_REQUESTED", "Patient", patient_id, "SUCCESS")
    flash("Access request recorded for patient review.", "success")
    return redirect(url_for("doctors.patients"))
