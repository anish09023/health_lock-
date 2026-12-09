from datetime import datetime, timezone
from flask import Blueprint, render_template, redirect, url_for, flash, request, session
from flask_login import login_user, logout_user, login_required, current_user
from app.extensions import db, bcrypt
from app.forms import LoginForm, RegisterPatientForm
from app.models import User
from app.authentication.services import register_patient
from app.audit.logger import log_activity
from app import limiter

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


def dashboard_endpoint_for_role(role):
    return {
        "ADMIN": "dashboard.admin",
        "DOCTOR": "dashboard.doctor",
        "PATIENT": "dashboard.patient",
    }.get(role, "dashboard.index")


@auth_bp.route("/register", methods=["GET", "POST"])
@limiter.limit("10 per hour")
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))
    form = RegisterPatientForm()
    if form.validate_on_submit():
        try:
            register_patient(
                form.full_name.data,
                form.email.data,
                form.password.data,
                form.phone.data,
                form.date_of_birth.data,
                form.gender.data,
                form.address.data,
                form.blood_group.data,
            )
            flash("Registration successful. Please sign in.", "success")
            return redirect(url_for("auth.login"))
        except ValueError as exc:
            flash(str(exc), "danger")
    return render_template("auth/register.html", form=form)


@auth_bp.route("/login", methods=["GET", "POST"])
@limiter.limit("5 per minute")
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data.strip().lower()).first()
        if user and not user.is_active:
            log_activity(user.id, "LOGIN_FAILED", "User", user.id, "FAILURE")
            flash("This account is inactive.", "danger")
        elif user and bcrypt.check_password_hash(user.password_hash, form.password.data):
            session.clear()
            login_user(user)
            user.last_login = datetime.now(timezone.utc)
            db.session.commit()
            log_activity(user.id, "LOGIN_SUCCESS", "User", user.id, "SUCCESS")
            return redirect(url_for(dashboard_endpoint_for_role(user.role)))
        else:
            if user:
                log_activity(user.id, "LOGIN_FAILED", "User", user.id, "FAILURE")
            else:
                log_activity(None, "LOGIN_FAILED", "User", None, "FAILURE")
            flash("Invalid email or password.", "danger")
    return render_template("auth/login.html", form=form)


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    log_activity(current_user.id, "LOGOUT", "User", current_user.id, "SUCCESS")
    logout_user()
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))
