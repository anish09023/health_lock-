from app.extensions import db, bcrypt
from app.models import User, Patient
from app.audit.logger import log_activity
from email_validator import validate_email, EmailNotValidError


def hash_password(password):
    return bcrypt.generate_password_hash(password).decode("utf-8")


def create_admin(full_name, email, password):
    full_name = full_name.strip()
    email = email.strip().lower()
    if not full_name or not email or not password:
        raise ValueError("All administrator fields are required.")
    if len(full_name) < 2 or len(full_name) > 120:
        raise ValueError("Admin name must be between 2 and 120 characters.")
    try:
        email = validate_email(email, check_deliverability=False).normalized.lower()
    except EmailNotValidError as exc:
        raise ValueError("A valid email address is required.") from exc
    if len(password) < 12:
        raise ValueError("Password must be at least 12 characters.")
    if User.query.filter_by(email=email).first():
        raise ValueError("An account already exists for this email.")
    user = User(full_name=full_name.strip(), email=email, password_hash=hash_password(password), role="ADMIN")
    db.session.add(user)
    db.session.commit()
    log_activity(user.id, "ADMIN_CREATED", "User", user.id, "SUCCESS")
    return user


def register_patient(full_name, email, password, phone, date_of_birth, gender, address, blood_group):
    email = email.strip().lower()
    if User.query.filter_by(email=email).first():
        raise ValueError("An account already exists for this email.")
    user = User(full_name=full_name.strip(), email=email, password_hash=hash_password(password), role="PATIENT", phone=phone)
    patient = Patient(
        user=user,
        date_of_birth=date_of_birth,
        gender=gender,
        address=address,
        blood_group=blood_group,
    )
    db.session.add(patient)
    db.session.commit()
    log_activity(user.id, "PATIENT_REGISTERED", "Patient", patient.id, "SUCCESS")
    return user
