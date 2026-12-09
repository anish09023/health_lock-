from functools import wraps
from flask import abort
from flask_login import current_user
from app.models import AccessPermission


def roles_required(*roles):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not current_user.is_authenticated:
                abort(403)
            if current_user.role not in roles:
                abort(403)
            return func(*args, **kwargs)
        return wrapper
    return decorator


def doctor_can_access_patient(doctor_id, patient_id):
    if not doctor_id or not patient_id:
        return False
    permission = AccessPermission.query.filter_by(
        patient_id=patient_id,
        doctor_id=doctor_id,
        is_active=True,
    ).first()
    if not permission or not permission.is_valid():
        return False
    return bool(permission.doctor and permission.doctor.user and permission.doctor.user.is_active)
