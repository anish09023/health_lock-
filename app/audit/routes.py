from flask import Blueprint, render_template, request
from datetime import datetime
from flask_login import login_required
from sqlalchemy import or_
from app.authorization import roles_required
from app.models import AuditLog, User

audit_bp = Blueprint("audit", __name__, url_prefix="/audit")


@audit_bp.route("/")
@login_required
@roles_required("ADMIN")
def logs():
    query = AuditLog.query
    user_id = request.args.get("user_id", type=int)
    action = request.args.get("action", "").strip()
    status = request.args.get("status", "").strip()
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    search = request.args.get("search", "").strip()

    if user_id:
        query = query.filter(AuditLog.user_id == user_id)
    if action:
        query = query.filter(AuditLog.action.ilike(f"%{action}%"))
    if status:
        query = query.filter(AuditLog.status == status.upper())
    if date_from:
        try:
            query = query.filter(AuditLog.timestamp >= datetime.strptime(date_from, "%Y-%m-%d"))
        except ValueError:
            pass
    if date_to:
        try:
            date_to_end = datetime.strptime(date_to, "%Y-%m-%d")
            date_to_end = date_to_end.replace(hour=23, minute=59, second=59)
            query = query.filter(AuditLog.timestamp <= date_to_end)
        except ValueError:
            pass
    if search:
        query = query.filter(
            or_(
                AuditLog.action.ilike(f"%{search}%"),
                AuditLog.resource_type.ilike(f"%{search}%"),
                AuditLog.ip_address.ilike(f"%{search}%"),
            )
        )
    logs = query.order_by(AuditLog.timestamp.desc()).limit(500).all()
    users = User.query.order_by(User.full_name).all()
    return render_template("admin/audit_logs.html", logs=logs, users=users)
