import time

from flask import current_app, g, request
from app.extensions import db
from app.models import AuditLog


def log_activity(user_id, action, resource_type=None, resource_id=None, status="SUCCESS"):
    access_duration_ms = None
    try:
        ip_address = request.remote_addr
        user_agent = request.user_agent.string[:255]
        request_started_at = getattr(g, "healthlock_request_started_at", None)
        if request_started_at is not None:
            access_duration_ms = max(
                0.0, (time.perf_counter() - request_started_at) * 1000.0
            )
    except RuntimeError:
        ip_address = None
        user_agent = None
    if access_duration_ms is not None:
        access_duration_ms = round(access_duration_ms, 3)
    log = AuditLog(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        ip_address=ip_address,
        user_agent=user_agent,
        status=status,
        duration_ms=access_duration_ms,
    )
    db.session.add(log)
    db.session.commit()
    if current_app.config.get("AI_AUTO_ANALYZE", True):
        from app.ai_engine.monitoring_service import analyze_audit_event

        analyze_audit_event(log, access_duration_ms=access_duration_ms)
    return log
