"""Safe audit-to-AI monitoring boundary."""

from __future__ import annotations

import logging
from typing import Any

from app.extensions import db


logger = logging.getLogger(__name__)


def analyze_audit_event(
    audit_event: Any,
    access_duration_ms: float | None = None,
) -> dict[str, Any]:
    """Analyze a committed audit event without affecting the protected request."""
    audit_log_id = getattr(audit_event, "id", None)
    if audit_log_id is None:
        return {
            "status": "SKIPPED",
            "audit_log_id": None,
            "reason": "uncommitted_audit_event",
        }

    try:
        from app.ai_engine import model_service

        result = model_service.analyze_audit_event(
            audit_event,
            access_duration_ms=access_duration_ms,
        )
    except Exception as exc:
        try:
            db.session.rollback()
        except Exception as rollback_error:
            logger.error(
                "AI monitoring rollback failed for audit event %s "
                "(failure type %s).",
                audit_log_id,
                type(rollback_error).__name__,
            )
        logger.error(
            "AI monitoring failed for audit event %s (failure type %s).",
            audit_log_id,
            type(exc).__name__,
        )
        return {
            "status": "FAILED",
            "audit_log_id": audit_log_id,
            "failure_type": type(exc).__name__,
        }

    if result is None:
        return {
            "status": "SKIPPED",
            "audit_log_id": audit_log_id,
            "reason": "no_analysis_result",
        }
    return result
