"""Persistence and lifecycle transitions for metadata-only security alerts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.exc import IntegrityError

from app.extensions import db
from app.models import AIAnalysisLog, SecurityAlert


ALERT_STATUSES = {"OPEN", "UNDER_REVIEW", "RESOLVED"}
ALERT_TRANSITIONS = {
    "OPEN": {"UNDER_REVIEW", "RESOLVED"},
    "UNDER_REVIEW": {"RESOLVED"},
    "RESOLVED": set(),
}
ALERT_RISK_LEVELS = {"HIGH", "CRITICAL"}


def create_security_alert(
    analysis: AIAnalysisLog,
    risk_result: dict[str, Any],
) -> SecurityAlert | None:
    """Create one HIGH/CRITICAL alert per analysis; retain existing alerts."""
    risk_level = str(risk_result.get("risk_level", "")).upper()
    if risk_level not in ALERT_RISK_LEVELS:
        return None
    if analysis.id is None:
        raise ValueError("Flush the analysis log before creating its alert.")

    existing = SecurityAlert.query.filter_by(analysis_id=analysis.id).first()
    if existing is not None:
        return existing

    explanations = risk_result.get("explanations") or []
    summary_parts = [
        str(item.get("message", "")).strip()
        for item in explanations
        if isinstance(item, dict) and item.get("message")
    ]
    for item in risk_result.get("contributing_indicators") or []:
        message = item.get("explanation") if isinstance(item, dict) else None
        if message and str(message).strip() not in summary_parts:
            summary_parts.append(str(message).strip())
    summary = "; ".join(summary_parts) or (
        f"{risk_level} metadata risk; manual review is recommended."
    )
    alert = SecurityAlert(
        analysis_id=analysis.id,
        pseudonymous_user_ref=analysis.pseudonymous_user_ref,
        user_role=analysis.user_role,
        risk_level=risk_level,
        summary=summary[:500],
        contributing_indicators=(
            risk_result.get("contributing_indicators") or []
        ),
        status="OPEN",
    )
    try:
        with db.session.begin_nested():
            db.session.add(alert)
            db.session.flush()
    except IntegrityError:
        existing = SecurityAlert.query.filter_by(analysis_id=analysis.id).first()
        if existing is None:
            raise
        return existing
    return alert


def transition_alert_status(
    alert: SecurityAlert,
    new_status: str,
    at: datetime | None = None,
) -> bool:
    """Advance alert status without deleting history or allowing reversal."""
    selected_status = str(new_status).strip().upper()
    if selected_status not in ALERT_STATUSES:
        raise ValueError("Alert status must be OPEN, UNDER_REVIEW, or RESOLVED.")
    if selected_status == alert.status:
        return False
    if selected_status not in ALERT_TRANSITIONS.get(alert.status, set()):
        raise ValueError(
            f"Cannot transition an alert from {alert.status} to {selected_status}."
        )

    timestamp = at or datetime.now(timezone.utc).replace(tzinfo=None)
    if selected_status == "UNDER_REVIEW":
        alert.acknowledged_at = alert.acknowledged_at or timestamp
    elif selected_status == "RESOLVED":
        alert.acknowledged_at = alert.acknowledged_at or timestamp
        alert.resolved_at = timestamp
    alert.status = selected_status
    db.session.flush()
    return True
