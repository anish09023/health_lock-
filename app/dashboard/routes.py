from datetime import datetime, timedelta, timezone
from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    url_for,
    render_template,
    request,
)
from flask_login import login_required, current_user
from sqlalchemy import func, or_
from sqlalchemy.orm import joinedload
from app.extensions import db
from app.models import (
    User, Patient, Doctor, MedicalRecord, AccessPermission, AuditLog,
    MedicalRecordSignature,
    AIAnalysisLog, SecurityAlert, ModelMetadata,
)

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/dashboard")
admin_ai_api_bp = Blueprint("admin_ai_api", __name__)


def _require_admin():
    if current_user.role != "ADMIN":
        abort(403)
    from app.audit.logger import log_activity

    log_activity(current_user.id, "ADMIN_ACCESS", "Dashboard", None, "SUCCESS")


def _alert_api_payload(alert):
    analysis = alert.analysis
    return {
        "id": alert.id,
        "analysis_log_id": alert.analysis_id,
        "user_role": alert.user_role,
        "pseudonymous_user_ref": alert.pseudonymous_user_ref,
        "risk_level": alert.risk_level,
        "summary": alert.summary,
        "contributing_indicators": alert.contributing_indicators or [],
        "status": alert.status,
        "created_at": alert.created_at.isoformat() if alert.created_at else None,
        "resolved_at": alert.resolved_at.isoformat() if alert.resolved_at else None,
        "model_version": analysis.model_version if analysis else None,
    }


def _analysis_api_payload(analysis):
    return {
        "id": analysis.id,
        "audit_log_id": analysis.audit_log_id,
        "event_reference": analysis.event_id,
        "pseudonymous_user_ref": analysis.pseudonymous_user_ref,
        "user_role": analysis.user_role,
        "action_type": analysis.action_type,
        "anomaly_score": analysis.anomaly_score,
        "risk_score": analysis.risk_score,
        "risk_level": analysis.risk_level,
        "prediction": analysis.prediction,
        "explanation": analysis.explanation,
        "top_features": analysis.top_features or [],
        "model_version": analysis.model_version,
        "analysis_status": analysis.analysis_status,
        "analysis_timestamp": (
            analysis.analysis_timestamp.isoformat()
            if analysis.analysis_timestamp
            else None
        ),
    }


def _api_pagination():
    try:
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "50"))
    except (TypeError, ValueError):
        abort(400, description="page and per_page must be integers.")
    if page < 1 or per_page < 1 or per_page > 100:
        abort(400, description="page must be positive and per_page must be 1-100.")
    return page, per_page


def _wants_html():
    return (
        request.accept_mimetypes["text/html"]
        > request.accept_mimetypes["application/json"]
    )


def _apply_api_date_filters(query, timestamp_column):
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    try:
        start = datetime.strptime(date_from, "%Y-%m-%d") if date_from else None
        end = datetime.strptime(date_to, "%Y-%m-%d") if date_to else None
    except ValueError:
        return query, "Dates must use YYYY-MM-DD format."
    if start and end and start > end:
        return query, "date_from must not be later than date_to."
    if start:
        query = query.filter(timestamp_column >= start)
    if end:
        query = query.filter(timestamp_column < end + timedelta(days=1))
    return query, None


@admin_ai_api_bp.get("/admin/ai-dashboard")
@login_required
def api_ai_dashboard():
    _require_admin()
    from app.ai_engine.model_service import ModelArtifactError, get_cached_models

    analyses = AIAnalysisLog.query
    risk_distribution = dict(
        analyses.with_entities(
            AIAnalysisLog.risk_level, func.count(AIAnalysisLog.id)
        ).group_by(AIAnalysisLog.risk_level).all()
    )
    anomaly_predictions = ("ANOMALOUS", "RULES_ONLY_ANOMALOUS")
    normal_predictions = ("NORMAL", "RULES_ONLY_NORMAL")
    anomaly_count = analyses.filter(
        AIAnalysisLog.prediction.in_(anomaly_predictions)
    ).count()
    prediction_counts = dict(
        analyses.with_entities(
            AIAnalysisLog.prediction, func.count(AIAnalysisLog.id)
        ).group_by(AIAnalysisLog.prediction).all()
    )
    role_counts = dict(
        analyses.with_entities(
            AIAnalysisLog.user_role, func.count(AIAnalysisLog.id)
        ).group_by(AIAnalysisLog.user_role).all()
    )
    alert_status_counts = dict(
        db.session.query(
            SecurityAlert.status, func.count(SecurityAlert.id)
        ).group_by(SecurityAlert.status).all()
    )
    alert_risk_counts = dict(
        db.session.query(
            SecurityAlert.risk_level, func.count(SecurityAlert.id)
        ).group_by(SecurityAlert.risk_level).all()
    )
    latest_analysis = analyses.with_entities(
        func.max(AIAnalysisLog.analysis_timestamp)
    ).scalar()
    trend_start = (
        datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=29)
    )
    trend_rows = (
        db.session.query(
            func.date(AIAnalysisLog.analysis_timestamp).label("day"),
            func.count(AIAnalysisLog.id),
        )
        .filter(
            AIAnalysisLog.analysis_timestamp >= trend_start,
            AIAnalysisLog.prediction.in_(anomaly_predictions),
        )
        .group_by(func.date(AIAnalysisLog.analysis_timestamp))
        .order_by(func.date(AIAnalysisLog.analysis_timestamp))
        .all()
    )

    model_metadata = ModelMetadata.query.order_by(
        ModelMetadata.is_active.desc(), ModelMetadata.created_at.desc()
    ).first()
    model_status = "Unavailable"
    loaded_model_version = None
    try:
        model_bundle = get_cached_models()
        model_status = "Loaded"
        loaded_model_version = model_bundle.metadata.get("model_version")
    except ModelArtifactError:
        model_status = "Unavailable"
    except OSError:
        current_app.logger.warning("AI model status could not be read.")
    if model_status == "Loaded" and loaded_model_version:
        model_metadata = ModelMetadata.query.filter_by(
            model_version=loaded_model_version
        ).first()

    metric_rows = []
    saved_metrics = (
        model_metadata.metrics
        if model_metadata and isinstance(model_metadata.metrics, dict)
        else {}
    )
    for metric_key, display_name in (
        ("isolation_forest", "Isolation Forest"),
        ("random_forest", "Random Forest"),
    ):
        metrics = saved_metrics.get(metric_key)
        if isinstance(metrics, dict):
            metric_rows.append(
                {"name": display_name, "values": metrics}
            )

    chart_data = {
        "risk": {
            "labels": ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
            "values": [
                int(risk_distribution.get(level, 0))
                for level in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
            ],
        },
        "trend": {
            "labels": [
                day.isoformat() if hasattr(day, "isoformat") else str(day)
                for day, _ in trend_rows
            ],
            "values": [int(count) for _, count in trend_rows],
        },
        "activity": {
            "labels": ["Normal", "Anomalous", "Unclassified"],
            "values": [
                sum(
                    int(count)
                    for prediction, count in prediction_counts.items()
                    if prediction in normal_predictions
                ),
                anomaly_count,
                sum(
                    int(count)
                    for prediction, count in prediction_counts.items()
                    if prediction not in normal_predictions
                    and prediction not in anomaly_predictions
                ),
            ],
        },
        "alerts": {
            "labels": ["OPEN", "UNDER_REVIEW", "RESOLVED"],
            "values": [
                int(alert_status_counts.get(status, 0))
                for status in ("OPEN", "UNDER_REVIEW", "RESOLVED")
            ],
        },
        "roles": {
            "labels": ["ADMIN", "DOCTOR", "PATIENT", "UNKNOWN"],
            "values": [
                int(role_counts.get(role, 0))
                for role in ("ADMIN", "DOCTOR", "PATIENT", "UNKNOWN")
            ],
        },
    }

    return render_template(
        "admin/ai_security_dashboard.html",
        total_analyzed=analyses.count(),
        anomaly_count=anomaly_count,
        open_alert_count=alert_status_counts.get("OPEN", 0),
        critical_alert_count=alert_risk_counts.get("CRITICAL", 0),
        high_alert_count=alert_risk_counts.get("HIGH", 0),
        medium_event_count=risk_distribution.get("MEDIUM", 0),
        low_event_count=risk_distribution.get("LOW", 0),
        model_metadata=model_metadata,
        model_version=(
            (model_metadata.model_version if model_metadata else None)
            or loaded_model_version
            or "Not registered"
        ),
        model_status=model_status,
        latest_analysis=latest_analysis,
        chart_data=chart_data,
        metric_rows=metric_rows,
        synthetic_evaluation=bool(model_metadata)
        and model_metadata.data_source.lower() == "synthetic",
    )


@dashboard_bp.route("/")
@login_required
def index():
    if current_user.role == "ADMIN":
        return redirect(url_for("dashboard.admin"))
    if current_user.role == "DOCTOR":
        return redirect(url_for("dashboard.doctor"))
    return redirect(url_for("dashboard.patient"))


@dashboard_bp.route("/admin")
@login_required
def admin():
    _require_admin()
    role_counts = dict(db.session.query(User.role, func.count(User.id)).group_by(User.role).all())
    record_counts = dict(db.session.query(MedicalRecord.record_type, func.count(MedicalRecord.id)).group_by(MedicalRecord.record_type).all())
    encrypted_record_count = MedicalRecord.query.filter(
        MedicalRecord.encryption_algorithm.isnot(None)
    ).count()
    encryption_algorithms = dict(
        db.session.query(
            MedicalRecord.encryption_algorithm,
            func.count(MedicalRecord.id),
        ).filter(
            MedicalRecord.encryption_algorithm.isnot(None)
        ).group_by(MedicalRecord.encryption_algorithm).all()
    )
    successful_integrity_checks = AuditLog.query.filter_by(
        action="HASH_VERIFICATION_SUCCESS", status="SUCCESS"
    ).count()
    failed_integrity_checks = AuditLog.query.filter_by(
        action="HASH_VERIFICATION_FAILED", status="FAILURE"
    ).count()
    valid_signatures = MedicalRecordSignature.query.filter_by(
        verification_status="VALID"
    ).count()
    invalid_signatures = MedicalRecordSignature.query.filter_by(
        verification_status="INVALID"
    ).count()
    crypto_actions = (
        "DOCUMENT_ENCRYPTED", "DOCUMENT_DECRYPTED",
        "HASH_VERIFICATION_SUCCESS", "HASH_VERIFICATION_FAILED",
        "SIGNATURE_GENERATED", "SIGNATURE_VERIFICATION_FAILED",
        "AES_AUTHENTICATION_FAILURE", "KEY_ROTATED",
        "UNAUTHORIZED_DECRYPTION_ATTEMPT",
    )
    recent_crypto_events = AuditLog.query.filter(
        AuditLog.action.in_(crypto_actions)
    ).order_by(AuditLog.timestamp.desc()).limit(10).all()
    return render_template(
        "admin/dashboard.html",
        total_users=User.query.count(),
        total_patients=Patient.query.count(),
        total_doctors=Doctor.query.count(),
        total_records=MedicalRecord.query.count(),
        recent_users=User.query.order_by(User.created_at.desc()).limit(5).all(),
        recent_logs=AuditLog.query.order_by(AuditLog.timestamp.desc()).limit(10).all(),
        role_counts=role_counts,
        record_counts=record_counts,
        encrypted_record_count=encrypted_record_count,
        encryption_algorithms=encryption_algorithms,
        successful_integrity_checks=successful_integrity_checks,
        failed_integrity_checks=failed_integrity_checks,
        valid_signatures=valid_signatures,
        invalid_signatures=invalid_signatures,
        recent_crypto_events=recent_crypto_events,
    )


@dashboard_bp.route("/security")
@login_required
def security():
    _require_admin()

    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    selected_risk = request.args.get("risk_level", "").strip().upper()
    selected_role = request.args.get("user_role", "").strip().upper()
    query = AIAnalysisLog.query
    try:
        if date_from:
            query = query.filter(
                AIAnalysisLog.analysis_timestamp
                >= datetime.strptime(date_from, "%Y-%m-%d")
            )
        if date_to:
            query = query.filter(
                AIAnalysisLog.analysis_timestamp
                < datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1)
            )
    except ValueError:
        from flask import abort
        abort(400, description="Dates must use YYYY-MM-DD format.")
    if selected_risk in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
        query = query.filter(AIAnalysisLog.risk_level == selected_risk)
    else:
        selected_risk = ""
    if selected_role in {"DOCTOR", "PATIENT", "ADMIN", "UNKNOWN"}:
        query = query.filter(AIAnalysisLog.user_role == selected_role)
    else:
        selected_role = ""

    total_analyzed = query.count()
    normal_events = query.filter(
        AIAnalysisLog.prediction.in_(
            ["NORMAL", "RULES_ONLY_NORMAL"]
        )
    ).count()
    suspicious_events = query.filter(
        AIAnalysisLog.prediction.in_(
            ["ANOMALOUS", "RULES_ONLY_ANOMALOUS"]
        )
    ).count()
    unclassified_events = query.filter(
        AIAnalysisLog.prediction == "MODEL_UNAVAILABLE"
    ).count()
    alert_query = SecurityAlert.query.join(AIAnalysisLog).filter(
        AIAnalysisLog.id.in_(query.with_entities(AIAnalysisLog.id))
    )
    alert_counts = dict(
        alert_query.with_entities(
            SecurityAlert.risk_level, func.count(SecurityAlert.id)
        ).group_by(SecurityAlert.risk_level).all()
    )
    recent_alerts = alert_query.order_by(
        SecurityAlert.created_at.desc()
    ).limit(25).all()

    risk_distribution = dict(
        query.with_entities(
            AIAnalysisLog.risk_level, func.count(AIAnalysisLog.id)
        ).group_by(AIAnalysisLog.risk_level).all()
    )
    analyses = query.order_by(
        AIAnalysisLog.analysis_timestamp.desc()
    ).limit(1000).all()
    user_activity = (
        query.with_entities(
            AIAnalysisLog.pseudonymous_user_ref,
            AIAnalysisLog.user_role,
            func.count(AIAnalysisLog.id).label("event_count"),
            func.max(AIAnalysisLog.analysis_timestamp).label("last_seen"),
        )
        .group_by(
            AIAnalysisLog.pseudonymous_user_ref,
            AIAnalysisLog.user_role,
        )
        .order_by(func.count(AIAnalysisLog.id).desc())
        .limit(10)
        .all()
    )
    trend: dict[str, dict[str, int]] = {}
    feature_totals: dict[str, float] = {}
    for analysis in reversed(analyses):
        day = analysis.analysis_timestamp.strftime("%Y-%m-%d")
        trend.setdefault(day, {"normal": 0, "suspicious": 0, "unknown": 0})
        if analysis.prediction in {"ANOMALOUS", "RULES_ONLY_ANOMALOUS"}:
            trend[day]["suspicious"] += 1
        elif analysis.prediction in {"NORMAL", "RULES_ONLY_NORMAL"}:
            trend[day]["normal"] += 1
        else:
            trend[day]["unknown"] += 1
    for analysis in analyses[:500]:
        for item in analysis.top_features or []:
            name = str(item.get("feature", "unknown"))
            contribution = abs(float(item.get("contribution", 0.0)))
            feature_totals[name] = feature_totals.get(name, 0.0) + contribution
    influential_features = sorted(
        feature_totals.items(), key=lambda item: item[1], reverse=True
    )[:10]

    return render_template(
        "admin/security_dashboard.html",
        total_analyzed=total_analyzed,
        normal_events=normal_events,
        suspicious_events=suspicious_events,
        unclassified_events=unclassified_events,
        alert_counts=alert_counts,
        recent_alerts=recent_alerts,
        recent_analyses=analyses[:10],
        user_activity=user_activity,
        active_model=ModelMetadata.query.filter_by(is_active=True)
        .order_by(ModelMetadata.created_at.desc())
        .first(),
        risk_distribution=risk_distribution,
        trend=trend,
        influential_features=influential_features,
        date_from=date_from,
        date_to=date_to,
        selected_risk=selected_risk,
        selected_role=selected_role,
    )


@dashboard_bp.route("/security/analysis")
@login_required
def security_analysis():
    _require_admin()
    page = request.args.get("page", 1, type=int)
    selected_risk = request.args.get("risk_level", "").strip().upper()
    query = AIAnalysisLog.query
    if selected_risk in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
        query = query.filter(AIAnalysisLog.risk_level == selected_risk)
    else:
        selected_risk = ""
    analyses = query.order_by(
        AIAnalysisLog.analysis_timestamp.desc()
    ).paginate(page=page, per_page=50, error_out=False)
    return render_template(
        "admin/security_analysis.html",
        analyses=analyses,
        selected_risk=selected_risk,
    )


@dashboard_bp.route("/security/analysis/<int:analysis_id>")
@login_required
def security_analysis_detail(analysis_id):
    _require_admin()
    analysis = db.get_or_404(AIAnalysisLog, analysis_id)
    return render_template(
        "admin/security_analysis_detail.html",
        analysis=analysis,
    )


@dashboard_bp.route("/security/alerts")
@login_required
def security_alerts():
    _require_admin()
    page = request.args.get("page", 1, type=int)
    selected_status = request.args.get("status", "").strip().upper()
    query = SecurityAlert.query
    if selected_status in {"OPEN", "UNDER_REVIEW", "RESOLVED"}:
        query = query.filter(SecurityAlert.status == selected_status)
    else:
        selected_status = ""
    alerts = query.order_by(
        SecurityAlert.created_at.desc()
    ).paginate(page=page, per_page=50, error_out=False)
    return render_template(
        "admin/security_alerts.html",
        alerts=alerts,
        selected_status=selected_status,
    )


@dashboard_bp.route("/security/alerts/<int:alert_id>")
@login_required
def security_alert_detail(alert_id):
    _require_admin()
    alert = db.get_or_404(SecurityAlert, alert_id)
    return render_template("admin/security_alert_detail.html", alert=alert)


@dashboard_bp.route("/security/alerts/<int:alert_id>/resolve", methods=["POST"])
@login_required
def resolve_security_alert(alert_id):
    _require_admin()
    alert = db.get_or_404(SecurityAlert, alert_id)
    from app.ai_engine.alert_service import transition_alert_status

    if transition_alert_status(alert, "RESOLVED"):
        db.session.commit()
        from app.audit.logger import log_activity

        log_activity(
            current_user.id,
            "AI_SECURITY_ALERT_RESOLVED",
            "SecurityAlert",
            alert.id,
            "SUCCESS",
        )
        flash("Security alert marked as resolved.", "success")
    else:
        flash("This security alert is already resolved.", "info")
    return redirect(url_for("dashboard.security_alert_detail", alert_id=alert.id))


@dashboard_bp.route("/security/models")
@login_required
def security_models():
    _require_admin()
    models = ModelMetadata.query.order_by(
        ModelMetadata.created_at.desc()
    ).limit(50).all()
    return render_template("admin/security_models.html", models=models)


@admin_ai_api_bp.get("/admin/ai-alerts")
@login_required
def api_ai_alerts():
    _require_admin()
    wants_html = _wants_html()
    page, per_page = _api_pagination()
    status = request.args.get("status", "").strip().upper()
    if status and status not in {"OPEN", "UNDER_REVIEW", "RESOLVED"}:
        if wants_html:
            abort(400, description="Invalid alert status.")
        return jsonify(error="Invalid alert status."), 400
    risk_level = request.args.get("risk_level", "").strip().upper()
    if risk_level and risk_level not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
        if wants_html:
            abort(400, description="Invalid risk level.")
        return jsonify(error="Invalid risk level."), 400
    query = SecurityAlert.query
    if status:
        query = query.filter(SecurityAlert.status == status)
    if risk_level:
        query = query.filter(SecurityAlert.risk_level == risk_level)
    query, date_error = _apply_api_date_filters(query, SecurityAlert.created_at)
    if date_error:
        if wants_html:
            abort(400, description=date_error)
        return jsonify(error=date_error), 400
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    search = request.args.get("search", "").strip()
    if len(search) > 100:
        if wants_html:
            abort(400, description="Search must be 100 characters or fewer.")
        return jsonify(error="Search must be 100 characters or fewer."), 400
    if search:
        search_pattern = f"%{search}%"
        query = query.filter(
            or_(
                SecurityAlert.summary.ilike(search_pattern),
                SecurityAlert.pseudonymous_user_ref.ilike(search_pattern),
            )
        )
    if wants_html:
        alerts = (
            query.options(joinedload(SecurityAlert.analysis))
            .order_by(SecurityAlert.created_at.desc(), SecurityAlert.id.desc())
            .paginate(page=page, per_page=per_page, error_out=False)
        )
        return render_template(
            "admin/ai_alerts.html",
            alerts=alerts,
            selected_status=status,
            selected_risk=risk_level,
            date_from=date_from,
            date_to=date_to,
            search=search,
        )
    total = query.count()
    alerts = (
        query.order_by(SecurityAlert.created_at.desc(), SecurityAlert.id.desc())
        .offset((page - 1) * per_page)
        .limit(per_page)
        .all()
    )
    return jsonify(
        items=[_alert_api_payload(alert) for alert in alerts],
        page=page,
        per_page=per_page,
        total=total,
    )


@admin_ai_api_bp.get("/admin/ai-alerts/<int:alert_id>")
@login_required
def api_ai_alert_detail(alert_id):
    _require_admin()
    if alert_id < 1:
        return jsonify(error="Invalid alert ID."), 400
    alert = db.session.get(SecurityAlert, alert_id)
    if alert is None:
        return jsonify(error="Alert not found."), 404
    payload = _alert_api_payload(alert)
    payload["analysis"] = (
        _analysis_api_payload(alert.analysis) if alert.analysis else None
    )
    return jsonify(payload)


@admin_ai_api_bp.post("/admin/ai-alerts/<int:alert_id>/resolve")
@login_required
def api_resolve_ai_alert(alert_id):
    _require_admin()
    if alert_id < 1:
        return jsonify(error="Invalid alert ID."), 400
    alert = db.session.get(SecurityAlert, alert_id)
    if alert is None:
        return jsonify(error="Alert not found."), 404

    if request.is_json:
        body = request.get_json(silent=True)
        if body is None:
            return jsonify(error="Request body must be valid JSON."), 400
    else:
        body = request.form.to_dict()
    if not isinstance(body, dict):
        return jsonify(error="Request body must be an object."), 400
    status = str(body.get("status", "RESOLVED")).strip().upper()
    if status not in {"UNDER_REVIEW", "RESOLVED"}:
        return jsonify(error="Status must be UNDER_REVIEW or RESOLVED."), 400

    from app.ai_engine.alert_service import transition_alert_status

    try:
        changed = transition_alert_status(alert, status)
    except ValueError as exc:
        db.session.rollback()
        return jsonify(error=str(exc)), 409
    if changed:
        from app.audit.logger import log_activity

        db.session.commit()
        log_activity(
            current_user.id,
            "AI_SECURITY_ALERT_" + status,
            "SecurityAlert",
            alert.id,
            "SUCCESS",
        )
    return jsonify(_alert_api_payload(alert))


@admin_ai_api_bp.get("/admin/ai-analysis")
@login_required
def api_ai_analysis():
    _require_admin()
    wants_html = _wants_html()
    page, per_page = _api_pagination()
    risk_level = request.args.get("risk_level", "").strip().upper()
    if risk_level and risk_level not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
        if wants_html:
            abort(400, description="Invalid risk level.")
        return jsonify(error="Invalid risk level."), 400
    query = AIAnalysisLog.query
    if risk_level:
        query = query.filter(AIAnalysisLog.risk_level == risk_level)
    query, date_error = _apply_api_date_filters(
        query, AIAnalysisLog.analysis_timestamp
    )
    if date_error:
        if wants_html:
            abort(400, description=date_error)
        return jsonify(error=date_error), 400
    date_from = request.args.get("date_from", "").strip()
    date_to = request.args.get("date_to", "").strip()
    if wants_html:
        analyses = query.order_by(
            AIAnalysisLog.analysis_timestamp.desc(), AIAnalysisLog.id.desc()
        ).paginate(page=page, per_page=per_page, error_out=False)
        return render_template(
            "admin/ai_analysis.html",
            analyses=analyses,
            selected_risk=risk_level,
            date_from=date_from,
            date_to=date_to,
        )
    total = query.count()
    analyses = (
        query.order_by(
            AIAnalysisLog.analysis_timestamp.desc(), AIAnalysisLog.id.desc()
        )
        .offset((page - 1) * per_page)
        .limit(per_page)
        .all()
    )
    return jsonify(
        items=[_analysis_api_payload(analysis) for analysis in analyses],
        page=page,
        per_page=per_page,
        total=total,
    )


@dashboard_bp.route("/doctor")
@login_required
def doctor():
    if current_user.role != "DOCTOR":
        from flask import abort
        abort(403)
    profile = current_user.doctor
    permissions = AccessPermission.query.filter_by(doctor_id=profile.id, is_active=True).all()
    records = MedicalRecord.query.filter_by(doctor_id=profile.id).order_by(MedicalRecord.created_at.desc()).limit(10).all()
    patient_ids = {permission.patient_id for permission in permissions if permission.is_valid()}
    recent_logs = AuditLog.query.filter_by(user_id=current_user.id).order_by(AuditLog.timestamp.desc()).limit(10).all()
    return render_template(
        "doctor/dashboard.html",
        profile=profile,
        authorized_count=len(patient_ids),
        record_count=MedicalRecord.query.filter_by(doctor_id=profile.id).count(),
        recent_records=records,
        recent_logs=recent_logs,
    )


@dashboard_bp.route("/patient")
@login_required
def patient():
    if current_user.role != "PATIENT":
        from flask import abort
        abort(403)
    profile = current_user.patient
    records = MedicalRecord.query.filter_by(patient_id=profile.id).order_by(MedicalRecord.created_at.desc()).limit(10).all()
    permissions = AccessPermission.query.filter_by(patient_id=profile.id).order_by(AccessPermission.granted_at.desc()).all()
    recent_logs = AuditLog.query.filter_by(user_id=current_user.id).order_by(AuditLog.timestamp.desc()).limit(10).all()
    return render_template(
        "patient/dashboard.html",
        profile=profile,
        records=records,
        record_count=MedicalRecord.query.filter_by(patient_id=profile.id).count(),
        permissions=permissions,
        authorized_count=sum(1 for permission in permissions if permission.is_valid()),
        recent_logs=recent_logs,
    )
