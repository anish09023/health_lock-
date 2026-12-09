import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.ai_engine.model_service import _event_metadata
from app.ai_engine.model_service import analyze_audit_event
from app.ai_engine.monitoring_service import analyze_audit_event as monitor_event
from app.extensions import db
from app.ai_engine.feature_engineering import (
    FEATURE_COLUMNS,
    engineer_access_features,
    model_feature_frame,
)
from app.ai_engine.model_service import (
    ModelArtifactError,
    get_cached_models,
    load_models,
    train_models,
)
from app.ai_engine.anomaly_detection import train_isolation_forest
from app.ai_engine.explainability import (
    global_feature_explanations,
    local_feature_explanations,
)
from app.ai_engine.preprocessing import (
    clean_access_data,
    outlier_analysis,
    split_train_test,
)
from app.ai_engine.risk_scoring import score_access_event
from app.audit.logger import log_activity
from app.models import AIAnalysisLog, AuditLog, ModelMetadata, SecurityAlert
from sklearn.ensemble import RandomForestClassifier
from datasets.generate_synthetic_access_logs import (
    generate_synthetic_access_logs,
    write_synthetic_datasets,
)
from tests.conftest import login


def test_synthetic_dataset_is_reproducible_and_covers_suspicious_scenarios(tmp_path):
    first = generate_synthetic_access_logs(rows=800, seed=13)
    second = generate_synthetic_access_logs(rows=800, seed=13)

    pd.testing.assert_frame_equal(first, second)
    assert set(first["anomaly_label"].unique()) == {0, 1}
    assert {"LOGIN_FAILED", "UNAUTHORIZED_ACCESS", "BULK_DOWNLOAD"}.issubset(
        set(first["action_type"])
    )
    assert (first["patient_record_count"] > 3).any()
    assert (first["unusual_access_time"] == 1).any()
    assert (first["department"] == "cross_department").any()
    normal_rows = first[first["anomaly_label"] == 0]
    normal_times = pd.to_datetime(normal_rows["timestamp"], utc=True)
    assert (normal_times.dt.dayofweek < 5).all()
    assert normal_times.dt.hour.between(7, 18).all()
    assert {"self", "assigned", "administrative"}.issubset(
        set(normal_rows["access_context"])
    )
    assert set(first["data_source"]) == {"synthetic"}

    raw_path, processed_path = write_synthetic_datasets(
        rows=800, seed=13, data_root=tmp_path
    )
    assert raw_path.is_file()
    processed = pd.read_csv(processed_path)
    assert {"hour_of_day", "day_of_week", "download_frequency"}.issubset(
        processed.columns
    )


def test_feature_pipeline_excludes_user_identity_and_label_and_splits_by_user():
    raw = generate_synthetic_access_logs(rows=1000, seed=7)
    cleaned = clean_access_data(raw)
    engineered = engineer_access_features(cleaned)
    model_frame = model_feature_frame(engineered)
    train_indices, test_indices, method = split_train_test(
        engineered, test_size=0.25, random_state=5
    )
    train_users = set(engineered.iloc[train_indices]["user_id"])
    test_users = set(engineered.iloc[test_indices]["user_id"])

    assert method == "user_grouped"
    assert train_users.isdisjoint(test_users)
    assert "user_id" not in model_frame.columns
    assert "timestamp" not in model_frame.columns
    assert "anomaly_label" not in model_frame.columns
    assert set(FEATURE_COLUMNS).issubset(model_frame.columns)
    assert outlier_analysis(engineered)["patient_record_count"]["outlier_count"] >= 0


def test_feature_engineering_fills_missing_metadata_without_identifiers():
    engineered = engineer_access_features(
        pd.DataFrame([{"timestamp": "2026-01-01T10:00:00Z"}])
    )
    model_frame = model_feature_frame(engineered)

    assert set(FEATURE_COLUMNS) == set(model_frame.columns)
    assert not model_frame.isna().any().any()
    assert "user_id" not in model_frame.columns
    assert "timestamp" not in model_frame.columns


def test_role_frequency_uses_only_prior_events_in_the_rolling_window():
    events = pd.DataFrame(
        {
            "user_role": ["doctor", "doctor", "doctor", "doctor", "patient"],
            "action_type": [
                "MEDICAL_RECORD_VIEW",
                "MEDICAL_RECORD_DOWNLOAD",
                "LOGIN_FAILED",
                "MEDICAL_RECORD_VIEW",
                "MEDICAL_RECORD_VIEW",
            ],
            "timestamp": [
                "2026-01-01T10:00:00Z",
                "2026-01-01T10:30:00Z",
                "2026-01-01T10:45:00Z",
                "2026-01-01T11:00:00Z",
                "2026-01-01T10:00:00Z",
            ],
        }
    )

    engineered = engineer_access_features(events)

    assert engineered["role_access_frequency"].tolist() == [0, 1, 2, 1, 0]


def test_average_duration_uses_only_prior_accesses():
    events = pd.DataFrame(
        {
            "user_id": ["synthetic-user", "synthetic-user"],
            "user_role": ["doctor", "doctor"],
            "action_type": ["MEDICAL_RECORD_VIEW", "MEDICAL_RECORD_DOWNLOAD"],
            "timestamp": [
                "2026-01-01T10:00:00Z",
                "2026-01-01T10:05:00Z",
            ],
            "access_duration": [100.0, 200.0],
        }
    )

    engineered = engineer_access_features(events)

    assert engineered["average_access_duration"].tolist() == [0.0, 100.0]


def test_isolation_forest_rejects_insufficient_training_data():
    with pytest.raises(ValueError, match="At least two"):
        train_isolation_forest(np.zeros((1, 2)))


def test_explainability_uses_fallback_when_shap_is_unavailable(monkeypatch):
    features = np.array([[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.8, 0.2]])
    model = RandomForestClassifier(n_estimators=5, random_state=3).fit(
        features, np.array([0, 1, 0, 1])
    )

    def unavailable(model, matrix):
        raise ImportError("synthetic SHAP failure")

    monkeypatch.setattr("app.ai_engine.explainability._shap_values", unavailable)
    global_items, method = global_feature_explanations(
        model, features, ["feature_a", "feature_b"], random_state=3
    )
    local_items = local_feature_explanations(
        model, features[1:2], ["feature_a", "feature_b"]
    )

    assert global_items
    assert "fallback" in method.lower()
    assert local_items
    assert all(item["source"] == "global-importance approximation" for item in local_items)


def test_model_loading_reports_missing_signed_manifest(app, tmp_path):
    with pytest.raises(ModelArtifactError, match="No signed model metadata"):
        load_models(tmp_path / "empty-model-directory")


def test_training_loads_signed_artifacts_and_reports_synthetic_metrics(
    app, tmp_path
):
    raw_path, _ = write_synthetic_datasets(
        rows=1000, seed=29, data_root=tmp_path / "dataset"
    )
    artifact_directory = tmp_path / "model_artifacts"
    with app.app_context():
        report = train_models(
            dataset_path=raw_path,
            output_directory=artifact_directory,
            random_state=29,
        )
        bundle = load_models(artifact_directory)
        cached_bundle = get_cached_models(artifact_directory)

        assert bundle.metadata["model_version"] == report["model_version"]
        assert cached_bundle is get_cached_models(artifact_directory)
        assert report["metadata"]["isolation_forest_contamination"] == 0.08
        assert (artifact_directory / "isolation_forest.pkl").is_file()
        assert (artifact_directory / "random_forest.pkl").is_file()
        assert (artifact_directory / "preprocessing_pipeline.pkl").is_file()
        assert (artifact_directory / "model_metadata.json").is_file()
        assert (
            artifact_directory / "evaluation_report.json"
        ).is_file()
        metrics = json.loads(
            (artifact_directory / "evaluation_report.json").read_text(
                encoding="utf-8"
            )
        )["metrics"]
        for estimator_metrics in (
            metrics["isolation_forest"],
            metrics["random_forest"],
        ):
            assert 0.0 <= estimator_metrics["accuracy"] <= 1.0
            assert estimator_metrics["false_positive_rate"] >= 0.0
            assert "roc_auc" in estimator_metrics
            assert "precision_recall_auc" in estimator_metrics
        assert "synthetic" in metrics["caution"].lower()
        assert report["explainability"]["top_features"]
        assert all("user_id" not in name for name in bundle.metadata["transformed_feature_names"])
        stored_metadata = ModelMetadata.query.filter_by(
            model_version=report["model_version"]
        ).one()
        assert stored_metadata.data_source == "synthetic"
        assert stored_metadata.is_active is True

        app.config["AI_MODEL_DIRECTORY"] = str(artifact_directory)
        audit_event = log_activity(
            None,
            "ADMIN_ACCESS",
            "Dashboard",
            None,
            "SUCCESS",
        )
        analysis = AIAnalysisLog.query.filter_by(
            audit_log_id=audit_event.id
        ).one()
        assert analysis.analysis_status == "MODEL"
        assert analysis.model_version == report["model_version"]
        assert analysis.prediction in {"NORMAL", "ANOMALOUS"}
        assert analysis.pseudonymous_user_ref == "system"

        root_model = artifact_directory / "random_forest.pkl"
        with root_model.open("ab") as artifact:
            artifact.write(b"tamper")
        with pytest.raises(ModelArtifactError):
            load_models(artifact_directory)


def test_training_rejects_data_without_synthetic_marker(app, tmp_path):
    source = tmp_path / "unmarked.csv"
    generate_synthetic_access_logs(rows=200, seed=3).drop(
        columns=["data_source"]
    ).to_csv(source, index=False)

    with pytest.raises(ValueError, match="only datasets marked as synthetic"):
        train_models(
            dataset_path=source,
            output_directory=tmp_path / "unmarked-model",
            persist_to_database=False,
        )


def test_risk_scores_are_prioritization_signals_and_explainable():
    unauthorized = score_access_event(
        {
            "is_authorized": 0,
            "unusual_access_time": 1,
            "failed_login_attempts": 6,
            "patient_record_count": 40,
            "previous_access_frequency": 70,
        },
        anomaly_score=0.2,
    )
    low = score_access_event(
        {
            "is_authorized": 1,
            "unusual_access_time": 0,
            "failed_login_attempts": 0,
            "patient_record_count": 1,
            "previous_access_frequency": 0,
        },
        anomaly_score=-0.2,
    )
    medium = score_access_event(
        {
            "is_authorized": 1,
            "unusual_access_time": 1,
            "failed_login_attempts": 5,
            "patient_record_count": 1,
            "previous_access_frequency": 0,
        },
        anomaly_score=None,
    )
    high = score_access_event(
        {
            "is_authorized": 1,
            "unusual_access_time": 1,
            "failed_login_attempts": 5,
            "patient_record_count": 1,
            "previous_access_frequency": 0,
        },
        anomaly_score=0.3,
    )

    assert unauthorized["risk_level"] == "CRITICAL"
    assert any("not authorized" in reason for reason in unauthorized["explanation"])
    assert low["risk_level"] == "LOW"
    assert not any(
        "differs from learned" in reason for reason in low["explanation"]
    )
    assert medium["risk_level"] == "MEDIUM"
    assert high["risk_level"] == "HIGH"
    with pytest.raises(ValueError):
        score_access_event({}, 0.0, thresholds={"medium": 0.8, "high": 0.5})


def test_runtime_metadata_includes_prior_download_frequency(app, make_user):
    user = make_user("Patient", "download-history@example.com")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    previous = AuditLog(
        user_id=user.id,
        action="MEDICAL_RECORD_DOWNLOAD",
        resource_type="MedicalRecord",
        resource_id="opaque",
        status="SUCCESS",
        duration_ms=120.0,
        timestamp=now - timedelta(minutes=5),
    )
    current = AuditLog(
        user_id=user.id,
        action="MEDICAL_RECORD_VIEW",
        resource_type="MedicalRecord",
        resource_id="opaque",
        status="SUCCESS",
        timestamp=now,
    )
    db.session.add_all([previous, current])
    db.session.flush()

    metadata, _, _ = _event_metadata(current, access_duration_ms=250.0)

    assert metadata["previous_download_frequency"] == 1
    assert metadata["access_duration"] == 250.0
    assert metadata["average_access_duration"] == 120.0
    assert metadata["unique_record_count"] == 1
    assert metadata["role_access_frequency"] == 1


def test_audit_metadata_analysis_stores_pseudonyms_and_creates_alert(
    app, client, make_user
):
    user = make_user("Patient", "ai-patient@example.com")
    login(client, "ai-patient@example.com")

    log_activity(
        user.id,
        "UNAUTHORIZED_ACCESS_ATTEMPT",
        "MedicalRecord",
        123456,
        "FAILURE",
    )

    analysis = AIAnalysisLog.query.order_by(AIAnalysisLog.id.desc()).first()
    alert = SecurityAlert.query.order_by(SecurityAlert.id.desc()).first()
    assert analysis is not None
    assert analysis.risk_level == "CRITICAL"
    assert analysis.audit_log_id is not None
    assert analysis.audit_log_id == AuditLog.query.filter_by(
        action="UNAUTHORIZED_ACCESS_ATTEMPT"
    ).order_by(AuditLog.id.desc()).first().id
    assert analysis.user_role == "PATIENT"
    assert analysis.pseudonymous_user_ref != str(user.id)
    assert len(analysis.event_id) == 64
    assert not hasattr(analysis, "user_id")
    assert analysis.analysis_status == "MODEL_UNAVAILABLE"
    assert analysis.prediction == "MODEL_UNAVAILABLE"
    assert "anomaly status is unknown" in analysis.explanation.lower()
    assert alert is not None
    assert alert.status == "OPEN"
    assert "patient medical" not in analysis.explanation.lower()
    duplicate = analyze_audit_event(analysis.audit_log)
    assert duplicate["status"] == "DUPLICATE"
    assert AIAnalysisLog.query.filter_by(audit_log_id=analysis.audit_log_id).count() == 1


def test_monitoring_covers_consent_bulk_and_admin_metadata_events(app, make_user):
    admin = make_user("AI Admin", "metadata-admin@example.com", role="ADMIN")
    actions = (
        "PERMISSION_GRANTED",
        "PERMISSION_REVOKED",
        "BULK_DOWNLOAD",
        "ADMIN_ACCESS",
    )
    for action in actions:
        audit_event = log_activity(
            admin.id,
            action,
            "MedicalRecord" if action == "BULK_DOWNLOAD" else "AccessPermission",
            3 if action == "BULK_DOWNLOAD" else None,
            "SUCCESS",
        )
        analysis = AIAnalysisLog.query.filter_by(
            audit_log_id=audit_event.id
        ).one()
        assert analysis.action_type == action
        assert analysis.pseudonymous_user_ref != str(admin.id)
        assert analysis.prediction == "MODEL_UNAVAILABLE"


def test_monitoring_service_returns_unknown_status_without_a_model(
    app, make_user
):
    app.config["AI_AUTO_ANALYZE"] = False
    user = make_user("Monitoring Patient", "monitor-result@example.com")
    audit_event = log_activity(
        user.id,
        "LOGIN_SUCCESS",
        "User",
        user.id,
        "SUCCESS",
    )

    result = monitor_event(audit_event)

    assert result["status"] == "MODEL_UNAVAILABLE"
    assert result["audit_log_id"] == audit_event.id
    assert result["analysis_log_id"] is not None
    assert result["prediction"] == "MODEL_UNAVAILABLE"
    analysis = db.session.get(AIAnalysisLog, result["analysis_log_id"])
    assert analysis.analysis_status == "MODEL_UNAVAILABLE"
    assert analysis.audit_log_id == audit_event.id


def test_medium_risk_event_does_not_create_alert(app, make_user):
    user = make_user("Patient", "medium-risk@example.com")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    prior_events = [
        AuditLog(
            user_id=user.id,
            action="LOGIN_FAILED",
            resource_type="User",
            status="FAILURE",
            timestamp=now - timedelta(minutes=5 + index),
        )
        for index in range(5)
    ]
    prior_events.extend(
        AuditLog(
            user_id=user.id,
            action="MEDICAL_RECORD_VIEW",
            resource_type="MedicalRecord",
            resource_id=index + 1,
            status="SUCCESS",
            timestamp=now - timedelta(minutes=1, seconds=index),
        )
        for index in range(23)
    )
    db.session.add_all(prior_events)
    db.session.commit()

    log_activity(
        user.id,
        "MEDICAL_RECORD_VIEW",
        "MedicalRecord",
        999,
        "SUCCESS",
    )

    analysis = AIAnalysisLog.query.order_by(AIAnalysisLog.id.desc()).first()
    assert analysis.risk_level == "MEDIUM"
    assert SecurityAlert.query.filter_by(analysis_id=analysis.id).count() == 0


def test_monitoring_failure_does_not_disable_authenticated_access(
    app, client, make_user, monkeypatch
):
    make_user("Patient", "monitoring-failure@example.com")

    def fail_analysis(event, **kwargs):
        raise RuntimeError("synthetic model failure")

    monkeypatch.setattr(
        "app.ai_engine.model_service.analyze_audit_event", fail_analysis
    )
    response = login(client, "monitoring-failure@example.com")

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/dashboard/patient")
    assert client.get("/dashboard/patient").status_code == 200
    success_event = AuditLog.query.filter_by(
        action="LOGIN_SUCCESS",
        status="SUCCESS",
    ).one()
    assert AIAnalysisLog.query.filter_by(audit_log_id=success_event.id).first() is None
    result = monitor_event(success_event)
    assert result["status"] == "FAILED"
    assert AIAnalysisLog.query.filter_by(audit_log_id=success_event.id).first() is None


def test_only_admin_can_view_system_security_analytics(client, make_user):
    make_user("Patient", "analytics-patient@example.com")
    login(client, "analytics-patient@example.com")
    assert client.get("/dashboard/security").status_code == 403

    client.post("/auth/logout")
    make_user("Doctor", "analytics-doctor@example.com", role="DOCTOR")
    login(client, "analytics-doctor@example.com")
    assert client.get("/dashboard/security").status_code == 403

    client.post("/auth/logout")
    make_user("Admin", "analytics-admin@example.com", role="ADMIN")
    login(client, "analytics-admin@example.com")
    response = client.get("/dashboard/security?risk_level=CRITICAL")
    assert response.status_code == 200
    assert b"Security analytics" in response.data


def test_admin_can_review_and_resolve_alerts_but_other_roles_cannot(
    app, client, make_user
):
    make_user("Patient", "ai-routes-patient@example.com")
    login(client, "ai-routes-patient@example.com")
    protected_paths = [
        "/dashboard/security/analysis",
        "/dashboard/security/analysis/1",
        "/dashboard/security/alerts",
        "/dashboard/security/alerts/1",
        "/dashboard/security/models",
        "/admin/ai-alerts",
        "/admin/ai-alerts/1",
        "/admin/ai-analysis",
    ]
    assert all(client.get(path).status_code == 403 for path in protected_paths)

    client.post("/auth/logout")
    make_user("Doctor", "ai-routes-doctor@example.com", role="DOCTOR")
    login(client, "ai-routes-doctor@example.com")
    assert all(client.get(path).status_code == 403 for path in protected_paths)

    client.post("/auth/logout")
    make_user("Admin", "ai-routes-admin@example.com", role="ADMIN")
    login(client, "ai-routes-admin@example.com")
    with app.app_context():
        analysis = AIAnalysisLog(
            event_id="a" * 64,
            pseudonymous_user_ref="b" * 64,
            user_role="PATIENT",
            action_type="MEDICAL_RECORD_VIEW",
            anomaly_score=0.4,
            risk_score=0.7,
            prediction="ANOMALOUS",
            risk_level="HIGH",
            explanation="Synthetic test explanation.",
            top_features=[{"feature": "access_frequency", "contribution": 0.4}],
            model_version="test-model-v1",
            analysis_status="MODEL",
        )
        db.session.add(analysis)
        db.session.flush()
        alert = SecurityAlert(
            analysis_id=analysis.id,
            pseudonymous_user_ref=analysis.pseudonymous_user_ref,
            user_role=analysis.user_role,
            risk_level=analysis.risk_level,
            summary="Synthetic test alert.",
        )
        db.session.add(alert)
        db.session.commit()
        alert_id = alert.id
        analysis_id = analysis.id

    assert client.get("/dashboard/security/analysis").status_code == 200
    assert client.get(
        f"/dashboard/security/analysis/{analysis_id}"
    ).status_code == 200
    assert client.get("/dashboard/security/alerts").status_code == 200
    detail = client.get(f"/dashboard/security/alerts/{alert_id}")
    assert detail.status_code == 200
    assert b"Synthetic test explanation" in detail.data
    assert client.get("/dashboard/security/models").status_code == 200
    assert client.get("/admin/ai-alerts").status_code == 200
    assert client.get("/admin/ai-analysis").status_code == 200
    assert client.get(f"/admin/ai-alerts/{alert_id}").status_code == 200
    filtered_alerts = client.get(
        "/admin/ai-alerts?status=OPEN&risk_level=HIGH"
        "&date_from=2000-01-01&date_to=2099-12-31&per_page=1"
    )
    assert filtered_alerts.status_code == 200
    assert filtered_alerts.json["total"] == 1
    filtered_analyses = client.get(
        "/admin/ai-analysis?risk_level=HIGH"
        "&date_from=2000-01-01&date_to=2099-12-31"
    )
    assert filtered_analyses.status_code == 200
    assert filtered_analyses.json["total"] == 1
    assert client.get("/admin/ai-analysis?date_from=bad-date").status_code == 400

    under_review = client.post(
        f"/admin/ai-alerts/{alert_id}/resolve",
        json={"status": "UNDER_REVIEW"},
    )
    assert under_review.status_code == 200
    assert under_review.json["status"] == "UNDER_REVIEW"

    resolved = client.post(
        f"/dashboard/security/alerts/{alert_id}/resolve",
        follow_redirects=True,
    )
    assert resolved.status_code == 200
    assert b"RESOLVED" in resolved.data
    with app.app_context():
        persisted_alert = db.session.get(SecurityAlert, alert_id)
        assert persisted_alert.resolved_at is not None
    assert AuditLog.query.filter_by(
        action="AI_SECURITY_ALERT_RESOLVED",
        resource_id=alert_id,
    ).one()


def test_admin_ai_dashboard_and_browser_pages_use_saved_database_data(
    app, client, make_user
):
    make_user("Patient", "ai-dashboard-patient@example.com")
    login(client, "ai-dashboard-patient@example.com")
    html_headers = {"Accept": "text/html"}
    assert client.get(
        "/admin/ai-dashboard", headers=html_headers
    ).status_code == 403
    assert client.get("/admin/ai-alerts", headers=html_headers).status_code == 403
    assert client.get("/admin/ai-analysis", headers=html_headers).status_code == 403
    assert client.post("/admin/ai-alerts/1/resolve").status_code == 403
    assert client.post(
        "/dashboard/security/alerts/1/resolve"
    ).status_code == 403

    client.post("/auth/logout")
    make_user("Doctor", "ai-dashboard-doctor@example.com", role="DOCTOR")
    login(client, "ai-dashboard-doctor@example.com")
    assert client.get(
        "/admin/ai-dashboard", headers=html_headers
    ).status_code == 403
    assert client.get("/admin/ai-alerts", headers=html_headers).status_code == 403
    assert client.get("/admin/ai-analysis", headers=html_headers).status_code == 403
    assert client.post("/admin/ai-alerts/1/resolve").status_code == 403
    assert client.post(
        "/dashboard/security/alerts/1/resolve"
    ).status_code == 403

    client.post("/auth/logout")
    make_user("Admin", "ai-dashboard-admin@example.com", role="ADMIN")
    login(client, "ai-dashboard-admin@example.com")
    unregistered_model_dashboard = client.get(
        "/admin/ai-dashboard", headers=html_headers
    )
    assert unregistered_model_dashboard.status_code == 200
    assert b"No model metadata has been registered" in unregistered_model_dashboard.data

    with app.app_context():
        normal = AIAnalysisLog(
            event_id="c" * 64,
            pseudonymous_user_ref="d" * 64,
            user_role="DOCTOR",
            action_type="MEDICAL_RECORD_VIEW",
            risk_score=8.0,
            prediction="NORMAL",
            risk_level="LOW",
            explanation="Routine metadata pattern.",
            top_features=[],
            model_version="dashboard-model-v2",
            analysis_status="MODEL",
        )
        anomaly = AIAnalysisLog(
            event_id="e" * 64,
            pseudonymous_user_ref="f" * 64,
            user_role="PATIENT",
            action_type="MEDICAL_RECORD_DOWNLOAD",
            anomaly_score=0.4,
            risk_score=82.0,
            prediction="ANOMALOUS",
            risk_level="CRITICAL",
            explanation="Multiple metadata indicators require review.",
            top_features=[],
            model_version="dashboard-model-v2",
            analysis_status="MODEL",
        )
        db.session.add_all([normal, anomaly])
        db.session.flush()
        db.session.add(
            SecurityAlert(
                analysis_id=anomaly.id,
                pseudonymous_user_ref=anomaly.pseudonymous_user_ref,
                user_role=anomaly.user_role,
                risk_level=anomaly.risk_level,
                summary="Dashboard review summary.",
                status="OPEN",
            )
        )
        db.session.add(
            ModelMetadata(
                model_version="dashboard-model-v2",
                model_type="IsolationForest + RandomForestClassifier",
                training_data_hash="1" * 64,
                metrics={
                    "isolation_forest": {
                        "accuracy": 0.91,
                        "precision": 0.81,
                        "recall": 0.72,
                        "f1": 0.76,
                        "false_positive_rate": 0.05,
                        "evaluation_scope": "synthetic held-out user groups",
                    },
                    "random_forest": {},
                },
                artifact_manifest={},
                data_source="synthetic",
                is_active=True,
            )
        )
        db.session.commit()

    dashboard = client.get("/admin/ai-dashboard", headers=html_headers)
    assert dashboard.status_code == 200
    assert dashboard.content_type.startswith("text/html")
    assert b"AI Security Monitoring" in dashboard.data
    assert b"Risk distribution" in dashboard.data
    assert b"Daily anomaly trend" in dashboard.data
    assert b"Normal and anomalous activity" in dashboard.data
    assert b"Security alert status" in dashboard.data
    assert b"Analyzed activity by user role" in dashboard.data
    assert b"dashboard-model-v2" in dashboard.data
    assert b"0.910" in dashboard.data
    assert b"Synthetic test data" in dashboard.data

    alerts = client.get(
        "/admin/ai-alerts?risk_level=CRITICAL&status=OPEN&search=Dashboard"
        "&date_from=2000-01-01&date_to=2099-12-31",
        headers=html_headers,
    )
    assert alerts.status_code == 200
    assert alerts.content_type.startswith("text/html")
    assert b"Dashboard review summary." in alerts.data
    assert b'name="csrf_token"' in alerts.data
    assert b"Resolve" in alerts.data

    analysis = client.get(
        "/admin/ai-analysis?risk_level=CRITICAL"
        "&date_from=2000-01-01&date_to=2099-12-31",
        headers=html_headers,
    )
    assert analysis.status_code == 200
    assert analysis.content_type.startswith("text/html")
    assert b"Multiple metadata indicators require review." in analysis.data
    assert b"Audit event" in analysis.data
    assert client.get(
        "/admin/ai-analysis?date_from=not-a-date", headers=html_headers
    ).status_code == 400

    api_alerts = client.get("/admin/ai-alerts")
    api_analysis = client.get("/admin/ai-analysis")
    assert api_alerts.is_json
    assert api_analysis.is_json


def test_admin_alert_api_post_requires_csrf(app, client, make_user):
    make_user("Admin", "csrf-admin@example.com", role="ADMIN")
    login(client, "csrf-admin@example.com")
    app.config["WTF_CSRF_ENABLED"] = True

    response = client.post(
        "/admin/ai-alerts/999/resolve",
        json={"status": "RESOLVED"},
    )

    assert response.status_code == 400
