from datetime import datetime, timedelta

import numpy as np
import pytest

from app.ai_engine.alert_service import (
    create_security_alert,
    transition_alert_status,
)
from app.ai_engine.explainability import generate_explanations
from app.ai_engine.risk_scoring import calculate_risk_score
from app.extensions import db
from app.models import AIAnalysisLog, SecurityAlert


def test_risk_levels_and_anomaly_score_convention():
    low = calculate_risk_score(
        {"records_accessed": 1, "failed_login_attempts": 0},
        {"is_anomaly": False, "anomaly_score": -0.5, "model_version": "test-v1"},
    )
    medium = calculate_risk_score(
        {"failed_login_attempts": 5, "is_unusual_hour": True},
        {"is_anomaly": False, "anomaly_score": -0.5},
    )
    high = calculate_risk_score(
        {
            "records_accessed": 20,
            "downloads_count": 10,
            "failed_login_attempts": 5,
        },
        {"is_anomaly": True, "anomaly_score": 0.1, "model_version": "test-v1"},
    )
    critical = calculate_risk_score(
        {"authorization_status": "DENIED"},
        {"is_anomaly": False, "anomaly_score": -0.5},
    )

    assert 0 < low["risk_score"] < 25
    assert low["risk_level"] == "LOW"
    assert low["signal_breakdown"]["model_anomaly"] == 0
    assert medium["risk_level"] == "MEDIUM"
    assert high["risk_level"] == "HIGH"
    assert critical["risk_level"] == "CRITICAL"
    assert high["is_anomaly"] is True
    assert high["model_version"] == "test-v1"
    assert high["score_interpretation"].find("not a probability") >= 0
    positive_margin = calculate_risk_score(
        {},
        {"is_anomaly": False, "anomaly_score": 0.1},
    )
    assert positive_margin["risk_score"] == 15
    assert calculate_risk_score(
        {},
        {"is_anomaly": False, "anomaly_score": -0.1},
    )["risk_score"] == 0
    volume = [
        item for item in high["contributing_indicators"]
        if item["indicator"] == "access_volume"
    ]
    assert len(volume) == 1


def test_missing_values_are_neutral_and_invalid_values_are_rejected():
    result = calculate_risk_score(
        {
            "records_accessed": np.nan,
            "downloads_count": None,
            "failed_login_attempts": None,
            "is_authorized": None,
        },
        {"is_anomaly": False, "anomaly_score": None},
    )
    assert result["risk_level"] == "LOW"
    assert result["risk_score"] == 0

    with pytest.raises(ValueError, match="finite non-negative"):
        calculate_risk_score(
            {"downloads_count": -1},
            {"is_anomaly": False},
        )
    with pytest.raises(ValueError, match="boolean-like"):
        calculate_risk_score(
            {"is_unusual_hour": "sometimes"},
            {"is_anomaly": False},
        )
    with pytest.raises(ValueError, match="ordered"):
        calculate_risk_score(
            {},
            {},
            thresholds={"medium": 50, "high": 25, "critical": 75},
        )
    with pytest.raises(ValueError, match="scale"):
        calculate_risk_score({}, {}, anomaly_score_scale=0)


def test_explanations_name_rules_without_accusing_users():
    explanations = generate_explanations(
        {
            "records_accessed": 12,
            "downloads_count": 6,
            "failed_login_attempts": 4,
            "authorization_status": "DENIED",
            "is_unusual_hour": 1,
            "previous_access_frequency": 12,
        },
        {"is_anomaly": True, "anomaly_score": 0.2},
    )

    assert {
        "records_accessed",
        "downloads_count",
        "failed_login_attempts",
        "authorization_status",
        "is_unusual_hour",
        "previous_access_frequency",
        "isolation_forest_prediction",
    }.issubset({item["feature"] for item in explanations})
    assert all("fraud" not in item["message"].lower() for item in explanations)
    assert all("malicious intent" not in item["message"].lower() for item in explanations)


def test_alert_creation_is_idempotent_and_status_transitions_are_terminal(app):
    with app.app_context():
        analysis = AIAnalysisLog(
            event_id="e" * 64,
            pseudonymous_user_ref="u" * 64,
            user_role="DOCTOR",
            action_type="MEDICAL_RECORD_VIEW",
            anomaly_score=0.2,
            risk_score=80,
            prediction="ANOMALOUS",
            risk_level="HIGH",
            explanation="Synthetic metadata indicator.",
            top_features=[],
            model_version="test-model-v1",
            analysis_status="MODEL",
        )
        db.session.add(analysis)
        db.session.flush()
        risk = {
            "risk_level": "HIGH",
            "contributing_indicators": [
                {
                    "indicator": "access_volume",
                    "feature": "records_accessed",
                    "contribution_points": 15,
                    "explanation": "Record volume contributes to review priority.",
                }
            ],
            "explanations": [
                {"feature": "records_accessed", "message": "High access volume."}
            ],
        }

        first = create_security_alert(analysis, risk)
        duplicate = create_security_alert(analysis, risk)
        assert first is not None
        assert duplicate.id == first.id
        assert SecurityAlert.query.filter_by(analysis_id=analysis.id).count() == 1
        assert first.contributing_indicators[0]["indicator"] == "access_volume"

        start = datetime(2025, 1, 1, 12, 0)
        resolved = start + timedelta(minutes=5)
        assert transition_alert_status(first, "UNDER_REVIEW", start) is True
        assert first.acknowledged_at == start
        assert transition_alert_status(first, "RESOLVED", resolved) is True
        assert first.resolved_at == resolved
        assert transition_alert_status(first, "RESOLVED") is False
        with pytest.raises(ValueError, match="Cannot transition"):
            transition_alert_status(first, "UNDER_REVIEW")
        db.session.commit()
