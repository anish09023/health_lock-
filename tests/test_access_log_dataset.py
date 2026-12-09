import re

import numpy as np
import pandas as pd

from app.ai_engine.feature_engineering import (
    ACCESS_LOG_FEATURE_COLUMNS,
    engineer_access_features,
    engineer_access_log_features,
    model_feature_frame,
    access_log_model_feature_frame,
)
from app.ai_engine.preprocessing import fit_transform_partitions, split_train_test
from datasets.generate_access_logs import (
    generate_access_logs,
    validate_access_logs,
)


def test_access_log_generation_is_reproducible_and_has_normal_and_suspicious_rows():
    first = generate_access_logs(rows=5000, seed=21)
    second = generate_access_logs(rows=5000, seed=21)

    pd.testing.assert_frame_equal(first, second)
    report = validate_access_logs(first)
    assert report["is_valid"] is True
    assert report["total_events"] == 5000
    assert report["normal_event_count"] > 0
    assert report["suspicious_event_count"] > 0
    assert first["event_id"].is_unique
    assert set(first["user_role"]) == {"ADMIN", "DOCTOR", "PATIENT"}
    assert set(first["action_type"]).issubset(
        {"LOGIN", "VIEW_RECORD", "DOWNLOAD", "UPLOAD", "LOGOUT"}
    )
    normal = first[first["anomaly_label"] == 0]
    suspicious = first[first["anomaly_label"] == 1]
    assert {"SELF", "ASSIGNED", "ADMINISTRATIVE"}.issubset(
        set(normal["access_context"])
    )
    assert (normal["is_unusual_hour"] == 0).all()
    assert (suspicious["records_accessed"] > 3).any()
    assert (suspicious["downloads_count"] >= 10).any()
    assert (suspicious["failed_login_attempts"] >= 5).any()
    assert (suspicious["authorization_status"] == "DENIED").any()
    assert (suspicious["is_unusual_hour"] == 1).any()
    assert (suspicious["previous_access_frequency"] >= 50).any()


def test_generated_dataset_contains_only_synthetic_pseudonymous_users():
    events = generate_access_logs(rows=300, seed=9)

    assert events["user_id"].map(
        lambda value: re.fullmatch(r"synthetic-user-\d{4}", value) is not None
    ).all()
    assert events["event_id"].map(
        lambda value: re.fullmatch(r"synthetic-event-\d{6}", value) is not None
    ).all()
    assert not events.astype(str).apply(
        lambda column: column.str.contains(r"@", regex=True).any()
    ).any()
    assert not {"name", "email", "patient_name", "diagnosis"}.intersection(
        events.columns
    )


def test_validation_reports_missing_duplicate_and_invalid_values():
    events = generate_access_logs(rows=100, seed=4)
    events.loc[1, "event_id"] = events.loc[0, "event_id"]
    events.loc[0, "user_role"] = "VISITOR"
    events.loc[1, "action_type"] = "DELETE"
    events.loc[2, "timestamp"] = "not-a-timestamp"
    events.loc[3, "records_accessed"] = -1
    events.loc[4, "access_duration_seconds"] = -0.5
    events.loc[4, "authorization_status"] = "MAYBE"
    events.loc[5, "downloads_count"] = np.nan

    report = validate_access_logs(events)

    assert report["is_valid"] is False
    assert report["missing_value_count"] == 1
    assert report["duplicate_event_id_count"] == 2
    assert report["invalid_role_count"] == 1
    assert report["invalid_action_type_count"] == 1
    assert report["invalid_timestamp_count"] == 1
    assert report["negative_value_count"] == 2
    assert report["invalid_authorization_status_count"] == 1


def test_access_log_features_exclude_identifiers_and_label():
    events = generate_access_logs(rows=300, seed=17)
    engineered = engineer_access_log_features(events)
    model_features = access_log_model_feature_frame(engineered)

    assert set(model_features.columns) == set(ACCESS_LOG_FEATURE_COLUMNS)
    assert model_features.columns.is_unique
    assert not {"event_id", "user_id", "anomaly_label"}.intersection(
        model_features.columns
    )
    assert {"hour_of_day", "day_of_week", "is_weekend"}.issubset(
        model_features.columns
    )
    assert {"unauthorized_access_indicator", "bulk_access_indicator"}.issubset(
        model_features.columns
    )
    assert set(model_features["user_role"]) == {"ADMIN", "DOCTOR", "PATIENT"}
    pd.testing.assert_frame_equal(
        model_features,
        model_feature_frame(engineer_access_features(events)),
    )


def test_historical_frequency_uses_only_events_preceding_each_event():
    events = pd.DataFrame(
        {
            "user_id": ["user-a", "user-a", "user-a", "user-b"],
            "timestamp": [
                "2026-01-01T10:30:00Z",
                "2026-01-01T10:00:00Z",
                "2026-01-01T10:45:00Z",
                "2026-01-01T10:45:00Z",
            ],
            "records_accessed": [1, 1, 1, 1],
            "downloads_count": [0, 0, 0, 0],
            "failed_login_attempts": [0, 0, 0, 0],
            "access_duration_seconds": [10, 10, 10, 10],
            "authorization_status": ["AUTHORIZED"] * 4,
            "user_role": ["DOCTOR"] * 4,
            "action_type": ["VIEW_RECORD"] * 4,
            "device_category": ["desktop"] * 4,
        }
    )

    engineered = engineer_access_log_features(events)

    assert engineered.loc[0, "previous_access_frequency"] == 1
    assert engineered.loc[1, "previous_access_frequency"] == 0
    assert engineered.loc[2, "previous_access_frequency"] == 2
    assert engineered.loc[3, "previous_access_frequency"] == 0


def test_target_and_identifiers_do_not_change_model_features():
    events = generate_access_logs(rows=300, seed=31)
    baseline = access_log_model_feature_frame(
        engineer_access_log_features(events)
    )
    changed = events.copy()
    changed["event_id"] = "different-event"
    changed["user_id"] = "different-user"
    changed["anomaly_label"] = 1 - changed["anomaly_label"]
    actual = access_log_model_feature_frame(
        engineer_access_log_features(changed)
    )

    pd.testing.assert_frame_equal(baseline, actual)


def test_access_log_train_test_split_keeps_users_disjoint():
    events = generate_access_logs(rows=1000, seed=37)

    train_indices, test_indices, method = split_train_test(events, random_state=11)

    training_users = set(events.iloc[train_indices]["user_id"])
    testing_users = set(events.iloc[test_indices]["user_id"])
    assert method == "user_grouped"
    assert training_users.isdisjoint(testing_users)


def test_access_log_preprocessing_imputes_and_fits_only_training_rows():
    columns = ACCESS_LOG_FEATURE_COLUMNS
    training = pd.DataFrame(
        {
            column: [0.0, 0.0, 0.0]
            if column not in {"user_role", "action_type", "device_category"}
            else ["DOCTOR", "DOCTOR", "DOCTOR"]
            for column in columns
        }
    )
    training["records_accessed"] = [np.nan, 2.0, 4.0]
    training.loc[0, "action_type"] = None
    testing = training.iloc[:1].copy()
    testing["records_accessed"] = 10000.0
    testing["user_role"] = "UNKNOWN_ROLE"
    testing["action_type"] = "UNKNOWN_ACTION"
    testing["device_category"] = "unknown-device"

    pipeline, train_matrix, test_matrix = fit_transform_partitions(training, testing)
    records_index = columns.index("records_accessed")
    scaler = pipeline.named_transformers_["numeric"].named_steps["scaler"]
    train_values = (
        train_matrix.toarray()
        if hasattr(train_matrix, "toarray")
        else np.asarray(train_matrix)
    )
    test_values = (
        test_matrix.toarray()
        if hasattr(test_matrix, "toarray")
        else np.asarray(test_matrix)
    )

    assert scaler.mean_[records_index] == 3.0
    assert np.isfinite(train_values).all()
    assert np.isfinite(test_values).all()
    assert any("user_role" in name for name in pipeline.get_feature_names_out())
    assert any("action_type" in name for name in pipeline.get_feature_names_out())
    assert any("device_category" in name for name in pipeline.get_feature_names_out())
