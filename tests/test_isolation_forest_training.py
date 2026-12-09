from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest

from app.ai_engine.feature_engineering import ACCESS_LOG_FEATURE_COLUMNS
from app.ai_engine.model_evaluation import evaluate_isolation_forest
from app.ai_engine.train_model import (
    ModelArtifactError,
    load_model,
    predict_anomaly,
    train_model,
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "synthetic_access_logs.csv"
)


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory):
    assert DATASET_PATH.is_file()
    return train_model(
        dataset_path=DATASET_PATH,
        output_directory=tmp_path_factory.mktemp("iforest-model"),
        random_state=42,
        n_estimators=32,
    )


def test_training_saves_model_pipeline_and_held_out_metadata(trained_model):
    model, preprocessor, metadata = load_model(trained_model["artifact_directory"])

    assert isinstance(model, IsolationForest)
    assert isinstance(preprocessor, ColumnTransformer)
    assert trained_model["training_records"] + trained_model["test_records"] == 5000
    assert trained_model["training_normal_records"] > 0
    assert trained_model["test_normal_records"] > 0
    assert trained_model["test_suspicious_records"] > 0
    assert metadata["training_strategy"] == "fit only on normal training events"
    assert metadata["feature_columns"] == list(ACCESS_LOG_FEATURE_COLUMNS)
    assert not {"event_id", "user_id", "anomaly_label"}.intersection(
        metadata["feature_columns"]
    )
    assert metadata["random_state"] == 42
    assert metadata["model_parameters"]["n_estimators"] == 32
    assert Path(trained_model["model_path"]).is_file()
    assert Path(trained_model["preprocessing_pipeline_path"]).is_file()
    assert Path(trained_model["evaluation_report_path"]).is_file()


def test_normal_event_prediction_returns_native_label_and_features(trained_model):
    events = pd.read_csv(DATASET_PATH)
    model, preprocessor, _ = load_model(trained_model["artifact_directory"])
    normal_rows = events.loc[events["anomaly_label"] == 0]
    normal_prediction = None
    for _, row in normal_rows.head(30).iterrows():
        result = predict_anomaly(
            row.to_dict(), model_directory=trained_model["artifact_directory"]
        )
        if result["prediction"] == 1:
            normal_prediction = result
            break

    assert normal_prediction is not None
    assert normal_prediction["prediction_label"] == "NORMAL"
    assert normal_prediction["model_version"] == trained_model["model_version"]
    assert set(normal_prediction["feature_values"]) == set(
        ACCESS_LOG_FEATURE_COLUMNS
    )
    assert not {"event_id", "user_id", "anomaly_label"}.intersection(
        normal_prediction["feature_values"]
    )
    assert preprocessor.n_features_in_ == len(ACCESS_LOG_FEATURE_COLUMNS)


def test_strongly_suspicious_event_is_flagged_and_explained(trained_model):
    event = {
        "event_id": "test-event",
        "user_id": "test-user",
        "user_role": "DOCTOR",
        "department": "synthetic",
        "timestamp": "2026-01-03T02:15:00Z",
        "action_type": "DOWNLOAD",
        "records_accessed": 80,
        "downloads_count": 80,
        "failed_login_attempts": 8,
        "access_duration_seconds": 2,
        "authorization_status": "DENIED",
        "device_category": "desktop",
        "previous_access_frequency": 90,
        "is_unusual_hour": 1,
        "anomaly_label": 0,
    }

    result = predict_anomaly(
        event, model_directory=trained_model["artifact_directory"]
    )

    assert result["prediction"] == -1
    assert result["prediction_label"] == "ANOMALY"
    assert result["anomaly_score"] > 0
    assert any("records accessed" in item.lower() for item in result["explanations"])
    assert any("not authorized" in item.lower() for item in result["explanations"])
    assert result["score_interpretation"].find("not a fraud probability") >= 0


def test_invalid_event_values_are_rejected_safely(trained_model):
    valid_event = {
        "user_role": "DOCTOR",
        "action_type": "VIEW_RECORD",
        "authorization_status": "AUTHORIZED",
        "timestamp": "2026-01-02T10:00:00Z",
        "records_accessed": 1,
        "downloads_count": 0,
        "failed_login_attempts": 0,
        "access_duration_seconds": 20,
        "previous_access_frequency": 0,
        "device_category": "desktop",
    }
    with pytest.raises(ValueError, match="missing required fields"):
        predict_anomaly(
            {"user_role": "DOCTOR"},
            model_directory=trained_model["artifact_directory"],
        )
    with pytest.raises(ValueError, match="Unsupported action_type"):
        predict_anomaly(
            {**valid_event, "action_type": "DELETE"},
            model_directory=trained_model["artifact_directory"],
        )
    with pytest.raises(ValueError, match="finite non-negative"):
        predict_anomaly(
            {**valid_event, "records_accessed": -1},
            model_directory=trained_model["artifact_directory"],
        )
    with pytest.raises(ValueError, match="valid datetime"):
        predict_anomaly(
            {**valid_event, "timestamp": "not-a-time"},
            model_directory=trained_model["artifact_directory"],
        )


def test_missing_model_artifacts_raise_an_explicit_error(tmp_path):
    empty_model_directory = tmp_path / "empty-model-directory"
    with pytest.raises(ModelArtifactError, match="Model directory does not exist"):
        load_model(empty_model_directory)
    with pytest.raises(ModelArtifactError, match="Model directory does not exist"):
        predict_anomaly(
            {
                "user_role": "DOCTOR",
                "action_type": "VIEW_RECORD",
                "authorization_status": "AUTHORIZED",
            },
            model_directory=empty_model_directory,
        )


def test_model_training_is_reproducible_on_the_same_existing_dataset(
    trained_model, tmp_path
):
    repeated = train_model(
        dataset_path=DATASET_PATH,
        output_directory=tmp_path / "repeat",
        random_state=42,
        n_estimators=32,
    )
    first_model, first_pipeline, _ = load_model(trained_model["artifact_directory"])
    repeated_model, repeated_pipeline, _ = load_model(
        repeated["artifact_directory"]
    )
    features = pd.read_csv(DATASET_PATH).iloc[[0]]
    from app.ai_engine.feature_engineering import (
        engineer_access_features,
        model_feature_frame,
    )

    model_features = model_feature_frame(engineer_access_features(features))
    first_matrix = first_pipeline.transform(model_features)
    repeated_matrix = repeated_pipeline.transform(model_features)

    np.testing.assert_array_equal(
        first_model.predict(first_matrix),
        repeated_model.predict(repeated_matrix),
    )
    np.testing.assert_allclose(
        -first_model.decision_function(first_matrix),
        -repeated_model.decision_function(repeated_matrix),
    )


def test_evaluation_converts_native_labels_and_reports_synthetic_metrics():
    metrics = evaluate_isolation_forest(
        truth=np.array([0, 1, 1, 0]),
        native_predictions=np.array([1, -1, 1, -1]),
        anomaly_scores=np.array([-0.8, 0.9, -0.1, 0.7]),
    )

    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["roc_auc"] is not None
    assert metrics["precision_recall_auc"] is not None
    assert "synthetic held-out" in metrics["evaluation_scope"]
    assert "not fraud probabilities" in metrics["score_interpretation"]


def test_evaluation_rejects_non_native_isolation_labels():
    with pytest.raises(ValueError, match="only -1 or 1"):
        evaluate_isolation_forest(
            np.array([0, 1]),
            np.array([0, 1]),
            np.array([0.1, 0.9]),
        )
