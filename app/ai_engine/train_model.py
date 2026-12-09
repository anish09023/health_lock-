"""Train and use the standalone, synthetic access-log Isolation Forest."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest

from app.ai_engine.anomaly_detection import (
    predict_isolation_forest_native,
    train_isolation_forest,
)
from app.ai_engine.feature_engineering import (
    ACCESS_LOG_FEATURE_COLUMNS,
    engineer_access_features,
    model_feature_frame,
)
from app.ai_engine.model_evaluation import evaluate_isolation_forest
from app.ai_engine.preprocessing import (
    TARGET_COLUMN,
    clean_access_data,
    fit_transform_partitions,
    split_train_test,
)
from datasets.generate_access_logs import (
    REQUIRED_COLUMNS,
    validate_access_logs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "datasets" / "synthetic_access_logs.csv"
DEFAULT_MODEL_DIRECTORY = (
    PROJECT_ROOT / "trained_models" / "access_log_isolation_forest"
)
MODEL_ARTIFACT_NAME = "isolation_forest.joblib"
PREPROCESSOR_ARTIFACT_NAME = "preprocessing_pipeline.joblib"
METADATA_NAME = "model_metadata.json"
EVALUATION_NAME = "evaluation_report.json"
SCHEMA_VERSION = 1
VALID_ROLES = {"ADMIN", "DOCTOR", "PATIENT"}
VALID_ACTIONS = {"LOGIN", "VIEW_RECORD", "DOWNLOAD", "UPLOAD", "LOGOUT"}
VALID_AUTHORIZATION = {"AUTHORIZED", "DENIED"}
NONNEGATIVE_EVENT_FIELDS = (
    "records_accessed",
    "downloads_count",
    "failed_login_attempts",
    "access_duration_seconds",
    "previous_access_frequency",
)


class ModelArtifactError(RuntimeError):
    """Raised when a trained model artifact is missing or invalid."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


def _contamination_value(contamination: float | None) -> float:
    if contamination is not None:
        value = float(contamination)
    else:
        value = float(os.getenv("AI_ISOLATION_CONTAMINATION", "0.08"))
    if not 0.0 < value <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")
    return value


def train_model(
    dataset_path: str | Path | None = None,
    output_directory: str | Path | None = None,
    random_state: int = 42,
    contamination: float | None = None,
    test_size: float = 0.25,
    n_estimators: int = 200,
) -> dict[str, Any]:
    """Train on normal training rows and evaluate once on held-out user groups."""
    source = Path(dataset_path or DEFAULT_DATASET_PATH).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Synthetic access dataset not found: {source}")

    raw_events = pd.read_csv(source)
    validation = validate_access_logs(raw_events)
    if not validation["is_valid"]:
        raise ValueError(f"Access dataset validation failed: {validation}")
    if (
        "data_source" not in raw_events
        or raw_events["data_source"].isna().any()
        or set(raw_events["data_source"].astype(str).str.lower()) != {"synthetic"}
    ):
        raise ValueError("Training accepts only rows marked as synthetic.")
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in raw_events.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Access dataset is missing required columns: {', '.join(missing_columns)}"
        )

    selected_contamination = _contamination_value(contamination)
    cleaned = clean_access_data(raw_events)
    engineered = engineer_access_features(cleaned)
    features = model_feature_frame(engineered)
    labels = engineered[TARGET_COLUMN].to_numpy(dtype="int8")

    train_indices, test_indices, split_method = split_train_test(
        engineered,
        test_size=test_size,
        random_state=random_state,
    )
    train_labels = labels[train_indices]
    test_labels = labels[test_indices]
    if set(np.unique(test_labels)) != {0, 1}:
        raise ValueError(
            "The held-out test split must contain both normal and suspicious events."
        )
    if int(np.sum(train_labels == 0)) < 2:
        raise ValueError("At least two normal training events are required.")

    preprocessor, train_matrix, test_matrix = fit_transform_partitions(
        features.iloc[train_indices],
        features.iloc[test_indices],
    )
    normal_training_matrix = train_matrix[train_labels == 0]
    model = train_isolation_forest(
        normal_training_matrix,
        contamination=selected_contamination,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    native_predictions, anomaly_scores = predict_isolation_forest_native(
        model, test_matrix
    )
    metrics = evaluate_isolation_forest(
        test_labels,
        native_predictions,
        anomaly_scores,
    )

    dataset_hash = _sha256_file(source)
    trained_at = datetime.now(timezone.utc)
    timestamp_token = trained_at.strftime("%Y%m%dT%H%M%S%fZ")
    contamination_token = f"{selected_contamination:g}".replace(".", "p")
    model_version = (
        f"iforest-{dataset_hash[:12]}-rs{random_state}-"
        f"c{contamination_token}-v{SCHEMA_VERSION}-{timestamp_token}"
    )
    base_directory = Path(
        output_directory or DEFAULT_MODEL_DIRECTORY
    ).expanduser().resolve()
    base_directory.mkdir(parents=True, exist_ok=True)
    release_directory = base_directory / model_version
    if release_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model artifacts: {release_directory}"
        )
    staging_directory = Path(
        tempfile.mkdtemp(prefix=".iforest-staging-", dir=base_directory)
    )
    try:
        model_path = staging_directory / MODEL_ARTIFACT_NAME
        preprocessor_path = staging_directory / PREPROCESSOR_ARTIFACT_NAME
        joblib.dump(model, model_path, compress=3)
        joblib.dump(preprocessor, preprocessor_path, compress=3)
        artifact_hashes = {
            MODEL_ARTIFACT_NAME: _sha256_file(model_path),
            PREPROCESSOR_ARTIFACT_NAME: _sha256_file(preprocessor_path),
        }
        train_user_count = (
            int(engineered.iloc[train_indices]["user_id"].nunique())
            if "user_id" in engineered
            else 0
        )
        test_user_count = (
            int(engineered.iloc[test_indices]["user_id"].nunique())
            if "user_id" in engineered
            else 0
        )
        metadata: dict[str, Any] = {
            "model_version": model_version,
            "model_type": "sklearn.ensemble.IsolationForest",
            "created_at": trained_at.isoformat(),
            "dataset_source": "synthetic only",
            "dataset_sha256": dataset_hash,
            "dataset_rows": int(len(cleaned)),
            "training_records": int(len(train_indices)),
            "training_normal_records": int(np.sum(train_labels == 0)),
            "training_suspicious_records": int(np.sum(train_labels == 1)),
            "test_records": int(len(test_indices)),
            "test_normal_records": int(np.sum(test_labels == 0)),
            "test_suspicious_records": int(np.sum(test_labels == 1)),
            "training_users": train_user_count,
            "test_users": test_user_count,
            "split_method": split_method,
            "training_strategy": "fit only on normal training events",
            "random_state": int(random_state),
            "feature_schema_version": SCHEMA_VERSION,
            "feature_columns": list(ACCESS_LOG_FEATURE_COLUMNS),
            "model_parameters": model.get_params(deep=False),
            "anomaly_score_definition": (
                "negative sklearn decision_function; higher is more anomalous; "
                "not a fraud probability"
            ),
            "artifact_sha256": artifact_hashes,
            "metrics_scope": "synthetic held-out user groups only",
        }
        evaluation_report = {
            "model_version": model_version,
            "dataset_source": "synthetic only",
            "dataset_sha256": dataset_hash,
            "training_records": int(len(train_indices)),
            "test_records": int(len(test_indices)),
            "training_normal_records": int(np.sum(train_labels == 0)),
            "test_normal_records": int(np.sum(test_labels == 0)),
            "test_suspicious_records": int(np.sum(test_labels == 1)),
            "split_method": split_method,
            "random_state": int(random_state),
            "contamination": selected_contamination,
            "metrics": metrics,
            "caveat": (
                "These metrics measure performance on synthetic data only and "
                "do not establish real-world healthcare fraud detection accuracy."
            ),
        }
        _write_json(staging_directory / METADATA_NAME, metadata)
        _write_json(staging_directory / EVALUATION_NAME, evaluation_report)
        os.rename(staging_directory, release_directory)
    except Exception:
        if staging_directory.exists():
            shutil.rmtree(staging_directory)
        raise

    return {
        "model_version": model_version,
        "artifact_directory": str(release_directory),
        "model_path": str(release_directory / MODEL_ARTIFACT_NAME),
        "preprocessing_pipeline_path": str(
            release_directory / PREPROCESSOR_ARTIFACT_NAME
        ),
        "metadata_path": str(release_directory / METADATA_NAME),
        "evaluation_report_path": str(release_directory / EVALUATION_NAME),
        "training_records": int(len(train_indices)),
        "training_normal_records": int(np.sum(train_labels == 0)),
        "training_suspicious_records": int(np.sum(train_labels == 1)),
        "test_records": int(len(test_indices)),
        "test_normal_records": int(np.sum(test_labels == 0)),
        "test_suspicious_records": int(np.sum(test_labels == 1)),
        "split_method": split_method,
        "model_parameters": metadata["model_parameters"],
        "metrics": metrics,
    }


def _resolve_release_directory(
    model_directory: str | Path | None,
) -> Path:
    root = Path(model_directory or DEFAULT_MODEL_DIRECTORY).expanduser().resolve()
    if (root / METADATA_NAME).is_file():
        return root
    if not root.is_dir():
        raise ModelArtifactError(f"Model directory does not exist: {root}")
    releases = [
        path
        for path in root.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and (path / METADATA_NAME).is_file()
    ]
    if not releases:
        raise ModelArtifactError(f"No trained Isolation Forest model in {root}")
    return max(releases, key=lambda path: path.stat().st_mtime_ns)


def load_model(
    model_directory: str | Path | None = None,
) -> tuple[IsolationForest, ColumnTransformer, dict[str, Any]]:
    """Load a model release and verify its local artifact checksums."""
    release = _resolve_release_directory(model_directory)
    try:
        metadata = json.loads(
            (release / METADATA_NAME).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactError("Model metadata is missing or invalid.") from exc

    if not isinstance(metadata, dict):
        raise ModelArtifactError("Model metadata must be a JSON object.")
    if metadata.get("feature_columns") != list(ACCESS_LOG_FEATURE_COLUMNS):
        raise ModelArtifactError("Model feature schema does not match this code.")
    try:
        model_path = release / MODEL_ARTIFACT_NAME
        preprocessor_path = release / PREPROCESSOR_ARTIFACT_NAME
        hashes = metadata["artifact_sha256"]
        if not isinstance(hashes, dict):
            raise ModelArtifactError("Model artifact checksums are invalid.")
        for path in (model_path, preprocessor_path):
            if not path.is_file() or _sha256_file(path) != hashes.get(path.name):
                raise ModelArtifactError(
                    f"Model artifact is missing or has changed: {path.name}"
                )
        model = joblib.load(model_path)
        preprocessor = joblib.load(preprocessor_path)
    except ModelArtifactError:
        raise
    except Exception as exc:
        raise ModelArtifactError("Model artifacts could not be loaded.") from exc
    if not isinstance(model, IsolationForest) or not isinstance(
        preprocessor, ColumnTransformer
    ):
        raise ModelArtifactError("Model artifacts have unexpected estimator types.")
    return model, preprocessor, metadata


def _event_payload(event: Mapping[str, Any] | pd.Series) -> dict[str, Any]:
    if isinstance(event, pd.Series):
        payload = event.to_dict()
    elif isinstance(event, Mapping):
        payload = dict(event)
    else:
        raise ValueError("event must be a mapping or pandas Series.")
    if not payload:
        raise ValueError("event cannot be empty.")

    required = ("user_role", "action_type", "authorization_status")
    missing = [field for field in required if field not in payload]
    if missing:
        raise ValueError(f"event is missing required fields: {', '.join(missing)}")

    role = str(payload["user_role"]).strip().upper()
    action = str(payload["action_type"]).strip().upper()
    authorization = str(payload["authorization_status"]).strip().upper()
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported user_role: {role}")
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unsupported action_type: {action}")
    if authorization not in VALID_AUTHORIZATION:
        raise ValueError(f"Unsupported authorization_status: {authorization}")

    timestamp = payload.get("timestamp")
    if timestamp is not None:
        missing_timestamp = pd.isna(timestamp)
        if not isinstance(missing_timestamp, (bool, np.bool_)):
            raise ValueError("timestamp must be a scalar datetime value.")
        if not missing_timestamp:
            parsed_timestamp = pd.to_datetime(
                timestamp, utc=True, errors="coerce"
            )
            if not isinstance(parsed_timestamp, pd.Timestamp) or pd.isna(
                parsed_timestamp
            ):
                raise ValueError("timestamp must be a valid datetime.")
    for field in NONNEGATIVE_EVENT_FIELDS:
        value = payload.get(field)
        if value is None:
            continue
        missing_value = pd.isna(value)
        if not isinstance(missing_value, (bool, np.bool_)):
            raise ValueError(f"{field} must be a scalar number.")
        if missing_value:
            continue
        number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(number) or not math.isfinite(float(number)) or number < 0:
            raise ValueError(f"{field} must be a finite non-negative number.")

    payload["user_role"] = role
    payload["action_type"] = action
    payload["authorization_status"] = authorization
    for identifier in ("event_id", "user_id", "anomaly_label"):
        payload.pop(identifier, None)
    return payload


def _explain_event(
    features: dict[str, Any], native_prediction: int
) -> list[str]:
    explanations: list[str] = []
    if float(features.get("records_accessed") or 0) >= 10:
        explanations.append("High number of records accessed.")
    if float(features.get("downloads_count") or 0) >= 10:
        explanations.append("Unusually frequent or bulk downloads.")
    if float(features.get("failed_login_attempts") or 0) >= 5:
        explanations.append("Multiple failed login attempts.")
    if int(features.get("unauthorized_access_indicator") or 0):
        explanations.append("The access attempt was not authorized.")
    if int(features.get("is_unusual_hour") or 0):
        explanations.append("Activity occurred outside configured working hours.")
    if float(features.get("previous_access_frequency") or 0) >= 10:
        explanations.append("Access frequency is unusually high.")
    if not explanations:
        if native_prediction == -1:
            explanations.append(
                "The combined metadata pattern differs from normal training "
                "activity; this is a review signal, not proof of malicious behavior."
            )
        else:
            explanations.append(
                "No configured high-signal rule was triggered; this does not prove "
                "the activity is benign."
            )
    return explanations


def predict_anomaly(
    event: Mapping[str, Any] | pd.Series,
    model_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Predict an event (1 normal, -1 anomalous) using metadata only."""
    payload = _event_payload(event)
    model, preprocessor, metadata = load_model(model_directory)
    engineered = engineer_access_features(pd.DataFrame([payload]))
    model_features = model_feature_frame(engineered)
    transformed = preprocessor.transform(model_features)
    predictions, scores = predict_isolation_forest_native(model, transformed)
    prediction = int(predictions[0])
    feature_values: dict[str, Any] = {}
    for name, value in model_features.iloc[0].items():
        if pd.isna(value):
            feature_values[name] = None
        elif isinstance(value, np.generic):
            feature_values[name] = value.item()
        else:
            feature_values[name] = value
    return {
        "prediction": prediction,
        "prediction_label": "ANOMALY" if prediction == -1 else "NORMAL",
        "anomaly_score": float(scores[0]),
        "model_version": str(metadata["model_version"]),
        "feature_values": feature_values,
        "explanations": _explain_event(feature_values, prediction),
        "score_interpretation": (
            "negated decision_function; higher is more anomalous, not a "
            "fraud probability"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIRECTORY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--contamination",
        type=float,
        default=float(os.getenv("AI_ISOLATION_CONTAMINATION", "0.08")),
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--n-estimators", type=int, default=200)
    arguments = parser.parse_args()
    result = train_model(
        dataset_path=arguments.dataset,
        output_directory=arguments.output_dir,
        random_state=arguments.seed,
        contamination=arguments.contamination,
        test_size=arguments.test_size,
        n_estimators=arguments.n_estimators,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
