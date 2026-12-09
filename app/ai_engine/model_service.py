"""Model training, trusted artifact loading, and metadata-only event analysis."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
from importlib.metadata import PackageNotFoundError, version
import ipaddress
import json
import os
from pathlib import Path
import shutil
from threading import RLock
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from flask import current_app, has_app_context
from sqlalchemy import and_, case, func
from sqlalchemy.exc import IntegrityError
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.compose import ColumnTransformer

from app.ai_engine.anomaly_detection import (
    predict_isolation_forest,
    predict_random_forest,
    train_isolation_forest,
    train_random_forest,
)
from app.ai_engine.feature_engineering import (
    FEATURE_COLUMNS,
    FEATURE_PIPELINE_VERSION,
    engineer_access_features,
    model_feature_frame,
)
from app.ai_engine.explainability import (
    generate_explanations,
    global_feature_explanations,
    local_feature_explanations,
)
from app.ai_engine.alert_service import create_security_alert
from app.ai_engine.model_evaluation import (
    compare_model_metrics,
    evaluate_predictions,
)
from app.ai_engine.preprocessing import (
    TARGET_COLUMN,
    clean_access_data,
    fit_transform_partitions,
    outlier_analysis,
    split_train_test,
)
from app.ai_engine.risk_scoring import calculate_risk_score


ARTIFACT_NAMES = (
    "isolation_forest.pkl",
    "random_forest.pkl",
    "preprocessing_pipeline.pkl",
)
RELEVANT_ACTIONS = {
    "LOGIN_SUCCESS",
    "LOGIN_FAILED",
    "MEDICAL_RECORD_VIEW",
    "MEDICAL_RECORD_DOWNLOAD",
    "BULK_DOWNLOAD",
    "UNAUTHORIZED_ACCESS_ATTEMPT",
    "UNAUTHORIZED_DECRYPTION_ATTEMPT",
    "ACCESS_DENIED",
    "CRYPTOGRAPHIC_VERIFICATION_FAILED",
    "AES_AUTHENTICATION_FAILURE",
    "SIGNATURE_VERIFICATION_FAILED",
    "MEDICAL_RECORD_UPLOAD",
    "DOCUMENT_ENCRYPTED",
    "SIGNATURE_GENERATED",
    "PERMISSION_GRANTED",
    "PERMISSION_REVOKED",
    "CONSENT_GRANTED",
    "CONSENT_REVOKED",
    "ADMIN_ACCESS",
}
ACCESS_ACTIONS = {
    "MEDICAL_RECORD_VIEW",
    "MEDICAL_RECORD_DOWNLOAD",
    "BULK_DOWNLOAD",
    "DOCUMENT_DECRYPTED",
}


class ModelArtifactError(RuntimeError):
    """Raised when an artifact is missing or fails the trusted-manifest check."""


def _package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not installed"


@dataclass(frozen=True)
class ModelBundle:
    isolation_forest: IsolationForest
    random_forest: RandomForestClassifier
    preprocessing_pipeline: ColumnTransformer
    metadata: dict[str, Any]


_MODEL_CACHE: dict[tuple[str, int | None, int | None, str], ModelBundle | str] = {}
_MODEL_CACHE_LOCK = RLock()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _model_directory() -> Path:
    configured = (
        current_app.config.get("AI_MODEL_DIRECTORY")
        if has_app_context()
        else None
    )
    return Path(configured).expanduser().resolve() if configured else (
        _project_root() / "trained_models"
    )


def _dataset_path() -> Path:
    configured = (
        current_app.config.get("AI_DATASET_PATH")
        if has_app_context()
        else None
    )
    return Path(configured).expanduser().resolve() if configured else (
        _project_root() / "datasets" / "raw" / "synthetic_access_logs.csv"
    )


def _canonical_json(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _signing_key() -> bytes:
    configured = (
        current_app.config.get("AI_MODEL_SIGNING_KEY")
        if has_app_context()
        else None
    )
    secret = configured or (
        current_app.config.get("SECRET_KEY") if has_app_context() else None
    )
    if not secret:
        raise ModelArtifactError(
            "Set AI_MODEL_SIGNING_KEY (or a strong Flask SECRET_KEY) before model use."
        )
    return hmac.new(
        str(secret).encode("utf-8"),
        b"healthlock-ai-artifact-manifest-v1",
        hashlib.sha256,
    ).digest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, contents: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(contents, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)


def _feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return [str(name) for name in preprocessor.get_feature_names_out()]


def train_models(
    dataset_path: str | Path | None = None,
    output_directory: str | Path | None = None,
    random_state: int = 42,
    test_size: float = 0.25,
    contamination: float | None = None,
    persist_to_database: bool = True,
) -> dict[str, Any]:
    """Train both models using grouped synthetic data and sign their artifacts."""
    source = Path(dataset_path).expanduser().resolve() if dataset_path else _dataset_path()
    output = (
        Path(output_directory).expanduser().resolve()
        if output_directory
        else _model_directory()
    )
    if not source.is_file():
        raise FileNotFoundError(f"Synthetic access dataset not found: {source}")
    output.mkdir(parents=True, exist_ok=True)
    raw_hash = _sha256_file(source)
    raw_data = pd.read_csv(source)
    if (
        "data_source" not in raw_data
        or raw_data["data_source"].isna().any()
        or set(raw_data["data_source"].astype(str).str.lower()) != {"synthetic"}
    ):
        raise ValueError(
            "Model training accepts only datasets marked as synthetic."
        )
    frame = clean_access_data(raw_data)
    engineered = engineer_access_features(frame)
    features = model_feature_frame(engineered)
    labels = engineered[TARGET_COLUMN].to_numpy(dtype="int8")
    selected_contamination = (
        float(contamination)
        if contamination is not None
        else float(
            current_app.config.get("AI_ISOLATION_CONTAMINATION", 0.08)
            if has_app_context()
            else 0.08
        )
    )
    train_indices, test_indices, split_method = split_train_test(
        engineered, test_size=test_size, random_state=random_state
    )
    train_features = features.iloc[train_indices]
    test_features = features.iloc[test_indices]
    train_labels = labels[train_indices]
    test_labels = labels[test_indices]

    preprocessor, train_matrix, test_matrix = fit_transform_partitions(
        train_features, test_features
    )
    normal_training = train_matrix[train_labels == 0]
    isolation_forest = train_isolation_forest(
        normal_training,
        contamination=selected_contamination,
        random_state=random_state,
    )
    random_forest = train_random_forest(
        train_matrix, train_labels, random_state=random_state
    )

    isolation_predictions, isolation_scores = predict_isolation_forest(
        isolation_forest, test_matrix
    )
    forest_predictions, forest_scores = predict_random_forest(
        random_forest, test_matrix
    )
    isolation_metrics = evaluate_predictions(
        test_labels, isolation_predictions, isolation_scores
    )
    forest_metrics = evaluate_predictions(
        test_labels, forest_predictions, forest_scores
    )
    comparison = compare_model_metrics(isolation_metrics, forest_metrics)
    outliers = outlier_analysis(engineered)
    names = _feature_names(preprocessor)
    global_importance, explanation_method = global_feature_explanations(
        random_forest, test_matrix, names, random_state
    )

    model_config_hash = hashlib.sha256(
        _canonical_json(
            {
                "features": FEATURE_COLUMNS,
                "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
                "contamination": selected_contamination,
                "random_state": random_state,
                "test_size": test_size,
            }
        )
    ).hexdigest()[:8]
    model_version = (
        f"synthetic-{random_state}-{raw_hash[:12]}-{model_config_hash}"
    )
    release_directory = output / "versions" / model_version
    release_directory.mkdir(parents=True, exist_ok=True)
    estimators = {
        "isolation_forest.pkl": isolation_forest,
        "random_forest.pkl": random_forest,
        "preprocessing_pipeline.pkl": preprocessor,
    }
    release_hashes: dict[str, str] = {}
    root_hashes: dict[str, str] = {}
    for filename, estimator in estimators.items():
        release_path = release_directory / filename
        joblib.dump(estimator, release_path, compress=3)
        root_path = output / filename
        shutil.copyfile(release_path, root_path)
        release_hashes[filename] = _sha256_file(release_path)
        root_hashes[filename] = _sha256_file(root_path)

    evaluation_report = {
        "model_version": model_version,
        "dataset_source": "synthetic only",
        "dataset_sha256": raw_hash,
        "rows": int(len(frame)),
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "train_users": int(
            engineered.iloc[train_indices]["user_id"].nunique()
            if "user_id" in engineered else 0
        ),
        "test_users": int(
            engineered.iloc[test_indices]["user_id"].nunique()
            if "user_id" in engineered else 0
        ),
        "split_method": split_method,
        "random_state": random_state,
        "isolation_forest_contamination": selected_contamination,
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "shap": _package_version("shap"),
        },
        "class_distribution": {
            "normal": int(np.sum(labels == 0)),
            "anomalous": int(np.sum(labels == 1)),
        },
        "metrics": comparison,
        "outlier_analysis": outliers,
        "caveat": (
            "Synthetic labels and generated behavior are experimental and do not "
            "represent confirmed healthcare fraud or real-world model performance."
        ),
    }
    explainability_report = {
        "model_version": model_version,
        "dataset_source": "synthetic only",
        "method": explanation_method,
        "top_features": global_importance,
        "caveat": (
            "Feature contributions describe this synthetic training/evaluation "
            "distribution, not causation or confirmed malicious intent."
        ),
    }
    _write_json(output / "evaluation_report.json", evaluation_report)
    _write_json(output / "explainability_report.json", explainability_report)

    metadata: dict[str, Any] = {
        "model_version": model_version,
        "model_types": ["IsolationForest", "RandomForestClassifier"],
        "data_source": "synthetic",
        "training_data_sha256": raw_hash,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "isolation_forest_contamination": selected_contamination,
        "split_method": split_method,
        "feature_columns": FEATURE_COLUMNS,
        "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
        "transformed_feature_names": names,
        "release_directory": str(Path("versions") / model_version),
        "release_artifact_sha256": release_hashes,
        "artifact_sha256": root_hashes,
        "metrics": comparison,
        "explainability_method": explanation_method,
        "top_features": global_importance,
    }
    metadata["manifest_hmac_sha256"] = hmac.new(
        _signing_key(), _canonical_json(metadata), hashlib.sha256
    ).hexdigest()
    _write_json(output / "model_metadata.json", metadata)
    clear_model_cache(output)
    if has_app_context() and persist_to_database:
        _persist_model_metadata(metadata, comparison, root_hashes)
    return {
        "model_version": model_version,
        "metrics": comparison,
        "explainability": explainability_report,
        "metadata": metadata,
    }


def _persist_model_metadata(
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    artifacts: dict[str, str],
) -> None:
    from app.extensions import db
    from app.models import ModelMetadata

    ModelMetadata.query.update({ModelMetadata.is_active: False})
    row = ModelMetadata.query.filter_by(
        model_version=metadata["model_version"]
    ).first()
    if row is None:
        row = ModelMetadata(
            model_version=metadata["model_version"],
            model_type="IsolationForest + RandomForestClassifier",
            training_data_hash=metadata["training_data_sha256"],
            metrics=metrics,
            artifact_manifest={
                "artifact_sha256": artifacts,
                "manifest_hmac_sha256": metadata["manifest_hmac_sha256"],
            },
            data_source="synthetic",
            is_active=True,
        )
        db.session.add(row)
    else:
        row.metrics = metrics
        row.artifact_manifest = {
            "artifact_sha256": artifacts,
            "manifest_hmac_sha256": metadata["manifest_hmac_sha256"],
        }
        row.is_active = True
    db.session.commit()


def load_models(model_directory: str | Path | None = None) -> ModelBundle:
    """Load only artifacts inside the trusted directory with a valid HMAC manifest."""
    root = (
        Path(model_directory).expanduser().resolve()
        if model_directory
        else _model_directory()
    )
    metadata_path = root / "model_metadata.json"
    if not metadata_path.is_file():
        raise ModelArtifactError("No signed model metadata is available.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactError("Model metadata is unreadable.") from exc
    signature = metadata.pop("manifest_hmac_sha256", None)
    expected_signature = hmac.new(
        _signing_key(), _canonical_json(metadata), hashlib.sha256
    ).hexdigest()
    if not isinstance(signature, str) or not hmac.compare_digest(
        signature, expected_signature
    ):
        raise ModelArtifactError("Model manifest signature verification failed.")
    metadata["manifest_hmac_sha256"] = signature

    release_relative = Path(metadata.get("release_directory", ""))
    if (
        release_relative.is_absolute()
        or ".." in release_relative.parts
        or len(release_relative.parts) != 2
        or release_relative.parts[0] != "versions"
    ):
        raise ModelArtifactError("Model release path is outside the trusted layout.")
    release_root = (root / release_relative).resolve()
    if root not in release_root.parents:
        raise ModelArtifactError("Model release path escapes the trusted directory.")
    for filename in ARTIFACT_NAMES:
        release_path = release_root / filename
        root_path = root / filename
        if not release_path.is_file() or not root_path.is_file():
            raise ModelArtifactError(f"Trusted model artifact is missing: {filename}")
        if _sha256_file(release_path) != metadata["release_artifact_sha256"].get(filename):
            raise ModelArtifactError(f"Versioned artifact hash mismatch: {filename}")
        if _sha256_file(root_path) != metadata["artifact_sha256"].get(filename):
            raise ModelArtifactError(f"Current artifact hash mismatch: {filename}")
    try:
        isolation = joblib.load(release_root / "isolation_forest.pkl")
        forest = joblib.load(release_root / "random_forest.pkl")
        preprocessor = joblib.load(release_root / "preprocessing_pipeline.pkl")
    except Exception as exc:
        raise ModelArtifactError("Trusted model artifacts could not be loaded.") from exc
    if not (
        isinstance(isolation, IsolationForest)
        and isinstance(forest, RandomForestClassifier)
        and isinstance(preprocessor, ColumnTransformer)
    ):
        raise ModelArtifactError("Model artifacts have unexpected estimator types.")
    return ModelBundle(isolation, forest, preprocessor, metadata)


def get_cached_models(
    model_directory: str | Path | None = None,
) -> ModelBundle:
    """Load and verify a release once per metadata version and signing key."""
    root = (
        Path(model_directory).expanduser().resolve()
        if model_directory
        else _model_directory()
    )
    metadata_path = root / "model_metadata.json"
    try:
        metadata_stat = metadata_path.stat()
        metadata_mtime = metadata_stat.st_mtime_ns
        metadata_size = metadata_stat.st_size
    except OSError:
        metadata_mtime = None
        metadata_size = None
    signing_key_fingerprint = hashlib.sha256(_signing_key()).hexdigest()
    cache_key = (
        str(root),
        metadata_mtime,
        metadata_size,
        signing_key_fingerprint,
    )

    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if isinstance(cached, ModelBundle):
            return cached
        if isinstance(cached, str):
            raise ModelArtifactError(cached)
        try:
            bundle = load_models(root)
        except ModelArtifactError as exc:
            _MODEL_CACHE[cache_key] = str(exc)
            raise

        for old_key in list(_MODEL_CACHE):
            if old_key[0] == str(root):
                del _MODEL_CACHE[old_key]
        _MODEL_CACHE[cache_key] = bundle
        while len(_MODEL_CACHE) > 32:
            del _MODEL_CACHE[next(iter(_MODEL_CACHE))]
        return bundle


def clear_model_cache(model_directory: str | Path | None = None) -> None:
    """Clear all cached bundles or just the configured model directory."""
    with _MODEL_CACHE_LOCK:
        if model_directory is None:
            _MODEL_CACHE.clear()
            return
        root = str(Path(model_directory).expanduser().resolve())
        for cache_key in list(_MODEL_CACHE):
            if cache_key[0] == root:
                del _MODEL_CACHE[cache_key]


def _pseudonym(user_id: int | None) -> str:
    if user_id is None:
        return "system"
    return hmac.new(
        _privacy_key(b"healthlock-ai-user-pseudonym-v1"),
        str(user_id).encode("ascii"),
        hashlib.sha256,
    ).hexdigest()


def _event_reference(event_id: int) -> str:
    return hmac.new(
        _privacy_key(b"healthlock-ai-event-reference-v1"),
        str(event_id).encode("ascii"),
        hashlib.sha256,
    ).hexdigest()


def _privacy_key(purpose: bytes) -> bytes:
    secret = str(
        current_app.config.get("AI_PSEUDONYM_KEY")
        or current_app.config["SECRET_KEY"]
    )
    return hmac.new(secret.encode("utf-8"), purpose, hashlib.sha256).digest()


def _utc_naive(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _location_category(address: str | None) -> str:
    if not address:
        return "unknown"
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return "unknown"
    return "internal" if parsed.is_private or parsed.is_loopback else "remote"


def _device_category(user_agent: str | None) -> str:
    if not user_agent:
        return "unknown"
    lowered = user_agent.lower()
    if any(token in lowered for token in ("ipad", "tablet", "kindle")):
        return "tablet"
    if any(token in lowered for token in ("mobile", "iphone", "android")):
        return "mobile"
    if any(token in lowered for token in ("windows", "macintosh", "linux")):
        return "desktop"
    return "unknown"


def _event_metadata(
    event: Any, access_duration_ms: float | None = None
) -> tuple[dict[str, Any], str, str]:
    from app.models import AuditLog, User

    event_time = _utc_naive(event.timestamp or datetime.now(timezone.utc))
    role = event.user.role.lower() if event.user else "unknown"
    doctor = event.user.doctor if event.user and event.user.doctor else None
    department = doctor.department.lower() if doctor else (
        "operations" if role == "admin" else role
    )
    action = str(event.action or "unknown").upper()
    prior_start = event_time - timedelta(hours=1)
    failed_start = event_time - timedelta(hours=24)
    recent_start = event_time - timedelta(minutes=10)
    is_record_access = action in ACCESS_ACTIONS and event.resource_type == "MedicalRecord"
    recent_record_condition = and_(
        AuditLog.resource_type == "MedicalRecord",
        AuditLog.timestamp >= recent_start,
        AuditLog.action.in_(ACCESS_ACTIONS),
    )
    same_record_condition = (
        and_(
            recent_record_condition,
            AuditLog.resource_id == event.resource_id,
        )
        if event.resource_id is not None
        else False
    )
    history = None
    if event.user_id:
        history = AuditLog.query.with_entities(
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                AuditLog.timestamp >= prior_start,
                                AuditLog.action.in_(RELEVANT_ACTIONS),
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("prior_events"),
            func.coalesce(
                func.sum(case((AuditLog.action == "LOGIN_FAILED", 1), else_=0)),
                0,
            ).label("prior_failures"),
            func.coalesce(
                func.sum(case((recent_record_condition, 1), else_=0)),
                0,
            ).label("recent_record_accesses"),
            func.count(
                func.distinct(
                    case(
                        (
                            and_(
                                recent_record_condition,
                                AuditLog.resource_id.isnot(None),
                            ),
                            AuditLog.resource_id,
                        ),
                        else_=None,
                    )
                )
            ).label("unique_record_count"),
            func.coalesce(
                func.max(case((same_record_condition, 1), else_=0)),
                0,
            ).label("current_record_seen"),
            func.coalesce(
                func.sum(
                    case(
                        (
                            and_(
                                AuditLog.resource_type == "MedicalRecord",
                                AuditLog.timestamp >= failed_start,
                                AuditLog.action.in_(
                                    ("MEDICAL_RECORD_DOWNLOAD", "BULK_DOWNLOAD")
                                ),
                            ),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ).label("prior_downloads"),
            func.avg(
                case(
                    (
                        and_(
                            AuditLog.resource_type == "MedicalRecord",
                            AuditLog.action.in_(ACCESS_ACTIONS),
                            AuditLog.duration_ms.isnot(None),
                        ),
                        AuditLog.duration_ms,
                    ),
                    else_=None,
                )
            ).label("average_access_duration"),
        ).filter(
            AuditLog.user_id == event.user_id,
            AuditLog.timestamp >= failed_start,
            AuditLog.timestamp < event_time,
        ).one()
    prior_events = int(history.prior_events) if history else 0
    prior_failures = int(history.prior_failures) if history else 0
    recent_record_accesses = (
        int(history.recent_record_accesses)
        if history and is_record_access
        else 0
    )
    unique_record_count = (
        int(history.unique_record_count)
        if history and is_record_access
        else 0
    )
    if (
        is_record_access
        and event.resource_id is not None
        and (not history or not history.current_record_seen)
    ):
        unique_record_count += 1
    if is_record_access:
        recent_record_accesses += 1
    role_access_frequency = 0
    if event.user_id and role != "unknown":
        role_access_frequency = AuditLog.query.join(
            User, AuditLog.user_id == User.id
        ).filter(
            User.role == role.upper(),
            AuditLog.timestamp >= event_time - timedelta(hours=1),
            AuditLog.timestamp < event_time,
            AuditLog.action.in_(ACCESS_ACTIONS),
            AuditLog.resource_type == "MedicalRecord",
        ).count()
    prior_downloads = int(history.prior_downloads) if history else 0
    average_access_duration = (
        float(history.average_access_duration)
        if history and history.average_access_duration is not None
        else 0.0
    )
    authorized = not (
        action in {
            "UNAUTHORIZED_ACCESS_ATTEMPT",
            "UNAUTHORIZED_DECRYPTION_ATTEMPT",
            "ACCESS_DENIED",
        }
    )
    if action.startswith("LOGIN_"):
        access_context = "authentication"
    elif not authorized:
        access_context = "unauthorized"
    elif role == "patient":
        access_context = "self"
    elif role == "doctor":
        access_context = "assigned"
    else:
        access_context = "administrative"
    metadata = {
        "timestamp": event_time.replace(tzinfo=timezone.utc).isoformat(),
        "action_type": action,
        "access_context": access_context,
        "user_role": role,
        "department": department,
        "patient_record_count": recent_record_accesses,
        "unique_record_count": unique_record_count,
        "role_access_frequency": role_access_frequency,
        "failed_login_attempts": prior_failures + int(action == "LOGIN_FAILED"),
        "access_duration": max(
            0.0,
            float(
                access_duration_ms
                if access_duration_ms is not None
                else getattr(event, "duration_ms", 0.0) or 0.0
            ),
        ),
        "average_access_duration": max(0.0, average_access_duration),
        "is_authorized": int(authorized),
        "access_location_category": _location_category(event.ip_address),
        "device_category": _device_category(event.user_agent),
        "previous_access_frequency": prior_events,
        "previous_download_frequency": prior_downloads,
        "unusual_access_time": int(
            event_time.hour < 6 or event_time.hour >= 20 or event_time.weekday() >= 5
        ),
    }
    return metadata, role, action


def analyze_audit_event(
    event: Any, access_duration_ms: float | None = None
) -> dict[str, Any]:
    """Analyze an audit row using access metadata only; never reads record contents."""
    audit_log_id = getattr(event, "id", None)
    if event.action not in RELEVANT_ACTIONS or audit_log_id is None:
        return {
            "status": "SKIPPED",
            "audit_log_id": audit_log_id,
            "reason": "irrelevant_or_uncommitted_event",
        }
    from app.extensions import db
    from app.models import AIAnalysisLog

    event_reference = _event_reference(audit_log_id)
    existing = AIAnalysisLog.query.filter_by(event_id=event_reference).first()
    if existing is not None:
        return {
            "status": "DUPLICATE",
            "audit_log_id": audit_log_id,
            "analysis_log_id": existing.id,
        }
    metadata, role, action = _event_metadata(event, access_duration_ms)
    engineered = engineer_access_features(pd.DataFrame([metadata]))
    feature_row = model_feature_frame(engineered)
    model_bundle = None
    model_unavailable = False
    try:
        model_bundle = get_cached_models()
    except ModelArtifactError:
        model_unavailable = True
        current_app.logger.warning(
            "AI model unavailable for audit event %s; anomaly status is unknown.",
            audit_log_id,
        )

    anomaly_score: float | None = None
    top_features: list[dict[str, Any]] = []
    analysis_status = "MODEL_UNAVAILABLE" if model_unavailable else "MODEL"
    anomaly_prediction = False
    model_version = "unavailable"
    if model_bundle:
        transformed = model_bundle.preprocessing_pipeline.transform(feature_row)
        if_predictions, if_scores = predict_isolation_forest(
            model_bundle.isolation_forest, transformed
        )
        rf_predictions, _ = predict_random_forest(
            model_bundle.random_forest, transformed
        )
        anomaly_prediction = bool(if_predictions[0] or rf_predictions[0])
        anomaly_score = float(if_scores[0])
        top_features = local_feature_explanations(
            model_bundle.random_forest,
            transformed,
            model_bundle.metadata.get("transformed_feature_names", []),
        )
        analysis_status = "MODEL"
        model_version = str(model_bundle.metadata["model_version"])

    anomaly_result = {
        "is_anomaly": anomaly_prediction if model_bundle else None,
        "anomaly_score": anomaly_score,
        "model_version": model_version,
    }
    risk = calculate_risk_score(
        feature_row.iloc[0].to_dict(),
        anomaly_result,
        thresholds=current_app.config.get("AI_RISK_SCORE_THRESHOLDS"),
        weights=current_app.config.get("AI_RISK_SCORE_WEIGHTS"),
        anomaly_score_scale=current_app.config.get(
            "AI_RISK_ANOMALY_SCORE_SCALE", 0.2
        ),
    )
    if not top_features:
        top_features = [
            {
                "feature": item["feature"],
                "contribution": round(
                    float(item["contribution_points"]) / 100.0, 6
                ),
                "source": "risk-score indicator",
                "direction": "increased",
            }
            for item in risk["contributing_indicators"]
        ][:5]
    if model_bundle:
        prediction = "ANOMALOUS" if anomaly_prediction else "NORMAL"
    else:
        prediction = "MODEL_UNAVAILABLE"
    reason_parts = [
        item["message"]
        for item in generate_explanations(feature_row.iloc[0].to_dict(), anomaly_result)
    ]
    if model_unavailable:
        reason_parts.insert(
            0,
            "Anomaly status is unknown because the signed model is unavailable; "
            "this event was not classified as normal.",
        )
    explanation = " ".join(reason_parts) or "No elevated metadata risk signals were found."
    pseudonym = _pseudonym(event.user_id)
    analysis = AIAnalysisLog(
        audit_log_id=audit_log_id,
        event_id=event_reference,
        pseudonymous_user_ref=pseudonym,
        user_role=role.upper(),
        action_type=action,
        anomaly_score=anomaly_score,
        risk_score=risk["risk_score"],
        prediction=prediction,
        risk_level=risk["risk_level"],
        explanation=explanation[:4000],
        top_features=top_features,
        model_version=model_version,
        analysis_status=analysis_status,
        analysis_timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
    )
    db.session.add(analysis)
    try:
        db.session.flush()
        alert = create_security_alert(analysis, risk)
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        existing = AIAnalysisLog.query.filter_by(event_id=event_reference).first()
        if existing is None:
            raise
        return {
            "status": "DUPLICATE",
            "audit_log_id": audit_log_id,
            "analysis_log_id": existing.id,
        }

    return {
        "status": "MODEL_UNAVAILABLE" if model_unavailable else "ANALYZED",
        "audit_log_id": audit_log_id,
        "analysis_log_id": analysis.id,
        "alert_id": alert.id if alert else None,
        "prediction": prediction,
        "anomaly_score": anomaly_score,
        "is_anomaly": anomaly_prediction if model_bundle else None,
        "risk_score": risk["risk_score"],
        "risk_level": risk["risk_level"],
        "model_version": model_version,
        "contributing_indicators": risk["contributing_indicators"],
    }

