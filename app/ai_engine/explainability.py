"""Optional SHAP explanations with deterministic model/rule fallbacks."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier


logger = logging.getLogger(__name__)

def _value(event: Mapping[str, Any], names: tuple[str, ...], default: Any = 0) -> Any:
    for name in names:
        if name in event and event[name] is not None:
            return event[name]
    return default


def _number(event: Mapping[str, Any], names: tuple[str, ...]) -> float:
    value = _value(event, names)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _is_model_anomaly(anomaly_result: Mapping[str, Any] | None) -> bool:
    if not anomaly_result:
        return False
    if "is_anomaly" in anomaly_result:
        value = anomaly_result["is_anomaly"]
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float, np.integer, np.floating)):
            return math.isfinite(float(value)) and float(value) != 0
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "anomaly", "anomalous"}
        return False
    label = anomaly_result.get("prediction_label")
    if isinstance(label, str):
        return label.strip().upper() in {"ANOMALY", "ANOMALOUS"}
    prediction = anomaly_result.get("prediction")
    return isinstance(prediction, (int, np.integer)) and int(prediction) == -1


def generate_explanations(
    event: Mapping[str, Any],
    anomaly_result: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Explain metadata risk indicators without asserting malicious intent."""
    explanations: list[dict[str, str]] = []
    records = _number(event, ("records_accessed", "patient_record_count"))
    downloads = _number(
        event, ("downloads_count", "download_frequency", "previous_download_frequency")
    )
    failures = _number(event, ("failed_login_attempts",))
    frequency = _number(
        event, ("previous_access_frequency", "access_frequency")
    )
    authorization_status = str(
        _value(event, ("authorization_status",), "")
    ).strip().upper()
    unauthorized = (
        authorization_status in {"DENIED", "UNAUTHORIZED"}
        or _number(event, ("unauthorized_access_attempts",)) > 0
        or _number(event, ("unauthorized_access_indicator",)) > 0
        or str(_value(event, ("is_authorized",), "1")).strip().lower()
        in {"0", "false", "no"}
    )
    unusual = str(
        _value(event, ("is_unusual_hour", "unusual_access_time"), "0")
    ).strip().lower() in {"1", "true", "yes"}

    if records >= 10:
        explanations.append(
            {
                "feature": "records_accessed",
                "rule": "records_accessed >= 10",
                "message": f"Unusually high number of records accessed ({records:g}).",
            }
        )
    if downloads >= 5:
        explanations.append(
            {
                "feature": "downloads_count",
                "rule": "downloads_count >= 5",
                "message": f"Unusually frequent downloads ({downloads:g}).",
            }
        )
    if failures >= 3:
        explanations.append(
            {
                "feature": "failed_login_attempts",
                "rule": "failed_login_attempts >= 3",
                "message": f"Multiple failed login attempts ({failures:g}).",
            }
        )
    if unauthorized:
        explanations.append(
            {
                "feature": "authorization_status",
                "rule": "authorization_status indicates denied access",
                "message": "Unauthorized record access attempt was denied.",
            }
        )
    if unusual:
        explanations.append(
            {
                "feature": "is_unusual_hour",
                "rule": "is_unusual_hour == 1",
                "message": "Access occurred outside configured working hours.",
            }
        )
    if frequency >= 10:
        explanations.append(
            {
                "feature": "previous_access_frequency",
                "rule": "previous_access_frequency >= 10",
                "message": (
                    "Access frequency deviates from the configured historical "
                    f"baseline ({frequency:g} recent accesses)."
                ),
            }
        )
    if _is_model_anomaly(anomaly_result):
        score = anomaly_result.get("anomaly_score")
        try:
            numeric_score = float(score)
            score_description = (
                f" (relative anomaly score {numeric_score:.4f})"
                if math.isfinite(numeric_score)
                else ""
            )
        except (TypeError, ValueError):
            score_description = ""
        explanations.append(
            {
                "feature": "isolation_forest_prediction",
                "rule": "Isolation Forest prediction == -1",
                "message": (
                    "Isolation Forest flagged the combined access metadata pattern"
                    f"{score_description}; review is warranted, not a finding of intent."
                ),
            }
        )
    if not explanations:
        explanations.append(
            {
                "feature": "metadata_pattern",
                "rule": "no_configured_explanation_rule_triggered",
                "message": (
                    "No configured high-signal rule was triggered; this does not "
                    "prove the activity is benign."
                ),
            }
        )
    return explanations


def _shap_values(model: RandomForestClassifier, matrix: Any) -> np.ndarray:
    import shap

    explanation = shap.TreeExplainer(model)(matrix)
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        class_positions = np.flatnonzero(model.classes_ == 1)
        class_position = int(class_positions[0]) if len(class_positions) else -1
        values = values[:, :, class_position]
    if values.ndim != 2:
        raise ValueError("SHAP returned an unsupported explanation shape.")
    return values


def global_feature_explanations(
    model: RandomForestClassifier,
    matrix: Any,
    names: list[str],
    random_state: int,
) -> tuple[list[dict[str, Any]], str]:
    """Rank global features using SHAP or Random Forest importance."""
    if matrix.shape[0] == 0:
        return [], "unavailable"
    sample_count = min(100, matrix.shape[0])
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(matrix.shape[0], size=sample_count, replace=False))
    sample = matrix[indices]
    try:
        values = _shap_values(model, sample)
        importance = np.mean(np.abs(values), axis=0)
        method = "SHAP mean absolute contribution on held-out synthetic sample"
    except Exception as exc:
        logger.warning("SHAP global explanation unavailable: %s", exc)
        importance = np.asarray(model.feature_importances_, dtype="float64")
        method = "Random Forest global impurity importance fallback"
    ranked = sorted(
        zip(names, importance.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )[:20]
    return [
        {"feature": name, "importance": float(value)} for name, value in ranked
    ], method


def local_feature_explanations(
    model: RandomForestClassifier,
    matrix: Any,
    names: list[str],
) -> list[dict[str, Any]]:
    """Explain one event with SHAP or a clearly labeled importance approximation."""
    try:
        contributions = _shap_values(model, matrix)[0]
        source = "SHAP"
    except Exception as exc:
        logger.warning("SHAP local explanation unavailable: %s", exc)
        row = matrix.toarray()[0] if hasattr(matrix, "toarray") else matrix[0]
        contributions = (
            np.asarray(model.feature_importances_, dtype="float64")
            * np.asarray(row, dtype="float64")
        )
        source = "global-importance approximation"
    ranked = np.argsort(np.abs(contributions))[::-1][:5]
    return [
        {
            "feature": str(names[index]) if index < len(names) else f"feature_{index}",
            "contribution": round(float(contributions[index]), 6),
            "source": source,
            "direction": "increased" if contributions[index] > 0 else "decreased",
        }
        for index in ranked
        if abs(float(contributions[index])) > 0
    ]
