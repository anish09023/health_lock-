"""Configurable security prioritization scores (not probabilities or proof)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from app.ai_engine.explainability import generate_explanations


DEFAULT_SCORE_THRESHOLDS = {
    "medium": 25.0,
    "high": 50.0,
    "critical": 75.0,
}
DEFAULT_SCORE_WEIGHTS = {
    "model_anomaly": 30.0,
    "failed_login": 20.0,
    "unauthorized": 25.0,
    "access_volume": 15.0,
    "unusual_hour": 5.0,
    "access_frequency": 5.0,
}


def _event_mapping(event: Any) -> dict[str, Any]:
    if hasattr(event, "to_dict"):
        event = event.to_dict()
    if not isinstance(event, Mapping):
        raise ValueError("event must be a mapping of metadata features.")
    return dict(event)


def _finite_number(
    event: Mapping[str, Any],
    names: tuple[str, ...],
    *,
    allow_negative: bool = False,
) -> float:
    value: Any = None
    for name in names:
        if name in event and event[name] is not None:
            value = event[name]
            break
    if value is None:
        return 0.0
    missing = pd_isna_scalar(value)
    if missing:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{names[0]} must be a finite number.") from exc
    if not math.isfinite(number) or (number < 0 and not allow_negative):
        qualifier = "finite" if allow_negative else "finite non-negative"
        raise ValueError(f"{names[0]} must be a {qualifier} number.")
    return number


def pd_isna_scalar(value: Any) -> bool:
    """Recognize scalar missing values without accepting array-shaped inputs."""
    try:
        missing = np.asarray(value)
        if missing.ndim != 0:
            raise ValueError("Risk indicators must be scalar values.")
        return bool(np.isnan(missing.astype("float64")))
    except (TypeError, ValueError):
        if value is None:
            return True
        if isinstance(value, str):
            return False
        if isinstance(value, (bool, np.bool_)):
            return False
        try:
            missing = np.asarray(value != value)
            return bool(missing) if missing.ndim == 0 else False
        except (TypeError, ValueError):
            return False


def _flag(event: Mapping[str, Any], names: tuple[str, ...]) -> bool:
    value: Any = None
    for name in names:
        if name in event and event[name] is not None:
            value = event[name]
            break
    if value is None or pd_isna_scalar(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{names[0]} must be a finite flag.")
        return float(value) != 0.0
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes", "1", "denied", "unauthorized"}:
        return True
    if normalized in {"false", "no", "0", "authorized", ""}:
        return False
    raise ValueError(f"{names[0]} must be a boolean-like value.")


def _anomaly_flag(anomaly_result: Mapping[str, Any]) -> bool:
    if "is_anomaly" in anomaly_result:
        return _flag(anomaly_result, ("is_anomaly",))
    label = anomaly_result.get("prediction_label")
    if isinstance(label, str):
        return label.strip().upper() in {"ANOMALY", "ANOMALOUS"}
    prediction = anomaly_result.get("prediction")
    return isinstance(prediction, (int, np.integer)) and int(prediction) == -1


def _normalize_thresholds(
    thresholds: Mapping[str, float] | None,
) -> dict[str, float]:
    if thresholds is not None and not isinstance(thresholds, Mapping):
        raise ValueError("Risk thresholds must be a mapping.")
    if thresholds and set(thresholds) - set(DEFAULT_SCORE_THRESHOLDS):
        raise ValueError("Risk thresholds contain unknown levels.")
    try:
        result = {
            name: float(value)
            for name, value in {
                **DEFAULT_SCORE_THRESHOLDS,
                **(thresholds or {}),
            }.items()
        }
    except (TypeError, ValueError) as exc:
        raise ValueError("Risk thresholds must be numeric.") from exc
    if not (
        0 <= result["medium"] < result["high"] < result["critical"] <= 100
    ):
        raise ValueError(
            "Risk thresholds must be ordered within the interval [0, 100]."
        )
    return result


def _normalize_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    if weights is not None and not isinstance(weights, Mapping):
        raise ValueError("Risk weights must be a mapping.")
    selected = {**DEFAULT_SCORE_WEIGHTS, **(weights or {})}
    if set(selected) != set(DEFAULT_SCORE_WEIGHTS):
        raise ValueError("Risk weights contain unknown indicators.")
    try:
        result = {name: float(value) for name, value in selected.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError("Risk weights must be numeric.") from exc
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in result.values()):
        raise ValueError("Risk weights must be finite and non-negative.")
    if sum(float(value) for value in result.values()) <= 0:
        raise ValueError("At least one risk weight must be positive.")
    return {name: float(value) for name, value in result.items()}


def calculate_risk_score(
    event: Any,
    anomaly_result: Mapping[str, Any] | None,
    weights: Mapping[str, float] | None = None,
    thresholds: Mapping[str, float] | None = None,
    anomaly_score_scale: float = 0.2,
) -> dict[str, Any]:
    """Return a 0–100 human-review priority score, never a fraud probability.

    Record volume and downloads share one max-normalized signal, as do current
    and historical access frequency, to avoid double-counting correlated values.
    """
    metadata = _event_mapping(event)
    if anomaly_result is not None and not isinstance(anomaly_result, Mapping):
        raise ValueError("anomaly_result must be a mapping.")
    model_result = dict(anomaly_result or {})
    selected_weights = _normalize_weights(weights)
    selected_thresholds = _normalize_thresholds(thresholds)
    try:
        selected_anomaly_scale = float(anomaly_score_scale)
    except (TypeError, ValueError) as exc:
        raise ValueError("Anomaly score scale must be a positive finite number.") from exc
    if not math.isfinite(selected_anomaly_scale) or selected_anomaly_scale <= 0:
        raise ValueError("Anomaly score scale must be a positive finite number.")
    anomaly_score = _finite_number(
        model_result, ("anomaly_score",), allow_negative=True
    )
    model_score_present = (
        "anomaly_score" in model_result
        and model_result["anomaly_score"] is not None
        and not pd_isna_scalar(model_result["anomaly_score"])
    )
    model_flag = _anomaly_flag(model_result)
    model_signal = (
        min(max(anomaly_score, 0.0) / selected_anomaly_scale, 1.0)
        if model_score_present
        else 0.0
    )
    if model_flag:
        model_signal = max(model_signal, 1.0)

    failed_logins = _finite_number(
        metadata, ("failed_login_attempts", "failed_login_count")
    )
    record_count = _finite_number(
        metadata, ("records_accessed", "patient_record_count", "record_access_count")
    )
    download_count = _finite_number(
        metadata, ("downloads_count", "download_frequency", "previous_download_frequency")
    )
    access_frequency = _finite_number(
        metadata, ("access_frequency", "previous_access_frequency")
    )
    unauthorized_attempts = _finite_number(
        metadata, ("unauthorized_access_attempts",)
    )
    status = str(metadata.get("authorization_status", "")).strip().upper()
    unauthorized = (
        status in {"DENIED", "UNAUTHORIZED"}
        or unauthorized_attempts > 0
        or _flag(
            metadata,
            ("unauthorized_access_indicator", "is_unauthorized"),
        )
        or (
            "is_authorized" in metadata
            and metadata["is_authorized"] is not None
            and not pd_isna_scalar(metadata["is_authorized"])
            and not _flag(metadata, ("is_authorized",))
        )
    )
    unusual_hour = _flag(
        metadata, ("is_unusual_hour", "unusual_access_time")
    )

    signals = {
        "model_anomaly": model_signal,
        "failed_login": min(failed_logins / 5.0, 1.0),
        "unauthorized": 1.0 if unauthorized else 0.0,
        "access_volume": max(
            min(record_count / 20.0, 1.0),
            min(download_count / 10.0, 1.0),
        ),
        "unusual_hour": 1.0 if unusual_hour else 0.0,
        "access_frequency": min(access_frequency / 20.0, 1.0),
    }
    total_weight = sum(selected_weights.values())
    score = 100.0 * sum(
        signals[name] * selected_weights[name] for name in signals
    ) / total_weight
    if unauthorized:
        score = max(score, selected_thresholds["critical"])
    score = min(100.0, max(0.0, score))

    if score >= selected_thresholds["critical"]:
        risk_level = "CRITICAL"
    elif score >= selected_thresholds["high"]:
        risk_level = "HIGH"
    elif score >= selected_thresholds["medium"]:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    explanations = generate_explanations(metadata, model_result)
    explanation_by_feature = {
        item["feature"]: item["message"] for item in explanations
    }
    feature_names = {
        "model_anomaly": "isolation_forest_prediction",
        "failed_login": "failed_login_attempts",
        "unauthorized": "authorization_status",
        "access_volume": "records_accessed/downloads_count",
        "unusual_hour": "is_unusual_hour",
        "access_frequency": "previous_access_frequency",
    }
    generic_explanations = {
        "model_anomaly": "Relative Isolation Forest score contributes to prioritization.",
        "failed_login": "Failed-login count contributes to prioritization.",
        "unauthorized": "Authorization status contributes to prioritization.",
        "access_volume": "Combined record/download volume contributes to prioritization.",
        "unusual_hour": "Access-time indicator contributes to prioritization.",
        "access_frequency": "Historical access-frequency value contributes to prioritization.",
    }
    contributors = []
    for name, strength in sorted(
        signals.items(),
        key=lambda item: item[1] * selected_weights[item[0]],
        reverse=True,
    ):
        contribution = (
            strength * selected_weights[name] / total_weight * 100.0
        )
        if contribution <= 0:
            continue
        feature = feature_names[name]
        contributors.append(
            {
                "indicator": name,
                "feature": feature,
                "normalized_value": round(float(strength), 4),
                "contribution_points": round(float(contribution), 2),
                "explanation": explanation_by_feature.get(
                    feature, generic_explanations[name]
                ),
            }
        )

    return {
        "risk_score": round(float(score), 2),
        "risk_level": risk_level,
        "is_anomaly": model_flag,
        "model_version": str(model_result.get("model_version") or "unknown"),
        "contributing_indicators": contributors,
        "explanations": explanations,
        "signal_breakdown": {
            name: round(float(value), 4) for name, value in signals.items()
        },
        "score_interpretation": (
            "Human-review priority score, not a probability of fraud or proof "
            "of malicious intent."
        ),
        "thresholds": selected_thresholds,
        "anomaly_score_scale": selected_anomaly_scale,
    }

DEFAULT_THRESHOLDS = {
    "medium": 0.25,
    "high": 0.50,
    "critical": 0.75,
}
DEFAULT_WEIGHTS = {
    "anomaly": 0.30,
    "failed_login": 0.15,
    "unusual_hours": 0.10,
    "bulk_access": 0.15,
    "unauthorized": 0.25,
    "frequency": 0.05,
}


def _anomaly_signal(raw_score: float | None) -> float:
    if raw_score is None:
        return 0.0
    bounded = max(-20.0, min(20.0, float(raw_score) * 8.0))
    return 1.0 / (1.0 + math.exp(-bounded))


def _risk_level(
    score: float, thresholds: dict[str, float], is_authorized: bool
) -> str:
    if not is_authorized:
        return "CRITICAL"
    if score >= thresholds["critical"]:
        return "CRITICAL"
    if score >= thresholds["high"]:
        return "HIGH"
    if score >= thresholds["medium"]:
        return "MEDIUM"
    return "LOW"


def score_access_event(
    features: dict[str, Any],
    anomaly_score: float | None,
    thresholds: dict[str, float] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Combine anomaly, authentication, time, volume, authorization, and frequency.

    The weighted score is a prioritization signal. Unauthorized access is assigned
    CRITICAL by policy regardless of the statistical model output.
    """
    selected_thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if not (
        0.0 <= selected_thresholds["medium"]
        < selected_thresholds["high"]
        < selected_thresholds["critical"]
        <= 1.0
    ):
        raise ValueError("Risk thresholds must be ordered within the interval [0, 1].")
    selected_weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    if any(value < 0 for value in selected_weights.values()):
        raise ValueError("Risk weights must be non-negative.")
    if not any(selected_weights.get(name, 0) > 0 for name in DEFAULT_WEIGHTS):
        raise ValueError("At least one risk weight must be positive.")

    count = max(0.0, float(features.get("patient_record_count", 0) or 0))
    failed = max(0.0, float(features.get("failed_login_attempts", 0) or 0))
    frequency = max(
        0.0, float(features.get("previous_access_frequency", 0) or 0)
    )
    authorized = bool(int(features.get("is_authorized", 1) or 0))
    signals = {
        "anomaly": _anomaly_signal(anomaly_score),
        "failed_login": min(failed / 5.0, 1.0),
        "unusual_hours": float(bool(features.get("unusual_access_time", 0))),
        "bulk_access": min(max(count - 3.0, 0.0) / 20.0, 1.0),
        "unauthorized": float(not authorized),
        "frequency": min(math.log1p(frequency) / math.log1p(100.0), 1.0),
    }
    score = min(
        1.0,
        sum(signals[name] * selected_weights[name] for name in signals),
    )
    level = _risk_level(score, selected_thresholds, authorized)
    explanations = explain_risk_signals(signals)
    return {
        "risk_score": round(score, 6),
        "risk_level": level,
        "signals": signals,
        "explanation": explanations,
        "thresholds": selected_thresholds,
    }


def explain_risk_signals(signals: dict[str, float]) -> list[str]:
    """Produce user-safe explanations from coarse metadata signals only."""
    messages = {
        "anomaly": "The event differs from learned synthetic access patterns.",
        "failed_login": "Several recent login failures were associated with this event.",
        "unusual_hours": "The event occurred outside the configured normal access hours.",
        "bulk_access": "The event involved an unusually large number of records.",
        "unauthorized": "The access attempt was not authorized.",
        "frequency": "Access frequency was higher than the historical baseline.",
    }
    return [
        messages[name]
        for name, strength in sorted(
            signals.items(), key=lambda item: item[1], reverse=True
        )
        if strength > (0.5 if name == "anomaly" else 0.0)
    ]
