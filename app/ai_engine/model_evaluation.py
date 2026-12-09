"""Metrics for transparent, synthetic-only anomaly model comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(
    truth: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Calculate classification metrics, including false-positive rate."""
    truth = np.asarray(truth, dtype="int8")
    predictions = np.asarray(predictions, dtype="int8")
    scores = np.asarray(scores, dtype="float64")
    matrix = confusion_matrix(truth, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )
    has_both_classes = len(np.unique(truth)) == 2
    has_positive = bool(np.any(truth == 1))
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "false_positive_rate": float(false_positive_rate),
        "roc_auc": (
            float(roc_auc_score(truth, scores)) if has_both_classes else None
        ),
        "precision_recall_auc": (
            float(average_precision_score(truth, scores)) if has_positive else None
        ),
        "evaluation_scope": "synthetic held-out user groups; not clinical performance",
    }


def isolation_predictions_to_dataset_labels(
    predictions: np.ndarray,
) -> np.ndarray:
    """Map sklearn's 1=normal/-1=anomaly labels to dataset 0/1 anomaly labels."""
    native = np.asarray(predictions)
    if native.ndim != 1:
        raise ValueError("Isolation Forest predictions must be a one-dimensional array.")
    if not np.isin(native, [-1, 1]).all():
        raise ValueError("Isolation Forest predictions must contain only -1 or 1.")
    return (native == -1).astype("int8")


def evaluate_isolation_forest(
    truth: np.ndarray,
    native_predictions: np.ndarray,
    anomaly_scores: np.ndarray,
) -> dict[str, Any]:
    """Evaluate native Isolation Forest predictions against synthetic 0/1 labels."""
    truth = np.asarray(truth)
    if truth.ndim != 1:
        raise ValueError("Synthetic anomaly labels must be one-dimensional.")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("Synthetic anomaly labels must contain only 0 or 1.")
    truth = truth.astype("int8")
    labels = isolation_predictions_to_dataset_labels(native_predictions)
    if len(truth) != len(labels):
        raise ValueError("Truth and prediction arrays must have matching lengths.")
    scores = np.asarray(anomaly_scores, dtype="float64")
    if scores.ndim != 1 or len(scores) != len(truth) or not np.isfinite(scores).all():
        raise ValueError("Anomaly scores must be finite and match truth rows.")
    metrics = evaluate_predictions(truth, labels, scores)
    metrics["prediction_convention"] = "sklearn: 1=normal, -1=anomaly"
    metrics["dataset_label_convention"] = "0=normal, 1=suspicious"
    metrics["score_interpretation"] = (
        "negated decision_function; higher scores are more anomalous, not "
        "fraud probabilities"
    )
    metrics["evaluation_scope"] = (
        "synthetic held-out user groups only; not real-world performance"
    )
    return metrics


def compare_model_metrics(
    isolation_metrics: dict[str, Any], supervised_metrics: dict[str, Any]
) -> dict[str, Any]:
    """Return a named comparison report without ranking synthetic metrics as truth."""
    return {
        "isolation_forest": isolation_metrics,
        "random_forest": supervised_metrics,
        "caution": (
            "Synthetic labels and generated behavior are experimental; these metrics "
            "do not establish real-world fraud or clinical security performance."
        ),
    }
