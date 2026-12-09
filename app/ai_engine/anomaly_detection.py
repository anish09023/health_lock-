"""Isolation Forest and supervised classifier helpers for access metadata."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier


def train_isolation_forest(
    normal_training_matrix: Any,
    contamination: float = 0.08,
    random_state: int = 42,
    n_estimators: int = 200,
) -> IsolationForest:
    """Fit Isolation Forest on normal training behavior only."""
    if not 0.0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")
    if normal_training_matrix.shape[0] < 2:
        raise ValueError("At least two normal training examples are required.")
    if n_estimators < 1:
        raise ValueError("n_estimators must be at least one.")
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(normal_training_matrix)
    return model


def predict_isolation_forest(
    model: IsolationForest, feature_matrix: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Return labels (1 anomalous/0 normal) and relative scores (higher is stranger).

    Labels here retain the existing app convention: 1 anomalous, 0 normal.
    Scores are negated decision_function values, so higher is stranger. Neither
    score nor label is a fraud probability or a claim of malicious intent.
    """
    predictions, scores = predict_isolation_forest_native(model, feature_matrix)
    labels = (predictions == -1).astype("int8")
    return labels, scores


def predict_isolation_forest_native(
    model: IsolationForest, feature_matrix: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Return sklearn labels (1 normal, -1 anomaly) and higher-is-stranger scores."""
    predictions = model.predict(feature_matrix).astype("int8")
    anomaly_scores = -model.decision_function(feature_matrix)
    return predictions, anomaly_scores


def train_random_forest(
    training_matrix: Any,
    labels: np.ndarray,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Fit a class-balanced Random Forest on labeled synthetic training events."""
    if len(np.unique(labels)) < 2:
        raise ValueError("Supervised training requires both normal and anomalous labels.")
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    model.fit(training_matrix, labels)
    return model


def predict_random_forest(
    model: RandomForestClassifier, feature_matrix: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictions and positive-class model scores, not real-world probabilities."""
    predictions = model.predict(feature_matrix).astype("int8")
    class_indices = np.flatnonzero(model.classes_ == 1)
    if not len(class_indices):
        raise ValueError("The classifier has no anomalous class.")
    scores = model.predict_proba(feature_matrix)[:, int(class_indices[0])]
    return predictions, scores
