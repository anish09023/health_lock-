"""Leakage-aware cleaning, splitting, and fitted preprocessing pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ai_engine.feature_engineering import (
    ACCESS_LOG_CATEGORICAL_FEATURES,
    ACCESS_LOG_FEATURE_COLUMNS,
    ACCESS_LOG_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
)


TARGET_COLUMN = "anomaly_label"
GROUP_COLUMN = "user_id"


def clean_access_data(events: pd.DataFrame) -> pd.DataFrame:
    """Normalize required metadata and labels without removing anomaly outliers."""
    if events.empty:
        raise ValueError("The access-event dataset is empty.")
    if TARGET_COLUMN not in events:
        raise ValueError(f"Dataset must contain {TARGET_COLUMN!r}.")
    frame = events.drop_duplicates().copy().reset_index(drop=True)
    if "timestamp" in frame:
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True, errors="coerce"
        )
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("anomaly_label must contain only binary 0/1 values.")
    frame[TARGET_COLUMN] = labels.astype("int8")

    for column in CATEGORICAL_FEATURES:
        if column in frame:
            frame[column] = frame[column].fillna("unknown").astype(str)
    for column in set(NUMERIC_FEATURES).intersection(frame.columns):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def outlier_analysis(
    frame: pd.DataFrame, numeric_columns: list[str] | None = None
) -> dict[str, dict[str, float | int]]:
    """Report IQR outlier counts; retain outliers because they signal anomalies."""
    columns = numeric_columns or [
        column for column in NUMERIC_FEATURES if column in frame.columns
    ]
    report: dict[str, dict[str, float | int]] = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            report[column] = {"outlier_count": 0, "lower_bound": 0.0, "upper_bound": 0.0}
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        spread = float(q3 - q1)
        lower = float(q1 - 1.5 * spread)
        upper = float(q3 + 1.5 * spread)
        report[column] = {
            "outlier_count": int(((values < lower) | (values > upper)).sum()),
            "lower_bound": lower,
            "upper_bound": upper,
        }
    return report


def split_train_test(
    frame: pd.DataFrame, test_size: float = 0.25, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, str]:
    """Split by user group; fall back to chronological separation if IDs are absent."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between zero and one.")
    if GROUP_COLUMN in frame and frame[GROUP_COLUMN].nunique(dropna=False) > 1:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_indices, test_indices = next(
            splitter.split(frame, groups=frame[GROUP_COLUMN].fillna("unknown"))
        )
        return train_indices, test_indices, "user_grouped"
    if "timestamp" not in frame:
        raise ValueError("A user_id or timestamp is required for leakage-aware splitting.")
    order = frame["timestamp"].sort_values(kind="stable").index.to_numpy()
    split_at = max(1, min(len(order) - 1, int(len(order) * (1.0 - test_size))))
    return order[:split_at], order[split_at:], "time_ordered"


def create_preprocessing_pipeline() -> ColumnTransformer:
    """Create preprocessing that is fitted only on the training partition."""
    return _create_preprocessing_pipeline(
        NUMERIC_FEATURES, CATEGORICAL_FEATURES
    )


def create_access_log_preprocessing_pipeline() -> ColumnTransformer:
    """Create preprocessing for the standalone synthetic access-log schema."""
    return _create_preprocessing_pipeline(
        ACCESS_LOG_NUMERIC_FEATURES,
        ACCESS_LOG_CATEGORICAL_FEATURES,
    )


def _create_preprocessing_pipeline(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def fit_transform_partitions(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> tuple[ColumnTransformer, Any, Any]:
    """Fit on training features only; transform train and test with that fitted state."""
    access_log_features_present = all(
        column in train_features and column in test_features
        for column in ACCESS_LOG_FEATURE_COLUMNS
    )
    if access_log_features_present:
        return fit_transform_access_log_partitions(
            train_features,
            test_features,
            preprocessor,
        )
    fitted = preprocessor or create_preprocessing_pipeline()
    training_matrix = fitted.fit_transform(train_features.loc[:, FEATURE_COLUMNS])
    testing_matrix = fitted.transform(test_features.loc[:, FEATURE_COLUMNS])
    return fitted, training_matrix, testing_matrix


def fit_transform_access_log_partitions(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> tuple[ColumnTransformer, Any, Any]:
    """Fit access-log preprocessing on training features, then transform both sets."""
    missing = [
        column
        for column in ACCESS_LOG_FEATURE_COLUMNS
        if column not in train_features or column not in test_features
    ]
    if missing:
        raise ValueError(f"Missing access-log feature columns: {', '.join(missing)}")
    fitted = preprocessor or create_access_log_preprocessing_pipeline()
    training_matrix = fitted.fit_transform(
        train_features.loc[:, ACCESS_LOG_FEATURE_COLUMNS]
    )
    testing_matrix = fitted.transform(
        test_features.loc[:, ACCESS_LOG_FEATURE_COLUMNS]
    )
    return fitted, training_matrix, testing_matrix
