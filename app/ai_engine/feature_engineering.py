"""Metadata-only feature derivation for healthcare access events."""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "access_frequency",
    "failed_login_frequency",
    "record_access_count",
    "unique_record_count",
    "role_access_frequency",
    "download_frequency",
    "average_access_duration",
    "failed_login_attempts",
    "patient_record_count",
    "access_duration",
    "is_authorized",
    "unusual_access_time",
    "previous_access_frequency",
]
CATEGORICAL_FEATURES = [
    "user_role",
    "department",
    "action_type",
    "access_location_category",
    "device_category",
    "access_context",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
FEATURE_PIPELINE_VERSION = 5
ACCESS_LOG_NUMERIC_FEATURES = [
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_unusual_hour",
    "records_accessed",
    "downloads_count",
    "failed_login_attempts",
    "access_duration_seconds",
    "previous_access_frequency",
    "unauthorized_access_indicator",
    "bulk_access_indicator",
]
ACCESS_LOG_CATEGORICAL_FEATURES = [
    "user_role",
    "action_type",
    "device_category",
]
ACCESS_LOG_FEATURE_COLUMNS = (
    ACCESS_LOG_NUMERIC_FEATURES + ACCESS_LOG_CATEGORICAL_FEATURES
)
ACCESS_ACTIONS = {
    "medical_record_view",
    "medical_record_download",
    "document_decrypted",
    "bulk_download",
}


def _numeric_column(
    frame: pd.DataFrame, column: str, default: float = 0.0
) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce").fillna(default)


def _prior_role_frequency(
    frame: pd.DataFrame, timestamps: pd.Series
) -> pd.Series:
    """Count prior role events in the previous hour without using future rows."""
    result = pd.Series(0, index=frame.index, dtype="float64")
    if "user_role" not in frame:
        return result
    ordering = pd.DataFrame(
        {
            "_role": frame["user_role"].fillna("unknown").astype(str).str.lower(),
            "_time": timestamps,
            "_position": range(len(frame)),
        },
        index=frame.index,
    )
    if "action_type" in frame:
        action_types = frame["action_type"].fillna("").astype(str).str.lower()
        ordering["_is_access"] = action_types.isin(ACCESS_ACTIONS)
    else:
        ordering["_is_access"] = False
    window_seconds = 3600
    for _, group in ordering.dropna(subset=["_time"]).groupby("_role", sort=False):
        group = group.sort_values(["_time", "_position"], kind="stable")
        prior_times: deque[pd.Timestamp] = deque()
        start = 0
        while start < len(group):
            current_time = group.iloc[start]["_time"]
            end = start + 1
            while (
                end < len(group)
                and group.iloc[end]["_time"] == current_time
            ):
                end += 1
            while (
                prior_times
                and (current_time - prior_times[0]).total_seconds() >= window_seconds
            ):
                prior_times.popleft()
            indices = group.index[start:end]
            result.loc[indices] = len(prior_times)
            access_count = int(group.iloc[start:end]["_is_access"].sum())
            prior_times.extend([current_time] * access_count)
            start = end
    return result


def _prior_average_duration(
    frame: pd.DataFrame, timestamps: pd.Series
) -> pd.Series:
    """Compute each user's prior 24-hour mean duration without future rows."""
    result = pd.Series(0.0, index=frame.index, dtype="float64")
    if "user_id" not in frame or "access_duration" not in frame:
        return result
    action_types = (
        frame["action_type"].fillna("").astype(str).str.lower()
        if "action_type" in frame
        else pd.Series("", index=frame.index)
    )
    durations = pd.to_numeric(frame["access_duration"], errors="coerce")
    ordering = pd.DataFrame(
        {
            "_user": frame["user_id"].fillna("unknown").astype(str),
            "_time": timestamps,
            "_duration": durations,
            "_is_access": action_types.isin(ACCESS_ACTIONS),
            "_position": range(len(frame)),
        },
        index=frame.index,
    )
    window_seconds = 24 * 60 * 60
    for _, group in ordering.dropna(subset=["_time"]).groupby("_user", sort=False):
        group = group.sort_values(["_time", "_position"], kind="stable")
        prior_durations: deque[tuple[pd.Timestamp, float]] = deque()
        start = 0
        while start < len(group):
            current_time = group.iloc[start]["_time"]
            end = start + 1
            while end < len(group) and group.iloc[end]["_time"] == current_time:
                end += 1
            while (
                prior_durations
                and (current_time - prior_durations[0][0]).total_seconds()
                >= window_seconds
            ):
                prior_durations.popleft()
            indices = group.index[start:end]
            mean_duration = (
                sum(duration for _, duration in prior_durations)
                / len(prior_durations)
                if prior_durations
                else 0.0
            )
            result.loc[indices] = mean_duration
            current_rows = group.iloc[start:end]
            for _, row in current_rows.iterrows():
                if row["_is_access"] and pd.notna(row["_duration"]):
                    prior_durations.append(
                        (current_time, float(row["_duration"]))
                    )
            start = end
    return result


def _prior_user_frequency(
    frame: pd.DataFrame, timestamps: pd.Series
) -> pd.Series:
    """Count each user's events in the previous hour without using future rows."""
    result = [0.0] * len(frame)
    if "user_id" not in frame:
        return pd.Series(result, index=frame.index, dtype="float64")

    ordering = pd.DataFrame(
        {
            "_user": frame["user_id"].fillna("unknown").astype(str).to_numpy(),
            "_time": timestamps.to_numpy(),
            "_position": range(len(frame)),
        }
    )
    window_seconds = 3600
    for _, group in ordering.dropna(subset=["_time"]).groupby("_user", sort=False):
        group = group.sort_values(["_time", "_position"], kind="stable")
        prior_times: deque[pd.Timestamp] = deque()
        start = 0
        while start < len(group):
            current_time = group.iloc[start]["_time"]
            end = start + 1
            while end < len(group) and group.iloc[end]["_time"] == current_time:
                end += 1
            while (
                prior_times
                and (current_time - prior_times[0]).total_seconds() >= window_seconds
            ):
                prior_times.popleft()
            for position in group.iloc[start:end]["_position"]:
                result[int(position)] = float(len(prior_times))
            prior_times.extend([current_time] * (end - start))
            start = end
    return pd.Series(result, index=frame.index, dtype="float64")


def engineer_access_log_features(events: pd.DataFrame) -> pd.DataFrame:
    """Derive features for the standalone synthetic access-log schema."""
    if events.empty:
        return events.copy()

    frame = events.copy()
    timestamps = pd.to_datetime(
        frame.get("timestamp", pd.Series(pd.NaT, index=frame.index)),
        utc=True,
        errors="coerce",
    )
    frame["hour_of_day"] = timestamps.dt.hour.astype("float64")
    frame["day_of_week"] = timestamps.dt.dayofweek.astype("float64")
    frame["is_weekend"] = timestamps.dt.dayofweek.isin([5, 6]).astype("int8")
    unusual = (
        (timestamps.dt.hour < 7)
        | (timestamps.dt.hour >= 19)
        | timestamps.dt.dayofweek.isin([5, 6])
    )
    frame["is_unusual_hour"] = unusual.where(timestamps.notna()).astype("float64")

    for column in (
        "records_accessed",
        "downloads_count",
        "failed_login_attempts",
        "access_duration_seconds",
    ):
        source = frame[column] if column in frame else pd.Series(np.nan, index=frame.index)
        frame[column] = pd.to_numeric(source, errors="coerce")

    if "previous_access_frequency" not in frame:
        frame["previous_access_frequency"] = _prior_user_frequency(
            frame, timestamps
        )
    else:
        frame["previous_access_frequency"] = pd.to_numeric(
            frame["previous_access_frequency"], errors="coerce"
        )

    authorization = (
        frame.get(
            "authorization_status",
            pd.Series("UNKNOWN", index=frame.index),
        )
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .str.upper()
    )
    frame["unauthorized_access_indicator"] = authorization.isin(
        {"DENIED", "UNAUTHORIZED"}
    ).astype("int8")
    frame["bulk_access_indicator"] = (
        (frame["records_accessed"] >= 10)
        | (frame["downloads_count"] >= 10)
    ).astype("int8")

    for column, default, transform in (
        ("user_role", "UNKNOWN", str.upper),
        ("action_type", "UNKNOWN", str.upper),
        ("device_category", "UNKNOWN", str.lower),
    ):
        values = frame[column] if column in frame else pd.Series(default, index=frame.index)
        frame[column] = values.fillna(default).astype(str).str.strip().map(transform)
    return frame


def access_log_model_feature_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Select encoded-by-pipeline features, excluding IDs, timestamps, and labels."""
    missing = [
        column for column in ACCESS_LOG_FEATURE_COLUMNS if column not in events
    ]
    if missing:
        raise ValueError(f"Missing engineered feature columns: {', '.join(missing)}")
    return events.loc[:, ACCESS_LOG_FEATURE_COLUMNS].copy()


def engineer_access_features(events: pd.DataFrame) -> pd.DataFrame:
    """Derive causal, non-identifying features while retaining label/group columns.

    Raw user identifiers are retained only for grouped evaluation and are excluded
    by :func:`model_feature_frame` before fitting any estimator.
    """
    if "records_accessed" in events and "access_duration_seconds" in events:
        return engineer_access_log_features(events)
    if events.empty:
        return events.copy()

    frame = events.copy()
    if "timestamp" not in frame:
        frame["timestamp"] = pd.NaT
    parsed = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame["hour_of_day"] = parsed.dt.hour.fillna(0).astype("int16")
    frame["day_of_week"] = parsed.dt.dayofweek.fillna(0).astype("int8")
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype("int8")

    if "action_type" not in frame:
        frame["action_type"] = frame.get("action", "unknown")
    frame["action_type"] = (
        frame["action_type"].fillna("unknown").astype(str).str.strip().str.lower()
    )
    for column in CATEGORICAL_FEATURES:
        if column not in frame:
            frame[column] = "unknown"
        frame[column] = frame[column].fillna("unknown").astype(str).str.lower()

    if "previous_access_frequency" not in frame:
        if "user_id" in frame:
            ordering = pd.DataFrame(
                {"_user": frame["user_id"], "_time": parsed, "_pos": range(len(frame))},
                index=frame.index,
            ).sort_values(["_user", "_time", "_pos"], kind="stable")
            prior_counts = ordering.groupby("_user", dropna=False).cumcount()
            frame["previous_access_frequency"] = prior_counts.reindex(frame.index)
        else:
            frame["previous_access_frequency"] = 0
    frame["previous_access_frequency"] = _numeric_column(
        frame, "previous_access_frequency"
    )
    frame["access_frequency"] = frame["previous_access_frequency"] + 1

    frame["failed_login_attempts"] = _numeric_column(
        frame, "failed_login_attempts"
    )
    frame["failed_login_frequency"] = frame["failed_login_attempts"]
    frame["patient_record_count"] = _numeric_column(frame, "patient_record_count")
    frame["record_access_count"] = frame["patient_record_count"]
    if "unique_record_count" not in frame:
        frame["unique_record_count"] = frame["patient_record_count"]
    else:
        frame["unique_record_count"] = _numeric_column(
            frame, "unique_record_count"
        )
    if "role_access_frequency" not in frame:
        frame["role_access_frequency"] = _prior_role_frequency(frame, parsed)
    frame["role_access_frequency"] = _numeric_column(
        frame, "role_access_frequency"
    )
    frame["access_duration"] = _numeric_column(frame, "access_duration")
    if "average_access_duration" not in frame:
        frame["average_access_duration"] = _prior_average_duration(frame, parsed)
    frame["average_access_duration"] = _numeric_column(
        frame, "average_access_duration"
    )
    frame["is_authorized"] = _numeric_column(frame, "is_authorized", default=1)

    if "unusual_access_time" not in frame:
        frame["unusual_access_time"] = (
            (frame["hour_of_day"] < 6) | (frame["hour_of_day"] >= 20)
        ).astype("int8")
    frame["unusual_access_time"] = _numeric_column(frame, "unusual_access_time")

    if "previous_download_frequency" in frame:
        frame["download_frequency"] = _numeric_column(
            frame, "previous_download_frequency"
        )
    elif "user_id" in frame:
        is_download = frame["action_type"].str.contains("download", regex=False)
        ordering = pd.DataFrame(
            {
                "_user": frame["user_id"],
                "_time": parsed,
                "_pos": range(len(frame)),
                "_download": is_download.astype("int8"),
            },
            index=frame.index,
        ).sort_values(["_user", "_time", "_pos"], kind="stable")
        previous_downloads = ordering.groupby("_user", dropna=False)["_download"].cumsum()
        previous_downloads = previous_downloads - ordering["_download"]
        frame["download_frequency"] = previous_downloads.reindex(frame.index)
    else:
        frame["download_frequency"] = 0
    frame["download_frequency"] = _numeric_column(frame, "download_frequency")
    return frame


def model_feature_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Return predictive features only; omit IDs, timestamps, labels, and raw data."""
    if "records_accessed" in events and "access_duration_seconds" in events:
        return access_log_model_feature_frame(events)
    missing = [column for column in FEATURE_COLUMNS if column not in events]
    if missing:
        raise ValueError(f"Missing engineered feature columns: {', '.join(missing)}")
    return events.loc[:, FEATURE_COLUMNS].copy()
