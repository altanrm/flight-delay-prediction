"""Feature engineering and preprocessing.

Everything lives inside one scikit-learn Pipeline, so training and prediction apply exactly
the same transformations and the saved model accepts raw flight records.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Columns a caller must provide: all of them are known before the aircraft leaves the gate.
RAW_INPUT_COLUMNS = [
    "scheduled_departure",
    "airline",
    "origin",
    "destination",
    "aircraft_type",
    "distance_km",
    "origin_hourly_departures",
    "weather_severity",
    "previous_leg_delay_min",
]

# Known only after departure. Using them as inputs would leak the answer into the model.
LEAKAGE_COLUMNS = ["departure_delay_min", "is_delayed"]

CATEGORICAL_FEATURES = ["airline", "origin", "destination", "aircraft_type", "day_of_week", "month"]
NUMERIC_FEATURES = [
    "dep_hour",
    "distance_km",
    "origin_hourly_departures",
    "weather_severity",
    "previous_leg_delay_min",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derives hour, weekday and month from the scheduled departure time."""
    out = df.copy()
    departure = pd.to_datetime(out["scheduled_departure"])
    out["dep_hour"] = departure.dt.hour
    out["day_of_week"] = departure.dt.dayofweek  # 0 = Monday
    out["month"] = departure.dt.month
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def make_pipeline(estimator) -> Pipeline:
    """Raw flight records -> time features -> encoding/scaling -> estimator."""
    return Pipeline(
        [
            ("time_features", FunctionTransformer(add_time_features)),
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )
