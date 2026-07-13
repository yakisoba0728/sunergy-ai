from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


_TIME_IDENTITY_COLUMNS = {"datetime", "source", "region"}
_ROW_ORDER_COLUMN = "__predict_row_order__"
_ENGINEERED_FEATURE_COLUMNS = {
    "year",
    "month",
    "day",
    "hour",
    "dayofweek",
    "is_weekend",
    "dayofyear",
    "season",
    "is_daylight",
    "sin_hour",
    "cos_hour",
    "sin_dayofyear",
    "cos_dayofyear",
    "solar_elevation",
    "extraterrestrial_radiation",
    "lag_1_generation_mwh",
    "rolling_24_generation_mwh",
}


def load_model_bundle(path: Path) -> dict:
    return joblib.load(Path(path))


def _needs_feature_build(features: list[str], frame: pd.DataFrame) -> bool:
    return _TIME_IDENTITY_COLUMNS.issubset(frame.columns) and any(
        feature in _ENGINEERED_FEATURE_COLUMNS for feature in features
    )


def _prepare_feature_frame(features: list[str], rows: pd.DataFrame) -> pd.DataFrame:
    frame = rows.copy()
    if _needs_feature_build(features, frame):
        frame[_ROW_ORDER_COLUMN] = np.arange(len(frame))
        if "generation_mwh" not in frame.columns:
            frame["generation_mwh"] = 0.0
        frame = build_features(frame)
        frame = frame.sort_values(_ROW_ORDER_COLUMN, kind="mergesort").reset_index(drop=True)
        frame = frame.drop(columns=[_ROW_ORDER_COLUMN])
    for feature in features:
        if feature not in frame.columns:
            frame[feature] = np.nan
    return frame


def _safe_capacity(frame: pd.DataFrame, *, require_positive: bool = False) -> pd.Series:
    if "capacity_mw" not in frame.columns:
        raise ValueError("capacity_mw is required to convert utilization predictions into generation.")
    capacity = frame["capacity_mw"].astype(float)
    if require_positive:
        invalid_capacity = capacity.isna() | (capacity <= 0)
        if invalid_capacity.any():
            raise ValueError("capacity_mw must be positive for utilization predictions.")
    return capacity


def predict_generation(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    features = bundle["features"]
    target = bundle["target"]
    model = bundle["model"]

    frame = _prepare_feature_frame(features, rows)
    predictions = np.asarray(model.predict(frame[features]), dtype=float)

    result = rows.copy()
    estimator = bundle.get("estimator", "unknown")

    if target == "utilization":
        capacity = _safe_capacity(result, require_positive=True)
        utilization = np.clip(predictions, 0, 1.2)
        result["predicted_utilization"] = utilization
        result["predicted_generation_mwh"] = utilization * capacity
    elif target == "generation_mwh":
        generation = np.clip(predictions, 0, None)
        result["predicted_generation_mwh"] = generation
        if "capacity_mw" in result.columns:
            capacity = result["capacity_mw"].astype(float)
            safe_capacity = capacity.where(capacity != 0)
            result["predicted_utilization"] = generation / safe_capacity
        else:
            result["predicted_utilization"] = np.nan
    else:
        raise ValueError(f"Unsupported prediction target: {target}")

    result["estimator"] = estimator
    return result
