from __future__ import annotations

import numpy as np
import pandas as pd


EXCLUDED_FEATURE_COLUMNS = {
    "datetime",
    "generation_mwh",
    "utilization",
}

_ORDER_COLUMNS = ("datetime", "source", "region")


def _ordered_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in _ORDER_COLUMNS if column in df.columns]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result = result.sort_values(_ordered_columns(result), kind="mergesort").reset_index(drop=True)
    dt = pd.to_datetime(result["datetime"], errors="coerce")
    result["year"] = dt.dt.year
    result["month"] = dt.dt.month
    result["day"] = dt.dt.day
    result["hour"] = dt.dt.hour
    result["dayofweek"] = dt.dt.dayofweek
    result["is_weekend"] = result["dayofweek"].isin([5, 6]).astype(int)
    result["dayofyear"] = dt.dt.dayofyear
    result["season"] = ((result["month"] % 12) // 3 + 1).astype("Int64")
    result["is_daylight"] = result["hour"].between(6, 20).astype(int)
    result["sin_hour"] = np.sin(2 * np.pi * result["hour"] / 24)
    result["cos_hour"] = np.cos(2 * np.pi * result["hour"] / 24)
    result["sin_dayofyear"] = np.sin(2 * np.pi * result["dayofyear"] / 366)
    result["cos_dayofyear"] = np.cos(2 * np.pi * result["dayofyear"] / 366)
    group = result.groupby(["source", "region"], dropna=False)["generation_mwh"]
    result["lag_1_generation_mwh"] = group.shift(1)
    result["rolling_24_generation_mwh"] = group.transform(lambda series: series.shift(1).rolling(window=24, min_periods=1).mean())
    return result


def time_split(df: pd.DataFrame, train_size: float = 0.7, val_size: float = 0.15):
    ordered = df.sort_values(_ordered_columns(df), kind="mergesort").reset_index(drop=True)
    if ordered.empty:
        return ordered.copy(), ordered.copy(), ordered.copy()

    unique_datetimes = ordered["datetime"].drop_duplicates().reset_index(drop=True)
    n_timestamps = len(unique_datetimes)
    train_end = int(n_timestamps * train_size)
    val_end = train_end + int(n_timestamps * val_size)

    train_datetimes = unique_datetimes.iloc[:train_end]
    val_datetimes = unique_datetimes.iloc[train_end:val_end]
    test_datetimes = unique_datetimes.iloc[val_end:]

    train = ordered[ordered["datetime"].isin(train_datetimes)].copy()
    val = ordered[ordered["datetime"].isin(val_datetimes)].copy()
    test = ordered[ordered["datetime"].isin(test_datetimes)].copy()
    return train, val, test


def feature_columns(df: pd.DataFrame, target: str) -> list[str]:
    excluded = set(EXCLUDED_FEATURE_COLUMNS)
    excluded.add(target)
    return [column for column in df.columns if column not in excluded]
