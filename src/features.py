from __future__ import annotations

import numpy as np
import pandas as pd


REGION_COORDINATES = {
    "강원도": (37.82, 128.16),
    "경기도": (37.41, 127.52),
    "경상남도": (35.46, 128.21),
    "경상북도": (36.49, 128.89),
    "광주광역시": (35.16, 126.85),
    "대구광역시": (35.87, 128.60),
    "대전광역시": (36.35, 127.38),
    "부산광역시": (35.18, 129.08),
    "서울특별시": (37.57, 126.98),
    "세종특별자치시": (36.48, 127.29),
    "울산광역시": (35.54, 129.31),
    "인천광역시": (37.46, 126.71),
    "전라남도": (34.87, 126.99),
    "전라북도": (35.72, 127.15),
    "제주특별자치도": (33.43, 126.55),
    "충청남도": (36.66, 126.67),
    "충청북도": (36.80, 127.70),
}
DEFAULT_COORDINATES = (36.5, 127.8)

_KST_MERIDIAN_DEG = 135.0
_SOLAR_CONSTANT_WM2 = 1367.0


def _day_angle(when: pd.Series) -> tuple[pd.Series, np.ndarray]:
    dt = pd.to_datetime(pd.Series(when), errors="coerce")
    dayofyear = dt.dt.dayofyear.astype("float64").to_numpy()
    return dt, 2 * np.pi * (dayofyear - 1) / 365.0


def solar_elevation_deg(latitude, longitude, when) -> pd.Series:
    dt, gamma = _day_angle(when)
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.asarray(longitude, dtype=float)
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    eot_minutes = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.04089 * np.sin(2 * gamma)
    )
    clock_minutes = dt.dt.hour.astype("float64").to_numpy() * 60 + dt.dt.minute.astype("float64").to_numpy()
    solar_minutes = clock_minutes + 4.0 * (lon - _KST_MERIDIAN_DEG) + eot_minutes
    hour_angle = np.radians(solar_minutes / 4.0 - 180.0)
    sin_elevation = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle)
    elevation = np.degrees(np.arcsin(np.clip(sin_elevation, -1.0, 1.0)))
    return pd.Series(elevation, index=dt.index)


def extraterrestrial_radiation(when, elevation_deg) -> pd.Series:
    dt, _ = _day_angle(when)
    dayofyear = dt.dt.dayofyear.astype("float64").to_numpy()
    eccentricity = 1 + 0.033 * np.cos(2 * np.pi * dayofyear / 365.0)
    sin_elevation = np.sin(np.radians(np.asarray(elevation_deg, dtype=float)))
    radiation = _SOLAR_CONSTANT_WM2 * eccentricity * np.clip(sin_elevation, 0.0, None)
    return pd.Series(radiation, index=dt.index)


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
    regions = result["region"] if "region" in result.columns else pd.Series(index=result.index, dtype=object)
    lat = regions.map(lambda value: REGION_COORDINATES.get(value, DEFAULT_COORDINATES)[0]).astype(float)
    lon = regions.map(lambda value: REGION_COORDINATES.get(value, DEFAULT_COORDINATES)[1]).astype(float)
    result["solar_elevation"] = solar_elevation_deg(lat.to_numpy(), lon.to_numpy(), dt)
    result["extraterrestrial_radiation"] = extraterrestrial_radiation(dt, result["solar_elevation"])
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
