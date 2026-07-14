"""시간·태양 기하·과거 발전량 피처를 만들고 시계열 데이터셋을 분할한다."""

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

# 한국 표준시의 기준 자오선과 태양상수. 지역 경도에 따른 태양시 보정에 사용한다.
_KST_MERIDIAN_DEG = 135.0
_SOLAR_CONSTANT_WM2 = 1367.0


def _day_angle(when: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """입력 시각과 Spencer 태양 위치 근사식의 연중 각도(라디안)를 반환한다."""
    dt = pd.to_datetime(pd.Series(when), errors="coerce")
    dayofyear = dt.dt.dayofyear.astype("float64").to_numpy()
    return dt, 2 * np.pi * (dayofyear - 1) / 365.0


def solar_elevation_deg(latitude, longitude, when) -> pd.Series:
    """위도·경도·한국 표준시를 이용해 각 행의 태양고도각을 계산한다.

    음수는 태양이 지평선 아래에 있는 야간을 뜻한다. 균시차와 경도 보정을
    포함하므로 같은 시각이라도 지역에 따라 태양 위치가 달라진다.
    """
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
    """대기 감쇠 전 수평면 일사량(W/m²)을 계산하며 야간은 0으로 제한한다."""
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
    """현재 프레임에 실제로 존재하는 안정 정렬 키만 반환한다."""
    return [column for column in _ORDER_COLUMNS if column in df.columns]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """표준 모델 프레임에 달력·주기·태양·과거 발전량 피처를 추가한다."""
    result = df.copy()
    # mergesort를 쓰면 같은 시각의 source/region 순서가 재현 가능하게 유지된다.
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
    # 23시와 0시, 연말과 연초가 수치상 멀어지지 않도록 주기를 sin/cos로 펼친다.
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
    # shift를 먼저 적용해 현재 행의 정답이 자기 피처에 들어가는 타깃 누수를 막는다.
    result["lag_1_generation_mwh"] = group.shift(1)
    result["rolling_24_generation_mwh"] = group.transform(lambda series: series.shift(1).rolling(window=24, min_periods=1).mean())
    return result


def time_split(df: pd.DataFrame, train_size: float = 0.7, val_size: float = 0.15):
    """동일 시각의 모든 지역을 한 묶음으로 유지하며 train/val/test를 나눈다.

    행 수가 아니라 고유 datetime 수를 기준으로 경계를 정해 같은 시각의 지역별
    관측치가 서로 다른 분할에 섞이는 시계열 누수를 방지한다.
    """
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
    """식별자와 타깃을 제외해 모델 입력 후보 열을 반환한다."""
    excluded = set(EXCLUDED_FEATURE_COLUMNS)
    excluded.add(target)
    return [column for column in df.columns if column not in excluded]
