"""Streamlit 데모에서 사용할 하루치 수동 예측 입력을 만든다."""

from __future__ import annotations

import pandas as pd

from src.features import DEFAULT_COORDINATES, REGION_COORDINATES, extraterrestrial_radiation, solar_elevation_deg


WEATHER_CONDITIONS = ("맑음", "흐림", "비")


def weather_defaults(prediction_datetime: pd.Timestamp, condition: str = "맑음") -> dict[str, float]:
    """선택한 계절과 날씨 상태에 맞는 대표 기상값을 반환한다.

    이 값들은 실측·예보가 아니라 사용자가 상세 입력을 열기 전 데모를 바로
    실행할 수 있게 하는 보수적인 초기값이다.
    """
    month = pd.Timestamp(prediction_datetime).month
    if month in {12, 1, 2}:
        temperature, humidity = 3.0, 58.0
    elif month in {3, 4, 5}:
        temperature, humidity = 16.0, 55.0
    elif month in {6, 7, 8}:
        temperature, humidity = 27.0, 72.0
    else:
        temperature, humidity = 17.0, 60.0

    presets = {
        "맑음": {"rainfall": 0.0, "wind_speed": 2.0, "cloud_cover": 2.0, "sunshine": 0.8, "solar_radiation": 0.75},
        "흐림": {"rainfall": 0.0, "wind_speed": 2.8, "cloud_cover": 7.0, "sunshine": 0.35, "solar_radiation": 0.35},
        "비": {"rainfall": 3.0, "wind_speed": 3.5, "cloud_cover": 9.0, "sunshine": 0.08, "solar_radiation": 0.12},
    }
    selected = presets.get(condition, presets["맑음"])
    return {"temperature": temperature, "humidity": humidity, **selected}


def build_hourly_rows(
    region: str,
    date_value,
    capacity_mw: float,
    weather: dict[str, float],
) -> pd.DataFrame:
    """하루 대표 기상값을 태양 위치에 맞춘 24개 시간별 입력으로 펼친다.

    사용자가 입력한 일조와 일사량은 하루 최대 수준으로 해석하고, 시간별
    대기권밖일사량 비율을 곱해 야간은 0, 정오 부근은 최대가 되게 만든다.
    """
    hours = pd.Series(pd.date_range(pd.Timestamp(date_value), periods=24, freq="h"))
    lat, lon = REGION_COORDINATES.get(region, DEFAULT_COORDINATES)
    elevation = solar_elevation_deg(lat, lon, hours)
    extra = extraterrestrial_radiation(hours, elevation)
    peak = float(extra.max())
    # 극야나 잘못된 날짜처럼 일사량 최대값이 0인 경우에도 0으로 안전하게 유지한다.
    scale = extra / peak if peak > 0 else extra * 0.0
    return pd.DataFrame(
        {
            "datetime": hours,
            "source": "manual",
            "region": region,
            "capacity_mw": capacity_mw,
            "temperature": weather["temperature"],
            "rainfall": weather["rainfall"],
            "humidity": weather["humidity"],
            "wind_speed": weather["wind_speed"],
            "cloud_cover": weather["cloud_cover"],
            "sunshine": (scale * weather["sunshine"]).round(4),
            "solar_radiation": (scale * weather["solar_radiation"]).round(4),
            "generation_mwh": 0.0,
        }
    )
