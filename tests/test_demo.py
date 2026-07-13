import pandas as pd

from src.demo import build_hourly_rows, weather_defaults


def test_weather_defaults_apply_simple_condition_presets():
    when = pd.Timestamp("2026-07-13 12:00:00")

    clear = weather_defaults(when, "맑음")
    cloudy = weather_defaults(when, "흐림")
    rainy = weather_defaults(when, "비")

    assert clear["solar_radiation"] > cloudy["solar_radiation"] > rainy["solar_radiation"]
    assert clear["cloud_cover"] < cloudy["cloud_cover"] < rainy["cloud_cover"]
    assert clear["rainfall"] == 0.0
    assert rainy["rainfall"] > 0.0


def test_build_hourly_rows_creates_day_profile_from_peak_weather_values():
    weather = weather_defaults(pd.Timestamp("2026-07-13 12:00:00"), "맑음")

    rows = build_hourly_rows("제주특별자치도", pd.Timestamp("2026-07-13"), 100.0, weather)

    assert len(rows) == 24
    assert rows["capacity_mw"].eq(100.0).all()
    assert rows.loc[rows["datetime"].dt.hour == 0, "solar_radiation"].iloc[0] == 0.0
    assert rows["solar_radiation"].max() == weather["solar_radiation"]
    assert rows["sunshine"].max() == weather["sunshine"]
