from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from src.load_data import load_raw_sources, read_csv_with_fallback


def test_read_csv_with_fallback_reads_cp949(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_bytes("일시,발전량\n2024-01-01,1.5\n".encode("cp949"))

    result = read_csv_with_fallback(csv_path)

    assert list(result.columns) == ["일시", "발전량"]
    assert result.loc[0, "발전량"] == 1.5


def test_load_raw_sources_reads_zip_when_national_csv_missing(tmp_path):
    raw = tmp_path / "data" / "raw"
    archive = tmp_path / "data" / "archive"
    raw.mkdir(parents=True)
    archive.mkdir(parents=True)
    minimal = pd.DataFrame({"시도명": ["제주"], "발전일자": ["2024-01-01 00:00"], "발전량(MWh)": [1.0]})
    minimal.to_csv(raw / "kmiti_gwangju_solar_energy_ml_training_20240117.csv", index=False)
    minimal.to_csv(raw / "korea_east_west_power_jeju_solar_generation_prediction_training_20241231.csv", index=False)
    minimal.to_csv(raw / "korea_east_west_power_jeju_weather_solar_generation_status_20240531.csv", index=False)
    minimal.to_csv(raw / "kpx_regional_hourly_solar_wind_generation_20251231.csv", index=False)
    zip_path = archive / "korea_east_west_power_national_solar_generation_prediction_training_20241231.zip"
    with ZipFile(zip_path, "w") as zf:
        zf.writestr("national.csv", minimal.to_csv(index=False).encode("utf-8-sig"))

    sources = load_raw_sources(tmp_path)

    assert "national_training" in sources
    assert sources["national_training"].loc[0, "시도명"] == "제주"
