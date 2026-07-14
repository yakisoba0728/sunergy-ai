"""서로 다른 한글 인코딩과 ZIP 배포 형식을 허용해 원천 CSV를 읽는다."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pandas as pd


ENCODINGS = ("utf-8-sig", "cp949", "euc-kr")

SOURCE_FILES = {
    "gwangju_ml": "kmiti_gwangju_solar_energy_ml_training_20240117.csv",
    "jeju_training": "korea_east_west_power_jeju_solar_generation_prediction_training_20241231.csv",
    "jeju_status": "korea_east_west_power_jeju_weather_solar_generation_status_20240531.csv",
    "national_training": "korea_east_west_power_national_solar_generation_prediction_training_20241231.csv",
    "kpx_2025": "kpx_regional_hourly_solar_wind_generation_20251231.csv",
}

NATIONAL_ZIP = "korea_east_west_power_national_solar_generation_prediction_training_20241231.zip"


def read_csv_with_fallback(path: Path) -> pd.DataFrame:
    """국내 공공데이터에서 흔한 인코딩을 순서대로 시도해 CSV를 읽는다."""
    last_error = None
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Could not decode {path}") from last_error


def read_first_csv_from_zip(path: Path) -> pd.DataFrame:
    """ZIP 안의 첫 CSV를 메모리에서 읽고 동일한 인코딩 폴백을 적용한다."""
    with ZipFile(path) as zf:
        csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError(f"No CSV file found inside {path}")
        with zf.open(csv_names[0]) as handle:
            content = handle.read()
    last_error = None
    for encoding in ENCODINGS:
        try:
            from io import BytesIO

            return pd.read_csv(BytesIO(content), encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Could not decode CSV in {path}") from last_error


def load_raw_sources(root: Path = Path(".")) -> dict[str, pd.DataFrame]:
    """필수 원천 5종을 source id별 DataFrame으로 로드한다.

    전국 학습 CSV만 원본 ZIP으로도 배포되므로, 압축 해제 파일이 없을 때
    `data/archive`의 ZIP을 대신 읽는다. 나머지 파일 누락은 즉시 오류로 알린다.
    """
    root = Path(root)
    raw_dir = root / "data" / "raw"
    archive_dir = root / "data" / "archive"
    sources: dict[str, pd.DataFrame] = {}
    for source, filename in SOURCE_FILES.items():
        path = raw_dir / filename
        if path.exists():
            sources[source] = read_csv_with_fallback(path)
            continue
        if source == "national_training":
            zip_path = archive_dir / NATIONAL_ZIP
            if zip_path.exists():
                sources[source] = read_first_csv_from_zip(zip_path)
                continue
        raise FileNotFoundError(f"Missing source file for {source}: {path}")
    return sources
