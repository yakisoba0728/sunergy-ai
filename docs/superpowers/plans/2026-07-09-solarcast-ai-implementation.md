# SolarCast AI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible SolarCast AI training pipeline that predicts solar utilization first, compares direct generation prediction, saves model artifacts, and provides a local Streamlit demo.

**Architecture:** The project is split into focused Python modules: loading handles file discovery and encoding/zip reads, preprocessing standardizes schemas and target rows, features builds model inputs and chronological splits, evaluation computes metrics and plots, train orchestrates model fitting and artifact writing, and predict/app expose inference. The first working version uses scikit-learn-compatible pipelines and automatically prefers LightGBM when installed.

**Tech Stack:** Python 3.11+, pandas, numpy, matplotlib, scikit-learn, joblib, streamlit, optional lightgbm.

## Global Constraints

- Project name: SolarCast AI.
- Read CSV encodings in this order: `utf-8-sig`, `cp949`, `euc-kr`.
- Normalize Korean source columns to stable English internal columns.
- Read the national ZIP archive when the extracted national CSV is not available.
- Filter mixed KPX rows to solar only: `연료원 == 태양광`.
- Primary target: `utilization = generation_mwh / capacity_mw`.
- Final utilization-path output: `predicted_generation_mwh = predicted_utilization * capacity_mw`.
- Secondary target: direct `generation_mwh`.
- Use chronological train/validation/test split, not random split.
- Main estimator preference: LightGBMRegressor when installed, otherwise HistGradientBoostingRegressor.
- Metrics: MAE, RMSE, R2, MAPE excluding zero or near-zero actual generation rows.
- Avoid training on target-null supervised rows.
- Aggregate duplicate `source + region + datetime` keys before supervised training.
- Store model outputs under `models/` and evaluation outputs under `outputs/`.

---

## File Structure

- Create `requirements.txt`: runtime and test dependencies.
- Create `src/__init__.py`: package marker.
- Create `src/load_data.py`: encoding fallback, zip fallback, raw source loading.
- Create `src/preprocess.py`: source-specific column mapping, region normalization, solar filtering, numeric coercion, utilization creation, duplicate aggregation.
- Create `src/features.py`: calendar/weather/categorical/lag feature generation and chronological split.
- Create `src/evaluate.py`: metrics, MAPE handling, plots, group error summaries.
- Create `src/train.py`: end-to-end training CLI, estimator selection, model persistence, metrics JSON.
- Create `src/predict.py`: load model bundle and predict utilization/generation for one row or a DataFrame.
- Create `app/streamlit_app.py`: local interactive demo.
- Create `tests/test_load_data.py`: loader behavior.
- Create `tests/test_preprocess.py`: normalization, filtering, utilization, duplicate aggregation.
- Create `tests/test_features.py`: feature generation and chronological split.
- Create `README.md`: project explanation, setup, training, outputs, demo.
- Create `.gitignore`: generated model/output/cache exclusions while keeping source data available locally.

---

### Task 1: Test And Dependency Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `src/__init__.py`
- Create: `tests/test_preprocess.py`

**Interfaces:**
- Produces: importable `src` package.
- Produces: initial failing tests that expect `src.preprocess.normalize_region`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_preprocess.py` with:

```python
from src.preprocess import normalize_region


def test_normalize_region_maps_short_names_to_full_names():
    assert normalize_region("전남") == "전라남도"
    assert normalize_region("제주") == "제주특별자치도"
    assert normalize_region("서울특별시") == "서울특별시"
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_preprocess.py::test_normalize_region_maps_short_names_to_full_names -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.preprocess'` or import error for `normalize_region`.

- [ ] **Step 3: Write minimal scaffolding**

Create `src/__init__.py`:

```python
"""SolarCast AI package."""
```

Create `src/preprocess.py`:

```python
REGION_NORMALIZATION = {
    "강원": "강원도",
    "경기": "경기도",
    "경남": "경상남도",
    "경북": "경상북도",
    "광주": "광주광역시",
    "대구": "대구광역시",
    "대전": "대전광역시",
    "부산": "부산광역시",
    "서울": "서울특별시",
    "세종": "세종특별자치시",
    "울산": "울산광역시",
    "인천": "인천광역시",
    "전남": "전라남도",
    "전북": "전라북도",
    "제주": "제주특별자치도",
    "충남": "충청남도",
    "충북": "충청북도",
}


def normalize_region(value):
    if value is None:
        return value
    text = str(value).strip()
    return REGION_NORMALIZATION.get(text, text)
```

Create `requirements.txt`:

```text
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
scikit-learn>=1.3
joblib>=1.3
streamlit>=1.30
pytest>=7.4
lightgbm>=4.0
```

Create `.gitignore`:

```gitignore
__pycache__/
*.py[cod]
.DS_Store
.pytest_cache/
.venv/
models/*.pkl
outputs/
data/processed/
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
python -m pytest tests/test_preprocess.py::test_normalize_region_maps_short_names_to_full_names -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add .gitignore requirements.txt src/__init__.py src/preprocess.py tests/test_preprocess.py
git commit -m "SolarCast AI 기본 패키지 구성"
```

---

### Task 2: Raw Data Loading

**Files:**
- Create: `src/load_data.py`
- Create: `tests/test_load_data.py`

**Interfaces:**
- Consumes: raw source paths under `data/raw` and `data/archive`.
- Produces: `read_csv_with_fallback(path: Path) -> pandas.DataFrame`.
- Produces: `load_raw_sources(root: Path = Path(".")) -> dict[str, pandas.DataFrame]`.

- [ ] **Step 1: Write failing tests**

Create `tests/test_load_data.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_load_data.py -v
```

Expected: FAIL because `src.load_data` does not exist.

- [ ] **Step 3: Implement loader**

Create `src/load_data.py`:

```python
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
    last_error = None
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Could not decode {path}") from last_error


def read_first_csv_from_zip(path: Path) -> pd.DataFrame:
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_load_data.py tests/test_preprocess.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/load_data.py tests/test_load_data.py
git commit -m "SolarCast AI 원천 데이터 로더 추가"
```

---

### Task 3: Source Normalization And Supervised Rows

**Files:**
- Modify: `src/preprocess.py`
- Modify: `tests/test_preprocess.py`

**Interfaces:**
- Produces: `standardize_source(source: str, df: pandas.DataFrame) -> pandas.DataFrame`.
- Produces: `build_model_frame(sources: dict[str, pandas.DataFrame]) -> pandas.DataFrame`.
- Output columns include `source`, `datetime`, `region`, `capacity_mw`, `generation_mwh`, `utilization`.

- [ ] **Step 1: Write failing tests**

Append to `tests/test_preprocess.py`:

```python
import pandas as pd

from src.preprocess import build_model_frame, standardize_source


def test_standardize_kpx_filters_wind_and_creates_datetime():
    raw = pd.DataFrame(
        {
            "거래일": ["2025-01-01", "2025-01-01"],
            "거래시간": [1, 1],
            "지역": ["제주특별자치도", "제주특별자치도"],
            "연료원": ["태양광", "풍력"],
            "전력거래량(MWh)": [10.0, 20.0],
        }
    )

    result = standardize_source("kpx_2025", raw)

    assert len(result) == 1
    assert result.loc[0, "generation_mwh"] == 10.0
    assert result.loc[0, "datetime"] == pd.Timestamp("2025-01-01 00:00:00")


def test_build_model_frame_computes_utilization_and_aggregates_duplicate_keys():
    raw = pd.DataFrame(
        {
            "시도명": ["제주", "제주"],
            "발전일자": ["2024-01-01 10:00", "2024-01-01 10:00"],
            "설비용량(MW)": [100.0, 100.0],
            "기온": [5.0, 7.0],
            "발전량(MWh)": [10.0, 14.0],
        }
    )

    result = build_model_frame({"national_training": raw})

    assert len(result) == 1
    assert result.loc[0, "region"] == "제주특별자치도"
    assert result.loc[0, "generation_mwh"] == 12.0
    assert result.loc[0, "temperature"] == 6.0
    assert result.loc[0, "utilization"] == 0.12
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_preprocess.py -v
```

Expected: FAIL because `standardize_source` and `build_model_frame` are not implemented.

- [ ] **Step 3: Implement preprocessing**

Replace `src/preprocess.py` with an implementation containing:

```python
from __future__ import annotations

import numpy as np
import pandas as pd

REGION_NORMALIZATION = {
    "강원": "강원도",
    "경기": "경기도",
    "경남": "경상남도",
    "경북": "경상북도",
    "광주": "광주광역시",
    "대구": "대구광역시",
    "대전": "대전광역시",
    "부산": "부산광역시",
    "서울": "서울특별시",
    "세종": "세종특별자치시",
    "울산": "울산광역시",
    "인천": "인천광역시",
    "전남": "전라남도",
    "전북": "전라북도",
    "제주": "제주특별자치도",
    "충남": "충청남도",
    "충북": "충청북도",
}

BASE_COLUMNS = [
    "source",
    "datetime",
    "region",
    "temperature",
    "rainfall",
    "humidity",
    "snowfall",
    "wind_speed",
    "wind_direction",
    "cloud_cover",
    "sunshine",
    "solar_radiation",
    "extra_solar_radiation",
    "capacity_mw",
    "generation_mwh",
]


def normalize_region(value):
    if value is None:
        return value
    text = str(value).strip()
    return REGION_NORMALIZATION.get(text, text)


def _empty_standard_frame(source: str, rows: int) -> pd.DataFrame:
    frame = pd.DataFrame(index=range(rows), columns=BASE_COLUMNS)
    frame["source"] = source
    return frame


def _to_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    for column in BASE_COLUMNS:
        if column not in {"source", "datetime", "region"} and column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def standardize_source(source: str, df: pd.DataFrame) -> pd.DataFrame:
    out = _empty_standard_frame(source, len(df))
    if source == "gwangju_ml":
        out["datetime"] = pd.to_datetime(df.get("일시"), errors="coerce")
        out["region"] = "광주광역시"
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강수량")
        out["humidity"] = df.get("습도")
        out["wind_speed"] = df.get("풍속")
        out["wind_direction"] = df.get("풍향")
        out["cloud_cover"] = df.get("전운량")
        out["sunshine"] = df.get("일조")
        out["solar_radiation"] = df.get("일사")
        out["generation_mwh"] = df.get("발전량(Target)")
    elif source == "jeju_training":
        out["datetime"] = pd.to_datetime(df.get("일자 및 시각"), errors="coerce")
        out["region"] = df.get("시도명", "제주").map(normalize_region)
        out["capacity_mw"] = df.get("태양광설비용량(MW)")
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강수량(mm)")
        out["humidity"] = df.get("습도")
        out["snowfall"] = df.get("적설(cm)")
        out["wind_speed"] = df.get("풍속")
        out["cloud_cover"] = df.get("전운량(10분위)")
        out["sunshine"] = df.get("일조(hr)")
        out["extra_solar_radiation"] = df.get("대기권밖일사량")
        out["solar_radiation"] = df.get("지표면일사량")
        out["generation_mwh"] = df.get("태양광 발전량 합계(MWh)")
    elif source == "jeju_status":
        out["datetime"] = pd.to_datetime(df.get("일시"), errors="coerce")
        out["region"] = "제주특별자치도"
        out["capacity_mw"] = df.get("태양광 설비용량(MW)")
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강수량(mm)")
        out["humidity"] = df.get("습도")
        out["snowfall"] = df.get("적설(cm)")
        out["cloud_cover"] = df.get("전운량(10분위)")
        out["sunshine"] = df.get("일조(hr)")
        out["solar_radiation"] = df.get("일사량")
        out["generation_mwh"] = df.get("태양광 발전량(MWh)")
    elif source == "national_training":
        out["datetime"] = pd.to_datetime(df.get("발전일자"), errors="coerce")
        out["region"] = df.get("시도명").map(normalize_region)
        out["capacity_mw"] = df.get("설비용량(MW)")
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강우량(mm)")
        out["humidity"] = df.get("습도")
        out["snowfall"] = df.get("적설량(mm)")
        out["wind_speed"] = df.get("풍속")
        out["cloud_cover"] = df.get("적운량(10분위)")
        out["sunshine"] = df.get("일조(hr)")
        out["extra_solar_radiation"] = df.get("대기권밖일사량계산값")
        out["solar_radiation"] = df.get("일사량")
        out["generation_mwh"] = df.get("발전량(MWh)")
    elif source == "kpx_2025":
        solar = df[df.get("연료원") == "태양광"].copy()
        out = _empty_standard_frame(source, len(solar))
        base_date = pd.to_datetime(solar.get("거래일"), errors="coerce")
        hour_index = pd.to_numeric(solar.get("거래시간"), errors="coerce") - 1
        out["datetime"] = base_date + pd.to_timedelta(hour_index, unit="h")
        out["region"] = solar.get("지역").map(normalize_region)
        out["generation_mwh"] = solar.get("전력거래량(MWh)")
    else:
        raise ValueError(f"Unknown source: {source}")
    out["region"] = out["region"].map(normalize_region)
    out = _to_numeric(out)
    return out.reset_index(drop=True)


def build_model_frame(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [standardize_source(source, df) for source, df in sources.items()]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["datetime", "region"])
    numeric_columns = [col for col in BASE_COLUMNS if col not in {"source", "datetime", "region"}]
    aggregations = {col: "mean" for col in numeric_columns}
    combined = (
        combined.groupby(["source", "region", "datetime"], as_index=False, dropna=False)
        .agg(aggregations)
        .sort_values(["source", "region", "datetime"])
        .reset_index(drop=True)
    )
    valid_capacity = combined["capacity_mw"] > 0
    combined["utilization"] = np.where(
        valid_capacity,
        combined["generation_mwh"] / combined["capacity_mw"],
        np.nan,
    )
    combined.loc[combined["generation_mwh"] < 0, "generation_mwh"] = np.nan
    combined.loc[combined["utilization"] < 0, "utilization"] = np.nan
    return combined
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_preprocess.py tests/test_load_data.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/preprocess.py tests/test_preprocess.py
git commit -m "SolarCast AI 데이터 표준화 추가"
```

---

### Task 4: Feature Engineering And Time Split

**Files:**
- Create: `src/features.py`
- Create: `tests/test_features.py`

**Interfaces:**
- Consumes: standardized model frame from `build_model_frame`.
- Produces: `build_features(df: pandas.DataFrame) -> pandas.DataFrame`.
- Produces: `time_split(df: pandas.DataFrame, train_size: float = 0.7, val_size: float = 0.15) -> tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]`.
- Produces: `feature_columns(df: pandas.DataFrame, target: str) -> list[str]`.

- [ ] **Step 1: Write failing tests**

Create `tests/test_features.py`:

```python
import pandas as pd

from src.features import build_features, feature_columns, time_split


def test_build_features_adds_time_cyclical_and_lag_columns():
    frame = pd.DataFrame(
        {
            "source": ["national_training"] * 3,
            "region": ["제주특별자치도"] * 3,
            "datetime": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"]),
            "capacity_mw": [100.0, 100.0, 100.0],
            "generation_mwh": [0.0, 1.0, 2.0],
            "utilization": [0.0, 0.01, 0.02],
        }
    )

    result = build_features(frame)

    assert {"hour", "month", "sin_hour", "cos_hour", "is_daylight", "lag_1_generation_mwh", "rolling_24_generation_mwh"}.issubset(result.columns)
    assert pd.isna(result.loc[0, "lag_1_generation_mwh"])
    assert result.loc[1, "lag_1_generation_mwh"] == 0.0


def test_time_split_preserves_chronological_order():
    frame = pd.DataFrame({"datetime": pd.date_range("2024-01-01", periods=10, freq="h")})

    train, val, test = time_split(frame, train_size=0.6, val_size=0.2)

    assert len(train) == 6
    assert len(val) == 2
    assert len(test) == 2
    assert train["datetime"].max() < val["datetime"].min()
    assert val["datetime"].max() < test["datetime"].min()


def test_feature_columns_excludes_targets_and_datetime():
    frame = pd.DataFrame(columns=["datetime", "generation_mwh", "utilization", "capacity_mw", "hour", "region"])

    columns = feature_columns(frame, target="utilization")

    assert "datetime" not in columns
    assert "generation_mwh" not in columns
    assert "utilization" not in columns
    assert "capacity_mw" in columns
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
python -m pytest tests/test_features.py -v
```

Expected: FAIL because `src.features` does not exist.

- [ ] **Step 3: Implement features**

Create `src/features.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd


EXCLUDED_FEATURE_COLUMNS = {
    "datetime",
    "generation_mwh",
    "utilization",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result = result.sort_values(["source", "region", "datetime"]).reset_index(drop=True)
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
    result["rolling_24_generation_mwh"] = group.shift(1).rolling(window=24, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    return result


def time_split(df: pd.DataFrame, train_size: float = 0.7, val_size: float = 0.15):
    ordered = df.sort_values("datetime").reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * train_size)
    val_end = train_end + int(n_rows * val_size)
    return ordered.iloc[:train_end].copy(), ordered.iloc[train_end:val_end].copy(), ordered.iloc[val_end:].copy()


def feature_columns(df: pd.DataFrame, target: str) -> list[str]:
    excluded = set(EXCLUDED_FEATURE_COLUMNS)
    excluded.add(target)
    return [column for column in df.columns if column not in excluded]
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_features.py tests/test_preprocess.py tests/test_load_data.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "SolarCast AI 피처 생성 추가"
```

---

### Task 5: Evaluation Utilities

**Files:**
- Create: `src/evaluate.py`
- Create: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `regression_metrics(y_true, y_pred, mape_floor: float = 1e-6) -> dict[str, float]`.
- Produces: `write_prediction_plots(results: pandas.DataFrame, output_dir: Path, feature_importance: pandas.DataFrame | None = None) -> None`.

- [ ] **Step 1: Write failing tests**

Create `tests/test_evaluate.py`:

```python
import numpy as np

from src.evaluate import regression_metrics


def test_regression_metrics_excludes_zero_actuals_from_mape():
    metrics = regression_metrics(np.array([0.0, 10.0, 20.0]), np.array([5.0, 12.0, 18.0]))

    assert round(metrics["mae"], 4) == 3.0
    assert round(metrics["mape"], 4) == 0.15
    assert "rmse" in metrics
    assert "r2" in metrics
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_evaluate.py -v
```

Expected: FAIL because `src.evaluate` does not exist.

- [ ] **Step 3: Implement evaluation**

Create `src/evaluate.py`:

```python
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred, mape_floor: float = 1e-6) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    mape_mask = np.abs(y_true) > mape_floor
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask]))) if mape_mask.any() else float("nan"),
    }


def write_prediction_plots(results: pd.DataFrame, output_dir: Path, feature_importance: pd.DataFrame | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sample = results.sort_values("datetime").tail(min(len(results), 1000))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sample["datetime"], sample["actual_generation_mwh"], label="Actual", linewidth=1.2)
    ax.plot(sample["datetime"], sample["predicted_generation_mwh"], label="Predicted", linewidth=1.2)
    ax.set_title("SolarCast AI Actual vs Predicted Generation")
    ax.set_xlabel("Datetime")
    ax.set_ylabel("Generation (MWh)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png")
    plt.close(fig)

    if feature_importance is not None and not feature_importance.empty:
        top = feature_importance.sort_values("importance", ascending=False).head(20).sort_values("importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top["feature"], top["importance"])
        ax.set_title("SolarCast AI Feature Importance")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(output_dir / "feature_importance.png")
        plt.close(fig)
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_evaluate.py tests/test_features.py tests/test_preprocess.py tests/test_load_data.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/evaluate.py tests/test_evaluate.py
git commit -m "SolarCast AI 평가 유틸리티 추가"
```

---

### Task 6: Training Pipeline And Artifacts

**Files:**
- Create: `src/train.py`
- Modify: `requirements.txt`
- Create: `tests/test_train.py`

**Interfaces:**
- Consumes: `load_raw_sources`, `build_model_frame`, `build_features`, `time_split`, `regression_metrics`.
- Produces: `make_estimator(random_state: int = 42) -> tuple[str, estimator]`.
- Produces: `train_all(root: Path = Path(".")) -> dict`.
- CLI: `python -m src.train`.

- [ ] **Step 1: Write failing tests**

Create `tests/test_train.py`:

```python
import pandas as pd

from src.train import make_preprocessor, prepare_xy


def test_prepare_xy_encodes_categoricals_and_keeps_numeric_columns():
    frame = pd.DataFrame(
        {
            "region": ["제주특별자치도", "전라남도"],
            "source": ["national_training", "national_training"],
            "hour": [10, 11],
            "capacity_mw": [100.0, 200.0],
            "generation_mwh": [10.0, 30.0],
            "utilization": [0.1, 0.15],
        }
    )
    features = ["region", "source", "hour", "capacity_mw"]

    x, y = prepare_xy(frame, features, "utilization")
    preprocessor = make_preprocessor(features)
    transformed = preprocessor.fit_transform(x)

    assert list(y) == [0.1, 0.15]
    assert transformed.shape[0] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_train.py -v
```

Expected: FAIL because `src.train` does not exist.

- [ ] **Step 3: Implement training pipeline**

Create `src/train.py` with these functions and CLI:

```python
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.evaluate import regression_metrics, write_prediction_plots
from src.features import build_features, feature_columns, time_split
from src.load_data import load_raw_sources
from src.preprocess import build_model_frame


def make_estimator(random_state: int = 42):
    try:
        from lightgbm import LGBMRegressor

        return "lightgbm", LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=random_state)
    except Exception:
        return "hist_gradient_boosting", HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, random_state=random_state)


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    categorical = [column for column in features if column in {"region", "source"}]
    numeric = [column for column in features if column not in categorical]
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
        ],
        remainder="drop",
    )


def prepare_xy(frame: pd.DataFrame, features: list[str], target: str):
    usable = frame.dropna(subset=[target]).copy()
    return usable[features], usable[target].astype(float)


def make_pipeline(features: list[str], estimator):
    return Pipeline(
        [
            ("preprocess", make_preprocessor(features)),
            ("model", estimator),
        ]
    )


def _feature_importance(model, features: list[str]) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    preprocess = model.named_steps["preprocess"]
    names = list(preprocess.get_feature_names_out())
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        return pd.DataFrame()
    clean_names = [name.replace("categorical__", "").replace("numeric__", "") for name in names]
    return pd.DataFrame({"feature": clean_names, "importance": values})


def _fit_generation_baseline(train, test, features):
    baseline = Pipeline(
        [
            ("preprocess", make_preprocessor(features)),
            ("model", LinearRegression()),
        ]
    )
    x_train, y_train = prepare_xy(train, features, "generation_mwh")
    x_test, y_test = prepare_xy(test, features, "generation_mwh")
    baseline.fit(x_train, y_train)
    pred = np.clip(baseline.predict(x_test), 0, None)
    return regression_metrics(y_test, pred)


def train_all(root: Path = Path(".")) -> dict:
    root = Path(root)
    models_dir = root / "models"
    outputs_dir = root / "outputs"
    figures_dir = outputs_dir / "figures"
    models_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    sources = load_raw_sources(root)
    model_frame = build_model_frame(sources)
    featured = build_features(model_frame)
    supervised = featured.dropna(subset=["generation_mwh"]).copy()
    train, val, test = time_split(supervised)

    utilization_frame = supervised.dropna(subset=["utilization", "capacity_mw"]).copy()
    util_train, util_val, util_test = time_split(utilization_frame)
    util_features = feature_columns(utilization_frame, target="utilization")
    util_features = [column for column in util_features if column != "generation_mwh"]
    estimator_name, estimator = make_estimator()
    utilization_model = make_pipeline(util_features, estimator)
    x_train, y_train = prepare_xy(util_train, util_features, "utilization")
    utilization_model.fit(x_train, y_train)
    x_test, y_util_test = prepare_xy(util_test, util_features, "utilization")
    pred_util = np.clip(utilization_model.predict(x_test), 0, 1.2)
    actual_generation = util_test.loc[x_test.index, "generation_mwh"].astype(float)
    capacity = util_test.loc[x_test.index, "capacity_mw"].astype(float)
    pred_generation = pred_util * capacity

    generation_features = feature_columns(supervised, target="generation_mwh")
    generation_features = [column for column in generation_features if column != "utilization"]
    _, generation_estimator = make_estimator()
    generation_model = make_pipeline(generation_features, generation_estimator)
    x_gen_train, y_gen_train = prepare_xy(train, generation_features, "generation_mwh")
    generation_model.fit(x_gen_train, y_gen_train)
    x_gen_test, y_gen_test = prepare_xy(test, generation_features, "generation_mwh")
    pred_gen_direct = np.clip(generation_model.predict(x_gen_test), 0, None)

    results = util_test.loc[x_test.index, ["datetime", "source", "region", "capacity_mw"]].copy()
    results["actual_generation_mwh"] = actual_generation.to_numpy()
    results["predicted_utilization"] = pred_util
    results["predicted_generation_mwh"] = pred_generation
    results.to_csv(outputs_dir / "test_predictions.csv", index=False)

    metrics = {
        "project": "SolarCast AI",
        "estimator": estimator_name,
        "rows": {
            "supervised": int(len(supervised)),
            "utilization_supervised": int(len(utilization_frame)),
            "train": int(len(train)),
            "validation": int(len(val)),
            "test": int(len(test)),
        },
        "utilization_model": {
            "utilization_metrics": regression_metrics(y_util_test, pred_util),
            "generation_metrics": regression_metrics(actual_generation, pred_generation),
        },
        "direct_generation_model": {
            "generation_metrics": regression_metrics(y_gen_test, pred_gen_direct),
        },
        "linear_generation_baseline": _fit_generation_baseline(train, test, generation_features),
    }
    (outputs_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    feature_importance = _feature_importance(utilization_model, util_features)
    if not feature_importance.empty:
        feature_importance.to_csv(outputs_dir / "feature_importance.csv", index=False)
    write_prediction_plots(results, figures_dir, feature_importance)
    joblib.dump({"model": utilization_model, "features": util_features, "target": "utilization", "estimator": estimator_name}, models_dir / "solarcast_utilization_model.pkl")
    joblib.dump({"model": generation_model, "features": generation_features, "target": "generation_mwh", "estimator": estimator_name}, models_dir / "solarcast_generation_model.pkl")
    return metrics


if __name__ == "__main__":
    train_all()
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_train.py tests/test_evaluate.py tests/test_features.py tests/test_preprocess.py tests/test_load_data.py -v
```

Expected: PASS.

- [ ] **Step 5: Run training**

Run:

```bash
python -m src.train
```

Expected: creates `models/solarcast_utilization_model.pkl`, `models/solarcast_generation_model.pkl`, `outputs/metrics.json`, `outputs/figures/actual_vs_predicted.png`, and, when available, `outputs/figures/feature_importance.png`.

- [ ] **Step 6: Commit**

```bash
git add src/train.py tests/test_train.py requirements.txt
git commit -m "SolarCast AI 학습 파이프라인 추가"
```

---

### Task 7: Prediction API And Streamlit Demo

**Files:**
- Create: `src/predict.py`
- Create: `app/streamlit_app.py`
- Create: `tests/test_predict.py`

**Interfaces:**
- Produces: `load_model_bundle(path: Path) -> dict`.
- Produces: `predict_generation(bundle: dict, rows: pandas.DataFrame) -> pandas.DataFrame`.
- Streamlit command: `streamlit run app/streamlit_app.py`.

- [ ] **Step 1: Write failing test**

Create `tests/test_predict.py`:

```python
import pandas as pd

from src.predict import predict_generation


class ConstantModel:
    def predict(self, rows):
        return [0.25] * len(rows)


def test_predict_generation_converts_utilization_to_generation():
    bundle = {"model": ConstantModel(), "features": ["capacity_mw"], "target": "utilization", "estimator": "test"}
    rows = pd.DataFrame({"capacity_mw": [100.0, 200.0]})

    result = predict_generation(bundle, rows)

    assert list(result["predicted_utilization"]) == [0.25, 0.25]
    assert list(result["predicted_generation_mwh"]) == [25.0, 50.0]
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
python -m pytest tests/test_predict.py -v
```

Expected: FAIL because `src.predict` does not exist.

- [ ] **Step 3: Implement prediction API**

Create `src/predict.py`:

```python
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


def load_model_bundle(path: Path) -> dict:
    return joblib.load(path)


def predict_generation(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    features = bundle["features"]
    target = bundle["target"]
    model = bundle["model"]
    frame = rows.copy()
    if "datetime" in frame.columns and "source" in frame.columns and "region" in frame.columns:
        frame = build_features(frame)
    for feature in features:
        if feature not in frame.columns:
            frame[feature] = np.nan
    predictions = model.predict(frame[features])
    result = rows.copy()
    if target == "utilization":
        utilization = np.clip(predictions, 0, 1.2)
        result["predicted_utilization"] = utilization
        result["predicted_generation_mwh"] = utilization * result["capacity_mw"].astype(float)
    else:
        generation = np.clip(predictions, 0, None)
        result["predicted_generation_mwh"] = generation
        result["predicted_utilization"] = generation / result["capacity_mw"].replace(0, np.nan).astype(float)
    result["estimator"] = bundle.get("estimator", "unknown")
    return result
```

- [ ] **Step 4: Create Streamlit app**

Create `app/streamlit_app.py`:

```python
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_model_bundle, predict_generation


st.set_page_config(page_title="SolarCast AI", layout="centered")
st.title("SolarCast AI")
st.caption("기상 데이터를 기반으로 지역별 태양광 발전량을 예측하는 AI 모델")

model_path = Path("models/solarcast_utilization_model.pkl")
fallback_path = Path("models/solarcast_generation_model.pkl")
if model_path.exists():
    bundle = load_model_bundle(model_path)
elif fallback_path.exists():
    bundle = load_model_bundle(fallback_path)
else:
    st.error("학습된 모델이 없습니다. 먼저 `python -m src.train`을 실행하세요.")
    st.stop()

region = st.selectbox("지역", ["제주특별자치도", "전라남도", "충청남도", "전라북도", "경상북도", "강원도", "광주광역시"])
date_value = st.date_input("날짜")
hour = st.slider("시간", 0, 23, 12)
capacity_mw = st.number_input("태양광 설비용량(MW)", min_value=0.01, value=100.0)
temperature = st.number_input("기온", value=20.0)
rainfall = st.number_input("강수량(mm)", value=0.0)
humidity = st.number_input("습도(%)", min_value=0.0, max_value=100.0, value=60.0)
wind_speed = st.number_input("풍속", value=2.0)
cloud_cover = st.number_input("전운량/구름량", min_value=0.0, max_value=10.0, value=3.0)
sunshine = st.number_input("일조시간(hr)", value=0.5)
solar_radiation = st.number_input("일사량", value=0.5)

if st.button("예측"):
    dt = datetime.combine(date_value, datetime.min.time()).replace(hour=hour)
    row = pd.DataFrame(
        [
            {
                "source": "manual",
                "region": region,
                "datetime": pd.Timestamp(dt),
                "capacity_mw": capacity_mw,
                "temperature": temperature,
                "rainfall": rainfall,
                "humidity": humidity,
                "wind_speed": wind_speed,
                "cloud_cover": cloud_cover,
                "sunshine": sunshine,
                "solar_radiation": solar_radiation,
                "generation_mwh": 0.0,
            }
        ]
    )
    prediction = predict_generation(bundle, row).iloc[0]
    st.metric("예상 이용률", f"{prediction['predicted_utilization']:.2%}")
    st.metric("예상 발전량", f"{prediction['predicted_generation_mwh']:.2f} MWh")
    st.caption(f"사용 모델: {prediction['estimator']}")
```

- [ ] **Step 5: Run tests to verify they pass**

Run:

```bash
python -m pytest tests/test_predict.py tests/test_train.py tests/test_evaluate.py tests/test_features.py tests/test_preprocess.py tests/test_load_data.py -v
```

Expected: PASS.

- [ ] **Step 6: Smoke-test Streamlit import**

Run:

```bash
python -m py_compile app/streamlit_app.py src/predict.py
```

Expected: no output and exit code 0.

- [ ] **Step 7: Commit**

```bash
git add src/predict.py app/streamlit_app.py tests/test_predict.py
git commit -m "SolarCast AI 예측 API와 데모 추가"
```

---

### Task 8: README And Final Verification

**Files:**
- Create: `README.md`
- Modify: `docs/superpowers/plans/2026-07-09-solarcast-ai-implementation.md` only to check off completed boxes if executing inline.

**Interfaces:**
- Consumes: generated `outputs/metrics.json`.
- Produces: reader-facing project documentation and final validation checklist.

- [ ] **Step 1: Write README**

Create `README.md`:

```markdown
# SolarCast AI

기상 데이터를 기반으로 지역별 태양광 발전량을 예측하는 AI 모델.

SolarCast AI는 기온, 습도, 강수량, 풍속, 구름량, 일조시간, 일사량, 설비용량, 시간 정보를 활용해 지역별 시간별 태양광 발전량을 예측하는 머신러닝 프로젝트입니다. 기본 전략은 발전량을 바로 예측하는 방식과 설비용량 대비 태양광 이용률을 먼저 예측한 뒤 발전량으로 환산하는 방식을 비교하는 것입니다.

## Modeling Strategy

주요 모델은 LightGBMRegressor를 우선 사용합니다. 로컬 환경에 LightGBM이 없으면 HistGradientBoostingRegressor로 자동 fallback합니다.

```text
utilization = generation_mwh / capacity_mw
predicted_generation_mwh = predicted_utilization * capacity_mw
```

## Data

원천 데이터는 `data/raw`에 둡니다.

- 광주 솔라 에너지 머신러닝 훈련자료
- 제주지역 태양광 발전량 예측 학습용 데이터셋
- 전국 태양광 발전량 예측값 학습데이터
- 제주 기상관측 및 태양광 발전 현황
- 지역별 시간별 태양광 및 풍력 발전량

KPX 데이터는 태양광 행만 사용합니다. 전국 데이터의 2024 중복 시간키는 학습 전 평균 집계합니다.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python -m src.train
```

생성 산출물:

- `models/solarcast_utilization_model.pkl`
- `models/solarcast_generation_model.pkl`
- `outputs/metrics.json`
- `outputs/figures/actual_vs_predicted.png`
- `outputs/figures/feature_importance.png`

## Demo

```bash
streamlit run app/streamlit_app.py
```

데모에서 지역, 날짜/시간, 기상 정보, 설비용량을 입력하면 예상 이용률과 예상 발전량을 출력합니다.

## Evaluation

평가 지표:

- MAE
- RMSE
- R2 Score
- MAPE, 단 실제 발전량이 0에 가까운 행은 제외

시간 기준 train/validation/test split을 사용해 미래 기간 예측에 가까운 방식으로 검증합니다.
```

- [ ] **Step 2: Run full test suite**

Run:

```bash
python -m pytest tests -v
```

Expected: PASS.

- [ ] **Step 3: Run training pipeline**

Run:

```bash
python -m src.train
```

Expected: model and output artifacts exist.

- [ ] **Step 4: Verify artifacts**

Run:

```bash
test -f models/solarcast_utilization_model.pkl
test -f models/solarcast_generation_model.pkl
test -f outputs/metrics.json
test -f outputs/figures/actual_vs_predicted.png
python -m py_compile src/load_data.py src/preprocess.py src/features.py src/evaluate.py src/train.py src/predict.py app/streamlit_app.py
```

Expected: no output and exit code 0.

- [ ] **Step 5: Commit**

```bash
git add README.md docs/superpowers/plans/2026-07-09-solarcast-ai-implementation.md
git commit -m "SolarCast AI 문서와 검증 절차 추가"
```

---

## Self-Review Notes

- Spec coverage: loading, encoding fallback, zip fallback, column normalization, solar filtering, utilization target, direct target, chronological split, metrics, plots, model artifacts, Streamlit demo, and README are all mapped to tasks.
- Completion-marker scan: no unresolved markers are used as implementation instructions.
- Type consistency: `standardize_source`, `build_model_frame`, `build_features`, `time_split`, `feature_columns`, `regression_metrics`, `train_all`, and `predict_generation` are defined before later tasks consume them.
- Scope: single end-to-end implementation is large but still one coherent ML pipeline; tasks are independently testable and commit-sized.
