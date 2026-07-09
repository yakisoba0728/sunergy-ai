# SolarCast AI

SolarCast AI predicts regional hourly solar generation from weather, time, region, and installed capacity data.

SolarCast AI is a machine learning project for forecasting solar power generation with two modeling paths:
1. predict utilization first, then convert it back to generation, and
2. predict generation directly as a comparison baseline.

## Modeling Strategy

The primary target is utilization, because it normalizes generation by installed capacity and makes the model easier to transfer across regions and plants.

```text
utilization = generation_mwh / capacity_mw
predicted_generation_mwh = predicted_utilization * capacity_mw
```

The training pipeline prefers `LightGBMRegressor` when LightGBM is installed. In this environment, LightGBM is unavailable, so the pipeline falls back to `HistGradientBoostingRegressor`.

## Data And Preprocessing

Raw source files live under `data/raw/`, with a ZIP fallback in `data/archive/` for the national training dataset when the extracted CSV is not present.

Supported sources:
- Gwangju solar energy ML training data
- Jeju solar generation prediction training data
- Jeju weather and solar generation status data
- National solar generation prediction training data
- KPX regional hourly solar and wind generation data

Key preprocessing steps:
- CSV encoding fallback tries `utf-8-sig`, then `cp949`, then `euc-kr`
- Korean source columns are mapped into a stable internal schema
- Region names are normalized to full administrative names
- KPX rows are filtered to solar only with `연료원 == 태양광`
- Duplicate `source + region + datetime` rows are aggregated before training
- Negative generation values are dropped
- Capacity values of zero or less are excluded from utilization target creation

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python3 -m src.train
```

This writes generated artifacts to `models/` and `outputs/`.

## Generated Artifacts

Training produces:
- `models/solarcast_utilization_model.pkl`
- `models/solarcast_generation_model.pkl`
- `outputs/metrics.json`
- `outputs/test_predictions.csv`
- `outputs/figures/actual_vs_predicted.png`
- `outputs/figures/feature_importance.png` when the fitted estimator exposes feature importances
- `outputs/feature_importance.csv` when the fitted estimator exposes feature importances
- `outputs/figures/error_by_region.csv`
- `outputs/figures/error_by_hour.csv`

`models/` and `outputs/` are generated directories and are not committed to git.

## Evaluation

Evaluation reports MAE, RMSE, R2, and MAPE. MAPE excludes rows where actual generation is zero or near zero.

Current local result from `outputs/metrics.json`:

| Model | Target | MAE | RMSE | R2 | MAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| Utilization path | utilization | 0.0211 | 0.0381 | 0.9602 | 12.11% |
| Utilization path | generation | 13.8447 | 43.6035 | 0.9486 | 35.84% |
| Direct generation | generation | 21.1165 | 94.4427 | 0.8066 | 370.30% |
| Linear baseline | generation | 22.3753 | 57.7594 | 0.9277 | 5297.31% |

The current run used `hist_gradient_boosting` because LightGBM is not installed in this environment.

## Prediction API And Demo

Load a trained bundle and predict from a dataframe:

```python
from pathlib import Path

import pandas as pd

from src.predict import load_model_bundle, predict_generation

bundle = load_model_bundle(Path("models/solarcast_utilization_model.pkl"))
rows = pd.DataFrame([
    {
        "datetime": pd.Timestamp("2024-06-01 13:00:00"),
        "source": "manual",
        "region": "제주특별자치도",
        "capacity_mw": 100.0,
        "temperature": 25.0,
        "rainfall": 0.0,
        "humidity": 55.0,
        "wind_speed": 2.5,
        "cloud_cover": 3.0,
        "sunshine": 0.8,
        "solar_radiation": 0.6,
    }
])

predictions = predict_generation(bundle, rows)
```

Run the Streamlit demo:

```bash
streamlit run app/streamlit_app.py
```

The demo accepts region, date, time, capacity, and weather inputs, then shows predicted utilization and generation.

## Repository Structure

- `src/load_data.py` raw data loading with encoding and ZIP fallback
- `src/preprocess.py` source normalization, filtering, and utilization creation
- `src/features.py` calendar features and chronological splitting
- `src/evaluate.py` metrics and plots
- `src/train.py` end-to-end training entry point
- `src/predict.py` model bundle loading and inference
- `app/streamlit_app.py` local interactive demo
- `tests/` automated checks for loading, preprocessing, features, prediction, and training
- `data/` source files used locally for training
- `models/` generated model bundles
- `outputs/` generated metrics, predictions, and plots
