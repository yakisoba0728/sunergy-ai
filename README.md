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

The training pipeline prefers `LGBMRegressor` when LightGBM is installed. In this environment, LightGBM is unavailable, so the pipeline falls back to `HistGradientBoostingRegressor`.

For the demo and presentation, the visible model is K-nearest neighbors regression. The training pipeline still writes the utilization and direct-generation models for comparison, but the Streamlit app loads the saved KNN generation model first and the analysis tab shows only KNN results.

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

The serialized production bundles are trained only on serving-safe inputs such as weather, calendar, region, source, and capacity fields. They do not require recent actual generation history at inference time.

## Generated Artifacts

Training produces:
- `models/solarcast_knn_generation_model.pkl`
- `models/solarcast_utilization_model.pkl`
- `models/solarcast_generation_model.pkl`
- `outputs/metrics.json`
- `outputs/knn_test_predictions.csv`
- `outputs/knn_error_by_region.csv`
- `outputs/knn_error_by_hour.csv`
- `outputs/test_predictions.csv`
- `outputs/figures/actual_vs_predicted.png`
- `outputs/figures/feature_importance.png` when the fitted estimator exposes feature importances
- `outputs/feature_importance.csv` when the fitted estimator exposes feature importances
- `outputs/error_by_region.csv`
- `outputs/error_by_hour.csv`

`models/` and `outputs/` are generated directories and are not committed to git.

## Evaluation

Evaluation reports MAE, RMSE, R2, and MAPE. MAPE excludes rows where actual generation is zero or near zero.

Current local KNN result from `outputs/metrics.json`:

| Model | Target | MAE | RMSE | R2 | MAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| KNN baseline | generation | 68.0131 | 195.7532 | 0.0903 | 4074.24% |

The saved demo model reports estimator `knn`. LightGBM or `hist_gradient_boosting` only affects the comparison bundles produced by the same training run.

## Prediction API And Demo

Load a trained bundle and predict from a dataframe:

```python
from pathlib import Path

import pandas as pd

from src.predict import load_model_bundle, predict_generation

bundle = load_model_bundle(Path("models/solarcast_knn_generation_model.pkl"))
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

The demo accepts region, date, time, capacity, and weather inputs, then shows KNN-predicted utilization and generation.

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
