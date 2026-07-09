# SolarCast AI Design

## Summary

SolarCast AI is a machine-learning project that predicts hourly regional solar power generation from weather, time, region, and installed-capacity features. The primary modeling path predicts solar utilization first, then converts that prediction into generation:

```text
utilization = generation_mwh / capacity_mw
predicted_generation_mwh = predicted_utilization * capacity_mw
```

The secondary modeling path directly predicts `generation_mwh` for comparison. The final reportable model choice is based on time-based test metrics, not random splits.

## Goals

- Load and standardize the five provided raw data sources.
- Use flexible column mapping so Korean source columns become stable internal English columns.
- Filter mixed-generation data to solar rows only.
- Build a reproducible training pipeline that prioritizes utilization prediction.
- Train baseline and tree-based models, preferring LightGBM when installed and falling back to a scikit-learn gradient boosting model when LightGBM is unavailable.
- Save model artifacts, metrics, comparison plots, feature importance, and a README suitable for project presentation.
- Provide a Streamlit demo for manual prediction inputs.

## Non-Goals

- Real-time weather API integration.
- Production deployment or scheduled retraining.
- Probabilistic forecasts or prediction intervals.
- Perfect reconciliation across all source definitions. Known source-quality issues are handled conservatively and documented.

## Data Sources

The pipeline reads from `data/raw` and supports the original archive in `data/archive` as fallback for the national CSV.

| Source | Current Path | Main Use |
| --- | --- | --- |
| Gwangju ML training | `data/raw/kmiti_gwangju_solar_energy_ml_training_20240117.csv` | Site-like Gwangju weather and target generation |
| Jeju prediction training | `data/raw/korea_east_west_power_jeju_solar_generation_prediction_training_20241231.csv` | Jeju regional training with capacity and utilization-like field |
| National prediction training | `data/raw/korea_east_west_power_national_solar_generation_prediction_training_20241231.csv` | Primary regional model data |
| Jeju weather/status | `data/raw/korea_east_west_power_jeju_weather_solar_generation_status_20240531.csv` | Additional Jeju weather/status data |
| KPX 2025 solar/wind | `data/raw/kpx_regional_hourly_solar_wind_generation_20251231.csv` | 2025 traded generation; solar rows only |

Encoding fallback order is `utf-8-sig`, `cp949`, then `euc-kr`.

## Known Data Quality Constraints

- `national_training` has duplicate `region + datetime` rows concentrated in 2024. The training pipeline must aggregate duplicate hourly keys before model training, using mean numeric values per key.
- `jeju_status` has target-generation nulls in late 2023 and especially 2024-01 through 2024-05. Those rows can contribute weather/capacity context only when the target is unavailable; they must not be used as supervised target rows unless backfilled explicitly.
- Gwangju rows only cover active hours from 06:00 to 20:00. Missing night hours should not be filled as if the source intended a full 24-hour grid.
- KPX includes wind and solar. Only `연료원 == 태양광` is included for solar modeling.
- Some rainfall, snow, sunshine, and radiation columns use high null rates. Nulls are kept as missing numeric values for tree models and median-imputed for linear baselines.

## Standard Schema

All source-specific columns are normalized into this internal schema when available:

| Internal Column | Meaning |
| --- | --- |
| `source` | Source dataset id |
| `datetime` | Hourly timestamp |
| `region` | Normalized Korean region name |
| `temperature` | Air temperature |
| `rainfall` | Rainfall amount |
| `humidity` | Relative humidity |
| `snowfall` | Snow amount |
| `wind_speed` | Wind speed |
| `wind_direction` | Wind direction |
| `cloud_cover` | Cloud cover or total cloud amount |
| `sunshine` | Sunshine duration |
| `solar_radiation` | Solar radiation |
| `extra_solar_radiation` | Extraterrestrial or calculated solar radiation when present |
| `capacity_mw` | Installed solar capacity |
| `generation_mwh` | Hourly solar generation target |
| `utilization` | `generation_mwh / capacity_mw` |

Rows without `datetime` or without a usable supervised target are excluded from supervised training. Rows without capacity cannot train the utilization model, but may be used for the direct-generation model if enough features remain.

## Feature Engineering

The feature builder creates:

- Calendar features: `year`, `month`, `day`, `hour`, `dayofweek`, `is_weekend`.
- Season feature from month.
- Daylight proxy: `is_daylight` from hour, plus `sin_hour`, `cos_hour`, `sin_dayofyear`, `cos_dayofyear`.
- Region and source categorical features.
- Weather numeric features from the standard schema.
- Capacity feature when available.
- Lag features per `source + region`: previous-hour generation and previous-24-hour rolling mean generation.

Lag features are generated after sorting by time and within each region/source group. They are shifted so the current row never uses its own target.

## Modeling Strategy

The first implementation builds two supervised pipelines:

1. Utilization model:
   - Target: `utilization`.
   - Prediction post-processing: clip predicted utilization to a reasonable range, default `[0, 1.2]`.
   - Final generation prediction: `predicted_utilization * capacity_mw`.

2. Direct generation model:
   - Target: `generation_mwh`.
   - Prediction post-processing: clip negative generation to 0.

Model selection:

- Preferred tree model: `lightgbm.LGBMRegressor` when LightGBM is installed.
- Fallback tree model: `sklearn.ensemble.HistGradientBoostingRegressor`.
- Baselines:
  - `LinearRegression`
  - `RandomForestRegressor` when available in the installed scikit-learn environment.

The code records which estimator was actually used so metrics and README output do not claim LightGBM when the fallback ran.

## Data Split

The split is chronological:

- Sort by `datetime`.
- Use the oldest rows for train, the next block for validation, and the newest block for test.
- Default split: 70% train, 15% validation, 15% test.

This avoids leakage from random mixing of future and past observations.

## Evaluation

Metrics are calculated on the test split:

- MAE
- RMSE
- R2
- MAPE, excluding rows where actual generation is zero or near zero

For the utilization model, evaluation is reported on final predicted generation as well as utilization target metrics when possible. The direct generation model is evaluated on generation only.

Additional analysis outputs:

- Actual vs predicted generation plot.
- Feature importance plot for models that expose importance.
- Hour-of-day error summary.
- Region-level error summary.
- Metrics JSON with model type, row counts, split ranges, and metric values.

## Project Structure

```text
data/
  raw/
  processed/
  archive/
notebooks/
  01_eda.ipynb
src/
  load_data.py
  preprocess.py
  features.py
  train.py
  evaluate.py
  predict.py
models/
  solarcast_utilization_model.pkl
  solarcast_generation_model.pkl
outputs/
  figures/
  metrics.json
app/
  streamlit_app.py
tests/
  test_preprocess.py
  test_features.py
README.md
requirements.txt
```

The existing `analysis/` directory remains a data-quality and exploration artifact. The model pipeline outputs go under `outputs/` and `models/`.

## Streamlit Demo

The demo loads the saved utilization model when available and falls back to the direct generation model only if necessary. It accepts:

- Region
- Date and hour
- Weather inputs
- Installed capacity

It displays:

- Expected utilization
- Expected generation in MWh
- Model type used

The demo is intentionally simple and local-only.

## Tests

Test-first implementation should cover these behaviors:

- Loading tries encodings in the required order and reads zip-contained CSVs.
- Column normalization maps known Korean source columns to internal English names.
- KPX wind rows are filtered out.
- Region names normalize consistently.
- Utilization is created only when generation and positive capacity are available.
- Duplicate `source + region + datetime` rows aggregate to one row.
- Time split preserves chronological order.
- Feature generation creates expected calendar/daylight/cyclical columns.

## Handoff Criteria

The implementation is complete when these commands work from the repository root:

```bash
python -m src.train
streamlit run app/streamlit_app.py
```

And these artifacts exist:

- `models/solarcast_utilization_model.pkl`
- `models/solarcast_generation_model.pkl`
- `outputs/metrics.json`
- `outputs/figures/actual_vs_predicted.png`
- `outputs/figures/feature_importance.png`
- `README.md`
- `requirements.txt`

If LightGBM is unavailable locally, the pipeline may complete with the documented fallback estimator. The metrics must state the estimator actually used.
