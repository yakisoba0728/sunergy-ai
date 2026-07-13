# SolarCast AI Improvements Design

## Summary

This iteration improves SolarCast AI along four axes agreed with the project owner:

1. Accuracy: physics-based solar geometry features, LightGBM activation, validation-set-based hyperparameter selection.
2. Intuitive demo: 24-hour prediction curve, utilization gauge, explained metric cards.
3. Optimization: model bundle caching and cheaper table loading in the Streamlit app.
4. Production readiness: model bundle metadata and input validation with user-facing warnings.

The existing pipeline architecture (load → preprocess → features → train → evaluate, plus predict/app) is kept. No REST API, no per-region model splits, no deep-learning experiments, and no dashboard rewrite (all explicitly out of scope).

## Baseline

Current local run (`outputs/metrics.json`, estimator `hist_gradient_boosting`, chronological 70/15/15 split):

| Model | Target | MAE | RMSE | R2 |
| --- | --- | ---: | ---: | ---: |
| Utilization path | utilization | 0.0310 | 0.0522 | 0.9195 |
| Utilization path | generation | 20.5449 | 59.0706 | 0.8932 |
| Direct generation | generation | 65.3400 | 199.9576 | 0.0596 |
| Linear baseline | generation | 73.9157 | 205.5328 | 0.0064 |

Success criterion: utilization-path generation MAE and R2 improve versus this baseline on the same chronological test split, with all tests passing.

Known reporting bug to fix: `regression_metrics` returns MAPE as a ratio (63.05 means 6,305%), but the README table renders it as `63.05%`. Night-time near-zero actuals make MAPE meaningless for this domain regardless of the unit fix, so headline reporting moves to daytime and capacity-normalized metrics.

## 1. Accuracy

### 1.1 Solar geometry features (`src/features.py`)

Add a module-level `REGION_COORDINATES` mapping of the 17 normalized region names to representative `(latitude, longitude)` pairs, with a mid-Korea default for unknown regions.

Add pure functions using standard solar-position formulas (Spencer/Cooper approximations, no new dependencies):

- Solar declination from day-of-year.
- Equation of time and true solar time from KST clock time and longitude.
- `solar_elevation_deg(latitude, longitude, datetime)` vectorized over pandas Series.

`build_features` gains two columns computed for every row:

- `solar_elevation`: solar elevation angle in degrees (negative at night).
- `extraterrestrial_radiation`: `1367 * (1 + 0.033 * cos(2π * dayofyear / 365)) * max(0, sin(elevation))` in W/m².

Rationale: 일사량 is null in ~45% of national rows; 대기권밖일사량 correlates ~0.80 with generation where present. Computing it uniformly gives every row a strong, leak-free signal. Existing calendar features (including `is_daylight`) are kept; tree models choose what helps.

`src/predict.py` adds the two new names to `_ENGINEERED_FEATURE_COLUMNS` so manual rows trigger feature building.

### 1.2 LightGBM activation

Install `lightgbm` (already pinned in `requirements.txt`) into the active Python 3.14 environment. `make_estimator` already prefers LightGBM and falls back to `HistGradientBoostingRegressor`; both paths stay supported. If no compatible wheel installs, the fallback continues to work and the README states the estimator actually used (existing behavior).

### 1.3 Validation-based candidate selection (`src/train.py`)

The validation split (currently unused) starts doing real work:

- Define 2–3 hyperparameter candidates per estimator family (LightGBM: roughly n_estimators 400/900/1500 with decreasing learning rate and increasing num_leaves; HistGBM: max_iter 250/500/800 analogues).
- For each candidate: fit on train, score MAE on validation (target scale).
- Pick the best candidate, refit on train + validation, evaluate once on test, save that model.
- When the validation frame is empty (tiny datasets, tests), skip selection and use the first candidate with the existing `_resolve_fit_frame` fallback behavior.

The test set is never used for selection. `tests/test_train.py` call-sequence assertions will be updated deliberately to the new contract (select on val, refit on train+val).

### 1.4 Honest, intuitive metrics (`src/evaluate.py`, `src/train.py`, README)

- Fix the MAPE unit in the README and stop using it as a headline number.
- Add daytime metrics: same regression metrics computed on rows with `solar_elevation > 0`.
- Add service metrics computed against capacity where available:
  - `nmae_pct`: MAE / mean capacity × 100 (generation error as % of installed capacity).
  - `within_5pct_capacity`: share of daytime rows whose absolute error ≤ 5% of that row's capacity — reported in the demo as "정확률".
- `metrics.json` gains `daytime_generation_metrics` and `service_metrics` blocks for the utilization model.
- README metric table refreshed from the new run, including a before/after comparison.

## 2. Demo (`app/streamlit_app.py`)

### 2.1 Prediction tab

- Form stays: region, date, time, capacity, weather expander (defaults as today).
- On submit, build 24 hourly rows for the selected date. The user's weather inputs act as day-representative values: 기온/습도/풍속/강수량/구름량 are applied unchanged to all 24 hours, while 일조/일사량 are treated as the daily peak and scaled per hour by `hour_extraterrestrial / max_hour_extraterrestrial` (reusing the features module), so night hours get zero and the curve follows the sun.
- Output, top to bottom:
  - Cards: 일 총 발전량 (MWh), 피크 시간대와 피크 발전량, 선택 시각 발전량, 선택 시각 이용률.
  - Utilization rendered with a progress-bar gauge plus "설비용량의 N%" caption.
  - 24-hour area/line chart of predicted generation with the selected hour highlighted.
  - Input-validation warnings (see §4.2) shown via `st.warning`; model metadata caption (estimator, 학습 시각, 데이터 기간).

### 2.2 Analysis tab

- Metric cards gain one-line Korean explanations (e.g., MAE → "평균적으로 실제와 ±N MWh 차이").
- New 정확률 card from `service_metrics.within_5pct_capacity`, and daytime MAE/R2 shown alongside full-period numbers.
- Existing charts (hourly error, regional error, actual-vs-predicted) are kept.

## 3. Optimization

- `_resolve_bundle` wrapped with `@st.cache_resource` so the ~1 MB joblib bundle loads once per process instead of on every Streamlit rerun.
- `_load_table("outputs/test_predictions.csv")` (17 MB) reads only the columns the charts need via `usecols`, still under `@st.cache_data`.
- No training-pipeline optimization: measured runtime is minutes-scale and not a bottleneck. Revisit only with measurements.

## 4. Production readiness (`src/predict.py`, `src/train.py`)

### 4.1 Bundle metadata

`train_all` embeds a `metadata` dict in each saved bundle:

- `model_version` (compact UTC timestamp), `trained_at` (ISO).
- Training data range (min/max datetime), row counts.
- Estimator name and selected hyperparameters.
- Test metrics summary for the bundle's target.

`predict_generation` behavior is unchanged; the app reads `bundle["metadata"]` for display. Bundles without metadata (older files) must keep working — all reads use `.get` with fallbacks.

### 4.2 Input validation

New function `validate_rows(bundle, rows) -> list[str]` returning human-readable Korean warning strings (empty list when clean):

- Weather values out of physical range (습도 outside 0–100, 전운량 outside 0–10, 음수 강수량/풍속).
- Region not seen during training (read from the fitted OneHotEncoder categories; unknown regions are one-hot-encoded as all zeros, so predictions degrade silently today).
- Model feature columns entirely absent from the input (they are median-imputed, which silently degrades accuracy).

Hard errors stay where they are today: `predict_generation` keeps raising `ValueError` for missing/non-positive `capacity_mw` on the utilization path. The demo calls `validate_rows` and surfaces warnings; the public `predict_generation` signature does not change.

## 5. Testing And Verification

Test-first for each unit:

- `tests/test_features.py`: solar elevation is maximal near solar noon and negative at midnight for a known Jeju summer date; extraterrestrial radiation is 0 at night and positive at noon; new columns appear in `build_features` output.
- `tests/test_train.py`: candidate selection picks the candidate with lower validation MAE (fake pipelines); final fit uses train+val; updated call-sequence assertions; bundle metadata present with required keys.
- `tests/test_evaluate.py`: service metrics (nMAE, within-tolerance rate) computed correctly on a hand-built frame; daytime filtering respected.
- `tests/test_predict.py`: `validate_rows` flags out-of-range weather, unknown region, missing feature columns; clean input returns no warnings; old bundles without metadata still predict.

End-to-end verification:

- `python3 -m pytest tests` green.
- `python3 -m src.train` completes; `outputs/metrics.json` shows improved utilization-path generation MAE/R2 versus the baseline table above; README updated with before/after.
- Streamlit demo launched and exercised in a browser: 24-hour curve renders, gauge and cards show sane values, invalid inputs produce warnings, cached bundle loads fast.

## Non-Goals

- REST API or any non-Streamlit serving surface.
- Per-region/per-season model splits, stacking, ensembles, deep learning.
- Full dashboard redesign or multi-page app.
- Live weather API integration.
- Hyperparameter search frameworks (Optuna etc.); the candidate list is a fixed, small, validation-scored set.

## Handoff Criteria

- All tests pass; new behaviors covered by the tests listed in §5.
- `python3 -m src.train` and `streamlit run app/streamlit_app.py` work from the repository root.
- `outputs/metrics.json` contains daytime and service metrics; saved bundles contain metadata.
- README metric table corrected (MAPE unit bug) and refreshed with the new run, stating the estimator actually used.
