from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluate import regression_metrics, write_error_summaries, write_prediction_plots
from src.features import build_features, feature_columns, time_split
from src.load_data import load_raw_sources
from src.preprocess import build_model_frame

_TARGET_HISTORY_FEATURES = {
    "lag_1_generation_mwh",
    "rolling_24_generation_mwh",
}


def make_estimator(random_state: int = 42):
    try:
        from lightgbm import LGBMRegressor

        return "lightgbm", LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            random_state=random_state,
        )
    except Exception:
        return "hist_gradient_boosting", HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.06,
            random_state=random_state,
        )


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    categorical = [column for column in features if column in {"region", "source"}]
    numeric = [column for column in features if column not in categorical]
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]), numeric),
        ],
        remainder="drop",
    )


def make_scaled_preprocessor(features: list[str]) -> ColumnTransformer:
    categorical = [column for column in features if column in {"region", "source"}]
    numeric = [column for column in features if column not in categorical]
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), numeric),
        ],
        remainder="drop",
    )


def prepare_xy(frame: pd.DataFrame, features: list[str], target: str):
    usable = frame.dropna(subset=[target]).copy()
    return usable[features], usable[target].astype(float)


def make_pipeline(features: list[str], estimator) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(features)),
            ("model", estimator),
        ]
    )


def _concat_frames(*frames: pd.DataFrame) -> pd.DataFrame:
    nonempty = [frame.copy() for frame in frames if frame is not None and not frame.empty]
    if not nonempty:
        return pd.DataFrame()
    return pd.concat(nonempty, ignore_index=True)


def _resolve_fit_frame(train: pd.DataFrame, val: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    if not train.empty:
        return train.copy()
    fit_frame = _concat_frames(val, fallback)
    if fit_frame.empty:
        return train.copy()
    return fit_frame


def _resolve_eval_frame(test: pd.DataFrame, val: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    if not test.empty:
        return test.copy()
    if not val.empty:
        return val.copy()
    return fallback.copy()


def _feature_importance(model: Pipeline) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame()

    preprocess = model.named_steps["preprocess"]
    names = list(preprocess.get_feature_names_out())
    clean_names = [name.replace("categorical__", "").replace("numeric__", "") for name in names]
    return pd.DataFrame(
        {
            "feature": clean_names,
            "importance": estimator.feature_importances_,
        }
    )


def _fit_and_predict(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str,
    estimator,
    clip_bounds: tuple[float | None, float | None],
) -> tuple[Pipeline, pd.DataFrame, pd.Series, np.ndarray]:
    fit_frame = _resolve_fit_frame(train, val, test)
    eval_frame = _resolve_eval_frame(test, val, fit_frame)
    x_fit, y_fit = prepare_xy(fit_frame, features, target)
    x_eval, y_eval = prepare_xy(eval_frame, features, target)
    if x_fit.empty:
        raise ValueError(f"No rows available to train target '{target}'")
    if x_eval.empty:
        raise ValueError(f"No rows available to evaluate target '{target}'")

    model = make_pipeline(features, estimator)
    model.fit(x_fit, y_fit)
    pred = model.predict(x_eval)
    lower, upper = clip_bounds
    pred = np.clip(pred, lower, upper)
    return model, eval_frame.loc[x_eval.index].copy(), y_eval, pred


def _fit_generation_baseline(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> dict[str, float]:
    baseline = Pipeline(
        [
            ("preprocess", make_preprocessor(features)),
            ("model", LinearRegression()),
        ]
    )
    fit_frame = _resolve_fit_frame(train, val, test)
    eval_frame = _resolve_eval_frame(test, val, fit_frame)
    x_fit, y_fit = prepare_xy(fit_frame, features, "generation_mwh")
    x_eval, y_eval = prepare_xy(eval_frame, features, "generation_mwh")
    baseline.fit(x_fit, y_fit)
    pred = np.clip(baseline.predict(x_eval), 0, None)
    return regression_metrics(y_eval, pred)


def _sample_frame(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if len(frame) <= max_rows:
        return frame.copy()
    positions = np.linspace(0, len(frame) - 1, max_rows).round().astype(int)
    return frame.iloc[np.unique(positions)].copy()


def _fit_knn_generation_baseline(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    output_dir: Path | None = None,
    max_train_rows: int = 5000,
    max_eval_rows: int = 5000,
) -> tuple[Pipeline | None, dict]:
    fit_frame = _sample_frame(_resolve_fit_frame(train, val, test), max_train_rows)
    eval_frame = _sample_frame(_resolve_eval_frame(test, val, fit_frame), max_eval_rows)
    x_fit, y_fit = prepare_xy(fit_frame, features, "generation_mwh")
    x_eval, y_eval = prepare_xy(eval_frame, features, "generation_mwh")
    if x_fit.empty or x_eval.empty:
        nan = float("nan")
        return None, {
            "generation_metrics": {"mae": nan, "rmse": nan, "r2": nan, "mape": nan},
            "train_rows": int(len(x_fit)),
            "eval_rows": int(len(x_eval)),
            "n_neighbors": 0,
        }

    n_neighbors = min(5, len(x_fit))
    baseline = Pipeline(
        [
            ("preprocess", make_scaled_preprocessor(features)),
            ("model", KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance")),
        ]
    )
    baseline.fit(x_fit, y_fit)
    pred = np.clip(baseline.predict(x_eval), 0, None)

    if output_dir is not None:
        result_columns = [column for column in ["datetime", "source", "region", "hour", "capacity_mw"] if column in eval_frame.columns]
        results = eval_frame.loc[x_eval.index, result_columns].copy()
        results["actual_generation_mwh"] = y_eval.to_numpy()
        results["predicted_generation_mwh"] = pred
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_dir / "knn_test_predictions.csv", index=False)
        write_error_summaries(results, output_dir, prefix="knn_")

    return baseline, {
        "generation_metrics": regression_metrics(y_eval, pred),
        "train_rows": int(len(x_fit)),
        "eval_rows": int(len(x_eval)),
        "n_neighbors": int(n_neighbors),
    }


def _production_features(df: pd.DataFrame, target: str) -> list[str]:
    features = feature_columns(df, target=target)
    excluded = set(_TARGET_HISTORY_FEATURES)
    if target == "utilization":
        excluded.add("generation_mwh")
    if target == "generation_mwh":
        excluded.add("utilization")
    return [column for column in features if column not in excluded]


def train_all(root: Path = Path(".")) -> dict:
    root = Path(root)
    models_dir = root / "models"
    outputs_dir = root / "outputs"
    figures_dir = outputs_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    sources = load_raw_sources(root)
    model_frame = build_model_frame(sources)
    featured = build_features(model_frame)
    supervised = featured.dropna(subset=["generation_mwh"]).copy()
    train, val, test = time_split(supervised)

    utilization_frame = supervised.dropna(subset=["utilization", "capacity_mw"]).copy()
    util_train, util_val, util_test = time_split(utilization_frame)
    util_features = _production_features(utilization_frame, target="utilization")
    estimator_name, estimator = make_estimator()
    utilization_model, util_eval_frame, y_util_eval, pred_util = _fit_and_predict(
        util_train,
        util_val,
        util_test,
        util_features,
        "utilization",
        estimator,
        (0, 1.2),
    )

    actual_generation = util_eval_frame["generation_mwh"].astype(float).to_numpy()
    capacity = util_eval_frame["capacity_mw"].astype(float).to_numpy()
    pred_generation = pred_util * capacity

    generation_features = _production_features(supervised, target="generation_mwh")
    _, generation_estimator = make_estimator()
    generation_model, gen_eval_frame, y_gen_eval, pred_gen_direct = _fit_and_predict(
        train,
        val,
        test,
        generation_features,
        "generation_mwh",
        generation_estimator,
        (0, None),
    )
    knn_model, knn_metrics = _fit_knn_generation_baseline(train, val, test, generation_features, output_dir=outputs_dir)

    result_columns = [column for column in ["datetime", "source", "region", "hour", "capacity_mw"] if column in util_eval_frame.columns]
    results = util_eval_frame[result_columns].copy()
    results["actual_generation_mwh"] = actual_generation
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
            "utilization_metrics": regression_metrics(y_util_eval, pred_util),
            "generation_metrics": regression_metrics(actual_generation, pred_generation),
        },
        "direct_generation_model": {
            "generation_metrics": regression_metrics(y_gen_eval, pred_gen_direct),
        },
        "linear_generation_baseline": _fit_generation_baseline(train, val, test, generation_features),
        "knn_generation_baseline": knn_metrics,
    }
    (outputs_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    feature_importance = _feature_importance(utilization_model)
    if not feature_importance.empty:
        feature_importance.to_csv(outputs_dir / "feature_importance.csv", index=False)
    write_prediction_plots(results, figures_dir, summary_output_dir=outputs_dir, feature_importance=feature_importance)

    joblib.dump(
        {
            "model": utilization_model,
            "features": util_features,
            "target": "utilization",
            "estimator": estimator_name,
        },
        models_dir / "solarcast_utilization_model.pkl",
    )
    joblib.dump(
        {
            "model": generation_model,
            "features": generation_features,
            "target": "generation_mwh",
            "estimator": estimator_name,
        },
        models_dir / "solarcast_generation_model.pkl",
    )
    if knn_model is not None:
        joblib.dump(
            {
                "model": knn_model,
                "features": generation_features,
                "target": "generation_mwh",
                "estimator": "knn",
            },
            models_dir / "solarcast_knn_generation_model.pkl",
        )

    return metrics


def main() -> None:
    metrics = train_all()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
