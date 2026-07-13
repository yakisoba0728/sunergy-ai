from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.evaluate import regression_metrics, service_metrics, write_prediction_plots
from src.features import build_features, feature_columns, time_split
from src.load_data import load_raw_sources
from src.preprocess import build_model_frame

_TARGET_HISTORY_FEATURES = {
    "lag_1_generation_mwh",
    "rolling_24_generation_mwh",
}


CANDIDATE_PARAMS: dict[str, list[dict]] = {
    "lightgbm": [
        {"n_estimators": 400, "learning_rate": 0.05},
        {"n_estimators": 900, "learning_rate": 0.03, "num_leaves": 63},
        {"n_estimators": 1500, "learning_rate": 0.02, "num_leaves": 127},
    ],
    "hist_gradient_boosting": [
        {"max_iter": 250, "learning_rate": 0.06},
        {"max_iter": 500, "learning_rate": 0.04},
        {"max_iter": 800, "learning_rate": 0.03, "max_leaf_nodes": 63},
    ],
}


def _estimator_family() -> str:
    try:
        import lightgbm  # noqa: F401

        return "lightgbm"
    except Exception:
        return "hist_gradient_boosting"


def make_estimator(random_state: int = 42, params: dict | None = None):
    family = _estimator_family()
    chosen = dict(CANDIDATE_PARAMS[family][0] if params is None else params)
    if family == "lightgbm":
        from lightgbm import LGBMRegressor

        return family, LGBMRegressor(random_state=random_state, verbose=-1, **chosen)
    return family, HistGradientBoostingRegressor(random_state=random_state, **chosen)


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


def _select_and_fit(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str,
    clip_bounds: tuple[float | None, float | None],
) -> tuple[Pipeline, pd.DataFrame, pd.Series, np.ndarray, dict]:
    candidates = CANDIDATE_PARAMS[_estimator_family()]
    lower, upper = clip_bounds
    fit_frame = _resolve_fit_frame(train, val, test)
    eval_frame = _resolve_eval_frame(test, val, fit_frame)
    x_eval, y_eval = prepare_xy(eval_frame, features, target)
    if x_eval.empty:
        raise ValueError(f"No rows available to evaluate target '{target}'")

    selection: list[dict] = []
    best_params = candidates[0]
    final_fit_frame = fit_frame
    if not train.empty and not val.empty and len(candidates) > 1:
        x_train, y_train = prepare_xy(train, features, target)
        x_val, y_val = prepare_xy(val, features, target)
        if not x_train.empty and not x_val.empty:
            for params in candidates:
                _, estimator = make_estimator(params=params)
                candidate = make_pipeline(features, estimator)
                candidate.fit(x_train, y_train)
                val_pred = np.clip(np.asarray(candidate.predict(x_val), dtype=float), lower, upper)
                selection.append(
                    {"params": params, "val_mae": float(np.mean(np.abs(y_val.to_numpy() - val_pred)))}
                )
            best_params = candidates[int(np.argmin([entry["val_mae"] for entry in selection]))]
            final_fit_frame = _concat_frames(train, val)

    x_fit, y_fit = prepare_xy(final_fit_frame, features, target)
    if x_fit.empty:
        raise ValueError(f"No rows available to train target '{target}'")
    estimator_name, estimator = make_estimator(params=best_params)
    model = make_pipeline(features, estimator)
    model.fit(x_fit, y_fit)
    pred = np.clip(np.asarray(model.predict(x_eval), dtype=float), lower, upper)
    info = {"estimator": estimator_name, "params": best_params, "candidates": selection}
    return model, eval_frame.loc[x_eval.index].copy(), y_eval, pred, info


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


def _production_features(df: pd.DataFrame, target: str) -> list[str]:
    features = feature_columns(df, target=target)
    excluded = set(_TARGET_HISTORY_FEATURES)
    if target == "utilization":
        excluded.add("generation_mwh")
    if target == "generation_mwh":
        excluded.add("utilization")
    return [column for column in features if column not in excluded]


def _build_metadata(frame: pd.DataFrame, info: dict, test_metrics: dict) -> dict:
    trained_at = datetime.now(timezone.utc)
    return {
        "model_version": trained_at.strftime("%Y%m%d%H%M%S"),
        "trained_at": trained_at.isoformat(),
        "data_start": str(frame["datetime"].min()),
        "data_end": str(frame["datetime"].max()),
        "training_rows": int(len(frame)),
        "estimator": info["estimator"],
        "params": info["params"],
        "test_metrics": test_metrics,
    }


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
    utilization_model, util_eval_frame, y_util_eval, pred_util, util_info = _select_and_fit(
        util_train,
        util_val,
        util_test,
        util_features,
        "utilization",
        (0, 1.2),
    )
    estimator_name = util_info["estimator"]

    actual_generation = util_eval_frame["generation_mwh"].astype(float).to_numpy()
    capacity = util_eval_frame["capacity_mw"].astype(float).to_numpy()
    pred_generation = pred_util * capacity
    if "solar_elevation" in util_eval_frame.columns:
        daytime_mask = (util_eval_frame["solar_elevation"] > 0).to_numpy()
    else:
        daytime_mask = actual_generation > 0

    generation_features = _production_features(supervised, target="generation_mwh")
    generation_model, gen_eval_frame, y_gen_eval, pred_gen_direct, gen_info = _select_and_fit(
        train,
        val,
        test,
        generation_features,
        "generation_mwh",
        (0, None),
    )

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
            "selection": util_info,
            "daytime_generation_metrics": regression_metrics(
                actual_generation[daytime_mask], pred_generation[daytime_mask]
            ),
            "service_metrics": service_metrics(actual_generation, pred_generation, capacity, daytime_mask),
        },
        "direct_generation_model": {
            "generation_metrics": regression_metrics(y_gen_eval, pred_gen_direct),
            "selection": gen_info,
        },
        "linear_generation_baseline": _fit_generation_baseline(train, val, test, generation_features),
    }
    utilization_metadata = _build_metadata(
        utilization_frame,
        util_info,
        {
            "utilization": metrics["utilization_model"]["utilization_metrics"],
            "generation": metrics["utilization_model"]["generation_metrics"],
        },
    )
    generation_metadata = _build_metadata(
        supervised,
        gen_info,
        {"generation": metrics["direct_generation_model"]["generation_metrics"]},
    )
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
            "params": util_info["params"],
            "metadata": utilization_metadata,
        },
        models_dir / "solarcast_utilization_model.pkl",
    )
    joblib.dump(
        {
            "model": generation_model,
            "features": generation_features,
            "target": "generation_mwh",
            "estimator": estimator_name,
            "params": gen_info["params"],
            "metadata": generation_metadata,
        },
        models_dir / "solarcast_generation_model.pkl",
    )

    return metrics


def main() -> None:
    metrics = train_all()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
