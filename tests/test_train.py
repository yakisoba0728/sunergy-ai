import builtins
from pathlib import Path

import numpy as np
import pandas as pd

from src.train import make_estimator, make_preprocessor, prepare_xy, train_all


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


def test_make_estimator_falls_back_when_lightgbm_missing():
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "lightgbm":
            raise ModuleNotFoundError("lightgbm unavailable in test")
        return original_import(name, *args, **kwargs)

    builtins.__import__ = fake_import
    try:
        name, estimator = make_estimator()
    finally:
        builtins.__import__ = original_import

    assert name == "hist_gradient_boosting"
    assert hasattr(estimator, "fit")
    assert hasattr(estimator, "predict")


def test_train_all_uses_time_split_and_excludes_target_null_rows(tmp_path, monkeypatch):
    base = pd.DataFrame(
        {
            "source": ["national_training"] * 8,
            "region": ["제주특별자치도"] * 8,
            "datetime": pd.date_range("2024-01-01 00:00", periods=8, freq="h"),
            "capacity_mw": [100.0, 105.0, 110.0, 115.0, 120.0, 125.0, None, 135.0],
            "generation_mwh": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, None],
            "utilization": [0.10, None, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17],
            "hour": list(range(8)),
        }
    )

    monkeypatch.setattr("src.train.load_raw_sources", lambda root: {"national_training": pd.DataFrame({"raw": [1]})})
    monkeypatch.setattr("src.train.build_model_frame", lambda sources: base.copy())
    monkeypatch.setattr("src.train.build_features", lambda frame: frame.copy())
    monkeypatch.setattr("src.train.make_estimator", lambda random_state=42: ("fake_estimator", object()))
    monkeypatch.setattr("src.train._feature_importance", lambda model: pd.DataFrame())

    split_calls: list[pd.DataFrame] = []

    def spy_time_split(frame: pd.DataFrame, train_size: float = 0.7, val_size: float = 0.15):
        ordered = frame.sort_values(["datetime", "source", "region"], kind="mergesort").reset_index(drop=True)
        split_calls.append(ordered.copy())
        if len(ordered) == 7:
            return ordered.iloc[:3].copy(), ordered.iloc[3:5].copy(), ordered.iloc[5:].copy()
        if len(ordered) == 5:
            return ordered.iloc[:2].copy(), ordered.iloc[2:3].copy(), ordered.iloc[3:].copy()
        raise AssertionError(f"Unexpected split length: {len(ordered)}")

    monkeypatch.setattr("src.train.time_split", spy_time_split)

    prepare_calls: list[dict[str, object]] = []
    original_prepare_xy = prepare_xy

    def spy_prepare_xy(frame: pd.DataFrame, features: list[str], target: str):
        prepare_calls.append(
            {
                "target": target,
                "datetimes": list(frame["datetime"]),
            }
        )
        return original_prepare_xy(frame, features, target)

    monkeypatch.setattr("src.train.prepare_xy", spy_prepare_xy)

    class FakePipeline:
        def __init__(self, prediction_value: float):
            self.prediction_value = prediction_value
            self.fit_records: list[tuple[pd.DataFrame, pd.Series]] = []

        def fit(self, x, y):
            self.fit_records.append((x.copy(), y.copy()))
            return self

        def predict(self, x):
            return np.full(len(x), self.prediction_value, dtype=float)

    pipelines: list[FakePipeline] = []

    def fake_make_pipeline(features, estimator):
        prediction_value = 0.5 if not pipelines else 1.0
        pipeline = FakePipeline(prediction_value)
        pipelines.append(pipeline)
        return pipeline

    monkeypatch.setattr("src.train.make_pipeline", fake_make_pipeline)
    monkeypatch.setattr(
        "src.train.joblib.dump",
        lambda payload, destination: Path(destination).write_text("stub", encoding="utf-8"),
    )

    metrics = train_all(tmp_path)
    predictions = pd.read_csv(tmp_path / "outputs" / "test_predictions.csv")

    assert metrics["project"] == "SolarCast AI"
    assert metrics["estimator"] == "fake_estimator"
    assert "generation_metrics" in metrics["knn_generation_baseline"]
    assert metrics["knn_generation_baseline"]["n_neighbors"] > 0
    assert len(split_calls) == 2
    assert split_calls[0]["datetime"].tolist() == list(base.loc[[0, 1, 2, 3, 4, 5, 6], "datetime"])
    assert split_calls[1]["datetime"].tolist() == list(base.loc[[0, 2, 3, 4, 5], "datetime"])
    assert len(prepare_calls) == 8
    assert prepare_calls[0]["target"] == "utilization"
    assert prepare_calls[0]["datetimes"] == list(base.loc[[0, 2], "datetime"])
    assert prepare_calls[1]["target"] == "utilization"
    assert prepare_calls[1]["datetimes"] == list(base.loc[[4, 5], "datetime"])
    assert prepare_calls[2]["target"] == "generation_mwh"
    assert prepare_calls[2]["datetimes"] == list(base.loc[[0, 1, 2], "datetime"])
    assert prepare_calls[3]["target"] == "generation_mwh"
    assert prepare_calls[3]["datetimes"] == list(base.loc[[5, 6], "datetime"])
    assert prepare_calls[4]["target"] == "generation_mwh"
    assert prepare_calls[4]["datetimes"] == list(base.loc[[0, 1, 2], "datetime"])
    assert prepare_calls[5]["target"] == "generation_mwh"
    assert prepare_calls[5]["datetimes"] == list(base.loc[[5, 6], "datetime"])
    assert prepare_calls[6]["target"] == "generation_mwh"
    assert prepare_calls[6]["datetimes"] == list(base.loc[[0, 1, 2], "datetime"])
    assert prepare_calls[7]["target"] == "generation_mwh"
    assert prepare_calls[7]["datetimes"] == list(base.loc[[5, 6], "datetime"])
    assert pipelines[0].fit_records[0][1].notna().all()
    assert pipelines[1].fit_records[0][1].notna().all()
    assert np.allclose(
        predictions["predicted_generation_mwh"],
        predictions["predicted_utilization"] * predictions["capacity_mw"],
    )
    assert (tmp_path / "models" / "solarcast_utilization_model.pkl").is_file()
    assert (tmp_path / "models" / "solarcast_generation_model.pkl").is_file()
    assert (tmp_path / "models" / "solarcast_knn_generation_model.pkl").is_file()
    assert (tmp_path / "outputs" / "metrics.json").is_file()
    assert (tmp_path / "outputs" / "test_predictions.csv").is_file()
    assert (tmp_path / "outputs" / "knn_test_predictions.csv").is_file()
    assert (tmp_path / "outputs" / "figures" / "actual_vs_predicted.png").is_file()
    assert (tmp_path / "outputs" / "error_by_region.csv").is_file()
    assert (tmp_path / "outputs" / "error_by_hour.csv").is_file()
    assert (tmp_path / "outputs" / "knn_error_by_region.csv").is_file()
    assert (tmp_path / "outputs" / "knn_error_by_hour.csv").is_file()


def test_train_all_excludes_target_history_features_from_serialized_bundles(tmp_path, monkeypatch):
    base = pd.DataFrame(
        {
            "source": ["national_training"] * 6,
            "region": ["제주특별자치도"] * 6,
            "datetime": pd.date_range("2024-01-01 00:00", periods=6, freq="h"),
            "capacity_mw": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "generation_mwh": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "utilization": [0.10, 0.11, 0.12, 0.13, 0.14, 0.15],
            "hour": list(range(6)),
            "lag_1_generation_mwh": [np.nan, 10.0, 11.0, 12.0, 13.0, 14.0],
            "rolling_24_generation_mwh": [np.nan, 10.0, 10.5, 11.0, 11.5, 12.0],
        }
    )

    monkeypatch.setattr("src.train.load_raw_sources", lambda root: {"national_training": pd.DataFrame({"raw": [1]})})
    monkeypatch.setattr("src.train.build_model_frame", lambda sources: base.copy())
    monkeypatch.setattr("src.train.build_features", lambda frame: frame.copy())
    monkeypatch.setattr("src.train.make_estimator", lambda random_state=42: ("fake_estimator", object()))
    monkeypatch.setattr("src.train._feature_importance", lambda model: pd.DataFrame())

    class FakePipeline:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.ones(len(x), dtype=float) * 0.5

    monkeypatch.setattr("src.train.make_pipeline", lambda features, estimator: FakePipeline())

    dumped_payloads: dict[str, dict] = {}

    def capture_dump(payload, destination):
        dumped_payloads[Path(destination).name] = payload
        Path(destination).write_text("stub", encoding="utf-8")

    monkeypatch.setattr("src.train.joblib.dump", capture_dump)

    train_all(tmp_path)

    utilization_features = dumped_payloads["solarcast_utilization_model.pkl"]["features"]
    generation_features = dumped_payloads["solarcast_generation_model.pkl"]["features"]
    knn_features = dumped_payloads["solarcast_knn_generation_model.pkl"]["features"]

    assert "lag_1_generation_mwh" not in utilization_features
    assert "rolling_24_generation_mwh" not in utilization_features
    assert "lag_1_generation_mwh" not in generation_features
    assert "rolling_24_generation_mwh" not in generation_features
    assert "lag_1_generation_mwh" not in knn_features
    assert "rolling_24_generation_mwh" not in knn_features
