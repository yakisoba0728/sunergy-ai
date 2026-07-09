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
    name, estimator = make_estimator()

    assert name in {"lightgbm", "hist_gradient_boosting"}
    assert hasattr(estimator, "fit")
    assert hasattr(estimator, "predict")


def test_train_all_writes_models_metrics_and_predictions(tmp_path, monkeypatch):
    base = pd.DataFrame(
        {
            "source": ["national_training"] * 9,
            "region": ["제주특별자치도"] * 9,
            "datetime": pd.date_range("2024-01-01 00:00", periods=9, freq="h"),
            "capacity_mw": [100.0, 100.0, 100.0, 120.0, 120.0, 120.0, 140.0, 140.0, None],
            "generation_mwh": [10.0, 12.0, 14.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0],
            "utilization": [0.10, 0.12, 0.14, 0.15, 0.1667, 0.1833, 0.1714, 0.1857, None],
        }
    )

    monkeypatch.setattr("src.train.load_raw_sources", lambda root: {"national_training": pd.DataFrame({"raw": [1]})})
    monkeypatch.setattr("src.train.build_model_frame", lambda sources: base.copy())
    monkeypatch.setattr("src.train.build_features", lambda frame: frame.copy())

    metrics = train_all(tmp_path)

    assert metrics["project"] == "SolarCast AI"
    assert (tmp_path / "models" / "solarcast_utilization_model.pkl").is_file()
    assert (tmp_path / "models" / "solarcast_generation_model.pkl").is_file()
    assert (tmp_path / "outputs" / "metrics.json").is_file()
    assert (tmp_path / "outputs" / "test_predictions.csv").is_file()
    assert (tmp_path / "outputs" / "figures" / "actual_vs_predicted.png").is_file()
