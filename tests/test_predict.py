from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.predict import load_model_bundle, predict_generation


class ConstantModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, rows):
        return [self.value] * len(rows)


def test_predict_generation_converts_utilization_to_generation():
    bundle = {
        "model": ConstantModel(0.25),
        "features": ["capacity_mw"],
        "target": "utilization",
        "estimator": "test",
    }
    rows = pd.DataFrame({"capacity_mw": [100.0, 200.0]})

    result = predict_generation(bundle, rows)

    assert list(result["predicted_utilization"]) == [0.25, 0.25]
    assert list(result["predicted_generation_mwh"]) == [25.0, 50.0]
    assert list(result["estimator"]) == ["test", "test"]


def test_predict_generation_raises_clear_error_when_utilization_capacity_missing():
    bundle = {
        "model": ConstantModel(0.25),
        "features": ["capacity_mw"],
        "target": "utilization",
        "estimator": "test",
    }
    rows = pd.DataFrame({"source": ["manual"]})

    with pytest.raises(ValueError, match="capacity_mw"):
        predict_generation(bundle, rows)


def test_predict_generation_builds_missing_time_features_for_manual_rows():
    bundle = {
        "model": ConstantModel(12.5),
        "features": [
            "source",
            "region",
            "capacity_mw",
            "year",
            "month",
            "hour",
            "lag_1_generation_mwh",
            "rolling_24_generation_mwh",
        ],
        "target": "generation_mwh",
        "estimator": "test",
    }
    rows = pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2024-06-01 13:00:00")],
            "source": ["manual"],
            "region": ["제주특별자치도"],
            "capacity_mw": [50.0],
        }
    )

    result = predict_generation(bundle, rows)

    assert result.loc[0, "predicted_generation_mwh"] == 12.5
    assert result.loc[0, "predicted_utilization"] == pytest.approx(0.25)


def test_predict_generation_clips_direct_generation_and_avoids_divide_by_zero():
    bundle = {
        "model": ConstantModel(-5.0),
        "features": ["capacity_mw"],
        "target": "generation_mwh",
        "estimator": "test",
    }
    rows = pd.DataFrame({"capacity_mw": [0.0]})

    result = predict_generation(bundle, rows)

    assert result.loc[0, "predicted_generation_mwh"] == 0.0
    assert pd.isna(result.loc[0, "predicted_utilization"])


def test_load_model_bundle_reads_joblib_bundle(tmp_path: Path):
    model_path = tmp_path / "bundle.pkl"
    bundle = {
        "model": "sentinel",
        "features": ["capacity_mw"],
        "target": "utilization",
        "estimator": "test",
    }
    joblib.dump(bundle, model_path)

    loaded = load_model_bundle(model_path)

    assert loaded == bundle
