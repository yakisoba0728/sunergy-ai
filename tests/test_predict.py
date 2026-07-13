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


@pytest.mark.parametrize("capacity_mw", [0.0, -10.0])
def test_predict_generation_rejects_non_positive_capacity_for_utilization(capacity_mw: float):
    bundle = {
        "model": ConstantModel(0.25),
        "features": ["capacity_mw"],
        "target": "utilization",
        "estimator": "test",
    }
    rows = pd.DataFrame({"capacity_mw": [capacity_mw]})

    with pytest.raises(ValueError, match="positive"):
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


def test_predict_generation_preserves_original_row_order_after_feature_build():
    class HourModel:
        def predict(self, rows):
            return rows["hour"].astype(float).to_numpy()

    bundle = {
        "model": HourModel(),
        "features": ["source", "region", "hour"],
        "target": "generation_mwh",
        "estimator": "test",
    }
    rows = pd.DataFrame(
        {
            "datetime": [
                pd.Timestamp("2024-06-01 03:00:00"),
                pd.Timestamp("2024-06-01 01:00:00"),
            ],
            "source": ["manual", "manual"],
            "region": ["제주특별자치도", "제주특별자치도"],
            "capacity_mw": [50.0, 50.0],
        }
    )

    result = predict_generation(bundle, rows)

    assert list(result["predicted_generation_mwh"]) == [3.0, 1.0]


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


def test_predict_generation_builds_solar_geometry_for_manual_rows():
    class ElevationSignModel:
        def predict(self, rows):
            return (rows["solar_elevation"] > 0).astype(float).to_numpy()

    bundle = {
        "model": ElevationSignModel(),
        "features": ["source", "region", "solar_elevation"],
        "target": "generation_mwh",
        "estimator": "test",
    }
    rows = pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2024-06-01 13:00:00"), pd.Timestamp("2024-06-01 01:00:00")],
            "source": ["manual", "manual"],
            "region": ["제주특별자치도", "제주특별자치도"],
            "capacity_mw": [50.0, 50.0],
        }
    )

    result = predict_generation(bundle, rows)

    assert list(result["predicted_generation_mwh"]) == [1.0, 0.0]
