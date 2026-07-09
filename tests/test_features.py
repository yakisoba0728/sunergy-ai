import pandas as pd

from src.features import build_features, feature_columns, time_split


def test_build_features_adds_time_cyclical_and_lag_columns():
    frame = pd.DataFrame(
        {
            "source": ["national_training"] * 3,
            "region": ["제주특별자치도"] * 3,
            "datetime": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"]),
            "capacity_mw": [100.0, 100.0, 100.0],
            "generation_mwh": [0.0, 1.0, 2.0],
            "utilization": [0.0, 0.01, 0.02],
        }
    )

    result = build_features(frame)

    assert {"hour", "month", "sin_hour", "cos_hour", "is_daylight", "lag_1_generation_mwh", "rolling_24_generation_mwh"}.issubset(result.columns)
    assert pd.isna(result.loc[0, "lag_1_generation_mwh"])
    assert result.loc[1, "lag_1_generation_mwh"] == 0.0


def test_time_split_preserves_chronological_order():
    frame = pd.DataFrame({"datetime": pd.date_range("2024-01-01", periods=10, freq="h")})

    train, val, test = time_split(frame, train_size=0.6, val_size=0.2)

    assert len(train) == 6
    assert len(val) == 2
    assert len(test) == 2
    assert train["datetime"].max() < val["datetime"].min()
    assert val["datetime"].max() < test["datetime"].min()


def test_feature_columns_excludes_targets_and_datetime():
    frame = pd.DataFrame(columns=["datetime", "generation_mwh", "utilization", "capacity_mw", "hour", "region"])

    columns = feature_columns(frame, target="utilization")

    assert "datetime" not in columns
    assert "generation_mwh" not in columns
    assert "utilization" not in columns
    assert "capacity_mw" in columns
