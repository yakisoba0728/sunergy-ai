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


def test_time_split_orders_tied_timestamps_by_source_then_region():
    frame = pd.DataFrame(
        {
            "source": ["beta", "beta", "alpha", "alpha", "beta", "alpha"],
            "region": ["south", "north", "south", "north", "south", "north"],
            "datetime": pd.to_datetime(
                [
                    "2024-01-01 00:00",
                    "2024-01-01 00:00",
                    "2024-01-01 00:00",
                    "2024-01-01 00:00",
                    "2024-01-01 01:00",
                    "2024-01-01 01:00",
                ]
            ),
        }
    )

    train, val, test = time_split(frame, train_size=0.5, val_size=0.25)
    ordered = pd.concat([train, val, test], ignore_index=True)

    assert ordered[["source", "region"]].to_dict("records") == [
        {"source": "alpha", "region": "north"},
        {"source": "alpha", "region": "south"},
        {"source": "beta", "region": "north"},
        {"source": "beta", "region": "south"},
        {"source": "alpha", "region": "north"},
        {"source": "beta", "region": "south"},
    ]


def test_time_split_keeps_identical_timestamps_in_single_split():
    frame = pd.DataFrame(
        {
            "source": ["alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta"],
            "region": ["north", "north", "south", "south", "east", "east", "west", "west"],
            "datetime": pd.to_datetime(
                [
                    "2024-01-01 00:00",
                    "2024-01-01 00:00",
                    "2024-01-01 01:00",
                    "2024-01-01 01:00",
                    "2024-01-01 02:00",
                    "2024-01-01 02:00",
                    "2024-01-01 03:00",
                    "2024-01-01 03:00",
                ]
            ),
        }
    )

    train, val, test = time_split(frame, train_size=0.5, val_size=0.25)

    assert set(train["datetime"]) == {
        pd.Timestamp("2024-01-01 00:00"),
        pd.Timestamp("2024-01-01 01:00"),
    }
    assert set(val["datetime"]) == {pd.Timestamp("2024-01-01 02:00")}
    assert set(test["datetime"]) == {pd.Timestamp("2024-01-01 03:00")}


def test_build_features_orders_chronologically_then_source_then_region():
    frame = pd.DataFrame(
        {
            "source": ["beta", "alpha", "beta", "alpha"],
            "region": ["south", "north", "north", "south"],
            "datetime": pd.to_datetime(
                [
                    "2024-01-01 00:00",
                    "2024-01-01 01:00",
                    "2024-01-01 00:00",
                    "2024-01-01 00:00",
                ]
            ),
            "capacity_mw": [100.0, 100.0, 100.0, 100.0],
            "generation_mwh": [3.0, 4.0, 2.0, 1.0],
            "utilization": [0.03, 0.04, 0.02, 0.01],
        }
    )

    result = build_features(frame)

    assert result[["datetime", "source", "region", "generation_mwh"]].to_dict("records") == [
        {
            "datetime": pd.Timestamp("2024-01-01 00:00"),
            "source": "alpha",
            "region": "south",
            "generation_mwh": 1.0,
        },
        {
            "datetime": pd.Timestamp("2024-01-01 00:00"),
            "source": "beta",
            "region": "north",
            "generation_mwh": 2.0,
        },
        {
            "datetime": pd.Timestamp("2024-01-01 00:00"),
            "source": "beta",
            "region": "south",
            "generation_mwh": 3.0,
        },
        {
            "datetime": pd.Timestamp("2024-01-01 01:00"),
            "source": "alpha",
            "region": "north",
            "generation_mwh": 4.0,
        },
    ]


def test_feature_columns_excludes_targets_and_datetime():
    frame = pd.DataFrame(columns=["datetime", "generation_mwh", "utilization", "capacity_mw", "hour", "region"])

    columns = feature_columns(frame, target="utilization")

    assert "datetime" not in columns
    assert "generation_mwh" not in columns
    assert "utilization" not in columns
    assert "capacity_mw" in columns
