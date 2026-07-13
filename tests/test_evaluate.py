from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import regression_metrics, write_prediction_plots


def test_regression_metrics_excludes_zero_actuals_from_mape():
    metrics = regression_metrics(np.array([0.0, 10.0, 20.0]), np.array([5.0, 12.0, 18.0]))

    assert round(metrics["mae"], 4) == 3.0
    assert round(metrics["mape"], 4) == 0.15
    assert "rmse" in metrics
    assert "r2" in metrics


def test_regression_metrics_excludes_near_zero_actuals_from_mape():
    metrics = regression_metrics(
        np.array([1e-8, 10.0, 20.0]),
        np.array([5.0, 12.0, 18.0]),
        mape_floor=1e-6,
    )

    assert round(metrics["mae"], 4) == 3.0
    assert round(metrics["mape"], 4) == 0.15


def test_regression_metrics_returns_nan_when_no_finite_pairs_remain():
    metrics = regression_metrics(np.array([np.nan, np.inf]), np.array([1.0, 2.0]))

    assert all(np.isnan(metrics[key]) for key in ("mae", "rmse", "r2", "mape"))


def test_write_prediction_plots_writes_plots_and_error_summaries(tmp_path: Path):
    results = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2026-07-01 00:00:00",
                    "2026-07-01 01:00:00",
                    "2026-07-01 02:00:00",
                    "2026-07-01 03:00:00",
                ]
            ),
            "region": ["north", "north", "south", "south"],
            "actual_generation_mwh": [10.0, 0.0, 15.0, 20.0],
            "predicted_generation_mwh": [11.0, 5.0, 12.0, 19.0],
        }
    )
    feature_importance = pd.DataFrame({"feature": ["temp", "cloud_cover"], "importance": [0.8, 0.2]})

    write_prediction_plots(
        results,
        tmp_path / "figures",
        summary_output_dir=tmp_path,
        feature_importance=feature_importance,
    )

    assert (tmp_path / "figures" / "actual_vs_predicted.png").is_file()
    assert (tmp_path / "figures" / "feature_importance.png").is_file()
    assert (tmp_path / "error_by_region.csv").is_file()
    assert (tmp_path / "error_by_hour.csv").is_file()

    region_summary = pd.read_csv(tmp_path / "error_by_region.csv")
    hour_summary = pd.read_csv(tmp_path / "error_by_hour.csv")

    assert set(region_summary.columns) == {"region", "count", "mae", "rmse", "mape"}
    assert set(hour_summary.columns) == {"hour", "count", "mae", "rmse", "mape"}
    assert sorted(region_summary["region"].tolist()) == ["north", "south"]
    assert sorted(hour_summary["hour"].tolist()) == [0, 1, 2, 3]


from src.evaluate import service_metrics


def test_service_metrics_computes_nmae_and_daytime_tolerance_rate():
    y_true = np.array([0.0, 50.0, 60.0, 10.0])
    y_pred = np.array([0.0, 53.0, 70.0, 11.0])
    capacity = np.array([100.0, 100.0, 100.0, 100.0])
    daytime = np.array([False, True, True, True])

    metrics = service_metrics(y_true, y_pred, capacity, daytime)

    assert round(metrics["nmae_pct"], 4) == 3.5
    assert round(metrics["within_5pct_capacity"], 4) == round(2 / 3, 4)
    assert metrics["daytime_rows"] == 3


def test_service_metrics_ignores_rows_without_positive_capacity():
    y_true = np.array([50.0, 60.0])
    y_pred = np.array([55.0, 70.0])
    capacity = np.array([0.0, 100.0])
    daytime = np.array([True, True])

    metrics = service_metrics(y_true, y_pred, capacity, daytime)

    assert round(metrics["nmae_pct"], 4) == 10.0
    assert metrics["daytime_rows"] == 1


def test_service_metrics_returns_nan_when_nothing_valid():
    metrics = service_metrics(np.array([np.nan]), np.array([1.0]), np.array([100.0]), np.array([True]))

    assert np.isnan(metrics["nmae_pct"])
    assert np.isnan(metrics["within_5pct_capacity"])
    assert metrics["daytime_rows"] == 0
