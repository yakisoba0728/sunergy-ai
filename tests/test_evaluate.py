import numpy as np

from src.evaluate import regression_metrics


def test_regression_metrics_excludes_zero_actuals_from_mape():
    metrics = regression_metrics(np.array([0.0, 10.0, 20.0]), np.array([5.0, 12.0, 18.0]))

    assert round(metrics["mae"], 4) == 3.0
    assert round(metrics["mape"], 4) == 0.15
    assert "rmse" in metrics
    assert "r2" in metrics
