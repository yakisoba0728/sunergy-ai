from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred, mape_floor: float = 1e-6) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    mape_mask = np.abs(y_true) > mape_floor
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask]))) if mape_mask.any() else float("nan"),
    }


def write_prediction_plots(results: pd.DataFrame, output_dir: Path, feature_importance: pd.DataFrame | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sample = results.sort_values("datetime").tail(min(len(results), 1000))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sample["datetime"], sample["actual_generation_mwh"], label="Actual", linewidth=1.2)
    ax.plot(sample["datetime"], sample["predicted_generation_mwh"], label="Predicted", linewidth=1.2)
    ax.set_title("SolarCast AI Actual vs Predicted Generation")
    ax.set_xlabel("Datetime")
    ax.set_ylabel("Generation (MWh)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png")
    plt.close(fig)

    if feature_importance is not None and not feature_importance.empty:
        top = feature_importance.sort_values("importance", ascending=False).head(20).sort_values("importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top["feature"], top["importance"])
        ax.set_title("SolarCast AI Feature Importance")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(output_dir / "feature_importance.png")
        plt.close(fig)
