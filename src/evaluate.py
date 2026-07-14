"""회귀 모델의 수치 지표와 진단용 표·그래프를 생성한다."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred, mape_floor: float = 1e-6) -> dict[str, float]:
    """유효한 실제값·예측값 쌍에서 MAE, RMSE, R², MAPE를 계산한다."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    if y_true.size == 0:
        nan = float("nan")
        return {"mae": nan, "rmse": nan, "r2": nan, "mape": nan}

    # 태양광 야간값처럼 실제값이 0에 가까우면 MAPE가 무한히 커지므로 제외한다.
    mape_mask = np.abs(y_true) > mape_floor
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if y_true.size > 1 else float("nan"),
        "mape": float(np.mean(np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask]))) if mape_mask.any() else float("nan"),
    }


def service_metrics(y_true, y_pred, capacity, daytime_mask, tolerance: float = 0.05) -> dict[str, float]:
    """설비용량 기준 nMAE와 주간 허용오차 충족률을 계산한다.

    nMAE는 행별 비율 평균이 아니라 전체 평균 절대오차를 평균 설비용량으로
    나눈 값이다. 작은 발전소 행이 지표를 과도하게 좌우하지 않게 하기 위함이다.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    capacity = np.asarray(capacity, dtype=float)
    daytime_mask = np.asarray(daytime_mask, dtype=bool)
    valid = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(capacity) & (capacity > 0)
    if not valid.any():
        nan = float("nan")
        return {"nmae_pct": nan, "within_5pct_capacity": nan, "daytime_rows": 0}

    errors = np.abs(y_true[valid] - y_pred[valid])
    nmae_pct = float(errors.mean() / capacity[valid].mean() * 100)
    day = valid & daytime_mask
    if day.any():
        day_errors = np.abs(y_true[day] - y_pred[day])
        within = float((day_errors <= tolerance * capacity[day]).mean())
    else:
        within = float("nan")
    return {"nmae_pct": nmae_pct, "within_5pct_capacity": within, "daytime_rows": int(day.sum())}


def _group_error_summary(
    results: pd.DataFrame,
    group_name: str,
    group_values: pd.Series,
    mape_floor: float = 1e-6,
) -> pd.DataFrame:
    """지역·시간처럼 지정한 그룹별 회귀 오차 요약표를 만든다."""
    frame = pd.DataFrame(
        {
            group_name: group_values,
            "actual_generation_mwh": results["actual_generation_mwh"],
            "predicted_generation_mwh": results["predicted_generation_mwh"],
        }
    )
    frame = frame[np.isfinite(frame["actual_generation_mwh"]) & np.isfinite(frame["predicted_generation_mwh"])].copy()
    if frame.empty:
        return pd.DataFrame(columns=[group_name, "count", "mae", "rmse", "mape"])

    summaries: list[dict[str, float | int | str]] = []
    for group_value, group_frame in frame.groupby(group_name, dropna=False, sort=False):
        metrics = regression_metrics(
            group_frame["actual_generation_mwh"].to_numpy(),
            group_frame["predicted_generation_mwh"].to_numpy(),
            mape_floor=mape_floor,
        )
        summaries.append(
            {
                group_name: group_value,
                "count": int(len(group_frame)),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "mape": metrics["mape"],
            }
        )

    return pd.DataFrame(summaries)


def write_error_summaries(results: pd.DataFrame, output_dir: Path) -> None:
    """예측 결과에 존재하는 지역·시간 열을 찾아 그룹별 CSV를 저장한다."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if "region" in results.columns:
        region_summary = _group_error_summary(results, "region", results["region"])
        region_summary.to_csv(output_dir / "error_by_region.csv", index=False)

    if "hour" in results.columns:
        hour_values = results["hour"]
    elif "datetime" in results.columns:
        hour_values = pd.to_datetime(results["datetime"], errors="coerce").dt.hour
    else:
        hour_values = None

    if hour_values is not None:
        hour_summary = _group_error_summary(results, "hour", hour_values)
        hour_summary.to_csv(output_dir / "error_by_hour.csv", index=False)


def write_prediction_plots(
    results: pd.DataFrame,
    output_dir: Path,
    feature_importance: pd.DataFrame | None = None,
    summary_output_dir: Path | None = None,
) -> None:
    """실제-예측 비교와 중요도 그래프를 저장하고 오차 요약 CSV도 생성한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_dir = output_dir if summary_output_dir is None else Path(summary_output_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    # 전체 데이터가 너무 많아도 그래프를 읽을 수 있도록 최신 1,000행만 그린다.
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

    write_error_summaries(results, summary_dir)
