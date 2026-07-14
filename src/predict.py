"""저장된 모델 번들을 검증하고 입력 행을 시간당 발전량 예측으로 변환한다."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


_TIME_IDENTITY_COLUMNS = {"datetime", "source", "region"}
_ROW_ORDER_COLUMN = "__predict_row_order__"
_ENGINEERED_FEATURE_COLUMNS = {
    "year",
    "month",
    "day",
    "hour",
    "dayofweek",
    "is_weekend",
    "dayofyear",
    "season",
    "is_daylight",
    "sin_hour",
    "cos_hour",
    "sin_dayofyear",
    "cos_dayofyear",
    "solar_elevation",
    "extraterrestrial_radiation",
    "lag_1_generation_mwh",
    "rolling_24_generation_mwh",
}

_RANGE_CHECKS: tuple[tuple[str, float, float | None, str], ...] = (
    ("humidity", 0.0, 100.0, "습도"),
    ("cloud_cover", 0.0, 10.0, "전운량"),
    ("rainfall", 0.0, None, "강수량"),
    ("wind_speed", 0.0, None, "풍속"),
)


def _trained_regions(bundle: dict) -> set[str] | None:
    """학습된 one-hot encoder에서 지역 범주를 찾고, 구조가 다르면 검사를 생략한다."""
    model = bundle.get("model")
    named_steps = getattr(model, "named_steps", None)
    if not named_steps or "preprocess" not in named_steps:
        return None
    preprocess = named_steps["preprocess"]
    try:
        encoder = preprocess.named_transformers_["categorical"]
        categorical_columns = list(preprocess.transformers_[0][2])
        region_index = categorical_columns.index("region")
        return set(encoder.categories_[region_index])
    except (AttributeError, KeyError, ValueError, IndexError):
        return None


def validate_rows(bundle: dict, rows: pd.DataFrame) -> list[str]:
    """예측은 계속 허용하되 정확도를 낮출 수 있는 입력 문제를 한국어로 알린다."""
    warnings: list[str] = []
    for column, lower, upper, label in _RANGE_CHECKS:
        if column not in rows.columns:
            continue
        values = pd.to_numeric(rows[column], errors="coerce")
        out_of_range = values < lower if upper is None else (values < lower) | (values > upper)
        if out_of_range.fillna(False).any():
            bounds = f"{lower:g} 이상" if upper is None else f"{lower:g}~{upper:g}"
            warnings.append(
                f"{label}({column}) 값이 유효 범위({bounds})를 벗어났습니다. 예측 정확도가 낮아질 수 있습니다."
            )
    trained_regions = _trained_regions(bundle)
    if trained_regions is not None and "region" in rows.columns:
        unknown = sorted(set(rows["region"].dropna()) - trained_regions)
        if unknown:
            warnings.append(
                f"학습 데이터에 없던 지역입니다: {', '.join(unknown)}. 지역 특성이 반영되지 않은 평균적인 예측이 됩니다."
            )
    missing = [
        feature
        for feature in bundle.get("features", [])
        if feature not in _ENGINEERED_FEATURE_COLUMNS and feature not in rows.columns
    ]
    if missing:
        warnings.append(
            f"입력에 없는 값: {', '.join(missing)}. 학습 데이터 중앙값으로 대치되어 정확도가 낮아질 수 있습니다."
        )
    return warnings


def load_model_bundle(path: Path) -> dict:
    """joblib로 저장한 모델과 피처·타깃 메타데이터 묶음을 읽는다."""
    return joblib.load(Path(path))


def _needs_feature_build(features: list[str], frame: pd.DataFrame) -> bool:
    """시간 식별 열이 있고 모델이 파생 피처를 요구하는지 확인한다."""
    return _TIME_IDENTITY_COLUMNS.issubset(frame.columns) and any(
        feature in _ENGINEERED_FEATURE_COLUMNS for feature in features
    )


def _prepare_feature_frame(features: list[str], rows: pd.DataFrame) -> pd.DataFrame:
    """필요한 파생 피처와 누락 열을 채워 모델 입력 순서를 맞춘다."""
    frame = rows.copy()
    if _needs_feature_build(features, frame):
        # build_features가 시간순으로 정렬하므로 임시 번호를 붙여 호출자 행 순서를 복원한다.
        frame[_ROW_ORDER_COLUMN] = np.arange(len(frame))
        if "generation_mwh" not in frame.columns:
            frame["generation_mwh"] = 0.0
        frame = build_features(frame)
        frame = frame.sort_values(_ROW_ORDER_COLUMN, kind="mergesort").reset_index(drop=True)
        frame = frame.drop(columns=[_ROW_ORDER_COLUMN])
    # 학습 당시 있었지만 수동 입력에 없는 기상 열은 NaN으로 두어 imputer가 처리하게 한다.
    for feature in features:
        if feature not in frame.columns:
            frame[feature] = np.nan
    return frame


def _safe_capacity(frame: pd.DataFrame, *, require_positive: bool = False) -> pd.Series:
    """이용률을 발전량으로 바꿀 수 있도록 설비용량 열과 양수 조건을 검증한다."""
    if "capacity_mw" not in frame.columns:
        raise ValueError("capacity_mw is required to convert utilization predictions into generation.")
    capacity = frame["capacity_mw"].astype(float)
    if require_positive:
        invalid_capacity = capacity.isna() | (capacity <= 0)
        if invalid_capacity.any():
            raise ValueError("capacity_mw must be positive for utilization predictions.")
    return capacity


def predict_generation(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """번들 타깃에 맞춰 모델 출력을 시간당 발전량과 이용률로 정규화한다.

    이용률 모델은 예측값을 물리적으로 허용한 0~1.2 범위로 제한한 뒤 설비용량을
    곱한다. 직접 발전량 모델은 음수만 0으로 제한하고 용량이 있으면 이용률도 계산한다.
    """
    features = bundle["features"]
    target = bundle["target"]
    model = bundle["model"]

    frame = _prepare_feature_frame(features, rows)
    predictions = np.asarray(model.predict(frame[features]), dtype=float)

    result = rows.copy()
    estimator = bundle.get("estimator", "unknown")

    if target == "utilization":
        capacity = _safe_capacity(result, require_positive=True)
        # 순간 과발전을 조금 허용하되 비현실적인 외삽은 막는다.
        utilization = np.clip(predictions, 0, 1.2)
        result["predicted_utilization"] = utilization
        result["predicted_generation_mwh"] = utilization * capacity
    elif target == "generation_mwh":
        generation = np.clip(predictions, 0, None)
        result["predicted_generation_mwh"] = generation
        if "capacity_mw" in result.columns:
            capacity = result["capacity_mw"].astype(float)
            safe_capacity = capacity.where(capacity != 0)
            result["predicted_utilization"] = generation / safe_capacity
        else:
            result["predicted_utilization"] = np.nan
    else:
        raise ValueError(f"Unsupported prediction target: {target}")

    result["estimator"] = estimator
    return result
