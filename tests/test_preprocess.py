from src.preprocess import build_model_frame, normalize_region, standardize_source

import pandas as pd


def test_normalize_region_maps_short_names_to_full_names():
    assert normalize_region("전남") == "전라남도"
    assert normalize_region("제주") == "제주특별자치도"
    assert normalize_region("서울특별시") == "서울특별시"


def test_normalize_region_preserves_missing_values():
    nan_value = float("nan")

    assert pd.isna(normalize_region(nan_value))
    assert normalize_region(pd.NA) is pd.NA


def test_standardize_kpx_filters_wind_and_creates_datetime():
    raw = pd.DataFrame(
        {
            "거래일": ["2025-01-01", "2025-01-01"],
            "거래시간": [1, 1],
            "지역": ["제주특별자치도", "제주특별자치도"],
            "연료원": ["태양광", "풍력"],
            "전력거래량(MWh)": [10.0, 20.0],
        }
    )

    result = standardize_source("kpx_2025", raw)

    assert len(result) == 1
    assert result.loc[0, "generation_mwh"] == 10.0
    assert result.loc[0, "datetime"] == pd.Timestamp("2025-01-01 00:00:00")


def test_standardize_jeju_training_defaults_missing_region_to_jeju():
    raw = pd.DataFrame(
        {
            "일자 및 시각": ["2024-01-01 10:00", "2024-01-01 11:00"],
            "태양광 발전량 합계(MWh)": [10.0, 12.0],
        }
    )

    result = standardize_source("jeju_training", raw)

    assert result["region"].tolist() == ["제주특별자치도", "제주특별자치도"]


def test_build_model_frame_computes_utilization_and_aggregates_duplicate_keys():
    raw = pd.DataFrame(
        {
            "시도명": ["제주", "제주"],
            "발전일자": ["2024-01-01 10:00", "2024-01-01 10:00"],
            "설비용량(MW)": [100.0, 100.0],
            "기온": [5.0, 7.0],
            "발전량(MWh)": [10.0, 14.0],
        }
    )

    result = build_model_frame({"national_training": raw})

    assert len(result) == 1
    assert result.loc[0, "region"] == "제주특별자치도"
    assert result.loc[0, "generation_mwh"] == 12.0
    assert result.loc[0, "temperature"] == 6.0
    assert result.loc[0, "utilization"] == 0.12


def test_build_model_frame_drops_missing_generation_but_keeps_missing_utilization():
    raw = pd.DataFrame(
        {
            "시도명": ["제주", "제주"],
            "발전일자": ["2024-01-01 10:00", "2024-01-01 11:00"],
            "설비용량(MW)": [100.0, None],
            "발전량(MWh)": [None, 15.0],
        }
    )

    result = build_model_frame({"national_training": raw})

    assert len(result) == 1
    assert result.loc[0, "datetime"] == pd.Timestamp("2024-01-01 11:00:00")
    assert result.loc[0, "generation_mwh"] == 15.0
    assert pd.isna(result.loc[0, "utilization"])


def test_build_model_frame_drops_negative_generation_rows():
    raw = pd.DataFrame(
        {
            "시도명": ["제주", "제주"],
            "발전일자": ["2024-01-01 10:00", "2024-01-01 11:00"],
            "설비용량(MW)": [100.0, 100.0],
            "발전량(MWh)": [-1.0, 12.0],
        }
    )

    result = build_model_frame({"national_training": raw})

    assert len(result) == 1
    assert result.loc[0, "datetime"] == pd.Timestamp("2024-01-01 11:00:00")
    assert result.loc[0, "generation_mwh"] == 12.0
