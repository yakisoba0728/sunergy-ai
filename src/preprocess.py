"""다섯 원천 데이터의 서로 다른 한글 스키마를 공통 모델 스키마로 통합한다."""

from __future__ import annotations

import numpy as np
import pandas as pd


REGION_NORMALIZATION = {
    "강원": "강원도",
    "경기": "경기도",
    "경남": "경상남도",
    "경북": "경상북도",
    "광주": "광주광역시",
    "대구": "대구광역시",
    "대전": "대전광역시",
    "부산": "부산광역시",
    "서울": "서울특별시",
    "세종": "세종특별자치시",
    "울산": "울산광역시",
    "인천": "인천광역시",
    "전남": "전라남도",
    "전북": "전라북도",
    "제주": "제주특별자치도",
    "충남": "충청남도",
    "충북": "충청북도",
}

BASE_COLUMNS = [
    "source",
    "datetime",
    "region",
    "temperature",
    "rainfall",
    "humidity",
    "snowfall",
    "wind_speed",
    "wind_direction",
    "cloud_cover",
    "sunshine",
    "solar_radiation",
    "extra_solar_radiation",
    "capacity_mw",
    "generation_mwh",
]


def normalize_region(value):
    """시도 약칭을 정식 명칭으로 바꾸고 알 수 없는 값은 그대로 보존한다."""
    if pd.isna(value):
        return value
    text = str(value).strip()
    return REGION_NORMALIZATION.get(text, text)


def _empty_standard_frame(source: str, rows: int) -> pd.DataFrame:
    """원천에 없는 열도 포함한 고정 스키마 프레임을 만든다."""
    frame = pd.DataFrame(index=range(rows), columns=BASE_COLUMNS)
    frame["source"] = source
    return frame


def _to_numeric(frame: pd.DataFrame) -> pd.DataFrame:
    """식별 열을 제외한 모델 입력을 숫자로 변환하고 실패값은 결측 처리한다."""
    for column in BASE_COLUMNS:
        if column not in {"source", "datetime", "region"} and column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def standardize_source(source: str, df: pd.DataFrame) -> pd.DataFrame:
    """원천별 열 이름과 시간 표현을 `BASE_COLUMNS` 스키마로 변환한다.

    원천에 존재하지 않는 관측치는 빈 표에서 시작하므로 NaN으로 남는다. 이후
    학습 파이프라인의 중앙값 대치가 이 결측을 일관되게 처리한다.
    """
    out = _empty_standard_frame(source, len(df))
    if source == "gwangju_ml":
        out["datetime"] = pd.to_datetime(df.get("일시"), errors="coerce")
        out["region"] = "광주광역시"
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강수량")
        out["humidity"] = df.get("습도")
        out["wind_speed"] = df.get("풍속")
        out["wind_direction"] = df.get("풍향")
        out["cloud_cover"] = df.get("전운량")
        out["sunshine"] = df.get("일조")
        out["solar_radiation"] = df.get("일사")
        out["generation_mwh"] = df.get("발전량(Target)")
    elif source == "jeju_training":
        out["datetime"] = pd.to_datetime(df.get("일자 및 시각"), errors="coerce")
        out["region"] = df["시도명"].map(normalize_region) if "시도명" in df else "제주특별자치도"
        out["capacity_mw"] = df.get("태양광설비용량(MW)")
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강수량(mm)")
        out["humidity"] = df.get("습도")
        out["snowfall"] = df.get("적설(cm)")
        out["wind_speed"] = df.get("풍속")
        out["cloud_cover"] = df.get("전운량(10분위)")
        out["sunshine"] = df.get("일조(hr)")
        out["extra_solar_radiation"] = df.get("대기권밖일사량")
        out["solar_radiation"] = df.get("지표면일사량")
        out["generation_mwh"] = df.get("태양광 발전량 합계(MWh)")
    elif source == "jeju_status":
        out["datetime"] = pd.to_datetime(df.get("일시"), errors="coerce")
        out["region"] = "제주특별자치도"
        out["capacity_mw"] = df.get("태양광 설비용량(MW)")
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강수량(mm)")
        out["humidity"] = df.get("습도")
        out["snowfall"] = df.get("적설(cm)")
        out["cloud_cover"] = df.get("전운량(10분위)")
        out["sunshine"] = df.get("일조(hr)")
        out["solar_radiation"] = df.get("일사량")
        out["generation_mwh"] = df.get("태양광 발전량(MWh)")
    elif source == "national_training":
        out["datetime"] = pd.to_datetime(df.get("발전일자"), errors="coerce")
        out["region"] = df.get("시도명").map(normalize_region)
        out["capacity_mw"] = df.get("설비용량(MW)")
        out["temperature"] = df.get("기온")
        out["rainfall"] = df.get("강우량(mm)")
        out["humidity"] = df.get("습도")
        out["snowfall"] = df.get("적설량(mm)")
        out["wind_speed"] = df.get("풍속")
        out["cloud_cover"] = df.get("적운량(10분위)")
        out["sunshine"] = df.get("일조(hr)")
        out["extra_solar_radiation"] = df.get("대기권밖일사량계산값")
        out["solar_radiation"] = df.get("일사량")
        out["generation_mwh"] = df.get("발전량(MWh)")
    elif source == "kpx_2025":
        # KPX 거래시간 1~24는 날짜의 0~23시를 뜻하므로 1을 빼서 timestamp를 만든다.
        solar = df[df.get("연료원") == "태양광"].copy()
        out = _empty_standard_frame(source, len(solar))
        base_date = pd.to_datetime(solar.get("거래일"), errors="coerce")
        hour_index = pd.to_numeric(solar.get("거래시간"), errors="coerce") - 1
        out["datetime"] = base_date + pd.to_timedelta(hour_index, unit="h")
        out["region"] = solar.get("지역").map(normalize_region)
        out["generation_mwh"] = solar.get("전력거래량(MWh)")
    else:
        raise ValueError(f"Unknown source: {source}")
    out["region"] = out["region"].map(normalize_region)
    out = _to_numeric(out)
    return out.reset_index(drop=True)


def build_model_frame(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """표준화된 원천을 중복 없는 학습용 시간순 프레임으로 합친다."""
    frames = [standardize_source(source, df) for source, df in sources.items()]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["datetime", "region"])
    numeric_columns = [col for col in BASE_COLUMNS if col not in {"source", "datetime", "region"}]
    # 같은 source/region/datetime이 재수록된 원천은 합산하면 과대계상되므로 평균낸다.
    aggregations = {col: "mean" for col in numeric_columns}
    combined = (
        combined.groupby(["source", "region", "datetime"], as_index=False, dropna=False)
        .agg(aggregations)
        .sort_values(["source", "region", "datetime"])
        .reset_index(drop=True)
    )
    # 발전량 음수는 물리적으로 유효한 감독학습 타깃이 아니므로 제거 대상으로 바꾼다.
    combined.loc[combined["generation_mwh"] < 0, "generation_mwh"] = np.nan
    combined = combined.dropna(subset=["generation_mwh"]).reset_index(drop=True)
    # 용량이 없거나 0인 원천도 직접 발전량 모델에는 쓸 수 있어 행 자체는 유지한다.
    valid_capacity = combined["capacity_mw"] > 0
    combined["utilization"] = np.where(
        valid_capacity,
        combined["generation_mwh"] / combined["capacity_mw"],
        np.nan,
    )
    combined.loc[combined["utilization"] < 0, "utilization"] = np.nan
    return combined
