"""원천 태양광 데이터 5종의 품질·기간·상관·중복 영향을 재현 분석한다.

이 스크립트는 학습 파이프라인과 독립적으로 원본을 읽어 `analysis/tables`,
`analysis/figures`, `analysis/data_analysis_report.md`를 한 번에 다시 만든다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ANALYSIS_DIR = ROOT / "analysis"
TABLE_DIR = ANALYSIS_DIR / "tables"
FIGURE_DIR = ANALYSIS_DIR / "figures"


@dataclass(frozen=True)
class DatasetSpec:
    """원천마다 다른 시간·지역·타깃·설비용량 열의 위치를 선언한다."""
    dataset_id: str
    title: str
    path: Path
    date_col: str | None
    key_cols: tuple[str, ...]
    generation_col: str | None = None
    capacity_col: str | None = None
    region_col: str | None = None
    fuel_col: str | None = None
    notes: str = ""


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        dataset_id="gwangju_ml",
        title="Gwangju solar ML training",
        path=RAW_DIR / "kmiti_gwangju_solar_energy_ml_training_20240117.csv",
        date_col="일시",
        key_cols=("일시",),
        generation_col="발전량(Target)",
        notes="Point/site-level Gwangju ML training data. Generation unit is not explicit in the file.",
    ),
    DatasetSpec(
        dataset_id="jeju_status",
        title="Jeju weather and solar generation status",
        path=RAW_DIR / "korea_east_west_power_jeju_weather_solar_generation_status_20240531.csv",
        date_col="일시",
        key_cols=("일시",),
        generation_col="태양광 발전량(MWh)",
        capacity_col="태양광 설비용량(MW)",
        region_col=None,
        notes="Jeju hourly weather, capacity, and generation status through 2024-05.",
    ),
    DatasetSpec(
        dataset_id="jeju_training",
        title="Jeju solar generation prediction training",
        path=RAW_DIR / "korea_east_west_power_jeju_solar_generation_prediction_training_20241231.csv",
        date_col="일자 및 시각",
        key_cols=("시도명", "일자 및 시각"),
        generation_col="태양광 발전량 합계(MWh)",
        capacity_col="태양광설비용량(MW)",
        region_col="시도명",
        notes="Jeju hourly ML training data through 2024-12.",
    ),
    DatasetSpec(
        dataset_id="national_training",
        title="National solar generation prediction training",
        path=RAW_DIR / "korea_east_west_power_national_solar_generation_prediction_training_20241231.csv",
        date_col="발전일자",
        key_cols=("시도명", "발전일자"),
        generation_col="발전량(MWh)",
        capacity_col="설비용량(MW)",
        region_col="시도명",
        notes="Regional hourly solar prediction training data through 2024-12.",
    ),
    DatasetSpec(
        dataset_id="kpx_2025",
        title="KPX regional hourly solar and wind generation",
        path=RAW_DIR / "kpx_regional_hourly_solar_wind_generation_20251231.csv",
        date_col=None,
        key_cols=("거래일", "거래시간", "지역", "연료원"),
        generation_col="전력거래량(MWh)",
        region_col="지역",
        fuel_col="연료원",
        notes="KPX 2025 hourly traded generation by region and fuel. 거래시간 is treated as hour-ending 1-24.",
    ),
)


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


def ensure_dirs() -> None:
    """분석 표와 그림을 저장할 디렉터리를 미리 만든다."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(spec: DatasetSpec) -> pd.DataFrame:
    """명세의 CSV를 읽고 이후 계산에 재사용할 표준 시간 열을 덧붙인다."""
    df = pd.read_csv(spec.path, low_memory=False)
    if spec.dataset_id == "kpx_2025":
        base_date = pd.to_datetime(df["거래일"], errors="coerce")
        hour_index = pd.to_numeric(df["거래시간"], errors="coerce") - 1
        df["_datetime"] = base_date + pd.to_timedelta(hour_index, unit="h")
        df["_date"] = base_date
    elif spec.date_col:
        df["_datetime"] = pd.to_datetime(df[spec.date_col], errors="coerce")
        df["_date"] = df["_datetime"].dt.floor("D")
    if spec.region_col and spec.region_col in df.columns:
        df["_region_normalized"] = df[spec.region_col].map(REGION_NORMALIZATION).fillna(df[spec.region_col])
    elif spec.dataset_id == "jeju_status":
        df["_region_normalized"] = "제주특별자치도"
    return df


def pct(value: float | int | None, digits: int = 2) -> str:
    """결측을 안전하게 처리해 보고서용 백분율 문자열을 만든다."""
    if value is None or pd.isna(value):
        return ""
    return f"{float(value) * 100:.{digits}f}%"


def fmt_num(value: Any, digits: int = 2) -> str:
    """수치 크기에 맞춰 천 단위 구분과 소수 자릿수를 적용한다."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if abs(float(value)) >= 1000:
        return f"{float(value):,.{digits}f}"
    return f"{float(value):.{digits}f}"


def markdown_table(df: pd.DataFrame, floatfmt: str | None = None) -> str:
    """외부 tabulate 의존성 없이 DataFrame을 Markdown 표로 직렬화한다."""
    if df.empty:
        return ""

    def render_cell(value: Any) -> str:
        if pd.isna(value):
            text = ""
        elif floatfmt and isinstance(value, (float, int, np.floating, np.integer)):
            text = f"{float(value):{floatfmt}}"
        else:
            text = str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    rendered = [[render_cell(value) for value in row] for row in df.to_numpy()]
    headers = [str(col).replace("|", "\\|") for col in df.columns]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rendered))
        for i in range(len(headers))
    ]
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    divider_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in rendered
    ]
    return "\n".join([header_line, divider_line, *body_lines])


def configure_matplotlib() -> None:
    """한글과 음수 기호가 운영체제별로 깨지지 않도록 글꼴을 설정한다."""
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ["AppleGothic", "NanumGothic", "Arial Unicode MS"]:
        if candidate in available_fonts:
            plt.rcParams["font.family"] = candidate
            break
    plt.rcParams["axes.unicode_minus"] = False


def profile_dataset(spec: DatasetSpec, df: pd.DataFrame) -> dict[str, Any]:
    """행 수, 기간, 지역 수, 타깃 합계, 키 중복률 등 한 줄 요약을 만든다."""
    row_count = len(df)
    parsed_dates = df["_datetime"] if "_datetime" in df.columns else pd.Series(dtype="datetime64[ns]")
    exact_duplicate_rows = int(df.duplicated().sum())
    key_duplicate_rows = int(df.duplicated(list(spec.key_cols)).sum()) if spec.key_cols else 0
    date_min = parsed_dates.min() if not parsed_dates.empty else pd.NaT
    date_max = parsed_dates.max() if not parsed_dates.empty else pd.NaT
    unique_regions = int(df[spec.region_col].nunique(dropna=True)) if spec.region_col else (1 if spec.dataset_id == "jeju_status" else None)
    unique_fuels = int(df[spec.fuel_col].nunique(dropna=True)) if spec.fuel_col else None
    generation_sum = float(df[spec.generation_col].sum()) if spec.generation_col else None
    generation_zero_rate = float((df[spec.generation_col] == 0).mean()) if spec.generation_col else None
    return {
        "dataset_id": spec.dataset_id,
        "title": spec.title,
        "rows": row_count,
        "columns": len(df.columns) - len([c for c in ["_datetime", "_date", "_region_normalized"] if c in df.columns]),
        "date_min": "" if pd.isna(date_min) else str(date_min),
        "date_max": "" if pd.isna(date_max) else str(date_max),
        "unique_regions": unique_regions,
        "unique_fuels": unique_fuels,
        "generation_sum": generation_sum,
        "generation_zero_rate": generation_zero_rate,
        "exact_duplicate_rows": exact_duplicate_rows,
        "key_duplicate_rows": key_duplicate_rows,
        "notes": spec.notes,
    }


def missing_profile(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """원천의 각 열에 대해 결측 개수와 비율을 계산한다."""
    original_cols = [c for c in df.columns if not c.startswith("_")]
    result = (
        df[original_cols]
        .isna()
        .mean()
        .rename("null_rate")
        .reset_index()
        .rename(columns={"index": "column"})
    )
    result["null_count"] = [int(df[c].isna().sum()) for c in result["column"]]
    result["dataset_id"] = spec.dataset_id
    result = result[["dataset_id", "column", "null_count", "null_rate"]]
    return result.sort_values(["dataset_id", "null_rate", "column"], ascending=[True, False, True])


def numeric_profile(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """숫자형 열의 범위·중앙값·평균과 유효 행 수를 요약한다."""
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not c.startswith("_")]
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        s = df[col]
        rows.append(
            {
                "dataset_id": spec.dataset_id,
                "column": col,
                "count": int(s.count()),
                "null_rate": float(s.isna().mean()),
                "zero_rate": float((s == 0).mean()) if len(s) else np.nan,
                "negative_count": int((s < 0).sum()),
                "min": float(s.min()) if s.count() else np.nan,
                "p01": float(s.quantile(0.01)) if s.count() else np.nan,
                "median": float(s.median()) if s.count() else np.nan,
                "mean": float(s.mean()) if s.count() else np.nan,
                "p99": float(s.quantile(0.99)) if s.count() else np.nan,
                "max": float(s.max()) if s.count() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def temporal_coverage(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """지역/연료 그룹마다 최소·최대 시각 사이의 누락 시간 수를 계산한다."""
    if "_datetime" not in df.columns:
        return pd.DataFrame()
    group_cols: list[str] = []
    if spec.region_col:
        group_cols.append(spec.region_col)
    if spec.fuel_col:
        group_cols.append(spec.fuel_col)
    if not group_cols:
        working = df.assign(_coverage_group=spec.dataset_id)
        group_cols = ["_coverage_group"]
    else:
        working = df.copy()
    rows: list[dict[str, Any]] = []
    for keys, part in working.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        dates = part["_datetime"].dropna().drop_duplicates()
        if dates.empty:
            expected_hours = 0
            missing_hours = 0
            min_dt = pd.NaT
            max_dt = pd.NaT
        else:
            min_dt = dates.min()
            max_dt = dates.max()
            expected_hours = int((max_dt - min_dt) / pd.Timedelta(hours=1)) + 1
            missing_hours = max(expected_hours - len(dates), 0)
        row = {
            "dataset_id": spec.dataset_id,
            "group": " | ".join(str(k) for k in keys),
            "date_min": "" if pd.isna(min_dt) else str(min_dt),
            "date_max": "" if pd.isna(max_dt) else str(max_dt),
            "observed_hours": int(len(dates)),
            "expected_hours_between_min_max": expected_hours,
            "missing_hours_between_min_max": missing_hours,
            "missing_hour_rate": missing_hours / expected_hours if expected_hours else np.nan,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def quality_findings(spec: DatasetSpec, df: pd.DataFrame) -> list[dict[str, Any]]:
    """원천 정의에 맞춘 고신호 품질 규칙을 실행해 조치 가능한 문제를 만든다."""
    findings: list[dict[str, Any]] = []
    rows = len(df)

    date_parse_failures = int(df["_datetime"].isna().sum()) if "_datetime" in df.columns else 0
    if date_parse_failures:
        findings.append(
            finding(
                spec.dataset_id,
                "High",
                "Timestamp parse failures",
                f"{date_parse_failures:,} rows ({date_parse_failures / rows:.2%}) did not parse to datetime.",
                "Date parsing failures break time-series joins, freshness checks, and hourly modeling.",
                "Fix source date formats or add explicit parsing rules.",
            )
        )

    exact_dupes = int(df.duplicated().sum())
    if exact_dupes:
        findings.append(
            finding(
                spec.dataset_id,
                "High" if exact_dupes / rows > 0.01 else "Medium",
                "Exact duplicate rows",
                f"{exact_dupes:,} rows ({exact_dupes / rows:.2%}) are exact duplicates.",
                "Duplicate facts can inflate generation totals and bias model training.",
                "Deduplicate at ingestion and add an exact-row duplicate test.",
            )
        )

    if spec.key_cols:
        key_dupes = int(df.duplicated(list(spec.key_cols)).sum())
        if key_dupes:
            findings.append(
                finding(
                    spec.dataset_id,
                    "Critical" if key_dupes / rows > 0.01 else "High",
                    "Duplicate candidate grain",
                    f"{key_dupes:,} rows ({key_dupes / rows:.2%}) duplicate the expected key {', '.join(spec.key_cols)}.",
                    "The expected hourly grain is not unique, so joins and aggregates may double-count.",
                    "Decide the authoritative record per key and enforce uniqueness.",
                )
            )

    if spec.generation_col:
        gen = pd.to_numeric(df[spec.generation_col], errors="coerce")
        missing_generation = int(gen.isna().sum())
        if missing_generation:
            findings.append(
                finding(
                    spec.dataset_id,
                    "High" if missing_generation / rows > 0.01 else "Medium",
                    "Missing target generation",
                    f"{missing_generation:,} rows ({missing_generation / rows:.2%}) have null {spec.generation_col}.",
                    "Missing target values reduce usable supervised-learning rows and can understate monthly generation sums.",
                    "Exclude or impute only with documented source semantics; add a not-null target test for finalized training sets.",
                )
            )
        negative_generation = int((gen < 0).sum())
        if negative_generation:
            findings.append(
                finding(
                    spec.dataset_id,
                    "High",
                    "Negative generation values",
                    f"{negative_generation:,} rows have {spec.generation_col} below zero.",
                    "Generation should not be negative for these use cases unless a settlement adjustment is documented.",
                    "Validate source semantics; separate adjustment records from physical generation if needed.",
                )
            )

    if spec.capacity_col:
        capacity = pd.to_numeric(df[spec.capacity_col], errors="coerce")
        invalid_capacity = int((capacity <= 0).sum())
        if invalid_capacity:
            findings.append(
                finding(
                    spec.dataset_id,
                    "High",
                    "Non-positive capacity values",
                    f"{invalid_capacity:,} rows have {spec.capacity_col} <= 0.",
                    "Capacity factor and utilization calculations require positive capacity.",
                    "Fix capacity reference data and add a positive-value test.",
                )
            )

    for humidity_col in [c for c in df.columns if c == "습도"]:
        humidity = pd.to_numeric(df[humidity_col], errors="coerce")
        invalid = int(((humidity < 0) | (humidity > 100)).sum())
        if invalid:
            findings.append(
                finding(
                    spec.dataset_id,
                    "Medium",
                    "Humidity outside 0-100",
                    f"{invalid:,} rows have humidity outside the expected percentage range.",
                    "Invalid weather values can distort weather-generation relationships.",
                    "Validate units and source transformations for humidity.",
                )
            )

    for cloud_col in [c for c in df.columns if "10분위" in c]:
        cloud = pd.to_numeric(df[cloud_col], errors="coerce")
        invalid = int(((cloud < 0) | (cloud > 10)).sum())
        if invalid:
            findings.append(
                finding(
                    spec.dataset_id,
                    "Medium",
                    "Cloud cover outside 0-10",
                    f"{invalid:,} rows have {cloud_col} outside 0-10.",
                    "Cloud-cover validity matters for solar generation modeling.",
                    "Check source coding for cloud-cover scale.",
                )
            )

    for cloud_col in [c for c in df.columns if "3분위" in c]:
        cloud = pd.to_numeric(df[cloud_col], errors="coerce")
        invalid = int(((cloud < 1) | (cloud > 3)).sum())
        if invalid:
            findings.append(
                finding(
                    spec.dataset_id,
                    "Medium",
                    "Three-bin cloud cover outside 1-3",
                    f"{invalid:,} rows have {cloud_col} outside 1-3.",
                    "Invalid bins can break categorical feature assumptions.",
                    "Check category definitions before using as an ordered feature.",
                )
            )

    if "_datetime" in df.columns:
        present_hours = sorted(int(hour) for hour in df["_datetime"].dropna().dt.hour.unique())
        coverage = temporal_coverage(spec, df)
        if not coverage.empty:
            high_gap = coverage[coverage["missing_hour_rate"].fillna(0) > 0.01]
            total_missing = int(coverage["missing_hours_between_min_max"].sum())
            total_expected = int(coverage["expected_hours_between_min_max"].sum())
            if total_expected and total_missing:
                if len(present_hours) < 24:
                    findings.append(
                        finding(
                            spec.dataset_id,
                            "Low",
                            "Non-24-hour temporal grid",
                            f"Rows occur in {len(present_hours)} hour-of-day values ({present_hours[0]}-{present_hours[-1]}), so {total_missing:,} apparent 24-hour gaps should be treated as source filtering, not automatic missing rows.",
                            "Daily totals and model splits need source-aware coverage rules; filling all missing night hours may create artificial records.",
                            "Document the intended active-hour grain and build coverage tests against expected active hours, not full 24-hour days.",
                        )
                    )
                else:
                    severity = "High" if total_missing / total_expected > 0.01 else "Medium"
                    evidence = f"{total_missing:,} missing group-hours out of {total_expected:,} expected ({total_missing / total_expected:.2%})."
                    if len(high_gap):
                        evidence += f" {len(high_gap):,} group(s) exceed 1% missing hours."
                    findings.append(
                        finding(
                            spec.dataset_id,
                            severity,
                            "Hourly time-series gaps",
                            evidence,
                            "Missing hours can bias seasonality, daily totals, and model validation splits.",
                            "Profile gaps by group/date before filling; add expected-hour coverage tests.",
                        )
                    )

    missing = missing_profile(spec, df)
    high_missing = missing[(missing["null_rate"] >= 0.25) & ~missing["column"].isin([spec.region_col, spec.fuel_col])]
    for _, row in high_missing.iterrows():
        findings.append(
            finding(
                spec.dataset_id,
                "Medium",
                "High missingness",
                f"{row['column']} is null in {int(row['null_count']):,} rows ({row['null_rate']:.2%}).",
                "High missingness may be expected for nighttime solar/weather fields, but must be encoded consistently before modeling.",
                "Document null semantics and convert structural zeroes separately from true missing values.",
            )
        )

    return findings


def finding(dataset_id: str, severity: str, issue: str, evidence: str, impact: str, recommendation: str) -> dict[str, str]:
    """품질 이슈를 보고서 표의 고정 열 구조로 만든다."""
    return {
        "dataset_id": dataset_id,
        "severity": severity,
        "issue": issue,
        "evidence": evidence,
        "impact": impact,
        "recommendation": recommendation,
        "confidence": "High",
    }


def annual_generation(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """원본 행 기준 연도·지역·연료별 발전량과 용량 지표를 집계한다."""
    if spec.generation_col is None or "_datetime" not in df.columns:
        return pd.DataFrame()
    working = df.copy()
    working["year"] = working["_datetime"].dt.year
    group_cols = ["dataset_id", "year"]
    working["dataset_id"] = spec.dataset_id
    if spec.region_col:
        working["region"] = working[spec.region_col]
        group_cols.append("region")
    elif spec.dataset_id == "jeju_status":
        working["region"] = "제주"
        group_cols.append("region")
    if spec.fuel_col:
        working["fuel"] = working[spec.fuel_col]
        group_cols.append("fuel")
    agg = working.groupby(group_cols, dropna=False).agg(
        generation_mwh=(spec.generation_col, "sum"),
        row_count=(spec.generation_col, "size"),
    )
    if spec.capacity_col:
        cap = working.groupby(group_cols, dropna=False).agg(
            capacity_mw_mean=(spec.capacity_col, "mean"),
            capacity_mw_hour_sum=(spec.capacity_col, "sum"),
        )
        agg = agg.join(cap)
        agg["capacity_factor"] = agg["generation_mwh"] / agg["capacity_mw_hour_sum"]
    return agg.reset_index()


def key_deduped_rows(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """후보 시간키가 같은 행을 숫자 열 평균으로 축약해 재수록 영향을 제거한다."""
    if spec.generation_col is None or not spec.key_cols or "_datetime" not in df.columns:
        return pd.DataFrame()
    aggregations: dict[str, tuple[str, str]] = {
        "_datetime": ("_datetime", "first"),
        "_generation": (spec.generation_col, "mean"),
    }
    if spec.capacity_col:
        aggregations["_capacity"] = (spec.capacity_col, "mean")
    if spec.region_col and spec.region_col not in spec.key_cols:
        aggregations[spec.region_col] = (spec.region_col, "first")
    if spec.fuel_col and spec.fuel_col not in spec.key_cols:
        aggregations[spec.fuel_col] = (spec.fuel_col, "first")
    keyed = df.groupby(list(spec.key_cols), dropna=False).agg(**aggregations).reset_index()
    keyed["dataset_id"] = spec.dataset_id
    if spec.region_col:
        keyed["region"] = keyed[spec.region_col]
    elif spec.dataset_id == "jeju_status":
        keyed["region"] = "제주"
    if spec.fuel_col:
        keyed["fuel"] = keyed[spec.fuel_col]
    return keyed


def annual_generation_key_dedup(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """후보키 중복 제거 후 연간 발전량을 다시 집계한다."""
    keyed = key_deduped_rows(spec, df)
    if keyed.empty:
        return pd.DataFrame()
    keyed["year"] = keyed["_datetime"].dt.year
    group_cols = ["dataset_id", "year"]
    if "region" in keyed.columns:
        group_cols.append("region")
    if "fuel" in keyed.columns:
        group_cols.append("fuel")
    agg = keyed.groupby(group_cols, dropna=False).agg(
        generation_mwh=("_generation", "sum"),
        row_count=("_generation", "size"),
    )
    if "_capacity" in keyed.columns:
        cap = keyed.groupby(group_cols, dropna=False).agg(
            capacity_mw_mean=("_capacity", "mean"),
            capacity_mw_hour_sum=("_capacity", "sum"),
        )
        agg = agg.join(cap)
        agg["capacity_factor"] = agg["generation_mwh"] / agg["capacity_mw_hour_sum"]
    return agg.reset_index()


def monthly_generation(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """원본 행 기준 월별 발전량을 지역·연료 단위로 집계한다."""
    if spec.generation_col is None or "_datetime" not in df.columns:
        return pd.DataFrame()
    working = df.copy()
    working["month"] = working["_datetime"].dt.to_period("M").astype(str)
    working["year"] = working["_datetime"].dt.year
    working["month_num"] = working["_datetime"].dt.month
    working["dataset_id"] = spec.dataset_id
    group_cols = ["dataset_id", "month", "year", "month_num"]
    if spec.region_col:
        working["region"] = working[spec.region_col]
        group_cols.append("region")
    elif spec.dataset_id == "jeju_status":
        working["region"] = "제주"
        group_cols.append("region")
    if spec.fuel_col:
        working["fuel"] = working[spec.fuel_col]
        group_cols.append("fuel")
    return (
        working.groupby(group_cols, dropna=False)
        .agg(generation_mwh=(spec.generation_col, "sum"), rows=(spec.generation_col, "size"))
        .reset_index()
    )


def monthly_generation_key_dedup(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """후보키 중복 제거 후 월별 발전량을 집계해 원천 간 비교에 사용한다."""
    keyed = key_deduped_rows(spec, df)
    if keyed.empty:
        return pd.DataFrame()
    keyed["month"] = keyed["_datetime"].dt.to_period("M").astype(str)
    keyed["year"] = keyed["_datetime"].dt.year
    keyed["month_num"] = keyed["_datetime"].dt.month
    group_cols = ["dataset_id", "month", "year", "month_num"]
    if "region" in keyed.columns:
        group_cols.append("region")
    if "fuel" in keyed.columns:
        group_cols.append("fuel")
    return (
        keyed.groupby(group_cols, dropna=False)
        .agg(generation_mwh=("_generation", "sum"), rows=("_generation", "size"))
        .reset_index()
    )


def top_correlations(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """숫자 피처와 발전량의 전체/양의 발전 시간 Pearson 상관을 계산한다."""
    if not spec.generation_col or spec.generation_col not in df.columns:
        return pd.DataFrame()
    numeric = df.select_dtypes(include=[np.number]).copy()
    if spec.generation_col not in numeric.columns:
        return pd.DataFrame()
    target = numeric[spec.generation_col]
    rows: list[dict[str, Any]] = []
    for col in numeric.columns:
        if col == spec.generation_col or numeric[col].nunique(dropna=True) <= 1:
            continue
        valid = target.notna() & numeric[col].notna()
        if valid.sum() < 100:
            continue
        corr = float(target[valid].corr(numeric.loc[valid, col]))
        if math.isnan(corr):
            continue
        daylight = target > 0
        valid_daylight = valid & daylight
        daylight_corr = np.nan
        if valid_daylight.sum() >= 100 and numeric.loc[valid_daylight, col].nunique(dropna=True) > 1:
            daylight_corr = float(target[valid_daylight].corr(numeric.loc[valid_daylight, col]))
        rows.append(
            {
                "dataset_id": spec.dataset_id,
                "target": spec.generation_col,
                "feature": col,
                "corr_all_rows": corr,
                "corr_generation_positive_rows": daylight_corr,
                "non_null_pairs": int(valid.sum()),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["abs_corr_all_rows"] = result["corr_all_rows"].abs()
    return result.sort_values(["dataset_id", "abs_corr_all_rows"], ascending=[True, False])


def jeju_reconciliation(monthly: pd.DataFrame) -> pd.DataFrame:
    """제주 관련 세 원천의 중복 제거 월합계를 같은 달 기준으로 나란히 맞춘다."""
    frames = []
    source_map = {
        "jeju_status": ("jeju_status", "제주"),
        "jeju_training": ("jeju_training", "제주"),
        "national_training": ("national_training", "제주"),
    }
    for dataset_id, region in source_map.values():
        part = monthly[(monthly["dataset_id"] == dataset_id) & (monthly.get("region") == region)]
        if not part.empty:
            frames.append(part[["month", "generation_mwh"]].rename(columns={"generation_mwh": dataset_id}))
    if not frames:
        return pd.DataFrame()
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="month", how="outer")
    merged = merged.sort_values("month")
    for a, b in [("jeju_status", "jeju_training"), ("jeju_training", "national_training"), ("jeju_status", "national_training")]:
        if a in merged.columns and b in merged.columns:
            merged[f"{a}_minus_{b}"] = merged[a] - merged[b]
            merged[f"{a}_vs_{b}_pct_diff"] = merged[f"{a}_minus_{b}"] / merged[[a, b]].mean(axis=1)
    return merged


def reconciliation_stats(recon: pd.DataFrame) -> pd.DataFrame:
    """제주 원천 쌍마다 일치 월 수와 상대 차이 분포를 요약한다."""
    rows = []
    pairs = [
        ("jeju_status", "jeju_training"),
        ("jeju_training", "national_training"),
        ("jeju_status", "national_training"),
    ]
    for a, b in pairs:
        if a not in recon.columns or b not in recon.columns:
            continue
        valid = recon[[a, b]].dropna()
        if valid.empty:
            continue
        pct_diff = (valid[a] - valid[b]) / valid[[a, b]].mean(axis=1)
        rows.append(
            {
                "source_a": a,
                "source_b": b,
                "overlap_months": len(valid),
                "first_month": valid.index.min(),
                "last_month": valid.index.max(),
                "correlation": float(valid[a].corr(valid[b])),
                "exact_match_months": int((pct_diff.abs() < 1e-9).sum()),
                "months_abs_pct_diff_gt_1pct": int((pct_diff.abs() > 0.01).sum()),
                "median_abs_pct_diff": float(pct_diff.abs().median()),
                "mean_abs_pct_diff": float(pct_diff.abs().mean()),
                "max_abs_pct_diff": float(pct_diff.abs().max()),
                "total_a_mwh": float(valid[a].sum()),
                "total_b_mwh": float(valid[b].sum()),
                "total_pct_diff": float((valid[a].sum() - valid[b].sum()) / np.mean([valid[a].sum(), valid[b].sum()])),
            }
        )
    stats = pd.DataFrame(rows)
    return stats


def deduplication_impact(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """원본·완전중복 제거·후보키 제거의 연간 발전량 차이를 비교한다."""
    if spec.generation_col is None or not spec.key_cols or "_datetime" not in df.columns:
        return pd.DataFrame()
    raw = df.copy()
    raw["year"] = raw["_datetime"].dt.year
    raw_annual = raw.groupby("year", as_index=False).agg(
        raw_rows=(spec.generation_col, "size"),
        raw_generation_mwh=(spec.generation_col, "sum"),
    )
    exact = raw.drop_duplicates()
    exact_annual = exact.groupby("year", as_index=False).agg(
        exact_dedup_rows=(spec.generation_col, "size"),
        exact_dedup_generation_mwh=(spec.generation_col, "sum"),
    )
    key_mean = key_deduped_rows(spec, raw)
    key_mean = key_mean.rename(columns={"_generation": "key_dedup_generation_mwh"})
    key_mean["year"] = key_mean["_datetime"].dt.year
    key_annual = key_mean.groupby("year", as_index=False).agg(
        key_dedup_rows=("key_dedup_generation_mwh", "size"),
        key_dedup_generation_mwh=("key_dedup_generation_mwh", "sum"),
    )
    result = raw_annual.merge(exact_annual, on="year", how="left").merge(key_annual, on="year", how="left")
    result["dataset_id"] = spec.dataset_id
    result["raw_minus_key_dedup_mwh"] = result["raw_generation_mwh"] - result["key_dedup_generation_mwh"]
    result["raw_inflation_vs_key_dedup_pct"] = result["raw_minus_key_dedup_mwh"] / result["key_dedup_generation_mwh"]
    return result[
        [
            "dataset_id",
            "year",
            "raw_rows",
            "exact_dedup_rows",
            "key_dedup_rows",
            "raw_generation_mwh",
            "exact_dedup_generation_mwh",
            "key_dedup_generation_mwh",
            "raw_minus_key_dedup_mwh",
            "raw_inflation_vs_key_dedup_pct",
        ]
    ]


def target_missing_by_month(spec: DatasetSpec, df: pd.DataFrame) -> pd.DataFrame:
    """발전량 타깃 결측이 있는 월만 골라 결측률과 관측 합계를 기록한다."""
    if spec.generation_col is None or "_datetime" not in df.columns:
        return pd.DataFrame()
    working = df.copy()
    working["month"] = working["_datetime"].dt.to_period("M").astype(str)
    result = (
        working.groupby("month", as_index=False)
        .agg(
            rows=(spec.generation_col, "size"),
            target_nulls=(spec.generation_col, lambda s: int(s.isna().sum())),
            generation_mwh=(spec.generation_col, "sum"),
        )
    )
    result = result[result["target_nulls"] > 0].copy()
    result["dataset_id"] = spec.dataset_id
    result["target_null_rate"] = result["target_nulls"] / result["rows"]
    return result[["dataset_id", "month", "rows", "target_nulls", "target_null_rate", "generation_mwh"]]


def write_tables(tables: dict[str, pd.DataFrame]) -> None:
    """이름이 붙은 모든 분석 표를 UTF-8 CSV로 저장한다."""
    for name, table in tables.items():
        table.to_csv(TABLE_DIR / f"{name}.csv", index=False)


def plot_figures(
    profile: pd.DataFrame,
    annual: pd.DataFrame,
    annual_key_dedup: pd.DataFrame,
    monthly: pd.DataFrame,
    monthly_key_dedup: pd.DataFrame,
    recon: pd.DataFrame,
    corr: pd.DataFrame,
) -> None:
    """핵심 추세·원천 대조·상관 결과를 발표 가능한 PNG로 저장한다."""
    configure_matplotlib()
    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 160, "font.size": 10})

    national_2024 = annual_key_dedup[
        (annual_key_dedup["dataset_id"] == "national_training")
        & (annual_key_dedup["year"] == 2024)
        & annual_key_dedup["region"].notna()
    ].sort_values("generation_mwh", ascending=False)
    if not national_2024.empty:
        top = national_2024.head(12).sort_values("generation_mwh")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(top["region"], top["generation_mwh"] / 1_000_000, color="#2f7d62")
        ax.set_title("National Training Data: 2024 Solar Generation by Region")
        ax.set_xlabel("Generation (million MWh)")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "national_training_2024_top_regions.png")
        plt.close(fig)

    kpx = annual[(annual["dataset_id"] == "kpx_2025") & annual["fuel"].notna()]
    if not kpx.empty:
        pivot = (
            kpx.groupby(["region", "fuel"], dropna=False)["generation_mwh"]
            .sum()
            .reset_index()
            .pivot(index="region", columns="fuel", values="generation_mwh")
            .fillna(0)
        )
        pivot["_total"] = pivot.sum(axis=1)
        pivot = pivot.sort_values("_total", ascending=False).head(12).drop(columns="_total").sort_values(by=list(pivot.columns.drop("_total"))[0] if len(pivot.columns) > 1 else pivot.columns[0])
        fig, ax = plt.subplots(figsize=(9, 5))
        pivot.plot(kind="barh", stacked=True, ax=ax, color=["#f0b429", "#5b7cfa"])
        ax.set_title("KPX 2025: Solar and Wind Generation by Region")
        ax.set_xlabel("Generation (MWh)")
        ax.set_ylabel("")
        ax.legend(title="Fuel")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "kpx_2025_generation_by_region_fuel.png")
        plt.close(fig)

    if not recon.empty:
        plot_recon = recon.copy()
        plot_recon["month_dt"] = pd.to_datetime(plot_recon["month"] + "-01")
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for col, color in [
            ("jeju_status", "#247ba0"),
            ("jeju_training", "#70c1b3"),
            ("national_training", "#b23a48"),
        ]:
            if col in plot_recon.columns:
                ax.plot(plot_recon["month_dt"], plot_recon[col], label=col, linewidth=1.4, color=color)
        ax.set_title("Jeju Monthly Solar Generation Across Sources")
        ax.set_xlabel("Month")
        ax.set_ylabel("Generation (MWh)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "jeju_monthly_source_comparison.png")
        plt.close(fig)

    nat_monthly = monthly_key_dedup[monthly_key_dedup["dataset_id"] == "national_training"].copy()
    if not nat_monthly.empty:
        total = nat_monthly.groupby("month", as_index=False)["generation_mwh"].sum()
        total["month_dt"] = pd.to_datetime(total["month"] + "-01")
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(total["month_dt"], total["generation_mwh"] / 1_000_000, color="#2f7d62", linewidth=1.5)
        ax.set_title("National Training Data: Monthly Solar Generation")
        ax.set_xlabel("Month")
        ax.set_ylabel("Generation (million MWh)")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "national_training_monthly_generation.png")
        plt.close(fig)

    if not corr.empty:
        selected = (
            corr.sort_values(["dataset_id", "abs_corr_all_rows"], ascending=[True, False])
            .groupby("dataset_id")
            .head(6)
            .copy()
        )
        selected["label"] = selected["dataset_id"] + " | " + selected["feature"]
        selected = selected.sort_values("corr_all_rows")
        fig, ax = plt.subplots(figsize=(8, max(5, len(selected) * 0.22)))
        colors = np.where(selected["corr_all_rows"] >= 0, "#2f7d62", "#b23a48")
        ax.barh(selected["label"], selected["corr_all_rows"], color=colors)
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_title("Top Feature Correlations With Generation")
        ax.set_xlabel("Pearson correlation")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "top_generation_correlations.png")
        plt.close(fig)


def annual_headlines(annual: pd.DataFrame, annual_key_dedup: pd.DataFrame, dedup_impact: pd.DataFrame) -> dict[str, Any]:
    """긴 표에서 보고서 본문에 인용할 대표 수치와 상위 지역을 추출한다."""
    result: dict[str, Any] = {}
    nat = annual[annual["dataset_id"] == "national_training"]
    if not nat.empty:
        nat_year = nat.groupby("year", as_index=False)["generation_mwh"].sum()
        result["national_training_total_2024"] = float(nat_year.loc[nat_year["year"] == 2024, "generation_mwh"].sum())
        result["national_training_total_2020"] = float(nat_year.loc[nat_year["year"] == 2020, "generation_mwh"].sum())
        nat_key = annual_key_dedup[annual_key_dedup["dataset_id"] == "national_training"]
        top_2024 = nat_key[nat_key["year"] == 2024].sort_values("generation_mwh", ascending=False).head(5)
        result["national_training_top_regions_2024"] = top_2024[["region", "generation_mwh", "capacity_factor"]].to_dict("records")
    if not dedup_impact.empty:
        nat_dedup = dedup_impact[dedup_impact["dataset_id"] == "national_training"]
        if not nat_dedup.empty:
            row_2024 = nat_dedup[nat_dedup["year"] == 2024]
            row_2020 = nat_dedup[nat_dedup["year"] == 2020]
            if not row_2024.empty:
                result["national_training_key_dedup_total_2024"] = float(row_2024["key_dedup_generation_mwh"].iloc[0])
                result["national_training_raw_inflation_2024"] = float(row_2024["raw_inflation_vs_key_dedup_pct"].iloc[0])
            if not row_2020.empty:
                result["national_training_key_dedup_total_2020"] = float(row_2020["key_dedup_generation_mwh"].iloc[0])
    kpx = annual[annual["dataset_id"] == "kpx_2025"]
    if not kpx.empty:
        by_fuel = kpx.groupby("fuel", as_index=False)["generation_mwh"].sum().sort_values("generation_mwh", ascending=False)
        result["kpx_by_fuel_2025"] = by_fuel.to_dict("records")
        top_region_fuel = kpx.sort_values("generation_mwh", ascending=False).head(8)
        result["kpx_top_region_fuel_2025"] = top_region_fuel[["region", "fuel", "generation_mwh"]].to_dict("records")
    return result


def render_markdown(
    profiles: pd.DataFrame,
    missing: pd.DataFrame,
    quality: pd.DataFrame,
    temporal: pd.DataFrame,
    annual: pd.DataFrame,
    monthly: pd.DataFrame,
    annual_key_dedup: pd.DataFrame,
    corr: pd.DataFrame,
    recon_stats: pd.DataFrame,
    dedup_impact: pd.DataFrame,
    target_missing_months: pd.DataFrame,
    headlines: dict[str, Any],
) -> str:
    """모든 분석 표와 핵심 수치를 하나의 재현 가능한 Markdown 보고서로 조립한다."""
    lines: list[str] = []
    lines.append("# Sunergy AI Raw Data Analysis")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append(
        "This analysis covers the five UTF-8 CSV files in `data/raw`: Gwangju ML training, Jeju weather/status, Jeju solar prediction training, national solar prediction training, and KPX 2025 regional solar/wind generation."
    )
    lines.append("")
    lines.append("Assumptions:")
    lines.append("")
    lines.append("- Rows are treated as hourly observations unless the source explicitly says otherwise.")
    lines.append("- KPX `거래시간` values 1-24 are converted to hour indexes 0-23 for coverage checks.")
    lines.append("- Capacity factor is calculated as `sum(hourly MWh) / sum(hourly MW)` for datasets with hourly capacity.")
    lines.append("- Null precipitation/snow/radiation/sunshine values are not automatically imputed; they may represent structural zeroes or missing source observations.")
    lines.append("")

    lines.append("## Dataset And Grain Summary")
    lines.append("")
    profile_view = profiles[
        [
            "dataset_id",
            "rows",
            "columns",
            "date_min",
            "date_max",
            "unique_regions",
            "unique_fuels",
            "generation_sum",
            "generation_zero_rate",
            "key_duplicate_rows",
        ]
    ].copy()
    profile_view["generation_sum"] = profile_view["generation_sum"].map(lambda x: "" if pd.isna(x) else f"{x:,.2f}")
    profile_view["generation_zero_rate"] = profile_view["generation_zero_rate"].map(lambda x: "" if pd.isna(x) else f"{x:.2%}")
    lines.append(markdown_table(profile_view))
    lines.append("")

    lines.append("## Main Findings")
    lines.append("")
    nat_2020 = headlines.get("national_training_key_dedup_total_2020")
    nat_2024 = headlines.get("national_training_key_dedup_total_2024")
    nat_raw_2024 = headlines.get("national_training_total_2024")
    nat_raw_inflation = headlines.get("national_training_raw_inflation_2024")
    if nat_2020 and nat_2024:
        growth = (nat_2024 / nat_2020 - 1) if nat_2020 else np.nan
        lines.append(
            f"- National training data still grows materially after hourly-key deduplication: generation rises from {nat_2020:,.0f} MWh in 2020 to {nat_2024:,.0f} MWh in 2024 ({growth:.1%}). The raw 2024 sum is {nat_raw_2024:,.0f} MWh, inflated by {nat_raw_inflation:.1%} versus the key-deduped total."
        )
    top_regions = headlines.get("national_training_top_regions_2024", [])
    if top_regions:
        top_txt = ", ".join(f"{r['region']} ({r['generation_mwh']:,.0f} MWh)" for r in top_regions[:5])
        lines.append(f"- The largest 2024 national-training solar regions are {top_txt}.")
    kpx_fuel = headlines.get("kpx_by_fuel_2025", [])
    if kpx_fuel:
        fuel_txt = ", ".join(f"{r['fuel']} {r['generation_mwh']:,.0f} MWh" for r in kpx_fuel)
        lines.append(f"- KPX 2025 contains both solar and wind traded generation: {fuel_txt}.")
    if not recon_stats.empty:
        training_vs_national = recon_stats[
            (recon_stats["source_a"] == "jeju_training") & (recon_stats["source_b"] == "national_training")
        ]
        worst = recon_stats.sort_values("max_abs_pct_diff", ascending=False).iloc[0]
        if not training_vs_national.empty:
            pair = training_vs_national.iloc[0]
            lines.append(
                f"- Jeju training and key-deduped national rows reconcile almost exactly: {int(pair['exact_match_months'])}/{int(pair['overlap_months'])} exact-match months, mean absolute monthly difference {pair['mean_abs_pct_diff']:.2%}. The large Jeju gaps are from `jeju_status`, with maximum monthly difference {worst['max_abs_pct_diff']:.1%} in months where `jeju_status` has target-generation nulls."
            )
        else:
            best = recon_stats.sort_values(["months_abs_pct_diff_gt_1pct", "mean_abs_pct_diff"]).iloc[0]
            lines.append(
                f"- Jeju source differences are concentrated, not broad. The closest pair is {best['source_a']} vs {best['source_b']} with {int(best['exact_match_months'])}/{int(best['overlap_months'])} exact-match months; the largest monthly gap is {worst['max_abs_pct_diff']:.1%}, concentrated in 2024 months where `jeju_status` has target-generation nulls."
            )
    if not corr.empty:
        by_dataset = corr.groupby("dataset_id").head(1)
        corr_txt = "; ".join(
            f"{r.dataset_id}: {r.feature} ({r.corr_all_rows:.3f})" for r in by_dataset.itertuples(index=False)
        )
        lines.append(f"- The strongest single-feature correlations with generation are mostly solar-resource/capacity fields: {corr_txt}.")
    lines.append("")

    lines.append("## Data Quality Findings")
    lines.append("")
    if quality.empty:
        lines.append("No high-signal quality failures were detected by the automated checks.")
    else:
        quality_view = quality[["dataset_id", "severity", "issue", "evidence", "impact", "recommendation"]].copy()
        severity_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
        quality_view["_order"] = quality_view["severity"].map(severity_order).fillna(9)
        quality_view = quality_view.sort_values(["_order", "dataset_id", "issue"]).drop(columns="_order")
        lines.append(markdown_table(quality_view))
    lines.append("")

    lines.append("## Deduplication Impact")
    lines.append("")
    if dedup_impact.empty:
        lines.append("No candidate-key duplicate impact was found.")
    else:
        dedup_view = dedup_impact.copy()
        dedup_view["year"] = dedup_view["year"].astype(int).astype(str)
        for col in ["raw_generation_mwh", "exact_dedup_generation_mwh", "key_dedup_generation_mwh", "raw_minus_key_dedup_mwh"]:
            dedup_view[col] = dedup_view[col].map(lambda x: f"{x:,.2f}")
        dedup_view["raw_inflation_vs_key_dedup_pct"] = dedup_view["raw_inflation_vs_key_dedup_pct"].map(lambda x: f"{x:.2%}")
        lines.append(markdown_table(dedup_view))
    lines.append("")

    lines.append("## Temporal Coverage")
    lines.append("")
    coverage_summary = (
        temporal.groupby("dataset_id", as_index=False)
        .agg(
            groups=("group", "count"),
            min_date=("date_min", "min"),
            max_date=("date_max", "max"),
            observed_hours=("observed_hours", "sum"),
            expected_hours=("expected_hours_between_min_max", "sum"),
            missing_hours=("missing_hours_between_min_max", "sum"),
        )
    )
    coverage_summary["missing_hour_rate"] = coverage_summary["missing_hours"] / coverage_summary["expected_hours"]
    coverage_view = coverage_summary.copy()
    coverage_view["missing_hour_rate"] = coverage_view["missing_hour_rate"].map(lambda x: "" if pd.isna(x) else f"{x:.2%}")
    lines.append(markdown_table(coverage_view))
    lines.append("")

    lines.append("## Missingness")
    lines.append("")
    missing_top = missing[missing["null_rate"] > 0].sort_values(["dataset_id", "null_rate"], ascending=[True, False]).groupby("dataset_id").head(8)
    if missing_top.empty:
        lines.append("No null values found in the inspected source columns.")
    else:
        missing_view = missing_top.copy()
        missing_view["null_rate"] = missing_view["null_rate"].map(lambda x: f"{x:.2%}")
        lines.append(markdown_table(missing_view))
    lines.append("")

    lines.append("Target-generation missingness by month:")
    lines.append("")
    if target_missing_months.empty:
        lines.append("No target-generation null months were found.")
    else:
        target_missing_view = target_missing_months.sort_values(["dataset_id", "month"]).copy()
        target_missing_view["target_null_rate"] = target_missing_view["target_null_rate"].map(lambda x: f"{x:.2%}")
        target_missing_view["generation_mwh"] = target_missing_view["generation_mwh"].map(lambda x: f"{x:,.2f}")
        lines.append(markdown_table(target_missing_view))
    lines.append("")

    lines.append("## Generation And Capacity")
    lines.append("")
    lines.append("Raw annual generation by dataset follows. For `national_training` 2024, use the key-deduped values in the deduplication section for trend interpretation.")
    lines.append("")
    annual_by_dataset = annual.groupby(["dataset_id", "year"], as_index=False).agg(generation_mwh=("generation_mwh", "sum"))
    annual_view = annual_by_dataset.copy()
    annual_view["year"] = annual_view["year"].astype(int).astype(str)
    annual_view["generation_mwh"] = annual_view["generation_mwh"].map(lambda x: f"{x:,.2f}")
    lines.append(markdown_table(annual_view))
    lines.append("")
    nat_cf = annual_key_dedup[
        (annual_key_dedup["dataset_id"] == "national_training") & (annual_key_dedup["year"] == 2024) & annual_key_dedup["capacity_factor"].notna()
    ].sort_values("capacity_factor", ascending=False).head(10)
    if not nat_cf.empty:
        lines.append("Top 2024 national-training regions by capacity factor:")
        lines.append("")
        nat_cf_view = nat_cf[["region", "generation_mwh", "capacity_mw_mean", "capacity_factor"]].copy()
        nat_cf_view["generation_mwh"] = nat_cf_view["generation_mwh"].map(lambda x: f"{x:,.2f}")
        nat_cf_view["capacity_mw_mean"] = nat_cf_view["capacity_mw_mean"].map(lambda x: f"{x:,.2f}")
        nat_cf_view["capacity_factor"] = nat_cf_view["capacity_factor"].map(lambda x: f"{x:.2%}")
        lines.append(markdown_table(nat_cf_view))
        lines.append("")

    lines.append("## Weather And Generation Relationships")
    lines.append("")
    corr_top = corr.sort_values(["dataset_id", "abs_corr_all_rows"], ascending=[True, False]).groupby("dataset_id").head(8)
    if corr_top.empty:
        lines.append("No numeric correlation results were available.")
    else:
        corr_view = corr_top[["dataset_id", "target", "feature", "corr_all_rows", "corr_generation_positive_rows", "non_null_pairs"]].copy()
        corr_view["corr_all_rows"] = corr_view["corr_all_rows"].map(lambda x: f"{x:.4f}")
        corr_view["corr_generation_positive_rows"] = corr_view["corr_generation_positive_rows"].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
        corr_view["non_null_pairs"] = corr_view["non_null_pairs"].astype(int).map(lambda x: f"{x:,}")
        lines.append(markdown_table(corr_view))
    lines.append("")

    lines.append("## Jeju Source Reconciliation")
    lines.append("")
    if recon_stats.empty:
        lines.append("No overlapping Jeju source pairs were available for monthly reconciliation.")
    else:
        recon_view = recon_stats.copy()
        for col in ["overlap_months", "exact_match_months", "months_abs_pct_diff_gt_1pct"]:
            recon_view[col] = recon_view[col].astype(int).astype(str)
        for col in ["correlation"]:
            recon_view[col] = recon_view[col].map(lambda x: f"{x:.3f}")
        for col in ["median_abs_pct_diff", "mean_abs_pct_diff", "max_abs_pct_diff", "total_pct_diff"]:
            recon_view[col] = recon_view[col].map(lambda x: f"{x:.2%}")
        for col in ["total_a_mwh", "total_b_mwh"]:
            recon_view[col] = recon_view[col].map(lambda x: f"{x:,.2f}")
        lines.append(markdown_table(recon_view))
    lines.append("")

    lines.append("## Recommended Next Steps")
    lines.append("")
    lines.append("1. Define the canonical target per use case before modeling: site-level Gwangju target, Jeju regional MWh, national regional MWh, and KPX traded MWh are related but not directly interchangeable.")
    lines.append("2. Normalize null semantics for rain, snow, sunshine, and radiation. Separate true missing values from zero/no-event values before feature engineering.")
    lines.append("3. Add automated tests for UTF-8 readability, unique hourly grain, non-negative generation, positive capacity, humidity/cloud valid ranges, and expected hourly coverage by region/fuel.")
    lines.append("4. For model work, use chronological validation splits and group by source/region; do not randomly split hourly rows because seasonality and regional repeated measures are strong.")
    lines.append("5. Avoid using `jeju_status` 2024 target rows as-is; either exclude the affected months or backfill only after verifying the data-provider definition against Jeju training/national rows.")
    lines.append("")

    lines.append("## Artifacts")
    lines.append("")
    lines.append("- Tables: `analysis/tables/*.csv`")
    lines.append("- Figures: `analysis/figures/*.png`")
    lines.append("- Reproducible script: `scripts/analyze_solar_data.py`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """원천별 분석을 실행해 표를 합치고 표·그림·보고서를 일괄 저장한다."""
    ensure_dirs()
    loaded: dict[str, pd.DataFrame] = {}
    profiles: list[dict[str, Any]] = []
    missing_tables: list[pd.DataFrame] = []
    numeric_tables: list[pd.DataFrame] = []
    temporal_tables: list[pd.DataFrame] = []
    quality_rows: list[dict[str, Any]] = []
    annual_tables: list[pd.DataFrame] = []
    annual_key_dedup_tables: list[pd.DataFrame] = []
    monthly_tables: list[pd.DataFrame] = []
    monthly_key_dedup_tables: list[pd.DataFrame] = []
    corr_tables: list[pd.DataFrame] = []
    dedup_tables: list[pd.DataFrame] = []
    target_missing_tables: list[pd.DataFrame] = []

    # 원천별 계산은 같은 명세 기반 함수를 거치므로 새 데이터셋도 DATASETS에 추가하면 된다.
    for spec in DATASETS:
        df = load_dataset(spec)
        loaded[spec.dataset_id] = df
        profiles.append(profile_dataset(spec, df))
        missing_tables.append(missing_profile(spec, df))
        numeric_tables.append(numeric_profile(spec, df))
        temporal_tables.append(temporal_coverage(spec, df))
        quality_rows.extend(quality_findings(spec, df))
        annual_tables.append(annual_generation(spec, df))
        annual_key_dedup_tables.append(annual_generation_key_dedup(spec, df))
        monthly_tables.append(monthly_generation(spec, df))
        monthly_key_dedup_tables.append(monthly_generation_key_dedup(spec, df))
        corr_tables.append(top_correlations(spec, df))
        dedup_tables.append(deduplication_impact(spec, df))
        target_missing_tables.append(target_missing_by_month(spec, df))

    profile_df = pd.DataFrame(profiles)
    missing_df = pd.concat(missing_tables, ignore_index=True)
    numeric_df = pd.concat(numeric_tables, ignore_index=True)
    temporal_df = pd.concat([t for t in temporal_tables if not t.empty], ignore_index=True)
    quality_df = pd.DataFrame(quality_rows)
    annual_df = pd.concat([t for t in annual_tables if not t.empty], ignore_index=True)
    annual_key_dedup_df = pd.concat([t for t in annual_key_dedup_tables if not t.empty], ignore_index=True)
    monthly_df = pd.concat([t for t in monthly_tables if not t.empty], ignore_index=True)
    monthly_key_dedup_df = pd.concat([t for t in monthly_key_dedup_tables if not t.empty], ignore_index=True)
    corr_df = pd.concat([t for t in corr_tables if not t.empty], ignore_index=True)
    dedup_impact_df = pd.concat([t for t in dedup_tables if not t.empty], ignore_index=True)
    target_missing_months_df = pd.concat([t for t in target_missing_tables if not t.empty], ignore_index=True)
    # 원천 대조에는 재수록 중복이 섞이지 않도록 key-dedup 월합계를 사용한다.
    recon_df = jeju_reconciliation(monthly_key_dedup_df)
    if not recon_df.empty:
        recon_for_stats = recon_df.set_index("month")
        recon_stats_df = reconciliation_stats(recon_for_stats)
    else:
        recon_stats_df = pd.DataFrame()
    headlines = annual_headlines(annual_df, annual_key_dedup_df, dedup_impact_df)

    write_tables(
        {
            "dataset_profile": profile_df,
            "missing_profile": missing_df,
            "numeric_profile": numeric_df,
            "temporal_coverage": temporal_df,
            "data_quality_findings": quality_df,
            "annual_generation": annual_df,
            "annual_generation_key_dedup": annual_key_dedup_df,
            "monthly_generation": monthly_df,
            "monthly_generation_key_dedup": monthly_key_dedup_df,
            "generation_correlations": corr_df,
            "jeju_monthly_reconciliation": recon_df,
            "jeju_reconciliation_stats": recon_stats_df,
            "deduplication_impact": dedup_impact_df,
            "target_missing_by_month": target_missing_months_df,
        }
    )
    plot_figures(profile_df, annual_df, annual_key_dedup_df, monthly_df, monthly_key_dedup_df, recon_df, corr_df)

    report = render_markdown(
        profile_df,
        missing_df,
        quality_df,
        temporal_df,
        annual_df,
        monthly_df,
        annual_key_dedup_df,
        corr_df,
        recon_stats_df,
        dedup_impact_df,
        target_missing_months_df,
        headlines,
    )
    (ANALYSIS_DIR / "data_analysis_report.md").write_text(report, encoding="utf-8")

    print(f"Wrote report: {ANALYSIS_DIR / 'data_analysis_report.md'}")
    print(f"Wrote tables: {TABLE_DIR}")
    print(f"Wrote figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
