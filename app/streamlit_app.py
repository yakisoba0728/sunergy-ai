"""SolarCast AI의 24시간 예측과 모델 진단을 제공하는 Streamlit 화면."""

from __future__ import annotations

import sys
import json
from datetime import datetime, time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.demo import WEATHER_CONDITIONS, build_hourly_rows, weather_defaults
from src.predict import load_model_bundle, predict_generation, validate_rows


REGIONS = [
    "제주특별자치도",
    "전라남도",
    "충청남도",
    "전라북도",
    "경상북도",
    "강원도",
    "광주광역시",
]

plt.rcParams["font.family"] = ["AppleGothic", "Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE = "#2563eb"
GOLD = "#f59e0b"
PINK = "#db2777"
INK = "#1f2937"
GRID = "#e5e7eb"


@st.cache_resource(show_spinner=False)
def _resolve_bundle() -> tuple[dict, str]:
    """이용률 모델을 우선해 사용 가능한 번들을 한 번만 로드한다."""
    candidates = [
        ROOT / "models" / "solarcast_utilization_model.pkl",
        ROOT / "models" / "solarcast_generation_model.pkl",
    ]
    for path in candidates:
        if path.exists():
            return load_model_bundle(path), path.name
    raise FileNotFoundError("No trained model bundle found in models/.")


def _load_metrics() -> dict:
    """학습 산출 지표를 읽고 파일이 없으면 빈 화면용 사전을 반환한다."""
    path = ROOT / "outputs" / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics_frame(metrics: dict) -> pd.DataFrame:
    """중첩된 metrics.json을 모델별 비교 차트용 행 구조로 바꾼다."""
    rows = []
    named = [
        ("이용률 경로", metrics.get("utilization_model", {}).get("generation_metrics", {})),
        ("직접 예측", metrics.get("direct_generation_model", {}).get("generation_metrics", {})),
        ("선형 베이스라인", metrics.get("linear_generation_baseline", {})),
    ]
    for model_name, values in named:
        if values:
            rows.append(
                {
                    "model": model_name,
                    "MAE": values.get("mae"),
                    "RMSE": values.get("rmse"),
                    "R2": values.get("r2"),
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _load_table(path: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """큰 산출물에서는 필요한 열만 읽어 Streamlit 재실행 비용을 줄인다."""
    table_path = ROOT / path
    if not table_path.exists():
        return pd.DataFrame()
    return pd.read_csv(table_path, usecols=list(columns) if columns else None)


def _prepare_axis(ax, title: str, subtitle: str | None = None) -> None:
    """모든 matplotlib 차트에 공통 대시보드 스타일을 적용한다."""
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=16)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#6b7280")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors="#4b5563", labelsize=9)


def _render_day_curve(day_prediction: pd.DataFrame, selected_hour: int) -> None:
    """24시간 예측 곡선에 사용자가 선택한 시각을 강조해 표시한다."""
    hours = day_prediction["datetime"].dt.hour
    predicted = day_prediction["predicted_generation_mwh"]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    ax.fill_between(hours, 0, predicted, color=GOLD, alpha=0.2)
    ax.plot(hours, predicted, color=GOLD, linewidth=2.4, marker="o", markersize=3.5)
    selected = day_prediction[hours == selected_hour]
    if not selected.empty:
        ax.scatter(selected_hour, selected["predicted_generation_mwh"].iloc[0], color=PINK, s=90, zorder=5, label="선택 시각")
        ax.axvline(selected_hour, color=PINK, linewidth=1.0, linestyle="--", alpha=0.5)
        ax.legend(frameon=False, loc="upper right")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("시간", color="#4b5563")
    ax.set_ylabel("MWh", color="#4b5563")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _prepare_axis(ax, "24시간 예상 발전 곡선", "태양 위치 기반 시간별 기상 프로파일로 계산")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def _render_model_comparison(metric_frame: pd.DataFrame) -> None:
    """모델별 오차와 설명력을 서로 다른 축에 나란히 그린다."""
    ordered = metric_frame.sort_values("MAE", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    y = range(len(ordered))
    axes[0].barh(y, ordered["MAE"], color=BLUE, height=0.5, label="MAE")
    axes[0].barh(y, ordered["RMSE"], color=GOLD, height=0.22, label="RMSE")
    axes[0].set_yticks(list(y), ordered["model"])
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, loc="lower right")
    _prepare_axis(axes[0], "오차 비교", "낮을수록 좋음")

    axes[1].barh(y, ordered["R2"], color=PINK, height=0.5)
    axes[1].set_yticks(list(y), ordered["model"])
    axes[1].invert_yaxis()
    axes[1].set_xlim(min(0, float(ordered["R2"].min()) - 0.05), 1.0)
    _prepare_axis(axes[1], "R2 비교", "높을수록 좋음")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def _render_hour_errors(hour_errors: pd.DataFrame) -> None:
    """일출·일몰 전후 패턴을 확인할 수 있도록 시간대별 오차를 그린다."""
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
    ax.bar(hour_errors["hour"], hour_errors["mae"], color=BLUE, alpha=0.85, label="MAE")
    ax.plot(hour_errors["hour"], hour_errors["rmse"], color=GOLD, linewidth=2.4, marker="o", markersize=3.5, label="RMSE")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("시간", color="#4b5563")
    ax.legend(frameon=False, loc="upper right")
    _prepare_axis(ax, "시간대별 예측 오차", "일출/일몰 전후 오차 패턴 확인")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def _render_region_errors(region_errors: pd.DataFrame) -> None:
    """지역별 MAE 막대와 RMSE 점을 같은 축에 비교한다."""
    ordered = region_errors.sort_values("mae", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    ax.barh(ordered["region"], ordered["mae"], color=BLUE, alpha=0.9, label="MAE")
    ax.scatter(ordered["rmse"], ordered["region"], color=GOLD, s=28, label="RMSE")
    ax.legend(frameon=False, loc="lower right")
    _prepare_axis(ax, "지역별 예측 오차", "상위 12개 지역, 낮을수록 좋음")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def _render_prediction_lines(sample: pd.DataFrame) -> None:
    """최근 테스트 구간의 실제 발전량과 예측 발전량을 겹쳐 그린다."""
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    ax.plot(sample["datetime"], sample["actual_generation_mwh"], color=INK, linewidth=1.6, label="실제")
    ax.plot(sample["datetime"], sample["predicted_generation_mwh"], color=BLUE, linewidth=1.8, alpha=0.9, label="예측")
    ax.fill_between(
        sample["datetime"],
        sample["actual_generation_mwh"],
        sample["predicted_generation_mwh"],
        color=BLUE,
        alpha=0.08,
    )
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylabel("MWh", color="#4b5563")
    _prepare_axis(ax, "실제값 vs 예측값", "최근 테스트 구간 240개 관측치")
    fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def _render_metadata_caption(bundle: dict, bundle_name: str) -> None:
    """현재 서비스 중인 모델의 파일·버전·학습 범위를 표시한다."""
    metadata = bundle.get("metadata") or {}
    parts = [f"사용 모델: {bundle.get('estimator', 'unknown')} ({bundle_name})"]
    if metadata:
        parts.append(f"버전 {metadata.get('model_version', '-')}")
        trained_at = str(metadata.get("trained_at", ""))[:10]
        if trained_at:
            parts.append(f"학습일 {trained_at}")
        data_start = str(metadata.get("data_start", ""))[:10]
        data_end = str(metadata.get("data_end", ""))[:10]
        if data_start and data_end:
            parts.append(f"데이터 {data_start} ~ {data_end}")
    st.caption(" · ".join(parts))


def _inject_styles() -> None:
    """Streamlit 기본 요소를 밝은 SolarCast 대시보드 스타일로 재정의한다."""
    st.markdown(
        """
        <style>
        .stApp { background: #f5f7fa; color: #182230; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"], #MainMenu, footer { display: none; }
        .block-container { max-width: 1440px; padding: 1.1rem 2.2rem 1.2rem; }
        h1, h2, h3, p { letter-spacing: 0 !important; }
        h3 { font-size: 1rem !important; margin: 0 0 .55rem !important; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border-color: #dfe5ec;
            border-radius: 8px;
            box-shadow: 0 7px 22px rgba(23, 34, 48, .05);
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dfe5ec;
            border-radius: 7px;
            padding: .72rem .82rem;
            min-height: 82px;
        }
        [data-testid="stMetricLabel"] { color: #667085; }
        [data-testid="stMetricValue"] { font-size: 1.35rem; color: #182230; }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stRadio"] label p,
        [data-testid="stCheckbox"] label p { color: #344054 !important; }
        [data-testid="stRadio"] [role="radiogroup"] { gap: .7rem; }
        .stButton > button[kind="primary"] {
            background: #182230;
            border: 1px solid #182230;
            border-radius: 6px;
            font-weight: 700;
            min-height: 42px;
        }
        .stButton > button[kind="primary"]:hover { background: #2a394d; border-color: #2a394d; }
        .solarcast-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: .8rem; }
        .solarcast-brand { display: flex; align-items: center; gap: .72rem; }
        .solarcast-mark { width: 22px; height: 22px; border-radius: 50%; background: #f4a62a; box-shadow: 0 0 0 6px #fff0cd; }
        .solarcast-title { font-size: 1.55rem; line-height: 1.15; font-weight: 800; color: #182230; }
        .solarcast-subtitle { color: #667085; font-size: .82rem; margin-top: .15rem; }
        .model-ready { color: #28775c; font-size: .76rem; font-weight: 700; }
        .quality-strip {
            display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px;
            border: 1px solid #dfe5ec; border-radius: 7px; overflow: hidden; background: #dfe5ec;
        }
        .quality-item { background: #fff; padding: .55rem .75rem; }
        .quality-label { display:block; color:#667085; font-size:.68rem; margin-bottom:.18rem; }
        .quality-value { display:block; color:#182230; font-size:.92rem; font-weight:750; }
        .input-summary { color:#667085; font-size:.74rem; line-height:1.5; padding:.5rem .1rem 0; }
        @media (max-width: 900px) {
            .block-container { padding: .8rem 1rem; }
            .solarcast-header { align-items:flex-start; }
            .quality-strip { grid-template-columns: repeat(2, 1fr); }
            .model-ready { display:none; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_quality_strip(metrics: dict) -> None:
    """대표 품질 지표 네 개를 상단 요약 띠로 표시한다."""
    utilization = metrics.get("utilization_model", {})
    generation = utilization.get("generation_metrics", {})
    service = utilization.get("service_metrics", {})
    r2 = generation.get("r2", float("nan"))
    mae = generation.get("mae", float("nan"))
    nmae = service.get("nmae_pct", float("nan"))
    within = service.get("within_5pct_capacity", float("nan"))
    st.markdown(
        f"""
        <div class="quality-strip">
          <div class="quality-item"><span class="quality-label">결정계수 R²</span><span class="quality-value">{r2:.3f}</span></div>
          <div class="quality-item"><span class="quality-label">평균 오차 MAE</span><span class="quality-value">{mae:.2f} MWh</span></div>
          <div class="quality-item"><span class="quality-label">설비용량 대비 오차</span><span class="quality-value">{nmae:.2f}%</span></div>
          <div class="quality-item"><span class="quality-label">±5% 허용오차 충족률</span><span class="quality-value">{within:.1%}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_charts() -> None:
    """저장된 평가 산출물이 있을 때 모델·시간·지역별 진단을 순서대로 그린다."""
    metrics = _load_metrics()
    metric_frame = _metrics_frame(metrics)
    if metric_frame.empty:
        st.info("outputs/metrics.json에 모델 결과가 없습니다. 먼저 `python3 -m src.train`을 실행하세요.")
        return

    utilization = metrics.get("utilization_model", {})
    generation_metrics = utilization.get("generation_metrics", {})
    daytime_metrics = utilization.get("daytime_generation_metrics", {})
    service = utilization.get("service_metrics", {})

    score_cols = st.columns(4)
    mae = generation_metrics.get("mae", float("nan"))
    score_cols[0].metric("MAE", f"{mae:.2f} MWh", help="예측이 실제와 평균적으로 벗어나는 발전량")
    score_cols[1].metric("R2", f"{generation_metrics.get('r2', float('nan')):.3f}", help="1에 가까울수록 실제 변동을 잘 설명")
    daytime_mae = daytime_metrics.get("mae")
    score_cols[2].metric(
        "주간 MAE",
        f"{daytime_mae:.2f} MWh" if daytime_mae is not None else "N/A",
        help="태양고도가 0보다 큰 시간대만 집계한 오차",
    )
    within = service.get("within_5pct_capacity")
    score_cols[3].metric(
        "정확률",
        f"{within:.1%}" if within is not None else "N/A",
        help="주간 예측 오차가 설비용량의 ±5% 이내인 시간 비율",
    )
    nmae = service.get("nmae_pct")
    if nmae is not None:
        st.caption(f"nMAE(설비용량 대비 평균 오차): {nmae:.2f}%")

    st.subheader("모델 성능 비교")
    _render_model_comparison(metric_frame)

    hour_errors = _load_table("outputs/error_by_hour.csv")
    if not hour_errors.empty:
        st.subheader("시간대별 오차")
        hour_errors = hour_errors.sort_values("hour")
        _render_hour_errors(hour_errors)

    region_errors = _load_table("outputs/error_by_region.csv")
    if not region_errors.empty:
        st.subheader("지역별 오차")
        top_regions = region_errors.sort_values("mae", ascending=False).head(12)
        _render_region_errors(top_regions)

    predictions = _load_table(
        "outputs/test_predictions.csv",
        columns=("datetime", "actual_generation_mwh", "predicted_generation_mwh"),
    )
    if not predictions.empty:
        st.subheader("실제값과 예측값")
        sample = predictions.sort_values("datetime").tail(240).copy()
        sample["datetime"] = pd.to_datetime(sample["datetime"], errors="coerce")
        _render_prediction_lines(sample)


# Streamlit은 위젯 변경마다 파일을 다시 실행하므로, 위의 캐시 함수가 모델과 표를 재사용한다.
st.set_page_config(page_title="SolarCast AI", layout="wide", initial_sidebar_state="collapsed")
_inject_styles()

try:
    BUNDLE, BUNDLE_NAME = _resolve_bundle()
except FileNotFoundError as exc:
    st.error(f"{exc} Run `python3 -m src.train` from the repository root first.")
    st.stop()

st.markdown(
    f"""
    <div class="solarcast-header">
      <div class="solarcast-brand">
        <span class="solarcast-mark"></span>
        <div><div class="solarcast-title">SolarCast AI</div><div class="solarcast-subtitle">지역과 기상 조건으로 예측하는 시간별 태양광 발전량</div></div>
      </div>
      <div class="model-ready">● {BUNDLE.get('estimator', 'model')} 모델 준비됨</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 왼쪽은 입력, 오른쪽은 결과로 고정해 예측 조건과 변화를 한 화면에서 비교한다.
input_col, result_col = st.columns([0.8, 2.2], gap="large")

with input_col:
    with st.container(border=True):
        st.subheader("예측 조건")
        region = st.selectbox("지역", REGIONS)
        date_col, time_col = st.columns(2)
        with date_col:
            selected_date = st.date_input("날짜")
        with time_col:
            selected_time = st.time_input("시간", value=time(hour=12))
        capacity_mw = st.number_input("설비용량 (MW)", min_value=0.1, value=100.0, step=0.1)
        condition = st.radio("날씨 상태", WEATHER_CONDITIONS, horizontal=True)
        prediction_datetime = pd.Timestamp(datetime.combine(selected_date, selected_time))
        defaults = weather_defaults(prediction_datetime, condition)

        manual_weather = st.toggle("상세 기상값 직접 조정", value=False)
        if manual_weather:
            weather_col1, weather_col2 = st.columns(2)
            with weather_col1:
                temperature = st.number_input("기온 (°C)", value=defaults["temperature"])
                humidity = st.number_input("습도 (%)", min_value=0.0, max_value=100.0, value=defaults["humidity"])
                cloud_cover = st.number_input("구름량", min_value=0.0, max_value=10.0, value=defaults["cloud_cover"])
                rainfall = st.number_input("강수량 (mm)", min_value=0.0, value=defaults["rainfall"])
            with weather_col2:
                wind_speed = st.number_input("풍속 (m/s)", min_value=0.0, value=defaults["wind_speed"])
                sunshine = st.number_input("일조시간 (hr)", min_value=0.0, value=defaults["sunshine"])
                solar_radiation = st.number_input("일사량", min_value=0.0, value=defaults["solar_radiation"])
            weather = {
                "temperature": temperature,
                "rainfall": rainfall,
                "humidity": humidity,
                "wind_speed": wind_speed,
                "cloud_cover": cloud_cover,
                "sunshine": sunshine,
                "solar_radiation": solar_radiation,
            }
        else:
            weather = defaults

        st.button("예측 업데이트", type="primary", use_container_width=True)
        st.markdown(
            f'<div class="input-summary">{condition} 기준 · 기온 {weather["temperature"]:g}°C · 습도 {weather["humidity"]:g}% · 구름량 {weather["cloud_cover"]:g}</div>',
            unsafe_allow_html=True,
        )

# 한 시각만 선택해도 하루 전체를 예측해 선택 시각과 일 발전량을 함께 보여 준다.
day_rows = build_hourly_rows(region, selected_date, capacity_mw, weather)
try:
    day_prediction = predict_generation(BUNDLE, day_rows)
except ValueError as exc:
    with result_col:
        st.error(str(exc))
else:
    selected_hour = selected_time.hour
    hours = day_prediction["datetime"].dt.hour
    selected_row = day_prediction[hours == selected_hour].iloc[0]
    peak_row = day_prediction.loc[day_prediction["predicted_generation_mwh"].idxmax()]
    daily_total = float(day_prediction["predicted_generation_mwh"].sum())
    utilization = selected_row["predicted_utilization"]

    with result_col:
        st.subheader("예측 결과")
        result_cols = st.columns(4)
        result_cols[0].metric(f"{selected_hour}시 발전량", f"{selected_row['predicted_generation_mwh']:.2f} MWh")
        result_cols[1].metric(f"{selected_hour}시 이용률", f"{utilization:.1%}" if pd.notna(utilization) else "N/A")
        result_cols[2].metric("일 발전량 합계", f"{daily_total:.1f} MWh")
        result_cols[3].metric(
            "피크 시간",
            f"{int(peak_row['datetime'].hour)}시",
        )
        if pd.notna(utilization):
            st.progress(
                min(max(float(utilization), 0.0), 1.0),
                text=f"설비용량 {capacity_mw:g} MW의 {utilization:.1%} 수준",
            )
        _render_day_curve(day_prediction, selected_hour)
        _render_quality_strip(_load_metrics())

    warnings = validate_rows(BUNDLE, day_rows)
    if warnings:
        with input_col:
            with st.expander("입력 데이터 알림"):
                for warning in warnings:
                    st.warning(warning)

# 운영 예측과 오프라인 평가를 분리해 기본 화면은 단순하게 유지한다.
with st.expander("상세 모델 분석 보기"):
    _render_metric_charts()
    _render_metadata_caption(BUNDLE, BUNDLE_NAME)
