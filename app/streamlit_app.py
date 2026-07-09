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

from src.predict import load_model_bundle, predict_generation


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


def _resolve_bundle() -> tuple[dict, Path]:
    candidates = [
        ROOT / "models" / "solarcast_utilization_model.pkl",
        ROOT / "models" / "solarcast_generation_model.pkl",
    ]
    for path in candidates:
        if path.exists():
            return load_model_bundle(path), path
    raise FileNotFoundError("No trained model bundle found in models/.")


def _weather_defaults(prediction_datetime: pd.Timestamp) -> dict[str, float]:
    month = prediction_datetime.month
    hour = prediction_datetime.hour
    if month in {12, 1, 2}:
        temperature, humidity, sunshine, radiation = 3.0, 58.0, 0.45, 0.35
    elif month in {3, 4, 5}:
        temperature, humidity, sunshine, radiation = 16.0, 55.0, 0.65, 0.55
    elif month in {6, 7, 8}:
        temperature, humidity, sunshine, radiation = 27.0, 72.0, 0.7, 0.65
    else:
        temperature, humidity, sunshine, radiation = 17.0, 60.0, 0.6, 0.5

    is_daylight = 6 <= hour <= 20
    return {
        "temperature": temperature,
        "rainfall": 0.0,
        "humidity": humidity,
        "wind_speed": 2.0,
        "cloud_cover": 3.0 if is_daylight else 6.0,
        "sunshine": sunshine if is_daylight else 0.0,
        "solar_radiation": radiation if is_daylight else 0.0,
    }


def _load_metrics() -> dict:
    path = ROOT / "outputs" / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics_frame(metrics: dict) -> pd.DataFrame:
    rows = []
    util_generation = metrics.get("utilization_model", {}).get("generation_metrics", {})
    direct_generation = metrics.get("direct_generation_model", {}).get("generation_metrics", {})
    linear = metrics.get("linear_generation_baseline", {})
    knn = metrics.get("knn_generation_baseline", {}).get("generation_metrics", {})
    for label, values in [
        ("이용률 기반", util_generation),
        ("직접 예측", direct_generation),
        ("선형 기준", linear),
        ("KNN 기준", knn),
    ]:
        if values:
            rows.append(
                {
                    "model": label,
                    "MAE": values.get("mae"),
                    "RMSE": values.get("rmse"),
                    "R2": values.get("r2"),
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _load_table(path: str) -> pd.DataFrame:
    table_path = ROOT / path
    if not table_path.exists():
        return pd.DataFrame()
    return pd.read_csv(table_path)


def _render_metric_charts() -> None:
    metrics = _load_metrics()
    metric_frame = _metrics_frame(metrics)
    if metric_frame.empty:
        st.info("outputs/metrics.json")
        return

    score_cols = st.columns(3)
    generation_metrics = metrics.get("utilization_model", {}).get("generation_metrics", {})
    score_cols[0].metric("MAE", f"{generation_metrics.get('mae', float('nan')):.2f}")
    score_cols[1].metric("RMSE", f"{generation_metrics.get('rmse', float('nan')):.2f}")
    score_cols[2].metric("R2", f"{generation_metrics.get('r2', float('nan')):.3f}")

    st.subheader("모델 비교")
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

    predictions = _load_table("outputs/test_predictions.csv")
    if not predictions.empty:
        st.subheader("실제값과 예측값")
        sample = predictions.sort_values("datetime").tail(240).copy()
        sample["datetime"] = pd.to_datetime(sample["datetime"], errors="coerce")
        _render_prediction_lines(sample)


def _prepare_axis(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=16)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#6b7280")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors="#4b5563", labelsize=9)


def _render_model_comparison(metric_frame: pd.DataFrame) -> None:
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
    ordered = region_errors.sort_values("mae", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    ax.barh(ordered["region"], ordered["mae"], color=BLUE, alpha=0.9, label="MAE")
    ax.scatter(ordered["rmse"], ordered["region"], color=GOLD, s=28, label="RMSE")
    ax.legend(frameon=False, loc="lower right")
    _prepare_axis(ax, "지역별 예측 오차", "상위 12개 지역, 낮을수록 좋음")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def _render_prediction_lines(sample: pd.DataFrame) -> None:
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


st.set_page_config(page_title="SolarCast AI", layout="centered")
st.title("SolarCast AI")
st.caption("기상 데이터를 기반으로 지역별 태양광 발전량과 이용률을 예측합니다.")

try:
    BUNDLE, BUNDLE_PATH = _resolve_bundle()
except FileNotFoundError as exc:
    st.error(f"{exc} Run `python3 -m src.train` from the repository root first.")
    st.stop()

prediction_tab, chart_tab = st.tabs(["예측", "분석 그래프"])

with prediction_tab:
    with st.form("prediction_form"):
        region = st.selectbox("지역", REGIONS)
        selected_date = st.date_input("날짜")
        selected_time = st.time_input("시간", value=time(hour=12))
        capacity_mw = st.number_input("설비용량 (MW)", min_value=0.1, value=100.0, step=0.1)
        prediction_datetime = pd.Timestamp(datetime.combine(selected_date, selected_time))
        defaults = _weather_defaults(prediction_datetime)

        with st.expander("기상 상세 입력"):
            col1, col2 = st.columns(2)
            with col1:
                temperature = st.number_input("기온 (°C)", value=defaults["temperature"])
                rainfall = st.number_input("강수량 (mm)", min_value=0.0, value=defaults["rainfall"])
                humidity = st.number_input("습도 (%)", min_value=0.0, max_value=100.0, value=defaults["humidity"])
                wind_speed = st.number_input("풍속 (m/s)", min_value=0.0, value=defaults["wind_speed"])
            with col2:
                cloud_cover = st.number_input("구름량", min_value=0.0, max_value=10.0, value=defaults["cloud_cover"])
                sunshine = st.number_input("일조시간 (hr)", min_value=0.0, value=defaults["sunshine"])
                solar_radiation = st.number_input("일사량", min_value=0.0, value=defaults["solar_radiation"])

        submitted = st.form_submit_button("예측")

    if submitted:
        input_rows = pd.DataFrame(
            [
                {
                    "datetime": prediction_datetime,
                    "source": "manual",
                    "region": region,
                    "capacity_mw": capacity_mw,
                    "temperature": temperature,
                    "rainfall": rainfall,
                    "humidity": humidity,
                    "wind_speed": wind_speed,
                    "cloud_cover": cloud_cover,
                    "sunshine": sunshine,
                    "solar_radiation": solar_radiation,
                    "generation_mwh": 0.0,
                }
            ]
        )

        try:
            prediction = predict_generation(BUNDLE, input_rows).iloc[0]
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.subheader("예측 결과")
            result_cols = st.columns(2)
            result_cols[0].metric("예상 발전량", f"{prediction['predicted_generation_mwh']:.2f} MWh")
            utilization = prediction["predicted_utilization"]
            result_cols[1].metric("예상 이용률", f"{utilization:.2%}" if pd.notna(utilization) else "N/A")
            st.caption(f"사용 모델: {prediction['estimator']} ({BUNDLE_PATH.name})")

with chart_tab:
    _render_metric_charts()
