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

from src.features import DEFAULT_COORDINATES, REGION_COORDINATES, extraterrestrial_radiation, solar_elevation_deg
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
    candidates = [
        ROOT / "models" / "solarcast_utilization_model.pkl",
        ROOT / "models" / "solarcast_generation_model.pkl",
    ]
    for path in candidates:
        if path.exists():
            return load_model_bundle(path), path.name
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


def _hourly_rows(region: str, date_value, capacity_mw: float, weather: dict[str, float]) -> pd.DataFrame:
    hours = pd.Series(pd.date_range(pd.Timestamp(date_value), periods=24, freq="h"))
    lat, lon = REGION_COORDINATES.get(region, DEFAULT_COORDINATES)
    elevation = solar_elevation_deg(lat, lon, hours)
    extra = extraterrestrial_radiation(hours, elevation)
    peak = float(extra.max())
    scale = extra / peak if peak > 0 else extra * 0.0
    return pd.DataFrame(
        {
            "datetime": hours,
            "source": "manual",
            "region": region,
            "capacity_mw": capacity_mw,
            "temperature": weather["temperature"],
            "rainfall": weather["rainfall"],
            "humidity": weather["humidity"],
            "wind_speed": weather["wind_speed"],
            "cloud_cover": weather["cloud_cover"],
            "sunshine": (scale * weather["sunshine"]).round(4),
            "solar_radiation": (scale * weather["solar_radiation"]).round(4),
            "generation_mwh": 0.0,
        }
    )


def _load_metrics() -> dict:
    path = ROOT / "outputs" / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics_frame(metrics: dict) -> pd.DataFrame:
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
    table_path = ROOT / path
    if not table_path.exists():
        return pd.DataFrame()
    return pd.read_csv(table_path, usecols=list(columns) if columns else None)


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


def _render_day_curve(day_prediction: pd.DataFrame, selected_hour: int) -> None:
    hours = day_prediction["datetime"].dt.hour
    predicted = day_prediction["predicted_generation_mwh"]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    ax.fill_between(hours, 0, predicted, color=BLUE, alpha=0.15)
    ax.plot(hours, predicted, color=BLUE, linewidth=2.2, marker="o", markersize=3.5)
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


def _render_metadata_caption(bundle: dict, bundle_name: str) -> None:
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


def _render_metric_charts() -> None:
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


st.set_page_config(page_title="SolarCast AI", layout="centered")
st.title("SolarCast AI")
st.caption("기상 데이터를 기반으로 지역별 태양광 발전량과 이용률을 예측합니다.")

try:
    BUNDLE, BUNDLE_NAME = _resolve_bundle()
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

        with st.expander("기상 상세 입력 (하루 대표값)"):
            st.caption("기온·습도·풍속·강수·구름은 24시간에 그대로 적용되고, 일조·일사량은 하루 최대값으로 보고 태양 위치에 따라 시간별로 조정됩니다.")
            col1, col2 = st.columns(2)
            with col1:
                temperature = st.number_input("기온 (°C)", value=defaults["temperature"])
                rainfall = st.number_input("강수량 (mm)", min_value=0.0, value=defaults["rainfall"])
                humidity = st.number_input("습도 (%)", min_value=0.0, max_value=100.0, value=defaults["humidity"])
                wind_speed = st.number_input("풍속 (m/s)", min_value=0.0, value=defaults["wind_speed"])
            with col2:
                cloud_cover = st.number_input("구름량", min_value=0.0, max_value=10.0, value=defaults["cloud_cover"])
                sunshine = st.number_input("일조시간 (hr)", min_value=0.0, value=max(defaults["sunshine"], 0.6))
                solar_radiation = st.number_input("일사량", min_value=0.0, value=max(defaults["solar_radiation"], 0.5))

        submitted = st.form_submit_button("예측")

    if submitted:
        weather = {
            "temperature": temperature,
            "rainfall": rainfall,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "cloud_cover": cloud_cover,
            "sunshine": sunshine,
            "solar_radiation": solar_radiation,
        }
        day_rows = _hourly_rows(region, selected_date, capacity_mw, weather)

        try:
            day_prediction = predict_generation(BUNDLE, day_rows)
        except ValueError as exc:
            st.error(str(exc))
        else:
            for warning in validate_rows(BUNDLE, day_rows):
                st.warning(warning)

            selected_hour = selected_time.hour
            hours = day_prediction["datetime"].dt.hour
            selected_row = day_prediction[hours == selected_hour].iloc[0]
            peak_row = day_prediction.loc[day_prediction["predicted_generation_mwh"].idxmax()]
            daily_total = float(day_prediction["predicted_generation_mwh"].sum())

            st.subheader("예측 결과")
            result_cols = st.columns(4)
            result_cols[0].metric("일 발전량 합계", f"{daily_total:.1f} MWh")
            result_cols[1].metric(
                "피크 시간",
                f"{int(peak_row['datetime'].hour)}시",
                f"{peak_row['predicted_generation_mwh']:.2f} MWh",
                delta_color="off",
            )
            result_cols[2].metric(f"{selected_hour}시 발전량", f"{selected_row['predicted_generation_mwh']:.2f} MWh")
            utilization = selected_row["predicted_utilization"]
            result_cols[3].metric(f"{selected_hour}시 이용률", f"{utilization:.1%}" if pd.notna(utilization) else "N/A")

            if pd.notna(utilization):
                st.progress(
                    min(max(float(utilization), 0.0), 1.0),
                    text=f"설비용량 {capacity_mw:g} MW의 {utilization:.1%} 수준으로 발전",
                )

            _render_day_curve(day_prediction, selected_hour)
            _render_metadata_caption(BUNDLE, BUNDLE_NAME)

with chart_tab:
    _render_metric_charts()
    _render_metadata_caption(BUNDLE, BUNDLE_NAME)
