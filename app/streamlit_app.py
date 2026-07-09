from __future__ import annotations

import sys
from datetime import datetime, time
from pathlib import Path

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


def _resolve_bundle() -> tuple[dict, Path]:
    candidates = [
        ROOT / "models" / "solarcast_utilization_model.pkl",
        ROOT / "models" / "solarcast_generation_model.pkl",
    ]
    for path in candidates:
        if path.exists():
            return load_model_bundle(path), path
    raise FileNotFoundError("No trained model bundle found in models/.")


st.set_page_config(page_title="SolarCast AI", layout="centered")
st.title("SolarCast AI")
st.caption("기상 데이터를 기반으로 지역별 태양광 발전량과 이용률을 예측합니다.")

try:
    BUNDLE, BUNDLE_PATH = _resolve_bundle()
except FileNotFoundError as exc:
    st.error(f"{exc} Run `python3 -m src.train` from the repository root first.")
    st.stop()


with st.form("prediction_form"):
    region = st.selectbox("지역", REGIONS)
    selected_date = st.date_input("날짜")
    selected_time = st.time_input("시간", value=time(hour=12))
    capacity_mw = st.number_input("설비용량 (MW)", min_value=0.0, value=100.0, step=1.0)

    col1, col2 = st.columns(2)
    with col1:
        temperature = st.number_input("기온 (°C)", value=20.0)
        rainfall = st.number_input("강수량 (mm)", min_value=0.0, value=0.0)
        humidity = st.number_input("습도 (%)", min_value=0.0, max_value=100.0, value=60.0)
        wind_speed = st.number_input("풍속 (m/s)", min_value=0.0, value=2.0)
    with col2:
        cloud_cover = st.number_input("구름량", min_value=0.0, max_value=10.0, value=3.0)
        sunshine = st.number_input("일조시간 (hr)", min_value=0.0, value=0.5)
        solar_radiation = st.number_input("일사량", min_value=0.0, value=0.5)

    submitted = st.form_submit_button("예측")

if submitted:
    prediction_datetime = pd.Timestamp(datetime.combine(selected_date, selected_time))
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
        st.metric("예상 발전량", f"{prediction['predicted_generation_mwh']:.2f} MWh")
        utilization = prediction["predicted_utilization"]
        if pd.notna(utilization):
            st.metric("예상 이용률", f"{utilization:.2%}")
        else:
            st.metric("예상 이용률", "N/A")
        st.caption(f"사용 모델: {prediction['estimator']} ({BUNDLE_PATH.name})")
