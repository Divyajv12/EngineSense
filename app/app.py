import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import load_cmapss_file, add_train_rul
from src.features import build_features, ACTIVE_SENSORS
from src.alerts import (
    compute_healthy_bounds,
    find_abnormal_sensors,
    classify_status,
    score_incoming_data,
)


st.set_page_config(page_title="EngineSense Monitor", layout="wide")


@st.cache_resource
def load_models_and_bounds():
    reports_dir = ROOT_DIR / "reports"
    xgb = joblib.load(reports_dir / "xgb_model.joblib")
    rf_rul = joblib.load(reports_dir / "rf_rul_model.joblib")
    feature_cols = joblib.load(reports_dir / "feature_cols.joblib")

    train_raw = add_train_rul(load_cmapss_file(ROOT_DIR / "data" / "train_FD001.txt"))
    bounds = compute_healthy_bounds(train_raw)
    return xgb, rf_rul, feature_cols, bounds


@st.cache_data
def load_test_fleet():
    xgb, rf_rul, feature_cols, _ = load_models_and_bounds()
    test_raw = load_cmapss_file(ROOT_DIR / "data" / "test_FD001.txt")
    feat_df, _ = build_features(test_raw, sensors=ACTIVE_SENSORS, horizon=30)

    feat_df["failure_prob"] = xgb.predict_proba(feat_df[feature_cols])[:, 1]
    feat_df["pred_rul"] = rf_rul.predict(feat_df[feature_cols]).round(1)

    # C-MAPSS has no vibration sensor, so generate a clearly labeled simulated RMS vibration stream
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.08, size=len(feat_df))
    feat_df["sim_vibration_mm_s"] = (1.1 + 1.4 * feat_df["failure_prob"] + noise).clip(lower=0.4).round(2)

    summary_df, alerts_df = score_incoming_data(
        test_raw, data_dir=str(ROOT_DIR / "data"), reports_dir=str(ROOT_DIR / "reports")
    )
    return feat_df, summary_df, alerts_df


xgb, rf_rul, feature_cols, bounds = load_models_and_bounds()
fleet_df, fleet_summary, fleet_alerts = load_test_fleet()

st.title("EngineSense - Predictive Maintenance Monitor")
st.caption(
    "Monitoring NASA C-MAPSS FD001 turbofan test engines. "
    "Note: C-MAPSS does not include a vibration sensor or direct fuel-rate column; "
    "s12 (phi) is used as a fuel-flow ratio indicator, and the Vibration metric below is simulated."
)

# Sidebar controls
st.sidebar.header("Engine Selection")
engine_ids = sorted(fleet_df["engine_id"].unique())
default_idx = engine_ids.index(34) if 34 in engine_ids else 0
selected_engine = st.sidebar.selectbox("Engine ID (test_FD001)", engine_ids, index=default_idx)

eng_df = fleet_df[fleet_df["engine_id"] == selected_engine].sort_values("cycle").reset_index(drop=True)
max_cycle = int(eng_df["cycle"].max())

slider_key = f"cycle_slider_{selected_engine}"
if slider_key not in st.session_state:
    st.session_state[slider_key] = max_cycle

col_btn1, col_btn2 = st.sidebar.columns(2)
if col_btn1.button("Reset to 30"):
    st.session_state[slider_key] = min(30, max_cycle)
if col_btn2.button("Step +10"):
    st.session_state[slider_key] = min(st.session_state[slider_key] + 10, max_cycle)

current_cycle = st.sidebar.slider("Current operating cycle", 1, max_cycle, key=slider_key)

hist_df = eng_df[eng_df["cycle"] <= current_cycle].copy()
latest = hist_df.iloc[-1]

abn_list = find_abnormal_sensors(latest, bounds)
prob = float(latest["failure_prob"])
pred_rul = float(latest["pred_rul"])
status = classify_status(prob, pred_rul, len(abn_list))

# 1. Health Status & Failure Prediction
st.subheader(f"Engine {selected_engine} - Health Overview (Cycle {current_cycle} of {max_cycle})")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Health Status", status)
m2.metric("Failure Prob (<= 30 cycles)", f"{prob:.1%}")
m3.metric("Estimated RUL", f"{pred_rul:.1f} cycles")
m4.metric("Abnormal Sensors", len(abn_list))

# Maintenance alert banner
if status == "CRITICAL":
    st.error(
        f"CRITICAL ALERT: Engine {selected_engine} has a {prob:.1%} predicted probability of "
        f"failure within 30 cycles (estimated RUL: {pred_rul:.1f} cycles). Schedule inspection immediately."
    )
elif status == "WARNING":
    st.warning(
        f"WARNING: Engine {selected_engine} shows early degradation signs "
        f"(fail prob: {prob:.1%}, estimated RUL: {pred_rul:.1f} cycles)."
    )
else:
    st.success(f"NORMAL: Engine {selected_engine} is operating within normal bounds.")

# 2. Current Cycle Sensor Readings
st.subheader("Current Sensor Readings")
s1, s2, s3, s4, s5, s6 = st.columns(6)
s1.metric("Engine Temp (s3)", f"{latest['s3']:.2f} R")
s2.metric("Exhaust Temp (s4)", f"{latest['s4']:.2f} R")
s3.metric("Static Pressure (s11)", f"{latest['s11']:.2f} psia")
s4.metric("Core Speed (s9)", f"{latest['s9']:.1f} rpm")
s5.metric("Fuel Ratio phi (s12)", f"{latest['s12']:.2f}")
s6.metric("Vibration [Simulated]", f"{latest['sim_vibration_mm_s']:.2f} mm/s")

# 3. Abnormality Detection
st.subheader("Abnormality Detection (±2.5 std from healthy baseline)")
if abn_list:
    st.write("Flagged sensors at current cycle:")
    for item in abn_list:
        st.write(f"- {item}")
else:
    st.write("No real C-MAPSS sensors are outside the ±2.5 std healthy band at this cycle.")

# 4. Historical Sensor Trends & Failure Probability
st.subheader("Historical Trends up to Current Cycle")
c1, c2 = st.columns(2)

with c1:
    st.write("**Exhaust Temp (s4) & Rolling Mean (5 cycles)**")
    temp_chart = hist_df[["cycle", "s4", "s4_rmean5"]].set_index("cycle")
    temp_chart.columns = ["Raw s4", "5-cycle mean"]
    st.line_chart(temp_chart)

with c2:
    st.write("**HPC Static Pressure (s11) & Rolling Mean (5 cycles)**")
    press_chart = hist_df[["cycle", "s11", "s11_rmean5"]].set_index("cycle")
    press_chart.columns = ["Raw s11", "5-cycle mean"]
    st.line_chart(press_chart)

c3, c4 = st.columns(2)
with c3:
    st.write("**Predicted Failure Probability Over Cycles**")
    prob_chart = hist_df[["cycle", "failure_prob"]].set_index("cycle")
    prob_chart.columns = ["Failure Probability"]
    st.line_chart(prob_chart)

with c4:
    st.write("**Vibration Over Cycles [Simulated]**")
    vib_chart = hist_df[["cycle", "sim_vibration_mm_s"]].set_index("cycle")
    vib_chart.columns = ["Simulated Vibration (mm/s)"]
    st.line_chart(vib_chart)

# 5. Fleet Alerts Overview
with st.expander(f"Fleet Maintenance Alerts ({len(fleet_alerts)} active engines in test_FD001)"):
    if not fleet_alerts.empty:
        st.dataframe(
            fleet_alerts[["engine_id", "cycle", "status", "failure_prob", "pred_rul", "message"]],
            width="stretch",
        )
    else:
        st.write("No active fleet alerts.")
