"""Step 8: EngineTwin dashboard. Run with: streamlit run dashboard/app.py"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data/raw/cmapss"

COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
STATUS_COLORS = {"red": "#E24B4A", "amber": "#EF9F27", "green": "#1D9E75"}

st.set_page_config(page_title="EngineTwin", layout="wide")


@st.cache_data
def load():
    fleet = pd.read_csv(RESULTS / "fd001_fleet_risk.csv")
    what_if = json.loads((RESULTS / "fd001_what_if.json").read_text())
    explanations = json.loads((RESULTS / "fd001_explanations.json").read_text())
    uncertainty = json.loads((RESULTS / "fd001_uncertainty.json").read_text())
    scores = json.loads((RESULTS / "fd001_results.json").read_text())
    history = pd.read_csv(DATA / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    return fleet, what_if, explanations, uncertainty, scores, history


fleet, what_if, explanations, uncertainty, scores, history = load()
width = uncertainty["range_half_width_flights"]

st.title("EngineTwin: turbofan fleet health")
st.caption("NASA C-MAPSS FD001 test fleet (simulated engines). Predictions by an LSTM; costs are example values.")

# ---------- Fleet overview ----------
counts = fleet["status"].value_counts().reindex(["red", "amber", "green"], fill_value=0)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Engines", len(fleet))
c2.metric("Red: service now", int(counts["red"]))
c3.metric("Amber: plan soon", int(counts["amber"]))
c4.metric("LSTM error (RMSE)", f"{scores['LSTM']['rmse']} flights")

left, right = st.columns([1, 2])
with left:
    donut = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.55,
                             marker_colors=[STATUS_COLORS[s] for s in counts.index], sort=False))
    donut.update_layout(title="Fleet status", height=320, margin=dict(t=40, b=0, l=0, r=0))
    st.plotly_chart(donut, width="stretch")
with right:
    st.subheader("Service order")
    st.dataframe(
        fleet.rename(columns={
            "predicted_flights_left": "flights left",
            "risk_fail_within_10": "risk in 10",
            "risk_fail_within_30": "risk in 30",
            "latest_safe_maintenance_in_flights": "service within",
        }),
        hide_index=True, height=320, width="stretch",
    )

st.divider()

# ---------- One engine ----------
engine = st.selectbox("Choose an engine", fleet["engine"].tolist(), format_func=lambda e: f"Engine {e}")
row = fleet[fleet["engine"] == engine].iloc[0]
pred = row["predicted_flights_left"]

a, b, c = st.columns(3)
a.metric("Predicted flights left", f"{pred:.0f}")
b.metric("90% range", f"{max(0, pred - width):.0f} to {min(125, pred + width):.0f}")
c.markdown(f"### Status: :{'red' if row['status'] == 'red' else 'orange' if row['status'] == 'amber' else 'green'}[{row['status']}]")

g1, g2 = st.columns(2)
with g1:
    reasons = pd.DataFrame(explanations[str(engine)]["top_reasons"])
    bar = px.bar(reasons, x="effect_flights", y="sensor", orientation="h",
                 title="Top reasons (SHAP): effect on flights left", color_discrete_sequence=["#D85A30"])
    bar.update_layout(height=300, yaxis={"categoryorder": "total descending"})
    st.plotly_chart(bar, width="stretch")
with g2:
    sensor = st.selectbox("Sensor history", FEATURES, index=FEATURES.index("sensor_11"))
    engine_history = history[history["engine"] == engine]
    line = px.line(engine_history, x="cycle", y=sensor, title=f"{sensor} over this engine's flights")
    line.update_traces(line_color="#378ADD")
    line.update_layout(height=300)
    st.plotly_chart(line, width="stretch")

# ---------- What if ----------
st.subheader("What if we wait?")
table = pd.DataFrame(what_if[str(engine)])
wait = st.slider("Flights until maintenance", 0, int(table["wait_flights"].max()), 10)
pick = table[table["wait_flights"] == wait].iloc[0]
w1, w2 = st.columns(2)
w1.metric("Chance it fails first", f"{pick['failure_risk']:.0%}")
w2.metric("Expected cost (planned visit = 1)", f"{pick['expected_cost']:.2f}")

curve = px.line(table, x="wait_flights", y="failure_risk", title="Failure risk if maintenance waits")
curve.add_vline(x=wait, line_dash="dash", line_color="grey")
curve.add_hline(y=0.05, line_dash="dot", line_color="#E24B4A", annotation_text="5% accepted risk")
curve.update_layout(height=320, yaxis_tickformat=".0%")
st.plotly_chart(curve, width="stretch")

# ---------- Models ----------
with st.expander("Model comparison on 100 test engines"):
    st.dataframe(pd.DataFrame(scores).T.rename(columns={"rmse": "RMSE (flights)", "nasa_score": "NASA score"}))