"""Step 15: live digital twin of one engine. Replays its flights: sensors on the engine, remaining life, risk."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/cmapss"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
RUL_CAP, WINDOW, SEED = 125, 30, 42
MAX_RISK, NEIGHBOURS = 0.05, 300          # same rules as Step 7
HEALTHY_FLIGHTS = 30                      # first 30 flights of each training engine = "normal"
STATUS_COLORS = {"red": "#E24B4A", "amber": "#EF9F27", "green": "#1D9E75"}
SCALE = [[0, "#1D9E75"], [0.5, "#EF9F27"], [1, "#E24B4A"]]

# Sensor: (short name, full name, x on the drawing, row above/below, x of the spot it measures)
SENSORS = {
    "sensor_8": ("Nf", "Fan speed (rpm)", 0.2, 1, 0.5),
    "sensor_15": ("BPR", "Bypass ratio", 1.4, 1, 1.0),
    "sensor_2": ("T24", "Temperature after low-pressure compressor (°R)", 2.6, 1, 2.4),
    "sensor_3": ("T30", "Temperature after high-pressure compressor (°R)", 3.8, 1, 4.4),
    "sensor_7": ("P30", "Pressure after high-pressure compressor (psia)", 5.0, 1, 4.4),
    "sensor_12": ("phi", "Fuel flow / Ps30 (pps/psi)", 6.2, 1, 5.1),
    "sensor_9": ("Nc", "Core speed (rpm)", 7.4, 1, 6.2),
    "sensor_4": ("T50", "Temperature after low-pressure turbine (°R)", 8.8, 1, 8.6),
    "sensor_13": ("NRf", "Corrected fan speed (rpm)", 0.4, -1, 0.5),
    "sensor_17": ("htBleed", "Bleed enthalpy", 2.0, -1, 3.5),
    "sensor_11": ("Ps30", "Static pressure after high-pressure compressor (psia)", 3.4, -1, 4.4),
    "sensor_14": ("NRc", "Corrected core speed (rpm)", 4.8, -1, 6.2),
    "sensor_20": ("W31", "High-pressure turbine coolant bleed (lbm/s)", 6.3, -1, 6.2),
    "sensor_21": ("W32", "Low-pressure turbine coolant bleed (lbm/s)", 7.8, -1, 7.7),
}
SHAPES = {
    "fan": [(0, -3.2), (1, -3.2), (1, 3.2), (0, 3.2)],
    "LPC": [(1.2, -2.0), (2.4, -1.8), (2.4, 1.8), (1.2, 2.0)],
    "HPC": [(2.6, -1.7), (4.4, -1.1), (4.4, 1.1), (2.6, 1.7)],
    "burner": [(4.6, -1.3), (5.6, -1.3), (5.6, 1.3), (4.6, 1.3)],
    "HPT": [(5.8, -1.2), (6.6, -1.4), (6.6, 1.4), (5.8, 1.2)],
    "LPT": [(6.8, -1.5), (8.6, -2.1), (8.6, 2.1), (6.8, 1.5)],
    "nozzle": [(8.8, -1.8), (10, -1.1), (10, 1.1), (8.8, 1.8)],
}

st.set_page_config(page_title="EngineTwin: live twin", layout="wide")


class LSTMModel(nn.Module):  # same model as Step 4
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def windows_every_flight(values):
    """One 30-flight window ending at every flight (short starts are padded with the first flight)."""
    padded = np.vstack([np.repeat(values[:1], WINDOW - 1, axis=0), values])
    return np.stack([padded[i:i + WINDOW] for i in range(len(values))]).astype(np.float32)


@st.cache_resource
def load_twin():
    train = pd.read_csv(DATA / "train_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    train["RUL"] = (train.groupby("engine")["cycle"].transform("max") - train["cycle"]).clip(upper=RUL_CAP)
    test = pd.read_csv(DATA / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    true_end = pd.read_csv(DATA / "RUL_FD001.txt", header=None)[0].to_numpy()
    low, high = train[FEATURES].min(), train[FEATURES].max()
    healthy = train[train["cycle"] <= HEALTHY_FLIGHTS]
    normal_mean, normal_std = healthy[FEATURES].mean(), healthy[FEATURES].std()

    model = LSTMModel(len(FEATURES))
    model.load_state_dict(torch.load(MODELS / "lstm_fd001.pt"))
    model.eval()

    def predict(x):
        with torch.no_grad():
            return (model(torch.from_numpy(x)) * RUL_CAP).clamp(0, RUL_CAP).numpy()

    # Calibration errors from the same 20 held-out engines as Steps 4-7 (for the failure risk).
    cal_engines = np.random.default_rng(SEED).choice(train["engine"].unique(), size=20, replace=False)
    xs, ys = [], []
    for _, engine in train[train["engine"].isin(cal_engines)].groupby("engine"):
        values = ((engine[FEATURES] - low) / (high - low)).to_numpy(np.float32)
        labels = engine["RUL"].to_numpy(np.float32)
        for end in range(WINDOW, len(values) + 1):
            xs.append(values[end - WINDOW:end])
            ys.append(labels[end - 1])
    cal_pred = predict(np.stack(xs))
    cal_error = np.array(ys) - cal_pred
    half_width = json.loads((RESULTS / "fd001_uncertainty.json").read_text())["range_half_width_flights"]
    return dict(test=test, true_end=true_end, low=low, high=high, normal_mean=normal_mean,
                normal_std=normal_std, predict=predict, cal_pred=cal_pred, cal_error=cal_error,
                half_width=half_width)


def failure_risk(t, pred, flights):
    nearest = np.argsort(np.abs(t["cal_pred"] - pred))[:NEIGHBOURS]
    return float(np.mean(pred + t["cal_error"][nearest] <= flights))


@st.cache_data
def replay(engine_id):
    """The twin's state after every flight of one test engine."""
    t = load_twin()
    life = t["test"][t["test"]["engine"] == engine_id].reset_index(drop=True)
    scaled = ((life[FEATURES] - t["low"]) / (t["high"] - t["low"])).to_numpy(np.float32)
    life["predicted"] = t["predict"](windows_every_flight(scaled))
    life["true_left"] = t["true_end"][engine_id - 1] + (len(life) - life["cycle"])
    life["risk_10"] = [failure_risk(t, p, 10) for p in life["predicted"]]
    life["risk_30"] = [failure_risk(t, p, 30) for p in life["predicted"]]
    life["status"] = np.where(life["risk_10"] > MAX_RISK, "red", np.where(life["risk_30"] > MAX_RISK, "amber", "green"))
    return life


def engine_picture(row, t):
    z = (row[FEATURES] - t["normal_mean"]) / t["normal_std"]
    hpc_wear = 1 - row["predicted"] / RUL_CAP  # FD001's only fault is high-pressure compressor wear
    fig = go.Figure()
    fig.add_shape(type="line", x0=-0.3, y0=0, x1=10.3, y1=0, line=dict(color="#888", width=2, dash="dot"))
    for part, corners in SHAPES.items():
        xs = [c[0] for c in corners] + [corners[0][0]]
        ys = [c[1] for c in corners] + [corners[0][1]]
        if part == "HPC":
            fill = pc.sample_colorscale(SCALE, float(np.clip(hpc_wear, 0, 1)))[0]
            label, hover = f"HPC<br>{hpc_wear * 100:.0f}% life used", "High-pressure compressor (FD001 fault mode)"
        else:
            fill, label, hover = "#cfd8dc", part, f"{part}: no fault simulated in FD001"
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=fill, mode="lines", hoveron="fills",
                                 line=dict(color="#333", width=1), hoverinfo="text", text=hover, showlegend=False))
        fig.add_annotation(x=sum(c[0] for c in corners) / 4, y=0, text=label, showarrow=False,
                           font=dict(size=12, color="black"))
    for col, (short, name, x, side, target) in SENSORS.items():
        y = 4.6 * side
        fig.add_shape(type="line", x0=x, y0=y - 0.45 * side, x1=target, y1=2.2 * side,
                      line=dict(color="#999", width=1, dash="dot"))
        dev = float(z[col])
        arrow = "▲" if dev > 0.5 else ("▼" if dev < -0.5 else "")
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", showlegend=False,
            marker=dict(size=22, color=pc.sample_colorscale(SCALE, min(abs(dev) / 4, 1.0))[0],
                        line=dict(color="#333", width=1)),
            text=[f"{short} {arrow}<br>{row[col]:.4g}"], textposition="top center" if side > 0 else "bottom center",
            textfont=dict(size=12, color="black"), hoverinfo="text",
            hovertext=[f"{name}<br>now {row[col]:.4g}<br>normal {t['normal_mean'][col]:.4g}"
                       f"<br>{dev:+.1f} std from normal"]))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale=SCALE, cmin=0, cmax=4, color=[0], showscale=True,
                                         colorbar=dict(title="sensor<br>std from<br>normal"))))
    fig.update_xaxes(visible=False, range=[-0.6, 10.6])
    fig.update_yaxes(visible=False, range=[-7, 6.6])
    fig.update_layout(height=560, margin=dict(t=10, b=10, l=10, r=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color="black"))
    return fig


def life_chart(life, flight, half_width):
    done = life[life["cycle"] <= flight]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=done["cycle"], y=(done["predicted"] + half_width).clip(upper=RUL_CAP + 30),
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=done["cycle"], y=(done["predicted"] - half_width).clip(lower=0), fill="tonexty",
                             fillcolor="rgba(42,111,176,0.2)", line=dict(width=0), name="90% range"))
    fig.add_trace(go.Scatter(x=done["cycle"], y=done["predicted"], name="twin's estimate", line=dict(color="#2a6fb0")))
    fig.add_trace(go.Scatter(x=done["cycle"], y=done["true_left"].clip(upper=RUL_CAP), name="NASA's true answer",
                             line=dict(color="black", dash="dash")))
    fig.update_layout(height=330, margin=dict(t=30, b=0), title="Flights left, as the twin saw it",
                      xaxis=dict(title="flight", range=[0, life["cycle"].max() + 1]),
                      yaxis=dict(title="flights left", range=[0, RUL_CAP + 30]))
    return fig


t = load_twin()
st.title("EngineTwin: live digital twin")
st.caption("A virtual copy of one engine, fed flight by flight with that engine's sensor readings "
           "(NASA C-MAPSS FD001 test engine, simulated). Press Play to replay its life.")

engines = sorted(t["test"]["engine"].unique())
c1, c2, c3 = st.columns([2, 2, 1])
engine_id = c1.selectbox("Engine", engines, index=engines.index(34))
speed = c2.select_slider("Replay speed", ["slow", "normal", "fast"], value="normal")
life = replay(int(engine_id))
last = int(life["cycle"].max())
if st.session_state.get("engine") != engine_id:
    st.session_state.engine, st.session_state.flight = engine_id, last
play = c3.button("▶ Play", width="stretch")
flight = st.slider("Flight", 1, last, key="flight")

header, picture, bottom = st.empty(), st.empty(), st.empty()


def draw(f):
    row = life.iloc[f - 1]
    with header.container():
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Flight", f"{f} of {last}")
        m2.metric("Flights left (twin)", f"{row['predicted']:.0f}",
                  help=f"90% range {max(0, row['predicted'] - t['half_width']):.0f}-{row['predicted'] + t['half_width']:.0f}")
        m3.metric("Chance of failing within 10 flights", f"{row['risk_10'] * 100:.0f}%")
        m4.markdown(f"<div style='margin-top:6px'>Status</div><div style='font-size:2rem;font-weight:700;"
                    f"color:{STATUS_COLORS[row['status']]}'>{row['status'].upper()}</div>", unsafe_allow_html=True)
    picture.plotly_chart(engine_picture(row, t), width="stretch", key=f"pic_{f}")
    with bottom.container():
        left, right = st.columns([1, 1])
        left.plotly_chart(life_chart(life, f, t["half_width"]), width="stretch", key=f"life_{f}")
        z = (row[FEATURES] - t["normal_mean"]) / t["normal_std"]
        right.dataframe(pd.DataFrame({
            "sensor": [SENSORS[c][0] for c in FEATURES],
            "what it measures": [SENSORS[c][1] for c in FEATURES],
            "now": [round(row[c], 2) for c in FEATURES],
            "normal": [round(t["normal_mean"][c], 2) for c in FEATURES],
            "std from normal": [round(float(z[c]), 1) for c in FEATURES],
        }).sort_values("std from normal", key=abs, ascending=False), hide_index=True, height=330, width="stretch")


if play:
    step = {"slow": 1, "normal": 2, "fast": 5}[speed]
    for f in list(range(1, last, step)) + [last]:
        draw(f)
        time.sleep(0.15)
else:
    draw(flight)
