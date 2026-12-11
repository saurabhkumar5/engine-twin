"""Step 11: engine picture coloured by part wear (N-CMAPSS test engines)."""
import json
from pathlib import Path

import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
PARTS = ["fan", "LPC", "HPC", "HPT", "LPT"]
NAMES = {"fan": "Fan", "LPC": "Low-pressure compressor", "HPC": "High-pressure compressor",
         "HPT": "High-pressure turbine", "LPT": "Low-pressure turbine"}
SCALE = [[0, "#1D9E75"], [0.5, "#EF9F27"], [1, "#E24B4A"]]

# Side view of the engine: (x, y) corners of each part, front of the engine on the left.
SHAPES = {
    "fan": [(0, -3.2), (1, -3.2), (1, 3.2), (0, 3.2)],
    "LPC": [(1.2, -2.0), (2.4, -1.8), (2.4, 1.8), (1.2, 2.0)],
    "HPC": [(2.6, -1.7), (4.4, -1.1), (4.4, 1.1), (2.6, 1.7)],
    "burner": [(4.6, -1.3), (5.6, -1.3), (5.6, 1.3), (4.6, 1.3)],
    "HPT": [(5.8, -1.2), (6.6, -1.4), (6.6, 1.4), (5.8, 1.2)],
    "LPT": [(6.8, -1.5), (8.6, -2.1), (8.6, 2.1), (6.8, 1.5)],
    "nozzle": [(8.8, -1.8), (10, -1.1), (10, 1.1), (8.8, 1.8)],
}

st.set_page_config(page_title="EngineTwin: part health", layout="wide")


@st.cache_data
def load():
    table = pd.read_csv(RESULTS / "ncmapss_part_health.csv")
    summary = json.loads((RESULTS / "ncmapss_part_health.json").read_text())
    return table, summary


table, summary = load()
top = max(table[[f"{p}_true" for p in PARTS] + [f"{p}_pred" for p in PARTS]].max())

st.title("EngineTwin: which part is wearing out?")
st.caption("NASA N-CMAPSS test engines (simulated). Wear predicted from flight sensors by a random forest; "
           "true wear comes from the simulator.")

c1, c2, c3 = st.columns(3)
c1.metric("Test engines", summary["test_engines"])
c2.metric("Most-worn part correct", f"{summary['most_worn_part_hits']} of {summary['most_worn_part_total']}")
c3.metric("Train engines", summary["train_engines"])

engine = st.selectbox("Engine", sorted(table["engine"].unique()))
life = table[table["engine"] == engine].sort_values("cycle")
top = max(life[[f"{p}_true" for p in PARTS] + [f"{p}_pred" for p in PARTS]].max())
flight = st.slider("Flight", int(life["cycle"].min()), int(life["cycle"].max()), int(life["cycle"].max()))
now = life[life["cycle"] == flight].iloc[0]
show = st.radio("Colour the picture by", ["predicted wear", "true wear"], horizontal=True)
key = "pred" if show == "predicted wear" else "true"


def colour(value):
    return pc.sample_colorscale(SCALE, min(value / top, 1.0) if top > 0 else 0)[0]


# ---------- Engine picture ----------
fig = go.Figure()
fig.add_shape(type="line", x0=-0.3, y0=0, x1=10.3, y1=0, line=dict(color="#888", width=2, dash="dot"))
for part, corners in SHAPES.items():
    xs = [c[0] for c in corners] + [corners[0][0]]
    ys = [c[1] for c in corners] + [corners[0][1]]
    if part in PARTS:
        wear = now[f"{part}_{key}"]
        fill, text = colour(wear), f"{part}<br>{wear:.2f}%"
        hover = (f"{NAMES[part]}<br>predicted {now[f'{part}_pred']:.2f}%<br>"
                 f"true {now[f'{part}_true']:.2f}%")
    else:
        fill, text, hover = "#d0d0d0", part, part
    fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=fill, mode="lines",
                             line=dict(color="#333", width=1), hoveron="fills", hoverinfo="text",
                             text=hover, showlegend=False))
    fig.add_annotation(x=sum(c[0] for c in corners) / 4, y=0, text=text, showarrow=False,
                       font=dict(size=13, color="black"))
fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                         marker=dict(colorscale=SCALE, cmin=0, cmax=top, color=[0], showscale=True,
                                     colorbar=dict(title="wear %"))))
fig.update_xaxes(visible=False, range=[-0.5, 10.5])
fig.update_yaxes(visible=False, range=[-3.6, 3.6], scaleanchor="x")
fig.update_layout(height=550, margin=dict(t=30, b=0, l=0, r=0), plot_bgcolor="white",
                  title=f"{engine}, flight {flight} ({int(now['RUL'])} flights before failure)")
st.plotly_chart(fig, width="stretch")

# ---------- Wear over life ----------
left, right = st.columns([2, 1])
with left:
    lines = go.Figure()
    for i, p in enumerate(PARTS):
        c = pc.qualitative.Plotly[i]
        lines.add_trace(go.Scatter(x=life["cycle"], y=life[f"{p}_pred"], name=f"{p} predicted",
                                   line=dict(color=c)))
        lines.add_trace(go.Scatter(x=life["cycle"], y=life[f"{p}_true"], name=f"{p} true",
                                   line=dict(color=c, dash="dash")))
    lines.add_vline(x=flight, line_dash="dot", line_color="gray")
    lines.update_layout(title="Wear over life (solid = predicted, dashed = true)", height=380,
                        xaxis_title="flight", yaxis_title="wear (%)", margin=dict(t=40, b=0))
    st.plotly_chart(lines, width="stretch")
with right:
    st.subheader(f"Flight {flight}")
    st.dataframe(pd.DataFrame({
        "part": [NAMES[p] for p in PARTS],
        "predicted %": [round(now[f"{p}_pred"], 2) for p in PARTS],
        "true %": [round(now[f"{p}_true"], 2) for p in PARTS],
    }), hide_index=True, width="stretch")
    worst_pred = max(PARTS, key=lambda p: now[f"{p}_pred"])
    worst_true = max(PARTS, key=lambda p: now[f"{p}_true"])
    st.write(f"Most worn, predicted: **{NAMES[worst_pred]}**")
    st.write(f"Most worn, true: **{NAMES[worst_true]}**")