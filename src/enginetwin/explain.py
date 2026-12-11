"""Step 6: explain each LSTM prediction - which sensors pushed the predicted flights left down or up (SHAP)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from torch import nn

DATA = Path("data/raw/cmapss")
FIGURES = Path("results/figures")
MODELS = Path("models")
RESULTS = Path("results")

COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
RUL_CAP = 125
WINDOW = 30
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)  # SHAP samples randomly; this keeps the numbers the same every run


def load(name):
    return pd.read_csv(DATA / f"{name}_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)


train = load("train")
test = load("test")
low, high = train[FEATURES].min(), train[FEATURES].max()
train[FEATURES] = (train[FEATURES] - low) / (high - low)
test[FEATURES] = (test[FEATURES] - low) / (high - low)


def last_windows(df):
    xs, ids = [], []
    for engine_id, engine in df.groupby("engine"):
        values = engine[FEATURES].to_numpy(np.float32)
        if len(values) < WINDOW:
            values = np.vstack([np.repeat(values[:1], WINDOW - len(values), axis=0), values])
        xs.append(values[-WINDOW:])
        ids.append(int(engine_id))
    return np.stack(xs), ids


def random_windows(df, count, rng):
    xs = []
    groups = [g[FEATURES].to_numpy(np.float32) for _, g in df.groupby("engine")]
    for _ in range(count):
        values = groups[rng.integers(len(groups))]
        end = rng.integers(WINDOW, len(values) + 1)
        xs.append(values[end - WINDOW:end])
    return np.stack(xs)


class LSTMModel(nn.Module):  # same model as Step 4
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1:]).squeeze(-1) * RUL_CAP  # (batch, 1), in flights


model = LSTMModel(len(FEATURES))
model.load_state_dict(torch.load(MODELS / "lstm_fd001.pt"))
model.eval()

# Background = what "normal" inputs look like: 200 random training windows.
background = torch.from_numpy(random_windows(train, 200, np.random.default_rng(SEED)))
x_test, engine_ids = last_windows(test)

explainer = shap.GradientExplainer(model, background)
values = explainer.shap_values(torch.from_numpy(x_test))
values = np.asarray(values).reshape(len(x_test), WINDOW, len(FEATURES))
per_sensor = values.sum(axis=1)  # add up the 30 flights -> effect of each sensor, in flights

with torch.no_grad():
    pred = model(torch.from_numpy(x_test)).squeeze(-1).clamp(0, RUL_CAP).numpy()

# Save the top 3 reasons for every test engine (the dashboard will use this).
explanations = {}
for i, engine_id in enumerate(engine_ids):
    order = np.argsort(per_sensor[i])  # most negative first = pushed flights left down the most
    explanations[engine_id] = {
        "predicted_flights_left": round(float(pred[i]), 1),
        "top_reasons": [
            {"sensor": FEATURES[j], "effect_flights": round(float(per_sensor[i, j]), 1)} for j in order[:3]
        ],
    }
(RESULTS / "fd001_explanations.json").write_text(json.dumps(explanations, indent=2))

# Graph 1: which sensors matter most overall (average size of their effect).
overall = pd.Series(np.abs(per_sensor).mean(axis=0), index=FEATURES).sort_values()
plt.figure(figsize=(7, 5))
plt.barh(overall.index, overall.values, color="#7F77DD")
plt.xlabel("Average effect on predicted flights left")
plt.title("LSTM: which sensors drive the prediction (SHAP)")
plt.tight_layout()
plt.savefig(FIGURES / "08_shap_overall.png", dpi=120)
plt.close()

# Graph 2: the reasons for the engine closest to failure.
worst = int(np.argmin(pred))
effects = pd.Series(per_sensor[worst], index=FEATURES).sort_values()
plt.figure(figsize=(7, 5))
plt.barh(effects.index, effects.values, color=["#D85A30" if v < 0 else "#1D9E75" for v in effects.values])
plt.axvline(0, color="grey", linewidth=0.8)
plt.xlabel("Effect on predicted flights left (red = pushes towards failure)")
plt.title(f"Why engine {engine_ids[worst]} is predicted at {pred[worst]:.0f} flights left")
plt.tight_layout()
plt.savefig(FIGURES / "09_shap_engine_closest_to_failure.png", dpi=120)
plt.close()

top = explanations[engine_ids[worst]]
print(f"Engine closest to failure: {engine_ids[worst]}, predicted {top['predicted_flights_left']} flights left")
for r in top["top_reasons"]:
    print(f"  {r['sensor']:10s} {r['effect_flights']:+6.1f} flights")
print(f"\nMost important sensors overall: {', '.join(overall.index[::-1][:4])}")
print("\nSaved results/fd001_explanations.json and 2 graphs in results/figures/")