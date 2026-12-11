"""Step 5: give the LSTM a range ("between X and Y flights") with split conformal prediction."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
COVERAGE = 0.90  # we want the true answer inside the range 90% of the time


def load(name):
    return pd.read_csv(DATA / f"{name}_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)


train = load("train")
train["RUL"] = (train.groupby("engine")["cycle"].transform("max") - train["cycle"]).clip(upper=RUL_CAP)
test = load("test")
true_rul = pd.read_csv(DATA / "RUL_FD001.txt", header=None)[0].clip(upper=RUL_CAP).to_numpy()

low, high = train[FEATURES].min(), train[FEATURES].max()
train[FEATURES] = (train[FEATURES] - low) / (high - low)
test[FEATURES] = (test[FEATURES] - low) / (high - low)


def windows(df, with_label=True):
    xs, ys = [], []
    for _, engine in df.groupby("engine"):
        values = engine[FEATURES].to_numpy(np.float32)
        if len(values) < WINDOW:
            values = np.vstack([np.repeat(values[:1], WINDOW - len(values), axis=0), values])
        if with_label:
            labels = engine["RUL"].to_numpy(np.float32)[-len(values):]
            for end in range(WINDOW, len(values) + 1):
                xs.append(values[end - WINDOW:end])
                ys.append(labels[end - 1])
        else:
            xs.append(values[-WINDOW:])
    return np.stack(xs), (np.array(ys, np.float32) if with_label else None)


class LSTMModel(nn.Module):  # same model as Step 4
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


model = LSTMModel(len(FEATURES))
model.load_state_dict(torch.load(MODELS / "lstm_fd001.pt"))
model.eval()


def predict(x):
    with torch.no_grad():
        return (model(torch.from_numpy(x)) * RUL_CAP).clamp(0, RUL_CAP).numpy()


# Calibration set: the 20 engines the LSTM never trained on (same split as Step 4).
rng = np.random.default_rng(SEED)
cal_engines = rng.choice(train["engine"].unique(), size=20, replace=False)
x_cal, y_cal = windows(train[train["engine"].isin(cal_engines)])
errors = np.abs(predict(x_cal) - y_cal)

# Split conformal: the width that covers 90% of the calibration errors.
n = len(errors)
q_level = min(1.0, np.ceil((n + 1) * COVERAGE) / n)
width = float(np.quantile(errors, q_level))
print(f"Calibration windows: {n}. Range width: +/- {width:.1f} flights")

# Apply to the 100 test engines.
x_test, _ = windows(test, with_label=False)
pred = predict(x_test)
lower = np.clip(pred - width, 0, RUL_CAP)
upper = np.clip(pred + width, 0, RUL_CAP)
inside = (true_rul >= lower) & (true_rul <= upper)
near_failure = true_rul <= 50

summary = {
    "target_coverage": COVERAGE,
    "range_half_width_flights": round(width, 1),
    "coverage_all_test_engines": round(float(inside.mean()), 2),
    "coverage_engines_near_failure": round(float(inside[near_failure].mean()), 2),
    "engines_near_failure": int(near_failure.sum()),
}
print(f"True answer inside the range: {inside.sum()} of {len(inside)} test engines ({inside.mean():.0%})")
print(f"Engines with 50 or fewer flights left: {inside[near_failure].sum()} of {near_failure.sum()} inside ({inside[near_failure].mean():.0%})")
(RESULTS / "fd001_uncertainty.json").write_text(json.dumps(summary, indent=2))

# Graph: every test engine, sorted by true flights left, with its predicted range.
order = np.argsort(true_rul)
x_axis = np.arange(len(order))
plt.figure(figsize=(11, 5))
plt.fill_between(x_axis, lower[order], upper[order], color="#85B7EB", alpha=0.5, label=f"Predicted range ({COVERAGE:.0%})")
plt.plot(x_axis, pred[order], color="#185FA5", linewidth=1, label="LSTM prediction")
plt.scatter(x_axis[inside[order]], true_rul[order][inside[order]], s=14, color="#1D9E75", label="True value, inside range", zorder=3)
plt.scatter(x_axis[~inside[order]], true_rul[order][~inside[order]], s=26, color="#E24B4A", marker="x", label="True value, outside range", zorder=3)
plt.xlabel("Test engines, sorted by true flights left")
plt.ylabel("Flights left")
plt.title(f"LSTM with conformal ranges: {inside.mean():.0%} of true values inside (target {COVERAGE:.0%})")
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig(FIGURES / "07_lstm_ranges.png", dpi=120)
plt.close()

print("\nSaved results/fd001_uncertainty.json and results/figures/07_lstm_ranges.png")