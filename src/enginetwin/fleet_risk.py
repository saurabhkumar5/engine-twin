"""Step 7: fleet risk list and a "what if we wait k flights?" calculator for every engine."""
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

# Maintenance assumptions (example values, not real airline costs - change them in one place).
PLANNED_COST = 1.0      # cost of a planned shop visit = 1 unit
FAILURE_COST = 10.0     # an unplanned failure costs 10x a planned visit
MAX_RISK = 0.05         # we accept at most a 5% chance of failing before maintenance
NEIGHBOURS = 300        # calibration windows with the most similar prediction


def load(name):
    return pd.read_csv(DATA / f"{name}_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)


train = load("train")
train["RUL"] = (train.groupby("engine")["cycle"].transform("max") - train["cycle"]).clip(upper=RUL_CAP)
test = load("test")
low, high = train[FEATURES].min(), train[FEATURES].max()
train[FEATURES] = (train[FEATURES] - low) / (high - low)
test[FEATURES] = (test[FEATURES] - low) / (high - low)


def windows(df, with_label=True):
    xs, ys, ids = [], [], []
    for engine_id, engine in df.groupby("engine"):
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
            ids.append(int(engine_id))
    return np.stack(xs), (np.array(ys, np.float32) if with_label else ids)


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


# Calibration engines (same 20 as Steps 4-5): how wrong was the LSTM, and in which direction?
rng = np.random.default_rng(SEED)
cal_engines = rng.choice(train["engine"].unique(), size=20, replace=False)
x_cal, y_cal = windows(train[train["engine"].isin(cal_engines)])
cal_pred = predict(x_cal)
cal_error = y_cal - cal_pred  # positive = engine lasted longer than predicted


def failure_risk(pred, flights):
    """Chance the engine fails within `flights` flights, from the errors of similar past predictions."""
    nearest = np.argsort(np.abs(cal_pred - pred))[:NEIGHBOURS]
    possible_true_rul = pred + cal_error[nearest]
    return float(np.mean(possible_true_rul <= flights))


def what_if(pred, max_wait=60):
    """For waiting 0..max_wait flights: risk of failing first, and expected cost."""
    rows = []
    for wait in range(0, max_wait + 1):
        risk = failure_risk(pred, wait)
        cost = risk * FAILURE_COST + (1 - risk) * PLANNED_COST
        rows.append({"wait_flights": wait, "failure_risk": round(risk, 3), "expected_cost": round(cost, 2)})
    return rows


def latest_safe_wait(pred):
    safe = [r["wait_flights"] for r in what_if(pred, RUL_CAP) if r["failure_risk"] <= MAX_RISK]
    return max(safe) if safe else 0


x_test, engine_ids = windows(test, with_label=False)
pred = predict(x_test)

fleet = []
for engine_id, p in zip(engine_ids, pred):
    risk_10 = failure_risk(p, 10)
    risk_30 = failure_risk(p, 30)
    status = "red" if risk_10 > MAX_RISK else ("amber" if risk_30 > MAX_RISK else "green")
    fleet.append({
        "engine": engine_id,
        "predicted_flights_left": round(float(p), 1),
        "risk_fail_within_10": round(risk_10, 3),
        "risk_fail_within_30": round(risk_30, 3),
        "latest_safe_maintenance_in_flights": latest_safe_wait(p),
        "status": status,
    })

fleet = pd.DataFrame(fleet).sort_values(["risk_fail_within_10", "risk_fail_within_30", "predicted_flights_left"],
                                        ascending=[False, False, True])

counts = fleet["status"].value_counts().reindex(["red", "amber", "green"], fill_value=0)
print(f"Fleet of {len(fleet)} engines: {counts['red']} red, {counts['amber']} amber, {counts['green']} green")
print("\nTop 5 engines to service first:")
print(fleet.head(5).to_string(index=False))

# Honest check against NASA's true answers (the model never saw them).
true_rul = pd.read_csv(DATA / "RUL_FD001.txt", header=None)[0]
fleet["true_flights_left"] = fleet["engine"].map(lambda e: int(true_rul[e - 1]))
too_late = int((fleet["true_flights_left"] <= fleet["latest_safe_maintenance_in_flights"]).sum())
print(f"\nCheck: {too_late} of {len(fleet)} engines would have failed before their 'latest safe' maintenance "
      f"(expected about {MAX_RISK * len(fleet):.0f} at {MAX_RISK:.0%} accepted risk)")
for k in (10, 30):
    print(f"Check: average predicted risk of failing within {k} flights {fleet[f'risk_fail_within_{k}'].mean():.0%}, "
          f"actual {np.mean(fleet['true_flights_left'] <= k):.0%}")
fleet.drop(columns="true_flights_left").to_csv(RESULTS / "fd001_fleet_risk.csv", index=False)

# What-if tables for the dashboard.
what_if_all = {int(e): what_if(float(p)) for e, p in zip(engine_ids, pred)}
(RESULTS / "fd001_what_if.json").write_text(json.dumps(what_if_all))

# Graph 1: donut of fleet status.
plt.figure(figsize=(5, 5))
plt.pie(counts.values, labels=[f"{s} ({n})" for s, n in counts.items()], colors=["#E24B4A", "#EF9F27", "#1D9E75"],
        wedgeprops={"width": 0.4, "edgecolor": "white"}, startangle=90)
plt.title("FD001 fleet status\nred: >5% risk within 10 flights, amber: within 30")
plt.tight_layout()
plt.savefig(FIGURES / "10_fleet_status_donut.png", dpi=120)
plt.close()

# Graph 2: what-if curves for three example engines.
examples = [fleet.iloc[0], fleet.iloc[len(fleet) // 2], fleet.iloc[-1]]
fig, ax = plt.subplots(figsize=(8, 4.5))
for row, color in zip(examples, ["#E24B4A", "#EF9F27", "#1D9E75"]):
    table = pd.DataFrame(what_if(row["predicted_flights_left"]))
    ax.plot(table["wait_flights"], table["failure_risk"] * 100, color=color,
            label=f"Engine {row['engine']} ({row['predicted_flights_left']:.0f} flights predicted)")
ax.axhline(MAX_RISK * 100, color="grey", linestyle="--", linewidth=0.8, label=f"Accepted risk ({MAX_RISK:.0%})")
ax.set_xlabel("If we wait this many flights before maintenance...")
ax.set_ylabel("...chance it fails first (%)")
ax.set_title("What if we wait? Failure risk by engine")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "11_what_if_risk.png", dpi=120)
plt.close(fig)

print("\nSaved fd001_fleet_risk.csv, fd001_what_if.json and 2 graphs")