"""Step 10: from flight sensors, estimate how worn each engine part is (N-CMAPSS)."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

DATA = Path("data/raw/ncmapss/ncmapss_flights.csv")
FIGURES = Path("results/figures")
MODELS = Path("models")
RESULTS = Path("results")

PARTS = ["fan", "LPC", "HPC", "HPT", "LPT"]
TARGETS = [f"{p}_{k}_mod" for p in PARTS for k in ("eff", "flow")]
CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
BASELINE_FLIGHTS = 10   # each engine's first 10 flights = its own "new engine" reference
SEED = 42

df = pd.read_csv(DATA)
df["engine"] = df["dataset"] + "_u" + df["unit"].astype(int).astype(str)
df = df.sort_values(["engine", "cycle"]).reset_index(drop=True)

# Change of every sensor compared with the same engine's first flights.
first = df[df["cycle"] <= BASELINE_FLIGHTS].groupby("engine")[SENSORS].mean()
delta = df[SENSORS].to_numpy() - first.loc[df["engine"]].to_numpy()
for i, s in enumerate(SENSORS):
    df[f"d_{s}"] = delta[:, i]
FEATURES = CONDITIONS + SENSORS + [f"d_{s}" for s in SENSORS] + ["cycle", "flight_seconds"]

train, test = df[df["split"] == "train"], df[df["split"] == "test"].copy()
print(f"Train: {train['engine'].nunique()} engines, {len(train)} flights | "
      f"Test: {test['engine'].nunique()} engines, {len(test)} flights")

model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
model.fit(train[FEATURES], train[TARGETS])
pred = pd.DataFrame(model.predict(test[FEATURES]), columns=TARGETS, index=test.index)
mean_guess = train[TARGETS].mean()


def damage(table):
    """Wear of each part in %: average size of its efficiency and flow change."""
    return pd.DataFrame({p: 50 * (table[f"{p}_eff_mod"].abs() + table[f"{p}_flow_mod"].abs()) for p in PARTS})


true_dmg, pred_dmg = damage(test), damage(pred)
base_dmg = damage(pd.DataFrame([mean_guess] * len(test), index=test.index))

print("\nPart wear error on test engines (mean absolute error, in % points):")
print(f"{'part':6s} {'average guess':>14s} {'model':>8s}")
metrics = {}
for p in PARTS:
    b = mean_absolute_error(true_dmg[p], base_dmg[p])
    m = mean_absolute_error(true_dmg[p], pred_dmg[p])
    metrics[p] = {"mae_average_guess": round(b, 3), "mae_model": round(m, 3)}
    print(f"{p:6s} {b:14.3f} {m:8.3f}")

# Which part is the most worn at each test engine's last flight?
last = test.groupby("engine")["cycle"].idxmax()
true_top = true_dmg.loc[last].idxmax(axis=1).to_numpy()
pred_top = pred_dmg.loc[last].idxmax(axis=1).to_numpy()
hits = int((true_top == pred_top).sum())
print(f"\nMost-worn part found correctly at last flight: {hits} of {len(last)} test engines")

# Save model, per-flight predictions for the dashboard, and metrics.
MODELS.mkdir(exist_ok=True)
joblib.dump(model, MODELS / "part_health_rf.joblib", compress=3)
out = test[["engine", "dataset", "unit", "cycle", "RUL"]].copy()
for p in PARTS:
    out[f"{p}_true"] = true_dmg[p].round(3)
    out[f"{p}_pred"] = pred_dmg[p].round(3)
out.to_csv(RESULTS / "ncmapss_part_health.csv", index=False)
summary = {
    "train_engines": int(train["engine"].nunique()),
    "test_engines": int(test["engine"].nunique()),
    "parts": metrics,
    "most_worn_part_hits": hits,
    "most_worn_part_total": int(len(last)),
}
(RESULTS / "ncmapss_part_health.json").write_text(json.dumps(summary, indent=2))

# Figure 12: error per part, average guess vs model.
x = np.arange(len(PARTS))
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(x - 0.2, [metrics[p]["mae_average_guess"] for p in PARTS], 0.4, label="average guess", color="#b0b0b0")
ax.bar(x + 0.2, [metrics[p]["mae_model"] for p in PARTS], 0.4, label="random forest", color="#2a6fb0")
ax.set_xticks(x, PARTS)
ax.set_ylabel("mean absolute error (% points)")
ax.set_title("Part wear error on test engines (lower is better)")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "12_part_wear_error.png", dpi=150)

# Figure 13: true vs predicted wear over life for the most worn test engine.
worst = true_dmg.loc[last].max(axis=1).idxmax()
engine = test.loc[worst, "engine"]
rows = test["engine"] == engine
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharey=True)
for ax, p in zip(axes, PARTS):
    ax.plot(test.loc[rows, "cycle"], true_dmg.loc[rows, p], label="true", color="black")
    ax.plot(test.loc[rows, "cycle"], pred_dmg.loc[rows, p], label="predicted", color="#d9534f")
    ax.set_title(p)
    ax.set_xlabel("flight")
axes[0].set_ylabel("wear (%)")
axes[0].legend()
fig.suptitle(f"Part wear over life, test engine {engine}")
fig.tight_layout()
fig.savefig(FIGURES / "13_part_wear_one_engine.png", dpi=150)
print(f"\nSaved models/part_health_rf.joblib, results/ncmapss_part_health.csv/.json, figures 12-13 ({engine})")