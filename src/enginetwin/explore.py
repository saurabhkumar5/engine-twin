"""Step 2: look at the NASA C-MAPSS FD001 data with graphs."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA = Path("data/raw/cmapss/train_FD001.txt")
FIGURES = Path("results/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
SENSORS = COLUMNS[5:]

df = pd.read_csv(DATA, sep=r"\s+", header=None, names=COLUMNS)

# RUL = flights left before failure. The last flight of each engine has RUL 0.
last_cycle = df.groupby("engine")["cycle"].transform("max")
df["RUL"] = last_cycle - df["cycle"]

# 1. Sensors that never change carry no information.
spread = df[SENSORS].std()
flat = spread[spread < 0.01].index.tolist()
useful = [s for s in SENSORS if s not in flat]
print(f"Sensors that barely change ({len(flat)}): {flat}")
print(f"Useful sensors ({len(useful)}): {useful}")

# 2. How long did the engines live?
lifetimes = df.groupby("engine")["cycle"].max()
print(f"Engine life: shortest {lifetimes.min()}, average {lifetimes.mean():.0f}, longest {lifetimes.max()} flights")

plt.figure(figsize=(7, 4))
plt.hist(lifetimes, bins=20, color="#378ADD", edgecolor="white")
plt.xlabel("Flights until failure")
plt.ylabel("Number of engines")
plt.title("FD001: how long each engine lived")
plt.tight_layout()
plt.savefig(FIGURES / "01_engine_lifetimes.png", dpi=120)
plt.close()

# 3. How each useful sensor changes as the engine nears failure (average of all engines).
fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharex=True)
for ax, sensor in zip(axes.flat, useful):
    mean_by_rul = df[df["RUL"] <= 200].groupby("RUL")[sensor].mean()
    ax.plot(mean_by_rul.index, mean_by_rul.values, color="#D85A30")
    ax.set_title(sensor)
    ax.set_xlim(200, 0)
for ax in axes.flat[len(useful):]:
    ax.axis("off")
fig.supxlabel("Flights left before failure (RUL)")
fig.suptitle("FD001: average sensor reading as engines approach failure")
fig.tight_layout()
fig.savefig(FIGURES / "02_sensors_vs_rul.png", dpi=110)
plt.close(fig)

# 4. How strongly each sensor follows RUL (correlation, -1 to +1).
corr = df[useful + ["RUL"]].corr()["RUL"].drop("RUL").sort_values()
print("\nCorrelation of each sensor with RUL:")
print(corr.round(2).to_string())

plt.figure(figsize=(7, 5))
colors = ["#D85A30" if v < 0 else "#1D9E75" for v in corr.values]
plt.barh(corr.index, corr.values, color=colors)
plt.axvline(0, color="grey", linewidth=0.8)
plt.xlabel("Correlation with flights left (RUL)")
plt.title("FD001: which sensors move with engine health")
plt.tight_layout()
plt.savefig(FIGURES / "03_sensor_correlation.png", dpi=120)
plt.close()

print(f"\nSaved 3 graphs in {FIGURES}/")