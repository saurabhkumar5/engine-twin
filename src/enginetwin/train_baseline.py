"""Step 3: first model (Random Forest) on NASA C-MAPSS FD001."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

DATA = Path("data/raw/cmapss")
FIGURES = Path("results/figures")
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)

COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
# The 14 sensors that change (found in Step 2).
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
RUL_CAP = 125  # while the engine is still healthy, we call it "125 flights left"


def load(name):
    return pd.read_csv(DATA / f"{name}_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)


# Training data: full life of 100 engines, so RUL is known for every flight.
train = load("train")
train["RUL"] = train.groupby("engine")["cycle"].transform("max") - train["cycle"]
train["RUL"] = train["RUL"].clip(upper=RUL_CAP)

# Test data: 100 other engines, stopped before failure. We predict RUL at their LAST flight.
test = load("test")
test_last = test.groupby("engine").tail(1).reset_index(drop=True)
true_rul = pd.read_csv(DATA / "RUL_FD001.txt", header=None)[0].clip(upper=RUL_CAP).to_numpy()


def nasa_score(true, pred):
    """NASA's PHM08 score: a late prediction is punished more than an early one. Lower is better."""
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def report(name, pred):
    rmse = mean_squared_error(true_rul, pred) ** 0.5
    print(f"{name:28s} RMSE {rmse:6.2f} flights   NASA score {nasa_score(true_rul, pred):10.0f}")
    return rmse


# Baseline 0: always guess the average. Any real model must beat this.
report("Always guess the average", np.full(len(true_rul), train["RUL"].mean()))

# Model 1: Random Forest = 200 decision trees that vote.
model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42)
model.fit(train[FEATURES], train["RUL"])
pred = model.predict(test_last[FEATURES])
rmse = report("Random Forest", pred)
joblib.dump(model, MODELS / "random_forest_fd001.joblib")

# Graph: true vs predicted flights left, one dot per test engine.
plt.figure(figsize=(6, 6))
plt.scatter(true_rul, pred, s=22, color="#378ADD", alpha=0.8)
plt.plot([0, RUL_CAP], [0, RUL_CAP], color="#D85A30", linewidth=1, label="Perfect prediction")
plt.xlabel("True flights left")
plt.ylabel("Predicted flights left")
plt.title(f"Random Forest on FD001 test engines (RMSE {rmse:.1f})")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "04_rf_true_vs_pred.png", dpi=120)
plt.close()

# Graph: which sensors the forest relied on most.
importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
plt.figure(figsize=(7, 5))
plt.barh(importance.index, importance.values, color="#1D9E75")
plt.xlabel("Importance (share of the forest's decisions)")
plt.title("Random Forest: which sensors it used most")
plt.tight_layout()
plt.savefig(FIGURES / "05_rf_sensor_importance.png", dpi=120)
plt.close()

print("\nSaved model in models/ and 2 graphs in results/figures/")