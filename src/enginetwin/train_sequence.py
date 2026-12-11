"""Step 4: LSTM and TCN models that read the last 30 flights, compared with Random Forest."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

DATA = Path("data/raw/cmapss")
FIGURES = Path("results/figures")
MODELS = Path("models")
RESULTS = Path("results")
MODELS.mkdir(exist_ok=True)

COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
RUL_CAP = 125
WINDOW = 30  # each sample = the last 30 flights of one engine
EPOCHS = 60
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(max(1, torch.get_num_threads()))


def load(name):
    return pd.read_csv(DATA / f"{name}_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)


train = load("train")
train["RUL"] = (train.groupby("engine")["cycle"].transform("max") - train["cycle"]).clip(upper=RUL_CAP)
test = load("test")
true_rul = pd.read_csv(DATA / "RUL_FD001.txt", header=None)[0].clip(upper=RUL_CAP).to_numpy()

# Scale every sensor to 0..1 using the training data only.
low = train[FEATURES].min()
high = train[FEATURES].max()
train[FEATURES] = (train[FEATURES] - low) / (high - low)
test[FEATURES] = (test[FEATURES] - low) / (high - low)


def windows(df, with_label=True):
    xs, ys = [], []
    for _, engine in df.groupby("engine"):
        values = engine[FEATURES].to_numpy(np.float32)
        if len(values) < WINDOW:  # pad short histories by repeating the first flight
            values = np.vstack([np.repeat(values[:1], WINDOW - len(values), axis=0), values])
        if with_label:
            labels = engine["RUL"].to_numpy(np.float32)[-len(values):]
            for end in range(WINDOW, len(values) + 1):
                xs.append(values[end - WINDOW:end])
                ys.append(labels[end - 1])
        else:
            xs.append(values[-WINDOW:])
    return np.stack(xs), (np.array(ys, np.float32) if with_label else None)


# Hold out 20 training engines to decide when to stop training.
engines = train["engine"].unique()
rng = np.random.default_rng(SEED)
val_engines = rng.choice(engines, size=20, replace=False)
x_train, y_train = windows(train[~train["engine"].isin(val_engines)])
x_val, y_val = windows(train[train["engine"].isin(val_engines)])
x_test, _ = windows(test, with_label=False)
print(f"Training windows: {len(x_train)}, validation windows: {len(x_val)}, test engines: {len(x_test)}")


class LSTMModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class TCNModel(nn.Module):
    """Temporal Convolutional Network: stacked 1D convolutions that look further back each layer."""

    def __init__(self, n_features, channels=64):
        super().__init__()
        layers, inp = [], n_features
        for dilation in (1, 2, 4, 8):
            layers += [
                nn.Conv1d(inp, channels, kernel_size=3, dilation=dilation, padding=dilation),
                nn.ReLU(),
                nn.Dropout(0.1),
            ]
            inp = channels
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(channels, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out = self.net(x.transpose(1, 2))  # (batch, channels, time)
        return self.head(out[:, :, -1]).squeeze(-1)


def train_model(model, name):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    # Train on RUL / 125 (0..1): neural networks learn much better on small numbers.
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train / RUL_CAP)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val / RUL_CAP)
    best, best_state, patience = float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            idx = order[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_rmse = loss_fn(model(xv), yv).item() ** 0.5 * RUL_CAP
        if val_rmse < best:
            best, best_state, patience = val_rmse, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
        if epoch % 5 == 0:
            print(f"  {name} epoch {epoch:2d}  validation RMSE {val_rmse:6.2f}")
        if patience >= 8:  # stop when it stops improving
            print(f"  {name} stopped early at epoch {epoch}")
            break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODELS / f"{name.lower()}_fd001.pt")
    model.eval()
    with torch.no_grad():
        return (model(torch.from_numpy(x_test)) * RUL_CAP).clamp(0, RUL_CAP).numpy()


def nasa_score(true, pred):
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def metrics(pred):
    return {
        "rmse": round(float(np.sqrt(np.mean((pred - true_rul) ** 2))), 2),
        "nasa_score": round(nasa_score(true_rul, pred)),
    }


results, predictions = {}, {}

rf = joblib.load(MODELS / "random_forest_fd001.joblib")  # from Step 3
raw_test = load("test").groupby("engine").tail(1)
predictions["Random Forest"] = rf.predict(raw_test[FEATURES])

predictions["LSTM"] = train_model(LSTMModel(len(FEATURES)), "LSTM")
predictions["TCN"] = train_model(TCNModel(len(FEATURES)), "TCN")

print("\nFD001 test results (100 engines, lower is better):")
for name, pred in predictions.items():
    results[name] = metrics(pred)
    print(f"  {name:14s} RMSE {results[name]['rmse']:6.2f}   NASA score {results[name]['nasa_score']:6d}")

(RESULTS / "fd001_results.json").write_text(json.dumps(results, indent=2))

# Graph: the three models side by side.
names = list(results)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(names, [results[n]["rmse"] for n in names], color=["#888780", "#378ADD", "#1D9E75"])
axes[0].set_title("RMSE (flights)")
axes[1].bar(names, [results[n]["nasa_score"] for n in names], color=["#888780", "#378ADD", "#1D9E75"])
axes[1].set_title("NASA score")
fig.suptitle("FD001: model comparison (lower is better)")
fig.tight_layout()
fig.savefig(FIGURES / "06_model_comparison.png", dpi=120)
plt.close(fig)

print("\nSaved models in models/, scores in results/fd001_results.json, graph in results/figures/")