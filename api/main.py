"""Step 12: EngineTwin REST API. Run with: uvicorn api.main:app --reload"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
DATA = ROOT / "data/raw/cmapss"

COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
PARTS = ["fan", "LPC", "HPC", "HPT", "LPT"]
RUL_CAP = 125
WINDOW = 30


class LSTMModel(nn.Module):  # same model as Step 4
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


# Load everything once when the API starts.
train = pd.read_csv(DATA / "train_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
LOW, HIGH = train[FEATURES].min().to_numpy(), train[FEATURES].max().to_numpy()
lstm = LSTMModel(len(FEATURES))
lstm.load_state_dict(torch.load(MODELS / "lstm_fd001.pt"))
lstm.eval()
fleet = pd.read_csv(RESULTS / "fd001_fleet_risk.csv")
what_if = json.loads((RESULTS / "fd001_what_if.json").read_text())
explanations = json.loads((RESULTS / "fd001_explanations.json").read_text())
HALF_WIDTH = json.loads((RESULTS / "fd001_uncertainty.json").read_text())["range_half_width_flights"]
parts = pd.read_csv(RESULTS / "ncmapss_part_health.csv")

app = FastAPI(title="EngineTwin API", description="Remaining life, fleet risk and part wear for simulated turbofan engines.")


class Flights(BaseModel):
    flights: list[list[float]] = Field(
        ..., min_length=1,
        description=f"One row per flight, oldest first, 14 raw sensor values each in this order: {FEATURES}. "
                    f"Only the last {WINDOW} flights are used.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/fleet")
def get_fleet():
    return fleet.to_dict(orient="records")


@app.get("/engines/{engine_id}")
def get_engine(engine_id: int):
    row = fleet[fleet["engine"] == engine_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Engine {engine_id} not found")
    result = row.iloc[0].to_dict()
    result["engine"] = int(result["engine"])
    result["top_reasons"] = explanations.get(str(engine_id), {}).get("top_reasons", [])
    result["what_if"] = what_if.get(str(engine_id), [])
    return result


@app.post("/predict")
def predict(body: Flights):
    x = np.array(body.flights, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(FEATURES):
        raise HTTPException(status_code=422, detail=f"Each flight needs exactly {len(FEATURES)} sensor values")
    x = (x - LOW) / (HIGH - LOW)
    if len(x) < WINDOW:  # too few flights: repeat the first one, same as in training
        x = np.vstack([np.repeat(x[:1], WINDOW - len(x), axis=0), x])
    x = torch.from_numpy(x[-WINDOW:].astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        flights_left = float((lstm(x) * RUL_CAP).clamp(0, RUL_CAP))
    return {
        "predicted_flights_left": round(flights_left, 1),
        "range_90_percent": [round(max(0.0, flights_left - HALF_WIDTH), 1), round(flights_left + HALF_WIDTH, 1)],
        "flights_used": min(len(body.flights), WINDOW),
    }


@app.get("/parts/{engine}")
def get_parts(engine: str):
    life = parts[parts["engine"] == engine].sort_values("cycle")
    if life.empty:
        raise HTTPException(status_code=404, detail=f"Engine {engine} not found")
    last = life.iloc[-1]
    wear = {p: round(float(last[f"{p}_pred"]), 3) for p in PARTS}
    return {
        "engine": engine,
        "flight": int(last["cycle"]),
        "predicted_wear_percent": wear,
        "most_worn_part": max(wear, key=wear.get),
    }