"""Step 13b: checks on the API. Skipped when the trained model or NASA data is not on this computer."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "models/lstm_fd001.pt").exists() or not (ROOT / "data/raw/cmapss/train_FD001.txt").exists():
    pytest.skip("trained model or C-MAPSS data missing", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from api.main import COLUMNS, FEATURES, app  # noqa: E402

client = TestClient(app)


def engine_flights(engine_id, n):
    test = pd.read_csv(ROOT / "data/raw/cmapss/test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    return test[test["engine"] == engine_id][FEATURES].tail(n).values.tolist()


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_fleet_has_100_engines():
    assert len(client.get("/fleet").json()) == 100


def test_engine_34_is_red_with_reasons():
    body = client.get("/engines/34").json()
    assert body["status"] == "red"
    assert len(body["top_reasons"]) == 3
    assert len(body["what_if"]) > 0


def test_unknown_engine_gives_404():
    assert client.get("/engines/999").status_code == 404


def test_predict_matches_saved_fleet_result():
    fleet = client.get("/engines/34").json()
    body = client.post("/predict", json={"flights": engine_flights(34, 30)}).json()
    assert abs(body["predicted_flights_left"] - fleet["predicted_flights_left"]) < 0.5
    low, high = body["range_90_percent"]
    assert low <= body["predicted_flights_left"] <= high


def test_predict_works_with_few_flights():
    body = client.post("/predict", json={"flights": engine_flights(34, 5)}).json()
    assert body["flights_used"] == 5
    assert 0 <= body["predicted_flights_left"] <= 125


def test_predict_rejects_wrong_number_of_sensors():
    assert client.post("/predict", json={"flights": [[1.0, 2.0, 3.0]]}).status_code == 422


def test_parts_for_known_and_unknown_engine():
    engine = pd.read_csv(ROOT / "results/ncmapss_part_health.csv")["engine"].iloc[0]
    body = client.get(f"/parts/{engine}").json()
    assert body["most_worn_part"] in body["predicted_wear_percent"]
    assert client.get("/parts/no_such_engine").status_code == 404
