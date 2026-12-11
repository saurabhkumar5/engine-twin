"""Step 13a: checks on the saved results. Needs only the results/ folder."""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
PARTS = ["fan", "LPC", "HPC", "HPT", "LPT"]


def test_fleet_table_is_sane():
    fleet = pd.read_csv(RESULTS / "fd001_fleet_risk.csv")
    assert len(fleet) == 100
    assert fleet["engine"].is_unique
    assert set(fleet["status"]) <= {"red", "amber", "green"}
    assert fleet["risk_fail_within_10"].between(0, 1).all()
    assert (fleet["risk_fail_within_10"] <= fleet["risk_fail_within_30"]).all()
    assert (fleet["predicted_flights_left"] >= 0).all()


def test_red_engines_are_riskiest():
    fleet = pd.read_csv(RESULTS / "fd001_fleet_risk.csv")
    red = fleet[fleet["status"] == "red"]["risk_fail_within_10"]
    green = fleet[fleet["status"] == "green"]["risk_fail_within_10"]
    assert red.min() > green.max()


def test_deep_model_beats_random_forest():
    scores = json.loads((RESULTS / "fd001_results.json").read_text())
    assert scores["LSTM"]["rmse"] < scores["Random Forest"]["rmse"] < 20


def test_uncertainty_range_covers_about_90_percent():
    u = json.loads((RESULTS / "fd001_uncertainty.json").read_text())
    assert u["coverage_all_test_engines"] >= 0.85


def test_part_model_beats_average_guess():
    summary = json.loads((RESULTS / "ncmapss_part_health.json").read_text())
    for part in PARTS:
        m = summary["parts"][part]
        assert m["mae_model"] < m["mae_average_guess"], part


def test_part_wear_is_never_negative():
    table = pd.read_csv(RESULTS / "ncmapss_part_health.csv")
    assert (table[[f"{p}_pred" for p in PARTS]] >= 0).all().all()