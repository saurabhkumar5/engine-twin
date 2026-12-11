# EngineTwin: predictive maintenance for turbofan engines

EngineTwin estimates how many flights a jet engine has left, how sure it is, which sensors drive the
estimate, and which engine part is wearing out. It turns that into a fleet service list, a
"what if we wait?" risk calculator, a dashboard and a REST API.

All engines are **simulated** (NASA C-MAPSS and N-CMAPSS). Nothing here has been tested on real aircraft.

<p align="center">
  <img src="docs/engine_twin.png" width="100%">
  <br><em>Live twin of test engine 34: 14 sensors on the engine, high-pressure compressor wear,
  flights left, failure risk and status, replayed flight by flight.</em>
</p>

<p align="center">
  <img src="results/figures/06_model_comparison.png" width="49%">
  <img src="results/figures/10_fleet_status_donut.png" width="40%">
</p>

## What it does

| Step | Script | What it does |
|---|---|---|
| 1-2 | `check_data.py`, `explore.py` | Loads C-MAPSS FD001-FD004. Finds 7 flat sensors and keeps 14 useful ones |
| 3 | `train_baseline.py` | Random forest baseline for remaining useful life (RUL), capped at 125 flights |
| 4 | `train_sequence.py` | LSTM and TCN (PyTorch) on 30-flight windows |
| 5 | `uncertainty.py` | 90% split-conformal range around each LSTM prediction |
| 6 | `explain.py` | SHAP: which sensors push each prediction up or down |
| 7 | `fleet_risk.py` | Failure risk per engine, red/amber/green status, cost of waiting k flights |
| 8, 11 | `dashboard/` | Streamlit dashboard: fleet page and an engine picture coloured by part wear |
| 15 | `dashboard/pages/0_Engine_twin.py` | Live twin: replays one engine flight by flight, with sensors on the engine drawing, flights left with a 90% range, failure risk and status |
| 9 | `ncmapss_aggregate.py` | Shrinks N-CMAPSS (one row per second, ~14 GB) to one row per flight |
| 10 | `part_health.py` | Predicts wear of fan, LPC, HPC, HPT and LPT from flight sensors |
| 12 | `api/main.py` | FastAPI: fleet, engine details, live prediction, part wear |
| 13 | `tests/` | 14 pytest checks; run on GitHub Actions for every push |

## Results

### Remaining useful life, C-MAPSS FD001 (100 test engines, last flight of each)

| Model | RMSE (flights) | NASA score (lower is better) |
|---|---|---|
| Average-life guess | 41.94 | 33354 |
| Random forest | 17.36 | 906 |
| TCN | 15.83 | 588 |
| **LSTM** | **13.43** | **336** |

<p align="center">
  <img src="results/figures/04_rf_true_vs_pred.png" width="49%">
  <img src="results/figures/07_lstm_ranges.png" width="49%">
</p>

- **Uncertainty:** the 90% range is ±24.4 flights. 93 of 100 test engines fall inside it, and so do
  all 33 engines that are close to failure.
- **Explanations:** for engine 34 (predicted 6.3 flights left), sensor 11 lowers the estimate by
  14.0 flights, sensor 8 by 10.9 and sensor 13 by 10.5. Over the whole fleet the most important
  sensors are 11, 9, 2 and 4.

<p align="center">
  <img src="results/figures/08_shap_overall.png" width="49%">
  <img src="results/figures/09_shap_engine_closest_to_failure.png" width="49%">
</p>
- **Fleet:** 8 red (service now), 23 amber (plan soon), 69 green. Engines to service first: 34, 81, 76, 68, 42.
  - Check against NASA's true answers: 7 of 100 engines would have failed before their "latest safe" service flight.
  - Predicted risk of failing within 10 flights: 5%, actual 7%. Within 30 flights: 23% predicted, 25% actual.

<p align="center">
  <img src="results/figures/11_what_if_risk.png" width="70%">
</p>

### Part wear, N-CMAPSS

The input is 7,473 flights: 60 training engines and 39 test engines. The error is the mean absolute
error in percentage points of wear.

| Part | Average guess | Random forest |
|---|---|---|
| Fan | 0.262 | 0.194 |
| Low-pressure compressor (LPC) | 0.184 | 0.166 |
| High-pressure compressor (HPC) | 0.207 | 0.150 |
| High-pressure turbine (HPT) | 0.116 | 0.083 |
| Low-pressure turbine (LPT) | 0.197 | 0.142 |

At each test engine's last flight, the model names the most worn part correctly on 18 of 39 engines.

<p align="center">
  <img src="results/figures/12_part_wear_error.png" width="60%">
</p>
<p align="center">
  <img src="results/figures/13_part_wear_one_engine.png" width="100%">
</p>

### The data

<p align="center">
  <img src="results/figures/01_engine_lifetimes.png" width="49%">
  <img src="results/figures/03_sensor_correlation.png" width="49%">
</p>
<p align="center">
  <img src="results/figures/02_sensors_vs_rul.png" width="100%">
</p>

## Honest limits

- **Simulated data only.** Both datasets come from NASA's engine simulator, not real airlines.
- **Same-width range.** The uncertainty range is ±24.4 flights for every engine. It does not get
  narrower for easy engines or wider for hard ones.
- **Risk check slightly over target.** 7 of 100 engines failed before their "latest safe" service,
  where the target was about 5.
- **Example costs.** The "what if we wait" costs are example values: planned service = 1, failure = 10.
- **Weak part-wear model.**
  - It beats the average guess by only 10-30%.
  - It finds the most worn part on fewer than half of the test engines.
  - Averaging each flight into one row loses detail.
- **Two separate models.** The life model (C-MAPSS FD001) and the part-wear model (N-CMAPSS) are
  trained on different datasets, so they are not one connected twin yet.
- **Replay, not physics.** The twin replays recorded test flights through the trained models; it does
  not simulate the engine's physics. Its compressor colour comes from the predicted flights left.
- **One file skipped.** N-CMAPSS file DS08d is skipped because it is truncated in the Kaggle copy we used.

## Run it

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

**Data.** Put the C-MAPSS text files in `data/raw/cmapss/`. Make
`data/raw/ncmapss/ncmapss_flights.csv` with `ncmapss_aggregate.py`; it needs `h5py`, and we ran it
in a Kaggle notebook.

**Train and evaluate.** Run the scripts from the project folder, in this order:

```bash
python src/enginetwin/train_baseline.py
python src/enginetwin/train_sequence.py
python src/enginetwin/uncertainty.py
python src/enginetwin/explain.py
python src/enginetwin/fleet_risk.py
python src/enginetwin/part_health.py
```

**Use it.**

```bash
streamlit run dashboard/app.py           # dashboard at http://localhost:8501
uvicorn api.main:app --reload            # API docs at http://localhost:8000/docs
python -m pytest -q                      # 14 tests
```

## Data and references

- **C-MAPSS:** A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft
  engine run-to-failure simulation", PHM 2008. NASA Prognostics Data Repository.
- **N-CMAPSS:** M. Arias Chao, C. Kulkarni, K. Goebel, O. Fink, "Aircraft Engine Run-to-Failure
  Dataset under Real Flight Conditions for Prognostics and Diagnostics", Data 6(1), 2021.
  We used the Kaggle copy `bishals098/nasa-cmapss-2-engine-degradation`.

## Author

Saurabh Kumar ([saurabhkumar5](https://github.com/saurabhkumar5)), MSc Artificial Intelligence, BSBI Berlin.
