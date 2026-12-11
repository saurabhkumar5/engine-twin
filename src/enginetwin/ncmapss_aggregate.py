# EngineTwin Step 9: shrink N-CMAPSS (1 row per second) to 1 row per flight.
# Run where the .h5 files are (we used a Kaggle notebook):  python ncmapss_aggregate.py /kaggle/input
import glob
import os
import sys

import h5py
import numpy as np
import pandas as pd

CHUNK = 1_000_000  # rows read at a time, keeps memory low


def names(hdf, key):
    return [n.decode() if isinstance(n, bytes) else str(n) for n in np.array(hdf[key]).ravel()]


def aggregate(path, split):
    with h5py.File(path, "r") as hdf:
        a_names = names(hdf, "A_var")
        cols = names(hdf, "W_var") + names(hdf, "X_s_var") + names(hdf, "T_var")
        n_rows = hdf[f"A_{split}"].shape[0]
        sums, counts = None, None
        for start in range(0, n_rows, CHUNK):
            stop = min(start + CHUNK, n_rows)
            a = pd.DataFrame(hdf[f"A_{split}"][start:stop], columns=a_names)
            values = np.hstack([
                hdf[f"W_{split}"][start:stop],
                hdf[f"X_s_{split}"][start:stop],
                hdf[f"T_{split}"][start:stop],
                hdf[f"Y_{split}"][start:stop].reshape(-1, 1),
            ])
            chunk = pd.DataFrame(values, columns=cols + ["RUL"])
            chunk["unit"] = a["unit"].astype(int).to_numpy()
            chunk["cycle"] = a["cycle"].astype(int).to_numpy()
            chunk["flight_class"] = a["Fc"].to_numpy()
            chunk["healthy"] = a["hs"].to_numpy()
            grouped = chunk.groupby(["unit", "cycle"])
            s, c = grouped.sum(), grouped.size()
            sums = s if sums is None else sums.add(s, fill_value=0)
            counts = c if counts is None else counts.add(c, fill_value=0)
    flights = sums.div(counts, axis=0).reset_index()
    flights["flight_seconds"] = counts.to_numpy()
    flights["healthy"] = (flights["healthy"] > 0.5).astype(int)
    flights["dataset"] = os.path.basename(path).replace("N-CMAPSS_", "").replace(".h5", "")
    flights["split"] = "train" if split == "dev" else "test"
    return flights


parts = []
H5_FOLDER = sys.argv[1] if len(sys.argv) > 1 else "data/raw/ncmapss"
for path in sorted(glob.glob(f"{H5_FOLDER}/**/*.h5", recursive=True)):
    if "DS08d" in path:  # this file is truncated in the Kaggle copy, so we skip it
        continue
    for split in ("dev", "test"):
        flights = aggregate(path, split)
        print(f"{os.path.basename(path):26s} {split:4s} units {flights['unit'].nunique():3d}  flights {len(flights):6d}")
        parts.append(flights)

all_flights = pd.concat(parts, ignore_index=True)
all_flights.to_csv("ncmapss_flights.csv", index=False)
print(f"\nSaved ncmapss_flights.csv: {len(all_flights)} flights, {all_flights.shape[1]} columns, "
      f"{os.path.getsize('ncmapss_flights.csv') / 1e6:.1f} MB")
