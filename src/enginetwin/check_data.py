"""Check that the NASA C-MAPSS files are complete."""
from pathlib import Path

import pandas as pd

FOLDER = Path("data/raw/cmapss")

for i in range(1, 5):
    train = pd.read_csv(FOLDER / f"train_FD00{i}.txt", sep=r"\s+", header=None)
    test = pd.read_csv(FOLDER / f"test_FD00{i}.txt", sep=r"\s+", header=None)
    print(
        f"FD00{i}  train engines: {train[0].nunique():3d}  train rows: {len(train):6d}  "
        f"test engines: {test[0].nunique():3d}  columns: {train.shape[1]}"
    )