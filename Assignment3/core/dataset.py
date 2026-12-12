"""Load the competition data, split off a validation set, write a submission file."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TARGET = "quality"


def load():
    """Return (train, test) as provided by Kaggle, with quality as int (the csv stores it as 7.0)."""
    return pd.read_csv(DATA / "train.csv", dtype={TARGET: int}), pd.read_csv(DATA / "test.csv")


def split(train, seed=0):
    """Hold out 20% of train for validation, keeping the quality distribution."""
    return train_test_split(train, test_size=0.2, random_state=seed, stratify=train[TARGET])


def folds(seed=0):
    """5-fold CV splitter, stratified by quality."""
    return StratifiedKFold(5, shuffle=True, random_state=seed)


def write_submission(ids, quality, path):
    """Save predictions in the format of sample_submission.csv."""
    sub = pd.DataFrame({"id": ids, TARGET: np.asarray(quality, dtype=int)})
    sample = pd.read_csv(DATA / "sample_submission.csv")
    assert sub["id"].tolist() == sample["id"].tolist(), "ids must match sample_submission.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
