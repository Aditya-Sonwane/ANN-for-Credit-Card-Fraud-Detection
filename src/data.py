from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def load_data(path=config.DATA_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for download steps.")
    return pd.read_csv(path)


def clean_data(df):
    return df.drop_duplicates().reset_index(drop=True)


def split_indices(y):
    # stratified 70/15/15 split: each split keeps the same (tiny) share of fraud
    rng = np.random.default_rng(config.SEED)
    train, val, test = [], [], []
    for label in np.unique(y):
        idx = rng.permutation(np.where(y == label)[0])
        n_train, n_val = int(0.70 * len(idx)), int(0.15 * len(idx))
        a, b, c = np.split(idx, [n_train, n_train + n_val])
        train.append(a); val.append(b); test.append(c)
    return tuple(rng.permutation(np.concatenate(part)) for part in (train, val, test))
