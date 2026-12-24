import numpy as np
import pandas as pd

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
REQUIRED_COLUMNS = ["Time"] + V_COLUMNS + ["Amount"]
FEATURES = V_COLUMNS + ["log_amount", "hour_sin", "hour_cos"]


def hour_of_day(time_seconds):
    return (time_seconds % 86400) / 3600


def build_features(df):
    out = df[V_COLUMNS].astype(float).copy()
    out["log_amount"] = np.log1p(df["Amount"].astype(float))     # amounts are very skewed

    hour = hour_of_day(df["Time"].astype(float))
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out[FEATURES]
