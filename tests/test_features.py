import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES, REQUIRED_COLUMNS, build_features, hour_of_day


def make_df(n=3, **overrides):
    data = {c: np.zeros(n) for c in REQUIRED_COLUMNS}
    data.update(overrides)
    return pd.DataFrame(data)


def test_feature_columns_and_order():
    assert list(build_features(make_df()).columns) == FEATURES


def test_log_amount_handles_zero_and_large_values():
    X = build_features(make_df(Amount=[0.0, 100.0, 25000.0]))
    assert X.log_amount.iloc[0] == 0.0
    assert X.log_amount.iloc[2] == pytest.approx(np.log1p(25000.0))


def test_hour_of_day_wraps_after_24_hours():
    assert hour_of_day(3600) == pytest.approx(1.0)
    assert hour_of_day(86400 + 7200) == pytest.approx(2.0)


def test_midnight_hours_are_close_on_the_clock():
    X = build_features(make_df(n=2, Time=[23.9 * 3600, 0.1 * 3600]))
    assert abs(X.hour_cos.iloc[0] - X.hour_cos.iloc[1]) < 0.01
