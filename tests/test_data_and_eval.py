import numpy as np
import pandas as pd
import pytest

from src.data import clean_data, split_indices
from src.evaluate import (average_precision, best_f1_threshold, confusion_counts, diagnose_fit,
                          precision_recall_f1, roc_auc)


def test_clean_data_removes_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "Class": [0, 0, 1]})
    assert len(clean_data(df)) == 2


def test_split_is_stratified_and_disjoint():
    y = np.array([0] * 980 + [1] * 20)
    train, val, test = split_indices(y)
    assert len(train) + len(val) + len(test) == 1000
    assert len(set(train) & set(test)) == 0 and len(set(train) & set(val)) == 0
    assert y[train].sum() == 14 and y[val].sum() == 3 and y[test].sum() == 3


def test_confusion_and_precision_recall():
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 0])
    assert confusion_counts(y_true, y_pred) == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert precision_recall_f1(y_true, y_pred) == pytest.approx((0.5, 0.5, 0.5))


def test_perfect_scores_give_perfect_auc():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert average_precision(y, s) == pytest.approx(1.0)
    assert roc_auc(y, s) == pytest.approx(1.0)


def test_best_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    assert 0.3 < best_f1_threshold(y, s) <= 0.7


def test_diagnose_fit():
    assert diagnose_fit(0.85, 0.80)[0] == "good_fit"
    assert diagnose_fit(0.95, 0.60)[0] == "overfitting"
    assert diagnose_fit(0.50, 0.50)[0] == "underfitting"
