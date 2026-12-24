import numpy as np
import pandas as pd


def confusion_counts(y_true, y_pred):
    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def precision_recall_f1(y_true, y_pred):
    c = confusion_counts(y_true, y_pred)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def average_precision(y_true, scores):
    order = np.argsort(-scores, kind="stable")
    y = y_true[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    precision, recall = tp / (tp + fp), tp / y.sum()
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def roc_auc(y_true, scores):
    ranks = pd.Series(scores).rank().values
    n_pos, n_neg = y_true.sum(), (1 - y_true).sum()
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def precision_recall_curve(y_true, scores):
    order = np.argsort(-scores, kind="stable")
    y = y_true[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    return tp / (tp + fp), tp / y.sum(), scores[order]


def best_f1_threshold(y_true, scores):
    precision, recall, sorted_scores = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(sorted_scores[np.argmax(f1)])


def diagnose_fit(train_pr_auc, val_pr_auc):
    gap = (train_pr_auc - val_pr_auc) / train_pr_auc

    if train_pr_auc < 0.70:
        return "underfitting", ("The network does not even separate fraud well on training data. "
                                "Try more neurons/layers, more epochs, or a higher fraud class weight.")
    if gap > 0.15:
        return "overfitting", (f"Validation PR-AUC is {gap:.0%} lower than training PR-AUC. "
                               "Try more dropout (0.4-0.5), larger L2 (1e-3), or a smaller network.")
    return "good_fit", f"Train PR-AUC {train_pr_auc:.3f} vs validation {val_pr_auc:.3f} (gap {gap:.1%})."
