import argparse
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.figure import Figure
from tensorflow import keras

from src import config
from src.data import clean_data, load_data, split_indices
from src.evaluate import (average_precision, best_f1_threshold, confusion_counts, diagnose_fit,
                          precision_recall_f1, roc_auc)
from src.features import build_features
from src.model import build_model


def save_loss_curve(history, path):
    fig = Figure(figsize=(10, 3.5))
    left, right = fig.subplots(1, 2)
    left.plot(history["loss"], label="train"); left.plot(history["val_loss"], label="validation")
    left.set(xlabel="Epoch", ylabel="Loss (binary cross-entropy)", title="Loss"); left.legend()
    right.plot(history["pr_auc"], label="train"); right.plot(history["val_pr_auc"], label="validation")
    right.set(xlabel="Epoch", ylabel="PR-AUC", title="PR-AUC"); right.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def threshold_row(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    precision, recall, f1 = precision_recall_f1(y_true, pred)
    return {"threshold": round(float(threshold), 4), "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4), **confusion_counts(y_true, pred)}


def save_sample_transactions(raw_test, path, n_legit=100, n_fraud=40):
    rng = np.random.default_rng(config.SEED)
    legit = raw_test[raw_test.Class == 0]
    fraud = raw_test[raw_test.Class == 1]
    sample = [legit.iloc[rng.choice(len(legit), n_legit, replace=False)],
              fraud.iloc[rng.choice(len(fraud), min(n_fraud, len(fraud)), replace=False)]]
    pd.concat(sample).sample(frac=1, random_state=config.SEED).to_csv(path, index=False)


def train(epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, save=True):
    np.random.seed(config.SEED)
    tf.random.set_seed(config.SEED)

    df = clean_data(load_data())
    X = build_features(df).values.astype("float32")
    y = df["Class"].values.astype("float32")
    train_idx, val_idx, test_idx = split_indices(y)
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    model = build_model(X_train, fraud_rate=float(y_train.mean()))

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=12, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=5),
    ]
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                        batch_size=batch_size, callbacks=callbacks, verbose=2)

    predict = lambda a: model.predict(a, batch_size=8192, verbose=0).ravel()
    p_train, p_val, p_test = predict(X_train), predict(X_val), predict(X_test)

    threshold = best_f1_threshold(y_val, p_val)           # chosen on validation data only
    train_ap, val_ap = average_precision(y_train, p_train), average_precision(y_val, p_val)
    status, message = diagnose_fit(train_ap, val_ap)

    metrics = {
        "rows_used": int(len(df)),
        "frauds": int(y.sum()),
        "fraud_rate_percent": round(float(y.mean() * 100), 3),
        "pr_auc": {"train": round(train_ap, 4), "val": round(val_ap, 4),
                   "test": round(average_precision(y_test, p_test), 4)},
        "roc_auc_test": round(roc_auc(y_test, p_test), 4),
        "tuned_threshold": round(threshold, 4),
        "test_at_tuned_threshold": threshold_row(y_test, p_test, threshold),
        "test_threshold_analysis": [threshold_row(y_test, p_test, t) for t in (0.3, 0.5, 0.7)],
        "fit_status": status,
        "fit_message": message,
    }

    if save:
        config.MODEL_PATH.parent.mkdir(exist_ok=True)
        model.save(config.MODEL_PATH)
        config.THRESHOLD_PATH.write_text(json.dumps({"threshold": threshold}))
        config.METRICS_PATH.parent.mkdir(exist_ok=True)
        config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        save_loss_curve(history.history, config.LOSS_CURVE_PATH)
        save_sample_transactions(df.iloc[test_idx], config.SAMPLE_PATH)

    return {"model": model, "metrics": metrics, "history": history.history,
            "y_test": y_test, "p_test": p_test, "threshold": threshold}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    print(json.dumps(train(epochs=args.epochs)["metrics"], indent=2))
