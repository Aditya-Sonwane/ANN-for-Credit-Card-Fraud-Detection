import json

from tensorflow import keras

from src import config
from src.features import build_features


def load_model():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train` first.")
    return keras.models.load_model(config.MODEL_PATH)


def load_threshold():
    return json.loads(config.THRESHOLD_PATH.read_text())["threshold"]


def score_transactions(model, df):
    X = build_features(df).values.astype("float32")
    return model.predict(X, batch_size=8192, verbose=0).ravel()
