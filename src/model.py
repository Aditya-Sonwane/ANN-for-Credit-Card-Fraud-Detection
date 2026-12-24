import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src import config


def build_model(X_train, fraud_rate, dropout=config.DROPOUT, l2=config.L2):
    normalizer = layers.Normalization()
    normalizer.adapt(X_train)

    reg = regularizers.l2(l2)
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        normalizer,
        layers.Dense(64, activation="relu", kernel_regularizer=reg),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu", kernel_regularizer=reg),
        layers.Dropout(dropout),
        # sigmoid output = probability of fraud; bias starts at the fraud base rate
        layers.Dense(1, activation="sigmoid",
                     bias_initializer=keras.initializers.Constant(float(np.log(fraud_rate / (1 - fraud_rate))))),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(config.LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="pr_auc", curve="PR"), keras.metrics.AUC(name="roc_auc")],
    )
    return model
