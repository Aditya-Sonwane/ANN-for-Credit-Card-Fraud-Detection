from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
SAMPLE_PATH = ROOT / "data" / "sample_transactions.csv"
MODEL_PATH = ROOT / "models" / "ann_model.keras"
THRESHOLD_PATH = ROOT / "models" / "threshold.json"
METRICS_PATH = ROOT / "reports" / "metrics.json"
LOSS_CURVE_PATH = ROOT / "reports" / "figures" / "loss_curve.png"

SEED = 42

DROPOUT = 0.3
L2 = 1e-4
LEARNING_RATE = 1e-3
EPOCHS = 100
BATCH_SIZE = 1024
