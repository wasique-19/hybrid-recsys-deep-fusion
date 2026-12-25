from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ml-100k"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"
SEED = 42
K = 10
REL_THRESHOLD = 4.0
MODELS = ROOT / "models"