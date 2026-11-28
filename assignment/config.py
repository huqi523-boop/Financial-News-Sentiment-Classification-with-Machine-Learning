"""Project-wide constants and paths.

`PROJECT_ROOT` is the directory that contains this file. Keep every other
module free of `__file__` arithmetic: paths belong here.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

RANDOM_STATE = 42
LABEL_NAMES = {0: "Bearish", 1: "Bullish", 2: "Neutral"}
LABEL_ORDER = [0, 1, 2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Persisted output of the processing stage (both datasets).
# Declared here, not in `data/process.py`, so that `pipeline/paths.py` can reach
# these without importing pandas/sklearn -- otherwise even the `download` stage
# would demand the full dependency set.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_CLEAN_PATH = PROCESSED_DIR / "twitter_train.csv"
VALID_CLEAN_PATH = PROCESSED_DIR / "twitter_valid.csv"