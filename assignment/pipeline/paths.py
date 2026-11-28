"""Path constants for the staged pipeline.

Imports only from `config`, never from the `data` package: `data.process` pulls in
pandas and scikit-learn, and the `download` stage must stay runnable before those
are installed.
"""
from __future__ import annotations

from config import (  # re-exported so stages import paths from one place
    OUTPUT_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    TRAIN_CLEAN_PATH as TRAIN_PATH,
    VALID_CLEAN_PATH as VALID_PATH,
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

# ---- Twitter ---------------------------------------------------------------
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"
TRAIN_MANIFEST_PATH = ARTIFACT_DIR / "train_manifest.json"

# ---- Financial PhraseBank ---------------------------------------------------
# Kept under dataset_comparison/ so the existing report paths stay valid.
PHRASEBANK_DIR = OUTPUT_DIR / "dataset_comparison"
PHRASEBANK_MANIFEST_DIR = ARTIFACT_DIR / "phrasebank"

__all__ = [
    "PROJECT_ROOT",
    "RAW_DIR",
    "OUTPUT_DIR",
    "PROCESSED_DIR",
    "TRAIN_PATH",
    "VALID_PATH",
    "ARTIFACT_DIR",
    "MODELS_DIR",
    "REPORTS_DIR",
    "TRAIN_MANIFEST_PATH",
    "PHRASEBANK_DIR",
    "PHRASEBANK_MANIFEST_DIR",
]