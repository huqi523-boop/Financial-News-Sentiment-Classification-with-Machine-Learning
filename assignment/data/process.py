"""Stage 2: turn the raw files into processed tables for **both** datasets.

    Twitter     raw CSVs            -> clean -> data/processed/twitter_{train,valid}.csv
    PhraseBank  zip + 4 tier files  -> parse -> data/processed/phrasebank_<tier>.csv

No cleaning logic is reimplemented here. Twitter goes through
`data.loaders.load_twitter_data()` and PhraseBank through
`data.phrasebank.load_phrasebank_config()`; both call the single `clean_text` in
`data/loaders.py`, which is what keeps the two datasets cleaned identically.

Why persist at all
------------------
Splitting the pipeline into separate commands needs a durable artifact between
the processing stage and the training stage, otherwise `pipeline train` would
silently re-download and re-clean. Persisting also makes the intermediate text
inspectable, which the audit alone does not give you.

Why PhraseBank persists the tier but not the split
--------------------------------------------------
PhraseBank has no official split: `data.phrasebank.split_phrasebank()` derives
70/15/15 from `RANDOM_STATE` on every run. Saving the *split* instead of the tier
would move that decision into files and let the two drift apart quietly, so only
the parsed tier is written and the split stays in exactly one place.

Format
------
CSV, UTF-8 **with BOM**, because `requirements.txt` has no pyarrow. Always read
back with ``encoding="utf-8-sig"``; plain utf-8 turns the first column name into
``\\ufefftext`` and every later lookup fails.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow `python data\process.py` in addition to `python -m data.process`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PROCESSED_DIR, TRAIN_CLEAN_PATH, VALID_CLEAN_PATH
from data.loaders import load_twitter_data
from data.phrasebank import CONFIG_FILES, load_phrasebank_config

TRAIN_PATH = TRAIN_CLEAN_PATH
VALID_PATH = VALID_CLEAN_PATH

COLUMNS = ["text", "clean_text", "label"]
ENCODING = "utf-8-sig"


# ------------------------------------------------------------------ Twitter
def process_twitter() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the official Twitter splits and persist them."""
    train_df, validation_df = load_twitter_data()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df[COLUMNS].to_csv(TRAIN_PATH, index=False, encoding=ENCODING)
    validation_df[COLUMNS].to_csv(VALID_PATH, index=False, encoding=ENCODING)
    return train_df, validation_df


def read_twitter() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the persisted Twitter splits, failing with an actionable message."""
    missing = [path for path in (TRAIN_PATH, VALID_PATH) if not path.exists()]
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"processed data not found: {names}\n"
            f"run `python -m pipeline process` first"
        )
    return _read_table(TRAIN_PATH), _read_table(VALID_PATH)


# -------------------------------------------------------------- PhraseBank
def phrasebank_path(config_name: str) -> Path:
    return PROCESSED_DIR / f"phrasebank_{config_name}.csv"


def process_phrasebank() -> dict[str, tuple[Path, int]]:
    """Parse all four agreement tiers and persist each one.

    The tiers are nested subsets (allagree ⊂ 75agree ⊂ 66agree ⊂ 50agree), so the
    files overlap by construction; they are written separately because each is
    evaluated separately.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    written: dict[str, tuple[Path, int]] = {}

    for config_name in CONFIG_FILES:
        frame = load_phrasebank_config(config_name)
        path = phrasebank_path(config_name)
        frame[COLUMNS].to_csv(path, index=False, encoding=ENCODING)
        written[config_name] = (path, len(frame))

    return written


def read_phrasebank(config_name: str) -> pd.DataFrame:
    """Load one persisted tier; raises FileNotFoundError if it was never processed."""
    path = phrasebank_path(config_name)
    if not path.exists():
        raise FileNotFoundError(
            f"processed tier not found: {path}\n"
            f"run `python -m pipeline process` first"
        )
    return _read_table(path)


# ------------------------------------------------------------------ helpers
def _read_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding=ENCODING)
    frame["text"] = frame["text"].astype(str)
    frame["clean_text"] = frame["clean_text"].astype(str)
    frame["label"] = frame["label"].astype(int)
    return frame


def main() -> None:
    train_df, validation_df = process_twitter()
    print(f"twitter train      : {len(train_df)} rows -> {TRAIN_PATH}")
    print(f"twitter validation : {len(validation_df)} rows -> {VALID_PATH}")
    print(f"label counts       : {train_df['label'].value_counts().sort_index().to_dict()}")

    for config_name, (path, rows) in process_phrasebank().items():
        print(f"phrasebank {config_name:<20} {rows:5d} rows -> {path}")


if __name__ == "__main__":
    main()