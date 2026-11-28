"""Stage 2: Twitter split loading, validation and shared text cleaning.

`clean_text` lives here rather than in a dataset-specific module because the
PhraseBank loader reuses it; keeping one implementation guarantees that both
datasets are cleaned identically.
"""
from __future__ import annotations

import html
import re

import pandas as pd

from config import LABEL_ORDER
from data.download import ensure_twitter_raw

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(value: str) -> str:
    """Unescape HTML, drop URLs, collapse whitespace.

    URLs are removed before any feature configuration sees the text: before
    cleaning, the most frequent bigram in this corpus is `https co`, which is
    a shortcut the model would happily learn.
    """
    text = html.unescape(str(value))
    text = URL_PATTERN.sub(" ", text)
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def _prepare(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    missing = {"text", "label"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{split_name} split is missing columns: {sorted(missing)}")

    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str)
    frame["label"] = frame["label"].astype(int)

    invalid = set(frame["label"].unique()).difference(LABEL_ORDER)
    if invalid:
        raise ValueError(f"unexpected labels in {split_name}: {sorted(invalid)}")

    frame["clean_text"] = frame["text"].map(clean_text)
    frame = frame[frame["clean_text"].str.len() > 0]
    return frame.reset_index(drop=True)


def load_twitter_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = ensure_twitter_raw()
    train_df = pd.read_csv(paths["train"])
    validation_df = pd.read_csv(paths["validation"])
    return _prepare(train_df, "train"), _prepare(validation_df, "validation")