"""Stage 2: Financial PhraseBank parsing and splitting.

The four agreement files overlap (allagree ⊂ 75agree ⊂ 66agree ⊂ 50agree), so
each one is split and evaluated on its own; results are never pooled.
"""
from __future__ import annotations

import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE
from data.download import ensure_phrasebank_zip
from data.loaders import clean_text

CONFIG_FILES = {
    "sentences_allagree": "sentences_allagree.txt",
    "sentences_75agree": "sentences_75agree.txt",
    "sentences_66agree": "sentences_66agree.txt",
    "sentences_50agree": "sentences_50agree.txt",
}
LABEL_TO_ID = {"negative": 0, "positive": 1, "neutral": 2}


def load_phrasebank_config(config_name: str) -> pd.DataFrame:
    zip_path = ensure_phrasebank_zip()
    expected_suffix = CONFIG_FILES[config_name]

    with zipfile.ZipFile(zip_path) as archive:
        matches = [
            name for name in archive.namelist() if name.lower().endswith(expected_suffix)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"expected exactly one {expected_suffix} in the archive, found {matches}"
            )
        # The archive is latin-1, not UTF-8; decoding with UTF-8 breaks on £ and é.
        content = archive.read(matches[0]).decode("iso-8859-1")

    rows = []
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "@" not in line:
            raise ValueError(f"malformed line {line_number} in {config_name}: {line!r}")

        text, label_name = line.rsplit("@", maxsplit=1)
        label_name = label_name.strip().lower()
        if label_name not in LABEL_TO_ID:
            raise ValueError(
                f"unexpected label {label_name!r} on line {line_number} of {config_name}"
            )
        rows.append(
            {
                "text": text.strip(),
                "clean_text": clean_text(text),
                "label": LABEL_TO_ID[label_name],
            }
        )

    frame = pd.DataFrame(rows)
    return frame[frame["clean_text"].str.len() > 0].reset_index(drop=True)


def split_phrasebank(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70/15/15 split.

    The second call works on the remaining 85%, so its test_size is 15/85 of
    that remainder, which yields 15% of the original frame.
    """
    train_dev, test = train_test_split(
        frame,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=frame["label"],
    )
    train, dev = train_test_split(
        train_dev,
        test_size=0.15 / 0.85,
        random_state=RANDOM_STATE,
        stratify=train_dev["label"],
    )
    return (
        train.reset_index(drop=True),
        dev.reset_index(drop=True),
        test.reset_index(drop=True),
    )