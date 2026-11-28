"""Entry point: Financial PhraseBank, four annotator-agreement levels.

Thin wrapper around `pipeline.phrasebank.run_all()`, kept so the old command line
keeps working. It now produces exactly what the staged form produces -- including
all 36 models -- because there is only one implementation.

Preferred form:

    python -m pipeline phrasebank all
    python -m pipeline phrasebank train
    python -m pipeline phrasebank test

Each tier is split 70/15/15 independently; the four tiers are nested subsets, so
their scores are not independent samples.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `python experiments\run_phrasebank.py` as well as `-m experiments.run_phrasebank`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import phrasebank  # noqa: E402


def main() -> None:
    phrasebank.run_all()


if __name__ == "__main__":
    main()