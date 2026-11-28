"""Stage 3: TF-IDF feature factories.

Each factory returns a *new* vectorizer instance. Never cache one: the nine
candidates must not share a fitted vectorizer.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def word_vectorizer(ngram_range: tuple[int, int]) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.95,
        max_features=20_000,
        sublinear_tf=True,
        strip_accents="unicode",
    )


def char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        ngram_range=(3, 5),
        min_df=2,
        max_features=30_000,
        sublinear_tf=True,
    )