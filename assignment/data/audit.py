"""Stage 2 (reporting): quantify what the cleaning step removed.

This module only produces evidence for the report; it never feeds training.
"""
from __future__ import annotations

import json

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from config import OUTPUT_DIR
from data.loaders import URL_PATTERN


def top_bigrams(texts: pd.Series, limit: int = 30) -> pd.DataFrame:
    vectorizer = CountVectorizer(ngram_range=(2, 2))
    matrix = vectorizer.fit_transform(texts)
    counts = matrix.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    order = counts.argsort()[::-1][:limit]
    return pd.DataFrame({"bigram": terms[order], "count": counts[order].astype(int)})


def save_cleaning_audit(train_df: pd.DataFrame, validation_df: pd.DataFrame) -> None:
    combined = pd.concat([train_df, validation_df], ignore_index=True)
    before = top_bigrams(combined["text"]).assign(stage="before_cleaning")
    after = top_bigrams(combined["clean_text"]).assign(stage="after_cleaning")
    pd.concat([before, after], ignore_index=True)[
        ["stage", "bigram", "count"]
    ].to_csv(
        OUTPUT_DIR / "top_bigrams_before_after.csv",
        index=False,
        encoding="utf-8-sig",
    )

    audit = {
        "total_rows": len(combined),
        "rows_containing_url_before_cleaning": int(
            combined["text"].str.contains(URL_PATTERN, regex=True).sum()
        ),
        "rows_containing_url_after_cleaning": int(
            combined["clean_text"].str.contains(URL_PATTERN, regex=True).sum()
        ),
        "top_bigram_before_cleaning": before.iloc[0]["bigram"],
        "top_bigram_before_count": int(before.iloc[0]["count"]),
        "top_bigram_after_cleaning": after.iloc[0]["bigram"],
        "top_bigram_after_count": int(after.iloc[0]["count"]),
    }
    (OUTPUT_DIR / "cleaning_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Cleaning audit:")
    print(json.dumps(audit, ensure_ascii=False, indent=2))