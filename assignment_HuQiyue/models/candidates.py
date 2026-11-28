"""Stage 3: the 3 x 3 candidate grid.

Feature granularity x classifier, each candidate a self-contained sklearn
Pipeline so vectorizer and classifier are always fit on the same rows.
"""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import RANDOM_STATE
from models.features import char_vectorizer, word_vectorizer


@dataclass(frozen=True)
class Candidate:
    name: str
    pipeline: Pipeline


def build_candidates() -> list[Candidate]:
    feature_factories = {
        "word_1_1": lambda: word_vectorizer((1, 1)),
        "word_1_2": lambda: word_vectorizer((1, 2)),
        "char_3_5": char_vectorizer,
    }
    classifier_factories = {
        "linear_svm": lambda: LinearSVC(
            C=1.0, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "logistic_regression": lambda: LogisticRegression(
            C=1.0,
            max_iter=2_000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "multinomial_nb": lambda: MultinomialNB(alpha=1.0),
    }

    return [
        Candidate(
            name=f"{feature_name}__{classifier_name}",
            pipeline=Pipeline(
                [
                    ("tfidf", feature_factory()),
                    ("classifier", classifier_factory()),
                ]
            ),
        )
        for feature_name, feature_factory in feature_factories.items()
        for classifier_name, classifier_factory in classifier_factories.items()
    ]