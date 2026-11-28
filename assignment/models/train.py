"""Stage 3: model selection on the development split.

Nothing in this module may look at the official validation/test split; that is
the whole point of keeping it separate from `models.evaluate`.
"""
from __future__ import annotations

import time

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE
from models.candidates import Candidate, build_candidates
from models.metrics import evaluate_predictions


def run_development_experiments(
    train_x, train_y, dev_x, dev_y
) -> tuple[pd.DataFrame, Candidate]:
    """Fit all nine candidates on dev-train, score on dev, return the ranking."""
    rows = []
    candidates = build_candidates()

    for candidate in candidates:
        print(f"Training candidate: {candidate.name}")
        start = time.perf_counter()
        candidate.pipeline.fit(train_x, train_y)
        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()
        predictions = candidate.pipeline.predict(dev_x)
        predict_seconds = time.perf_counter() - start

        metrics = evaluate_predictions(dev_y, predictions)
        feature_name, classifier_name = candidate.name.split("__", maxsplit=1)
        rows.append(
            {
                "candidate": candidate.name,
                "feature": feature_name,
                "classifier": classifier_name,
                **metrics,
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
        )
        print(
            f"  macro_f1={metrics['macro_f1']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    )
    best_name = str(results.iloc[0]["candidate"])
    best = next(candidate for candidate in candidates if candidate.name == best_name)
    return results, best


def stratified_fraction(x, y, fraction: float):
    if fraction >= 1.0:
        return x, y
    subset_x, _, subset_y, _ = train_test_split(
        x,
        y,
        train_size=fraction,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return subset_x, subset_y


def run_learning_curve(
    pipeline, train_x, train_y, dev_x, dev_y
) -> pd.DataFrame:
    rows = []
    for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
        subset_x, subset_y = stratified_fraction(train_x, train_y, fraction)
        model = clone(pipeline)
        start = time.perf_counter()
        model.fit(subset_x, subset_y)
        fit_seconds = time.perf_counter() - start

        metrics = evaluate_predictions(dev_y, model.predict(dev_x))
        rows.append(
            {
                "train_fraction": fraction,
                "train_samples": len(subset_x),
                **metrics,
                "fit_seconds": fit_seconds,
            }
        )
    return pd.DataFrame(rows)