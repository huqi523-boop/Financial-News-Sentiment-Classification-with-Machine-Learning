"""Stage 4: final evaluation on the held-out split.

Every candidate is refit on the full training data here. The selected model is
returned already fitted on that full data, so downstream code never evaluates
a model that was fitted on the development split.
"""
from __future__ import annotations

import time

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from config import LABEL_ORDER
from models.candidates import build_candidates
from models.metrics import evaluate_predictions


def run_official_test_matrix(
    train_x, train_y, test_x, test_y, selected_candidate_name: str
) -> tuple[pd.DataFrame, Pipeline, object]:
    rows = []
    selected_model: Pipeline | None = None
    selected_predictions = None

    for candidate in build_candidates():
        print(f"Official test candidate: {candidate.name}")
        start = time.perf_counter()
        candidate.pipeline.fit(train_x, train_y)
        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()
        predictions = candidate.pipeline.predict(test_x)
        predict_seconds = time.perf_counter() - start

        metrics = evaluate_predictions(test_y, predictions)
        per_class_f1 = f1_score(
            test_y,
            predictions,
            labels=LABEL_ORDER,
            average=None,
            zero_division=0,
        )
        feature_name, classifier_name = candidate.name.split("__", maxsplit=1)
        rows.append(
            {
                "candidate": candidate.name,
                "feature": feature_name,
                "classifier": classifier_name,
                **metrics,
                "bearish_f1": float(per_class_f1[0]),
                "bullish_f1": float(per_class_f1[1]),
                "neutral_f1": float(per_class_f1[2]),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
        )
        print(
            f"  macro_f1={metrics['macro_f1']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}"
        )

        if candidate.name == selected_candidate_name:
            selected_model = candidate.pipeline
            selected_predictions = predictions

    if selected_model is None or selected_predictions is None:
        raise RuntimeError(f"selected candidate not found: {selected_candidate_name}")

    results = pd.DataFrame(rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    )
    return results, selected_model, selected_predictions