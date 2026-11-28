"""Shared metric definitions.

Kept separate from train/evaluate so neither has to import the other.
"""
from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score


def evaluate_predictions(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }