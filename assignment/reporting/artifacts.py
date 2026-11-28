"""Stage 5: non-plot artifacts (CSV/JSON/joblib).

Kept dumb on purpose: these functions write what they are handed and never
compute experiment decisions.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from config import LABEL_NAMES, LABEL_ORDER


def save_classification_report(y_true, y_pred, path: Path) -> None:
    report = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        target_names=[LABEL_NAMES[index] for index in LABEL_ORDER],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        path, index_label="label", encoding="utf-8-sig"
    )


def save_confusion_csv(y_true, y_pred, path: Path):
    """Write the matrix and return it, so the caller can plot without recomputing."""
    matrix = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    pd.DataFrame(
        matrix,
        index=[f"true_{LABEL_NAMES[index]}" for index in LABEL_ORDER],
        columns=[f"pred_{LABEL_NAMES[index]}" for index in LABEL_ORDER],
    ).to_csv(path, encoding="utf-8-sig")
    return matrix


def save_predictions(
    frame: pd.DataFrame,
    predictions,
    path: Path,
    errors_path: Path | None = None,
) -> pd.DataFrame:
    output = frame.copy()
    output["true_name"] = output["label"].map(LABEL_NAMES)
    output["predicted_label"] = predictions
    output["predicted_name"] = output["predicted_label"].map(LABEL_NAMES)
    output["correct"] = output["label"] == output["predicted_label"]
    output.to_csv(path, index=False, encoding="utf-8-sig")

    errors_path = errors_path or path.with_name("error_examples.csv")
    output.loc[~output["correct"]].to_csv(
        errors_path, index=False, encoding="utf-8-sig"
    )
    return output


def save_json(payload: dict, path: Path) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_model(model, path: Path) -> None:
    joblib.dump(model, path)