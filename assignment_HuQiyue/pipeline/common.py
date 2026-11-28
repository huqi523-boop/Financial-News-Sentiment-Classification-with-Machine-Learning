"""Helpers shared by the two dataset pipelines.

Both datasets run the same 3x3 candidate grid through the same two-phase
protocol, so the "fit all nine and persist them" and "load all nine and evaluate
them alike" steps live here instead of being written twice.

The helpers do no experiment design: they call `models/` and `reporting/` and
only decide file names.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd


def reconfigure_stdout() -> None:
    """Keep output stable when the console code page is GBK."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - never let output encoding break a run
        pass


def fit_all_on_full(train_df: pd.DataFrame, dev_results: pd.DataFrame,
                    models_dir: Path) -> list[dict]:
    """Fit all nine candidates on `train_df` and persist every one of them.

    `dev_results` only supplies the feature/classifier names and the dev scores
    that go into the manifest; nothing here privileges a winner.
    """
    from models.candidates import build_candidates
    from reporting import artifacts

    models_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []

    for candidate in build_candidates():
        started = time.perf_counter()
        candidate.pipeline.fit(train_df["clean_text"], train_df["label"])
        fit_seconds = time.perf_counter() - started

        path = models_dir / f"{candidate.name}.joblib"
        artifacts.save_model(candidate.pipeline, path)

        row = dev_results.loc[dev_results["candidate"] == candidate.name].iloc[0]
        entries.append(
            {
                "candidate": candidate.name,
                "feature": str(row["feature"]),
                "classifier": str(row["classifier"]),
                "model_file": path.name,
                "fit_seconds_full_train": round(fit_seconds, 4),
                "dev_macro_f1": float(row["macro_f1"]),
                "dev_accuracy": float(row["accuracy"]),
            }
        )
        print(f"    {candidate.name:<34} fit {fit_seconds:5.2f}s -> {path.name}")

    return entries


def evaluate_all(entries: list[dict], models_dir: Path, eval_df: pd.DataFrame,
                 reports_dir: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load every persisted model and score all of them identically on `eval_df`.

    One loop, one metric set, one artifact set per model -- no winner branch.
    Returns the result table (sorted by candidate, with a macro-F1 rank column)
    and the per-candidate predictions.
    """
    import joblib
    from sklearn.metrics import precision_recall_fscore_support

    from config import LABEL_ORDER
    from models.metrics import evaluate_predictions
    from reporting import artifacts, plots

    labels = eval_df["label"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    predictions_by_candidate: dict[str, object] = {}

    for entry in entries:
        candidate = entry["candidate"]
        model_path = models_dir / entry["model_file"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"missing trained model {model_path}\n"
                f"run the `train` stage for this dataset first"
            )

        model = joblib.load(model_path)
        started = time.perf_counter()
        predictions = model.predict(eval_df["clean_text"])
        predict_seconds = time.perf_counter() - started
        predictions_by_candidate[candidate] = predictions

        metrics = evaluate_predictions(labels, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, labels=LABEL_ORDER, zero_division=0
        )

        report_dir = reports_dir / candidate
        report_dir.mkdir(parents=True, exist_ok=True)
        artifacts.save_classification_report(
            labels, predictions, report_dir / "classification_report.csv"
        )
        matrix = artifacts.save_confusion_csv(
            labels, predictions, report_dir / "confusion_matrix.csv"
        )
        plots.save_confusion_matrix(matrix, output_dir=report_dir)

        rows.append(
            {
                "candidate": candidate,
                "feature": entry["feature"],
                "classifier": entry["classifier"],
                **metrics,
                "bearish_precision": float(precision[0]),
                "bearish_recall": float(recall[0]),
                "bearish_f1": float(f1[0]),
                "bearish_support": int(support[0]),
                "bullish_precision": float(precision[1]),
                "bullish_recall": float(recall[1]),
                "bullish_f1": float(f1[1]),
                "bullish_support": int(support[1]),
                "neutral_precision": float(precision[2]),
                "neutral_recall": float(recall[2]),
                "neutral_f1": float(f1[2]),
                "neutral_support": int(support[2]),
                "dev_macro_f1": entry["dev_macro_f1"],
                "dev_accuracy": entry["dev_accuracy"],
                "fit_seconds_full_train": entry["fit_seconds_full_train"],
                "predict_seconds": round(predict_seconds, 4),
            }
        )
        print(f"  {candidate:<34} acc={metrics['accuracy']:.4f} "
              f"macro_f1={metrics['macro_f1']:.4f}")

    results = pd.DataFrame(rows).sort_values("candidate").reset_index(drop=True)
    results["macro_f1_rank"] = (
        results["macro_f1"].rank(ascending=False, method="min").astype(int)
    )
    return results, predictions_by_candidate


def write_combined_predictions(eval_df: pd.DataFrame,
                               predictions_by_candidate: dict[str, object],
                               path: Path) -> None:
    """One row per evaluated text, one column per candidate."""
    from config import LABEL_NAMES

    combined = eval_df[["text", "label"]].copy()
    combined["true_name"] = combined["label"].map(LABEL_NAMES)
    for candidate, predictions in predictions_by_candidate.items():
        combined[f"pred__{candidate}"] = predictions
    combined.to_csv(path, index=False, encoding="utf-8-sig")


def best_on_dev(dev_results: pd.DataFrame) -> tuple[str, pd.Series]:
    """The dev leaderboard's top row. Information only; it privileges nothing."""
    row = dev_results.iloc[0]
    return str(row["candidate"]), row