"""Entry point: Twitter Financial News Sentiment.

Orchestration only. If you want to know what the experiment *does*, read
`models/train.py` and `models/evaluate.py`; this file only decides order and
file names.

Run from the project root:
    .\\.venv\\Scripts\\python.exe experiments\\run_twitter.py
or, equivalently:
    .\\.venv\\Scripts\\python.exe -m experiments.run_twitter
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

# Allow `python experiments\run_twitter.py` as well as `-m experiments.run_twitter`:
# in the first case the project root is not on sys.path, only `experiments/` is.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from config import OUTPUT_DIR, RANDOM_STATE
from data.audit import save_cleaning_audit
from data.loaders import load_twitter_data
from models.evaluate import run_official_test_matrix
from models.metrics import evaluate_predictions
from models.train import run_development_experiments, run_learning_curve
from reporting import artifacts, plots


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, validation_df = load_twitter_data()
    print(f"Official train rows: {len(train_df)}")
    print(f"Official validation rows: {len(validation_df)}")
    print(f"Train label counts: {train_df['label'].value_counts().sort_index().to_dict()}")
    save_cleaning_audit(train_df, validation_df)

    # 80/20 stratified split of the official train set. The official validation
    # set stays untouched until the very end.
    dev_train, dev_dev = train_test_split(
        train_df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=train_df["label"],
    )

    dev_results, best = run_development_experiments(
        dev_train["clean_text"],
        dev_train["label"],
        dev_dev["clean_text"],
        dev_dev["label"],
    )
    dev_results.to_csv(
        OUTPUT_DIR / "development_results.csv", index=False, encoding="utf-8-sig"
    )
    plots.save_metric_matrix(
        dev_results,
        "experiment_matrix_macro_f1.csv",
        "experiment_matrix_macro_f1.png",
        "3 x 3 Development Experiment Matrix",
    )
    print(f"Selected candidate: {best.name}")

    curve = run_learning_curve(
        best.pipeline,
        dev_train["clean_text"],
        dev_train["label"],
        dev_dev["clean_text"],
        dev_dev["label"],
    )
    curve.to_csv(OUTPUT_DIR / "learning_curve.csv", index=False, encoding="utf-8-sig")
    plots.save_learning_curve(curve)

    # Every candidate is refit on the full official train set; the selected one
    # is the model that gets scored and persisted.
    test_results, final_model, final_predictions = run_official_test_matrix(
        train_df["clean_text"],
        train_df["label"],
        validation_df["clean_text"],
        validation_df["label"],
        best.name,
    )
    test_results.to_csv(
        OUTPUT_DIR / "official_test_results_all_9.csv",
        index=False,
        encoding="utf-8-sig",
    )
    plots.save_metric_matrix(
        test_results,
        "official_test_matrix_macro_f1.csv",
        "official_test_matrix_macro_f1.png",
        "3 x 3 Official Test Experiment Matrix",
    )

    selected_row = test_results.loc[test_results["candidate"] == best.name].iloc[0]
    final_scores = evaluate_predictions(validation_df["label"], final_predictions)

    artifacts.save_classification_report(
        validation_df["label"], final_predictions, OUTPUT_DIR / "classification_report.csv"
    )
    matrix = artifacts.save_confusion_csv(
        validation_df["label"], final_predictions, OUTPUT_DIR / "confusion_matrix.csv"
    )
    plots.save_confusion_matrix(matrix)
    artifacts.save_predictions(
        validation_df,
        final_predictions,
        OUTPUT_DIR / "validation_predictions.csv",
        errors_path=OUTPUT_DIR / "error_examples.csv",
    )
    artifacts.save_model(final_model, OUTPUT_DIR / "best_model.joblib")

    summary = {
        "dataset": "zeroshot/twitter-financial-news-sentiment",
        "random_state": RANDOM_STATE,
        "official_train_rows": len(train_df),
        "official_validation_rows": len(validation_df),
        "selected_candidate": best.name,
        "best_test_candidate_descriptive_only": str(test_results.iloc[0]["candidate"]),
        "best_test_macro_f1_descriptive_only": float(test_results.iloc[0]["macro_f1"]),
        **final_scores,
        "fit_seconds_full_train": float(selected_row["fit_seconds"]),
        "predict_seconds_validation": float(selected_row["predict_seconds"]),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    artifacts.save_json(summary, OUTPUT_DIR / "final_metrics.json")

    print("\nFinal official validation result")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()