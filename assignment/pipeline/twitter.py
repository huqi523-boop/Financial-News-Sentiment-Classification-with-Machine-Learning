"""Twitter Financial News Sentiment pipeline: download -> process -> train -> test -> plots.

All fitting happens in `train`: nine candidates on dev-train to rank them, then
all nine again on the full official train set, every one persisted. `test` only
loads those nine models and predicts -- it contains no `fit()` call, and it
treats all nine identically.

Inputs/outputs
--------------
download : network                              -> data/raw/*.csv (+ checksums)
process  : data/raw/*                          -> data/processed/twitter_{train,valid}.csv
                                               -> outputs/cleaning_audit.json
                                               -> outputs/top_bigrams_before_after.csv
train    : data/processed/twitter_train.csv    -> outputs/development_results.csv
                                               -> outputs/learning_curve.csv
                                               -> outputs/experiment_matrix_macro_f1.{csv,png}
                                               -> outputs/models/<candidate>.joblib  (x9)
                                               -> artifacts/train_manifest.json
test     : data/processed/twitter_valid.csv    -> outputs/official_test_results_all_9.csv
           + outputs/models/*.joblib           -> outputs/official_test_matrix_macro_f1.{csv,png}
           + artifacts/train_manifest.json      -> outputs/test_predictions_all_9.csv
                                               -> outputs/reports/<candidate>/{report,matrix}(x9)
                                               -> outputs/final_metrics.json
plots    : outputs/*.csv                       -> outputs/*.png
"""
from __future__ import annotations

import json

from pipeline.common import (
    best_on_dev,
    evaluate_all,
    fit_all_on_full,
    reconfigure_stdout,
    write_combined_predictions,
)
from pipeline.paths import (
    MODELS_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    TRAIN_MANIFEST_PATH,
)


# ---------------------------------------------------------------- stage 1
def stage_download() -> None:
    """Fetch the raw files (mirror-first, checksum-verified, atomic)."""
    from data.download import ensure_twitter_raw

    reconfigure_stdout()
    print("[twitter 1/5] download")
    for split, path in ensure_twitter_raw().items():
        print(f"  data/raw/{path.name:<24} {path.stat().st_size / 1024:8.0f} KB  ({split})")


# ---------------------------------------------------------------- stage 2
def stage_process() -> None:
    """Clean the official splits, persist them, and emit the cleaning audit."""
    from data.audit import save_cleaning_audit
    from data.process import process_twitter

    reconfigure_stdout()
    print("[twitter 2/5] process")

    train_df, validation_df = process_twitter()
    print(f"  train {len(train_df)} rows / valid {len(validation_df)} rows")
    print(f"  labels {train_df['label'].value_counts().sort_index().to_dict()}")

    save_cleaning_audit(train_df, validation_df)
    print("  outputs/cleaning_audit.json + top_bigrams_before_after.csv")


# ---------------------------------------------------------------- stage 3
def stage_train() -> None:
    """Rank the nine candidates on dev, then fit all nine on the full train set."""
    from sklearn.model_selection import train_test_split

    from config import RANDOM_STATE
    from data.process import read_twitter
    from models.train import run_development_experiments, run_learning_curve
    from reporting import artifacts, plots

    reconfigure_stdout()
    print("[twitter 3/5] train")

    train_df, _ = read_twitter()          # the validation split is deliberately discarded
    dev_train, dev_dev = train_test_split(
        train_df, test_size=0.2, random_state=RANDOM_STATE, stratify=train_df["label"],
    )
    print(f"  dev-train {len(dev_train)} rows / dev {len(dev_dev)} rows")

    dev_results, best = run_development_experiments(
        dev_train["clean_text"], dev_train["label"],
        dev_dev["clean_text"], dev_dev["label"],
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_results.to_csv(OUTPUT_DIR / "development_results.csv",
                       index=False, encoding="utf-8-sig")
    plots.save_metric_matrix(
        dev_results, "experiment_matrix_macro_f1.csv",
        "experiment_matrix_macro_f1.png", "3 x 3 Development Experiment Matrix",
    )

    curve = run_learning_curve(
        best.pipeline, dev_train["clean_text"], dev_train["label"],
        dev_dev["clean_text"], dev_dev["label"],
    )
    curve.to_csv(OUTPUT_DIR / "learning_curve.csv", index=False, encoding="utf-8-sig")
    plots.save_learning_curve(curve)

    print(f"  fitting all 9 candidates on the full train set ({len(train_df)} rows) ...")
    entries = fit_all_on_full(train_df, dev_results, MODELS_DIR)

    name, row = best_on_dev(dev_results)
    artifacts.save_json(
        {
            "dataset": "twitter_financial_news",
            "best_on_dev": name,
            "dev_macro_f1": float(row["macro_f1"]),
            "dev_train_rows": int(len(dev_train)),
            "dev_rows": int(len(dev_dev)),
            "full_train_rows": int(len(train_df)),
            "models_dir": "outputs/models",
            "random_state": RANDOM_STATE,
            "note": ("The dev ranking is information only. All nine models are "
                     "trained here and evaluated identically later."),
            "models": entries,
        },
        TRAIN_MANIFEST_PATH,
    )

    print(f"  best on dev: {name}  (dev macro-F1={float(row['macro_f1']):.4f})")
    print(f"  saved {len(entries)} full-train models -> {MODELS_DIR}")
    print("  outputs/development_results.csv")
    print("  outputs/experiment_matrix_macro_f1.csv/.png")
    print("  outputs/learning_curve.csv/.png")
    print("  artifacts/train_manifest.json")


# ---------------------------------------------------------------- stage 4
def stage_test() -> None:
    """Load the nine trained models and evaluate all of them identically."""
    import platform
    import sys

    import pandas as pd
    import sklearn

    from config import RANDOM_STATE
    from data.process import read_twitter
    from reporting import artifacts, plots

    reconfigure_stdout()
    print("[twitter 4/5] test")

    if not TRAIN_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"no train manifest at {TRAIN_MANIFEST_PATH}\n"
            f"run `python -m pipeline twitter train` first"
        )
    manifest = json.loads(TRAIN_MANIFEST_PATH.read_text(encoding="utf-8"))
    print(f"  manifest: {len(manifest['models'])} models "
          f"(best on dev: {manifest.get('best_on_dev')})")

    _, validation_df = read_twitter()
    results, predictions = evaluate_all(
        manifest["models"], MODELS_DIR, validation_df, REPORTS_DIR
    )
    results.to_csv(OUTPUT_DIR / "official_test_results_all_9.csv",
                   index=False, encoding="utf-8-sig")
    plots.save_metric_matrix(
        results, "official_test_matrix_macro_f1.csv",
        "official_test_matrix_macro_f1.png", "3 x 3 Official Test Experiment Matrix",
    )
    write_combined_predictions(
        validation_df, predictions, OUTPUT_DIR / "test_predictions_all_9.csv"
    )

    by_candidate = {}
    for row in results.to_dict(orient="records"):
        by_candidate[row["candidate"]] = {
            "accuracy": float(row["accuracy"]),
            "macro_f1": float(row["macro_f1"]),
            "weighted_f1": float(row["weighted_f1"]),
            "macro_f1_rank": int(row["macro_f1_rank"]),
            "bearish_f1": float(row["bearish_f1"]),
            "bullish_f1": float(row["bullish_f1"]),
            "neutral_f1": float(row["neutral_f1"]),
            "dev_macro_f1": float(row["dev_macro_f1"]),
            "fit_seconds_full_train": float(row["fit_seconds_full_train"]),
        }

    artifacts.save_json(
        {
            "dataset": "zeroshot/twitter-financial-news-sentiment",
            "random_state": RANDOM_STATE,
            "official_train_rows": int(manifest["full_train_rows"]),
            "official_validation_rows": len(validation_df),
            "models_trained": len(manifest["models"]),
            "trained_by": "pipeline twitter train (all nine fitted on the full train set)",
            "best_on_dev": manifest.get("best_on_dev"),
            "note": ("Every model is evaluated identically; rank by macro_f1 and "
                     "state which candidate you report."),
            "models": by_candidate,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        OUTPUT_DIR / "final_metrics.json",
    )

    print("  macro-F1 by candidate:")
    for row in results.to_dict(orient="records"):
        print(f"    #{row['macro_f1_rank']}  {row['candidate']:<34} "
              f"acc={row['accuracy']:.4f} macro_f1={row['macro_f1']:.4f}")
    print("  outputs/official_test_results_all_9.csv")
    print("  outputs/official_test_matrix_macro_f1.csv/.png")
    print("  outputs/test_predictions_all_9.csv")
    print(f"  outputs/reports/<candidate>/  x{len(manifest['models'])}")
    print("  outputs/final_metrics.json")


# ---------------------------------------------------------------- stage 5
def stage_plots() -> None:
    """Redraw every Twitter figure from the CSVs alone."""
    import pandas as pd

    from reporting import plots

    reconfigure_stdout()
    print("[twitter 5/5] plots")

    def read(name: str, **kwargs) -> pd.DataFrame:
        path = OUTPUT_DIR / name
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}\nrun the stages that produce it first"
            )
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)

    plots.save_metric_matrix(
        read("development_results.csv"), "experiment_matrix_macro_f1.csv",
        "experiment_matrix_macro_f1.png", "3 x 3 Development Experiment Matrix",
    )
    plots.save_metric_matrix(
        read("official_test_results_all_9.csv"), "official_test_matrix_macro_f1.csv",
        "official_test_matrix_macro_f1.png", "3 x 3 Official Test Experiment Matrix",
    )
    plots.save_learning_curve(read("learning_curve.csv"))

    redrawn = 0
    if REPORTS_DIR.exists():
        for report_dir in sorted(p for p in REPORTS_DIR.iterdir() if p.is_dir()):
            matrix_csv = report_dir / "confusion_matrix.csv"
            if matrix_csv.exists():
                plots.save_confusion_matrix(
                    pd.read_csv(matrix_csv, index_col=0, encoding="utf-8-sig").to_numpy(),
                    output_dir=report_dir,
                )
                redrawn += 1

    print("  outputs/experiment_matrix_macro_f1.png")
    print("  outputs/official_test_matrix_macro_f1.png")
    print("  outputs/learning_curve.png")
    print(f"  outputs/reports/*/confusion_matrix.png  (x{redrawn})")


# ---------------------------------------------------------------- helpers
STAGE_ORDER = ("download", "process", "train", "test", "plots")

# `all` stops after `test`: train and test already render every figure, so
# running `plots` in the same sweep would only rewrite identical files.
# `plots` remains a standalone maintenance command -- use it when the plots
# changed (colours, size, dpi) or when only the CSVs survived.
RUN_ALL_ORDER = ("download", "process", "train", "test")

STAGES = {
    "download": stage_download,
    "process": stage_process,
    "train": stage_train,
    "test": stage_test,
    "plots": stage_plots,
}

ALIASES = {"clean": "process"}


def run_all() -> None:
    for name in RUN_ALL_ORDER:
        STAGES[name]()
        print()
    print(f"done. outputs -> {OUTPUT_DIR}")
    print("figures were rendered by train/test; run `plots` only to re-render")