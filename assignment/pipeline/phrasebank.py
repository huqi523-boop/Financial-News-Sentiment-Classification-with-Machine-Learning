"""Financial PhraseBank pipeline: download -> process -> train -> test -> plots.

PhraseBank has **four agreement tiers** and no official split, so each tier is
independently split 70/15/15 and carries its own nine models. That is 4 x 9 = 36
models, all persisted, all evaluated identically -- mirroring what the Twitter
pipeline does for its single dataset.

The tiers are nested subsets (allagree ⊂ 75agree ⊂ 66agree ⊂ 50agree), so the
four sets of models are not interchangeable; they are trained on different rows.

Inputs/outputs
--------------
download : network                                -> data/raw/FinancialPhraseBank-v1.0.zip
process  : that zip                              -> data/processed/phrasebank_<tier>.csv  (x4)
train    : data/processed/phrasebank_<tier>.csv   -> outputs/dataset_comparison/<tier>/development_results.csv
                                                  -> outputs/dataset_comparison/<tier>/development_matrix_macro_f1.{csv,png}
                                                  -> outputs/dataset_comparison/<tier>/learning_curve.csv/.png
                                                  -> outputs/dataset_comparison/<tier>/models/*.joblib  (x9 per tier)
                                                  -> artifacts/phrasebank/<tier>.json
test     : same CSV + those models               -> outputs/dataset_comparison/<tier>/test_results_all_9.csv
                                                  -> outputs/dataset_comparison/<tier>/test_matrix_macro_f1.{csv,png}
                                                  -> outputs/dataset_comparison/<tier>/test_predictions_all_9.csv
                                                  -> outputs/dataset_comparison/<tier>/reports/<candidate>/{report,matrix}  (x9 per tier)
                                                  -> outputs/dataset_comparison/phrasebank_summary.csv
                                                  -> outputs/dataset_comparison/phrasebank_all_36_test_results.csv
                                                  -> outputs/dataset_comparison/twitter_vs_phrasebank_all_results.csv
                                                  -> outputs/dataset_comparison/phrasebank_experiment_metadata.json
plots    : those CSVs                            -> every PNG under dataset_comparison/
"""
from __future__ import annotations

import json

import pandas as pd

from pipeline.common import (
    evaluate_all,
    fit_all_on_full,
    reconfigure_stdout,
    write_combined_predictions,
)
from pipeline.paths import PHRASEBANK_DIR, PHRASEBANK_MANIFEST_DIR


def tier_dir(tier: str):
    return PHRASEBANK_DIR / tier


def manifest_path(tier: str):
    return PHRASEBANK_MANIFEST_DIR / f"{tier}.json"


def _tiers() -> list[str]:
    from data.phrasebank import CONFIG_FILES
    return list(CONFIG_FILES)


def _load_tier(tier: str):
    """Prefer the persisted tier; fall back to parsing the zip."""
    from data.phrasebank import load_phrasebank_config
    from data.process import read_phrasebank

    try:
        return read_phrasebank(tier), "data/processed"
    except FileNotFoundError:
        return load_phrasebank_config(tier), "raw zip"


# ---------------------------------------------------------------- stage 1
def stage_download() -> None:
    """Fetch the PhraseBank archive (checksum-verified)."""
    from data.download import ensure_phrasebank_zip

    reconfigure_stdout()
    print("[phrasebank 1/5] download")
    path = ensure_phrasebank_zip()
    print(f"  data/raw/{path.name}  {path.stat().st_size / 1024:.0f} KB")


# ---------------------------------------------------------------- stage 2
def stage_process() -> None:
    """Parse the four agreement tiers and persist each one."""
    from data.process import process_phrasebank

    reconfigure_stdout()
    print("[phrasebank 2/5] process")
    for tier, (path, rows) in process_phrasebank().items():
        print(f"  {tier:<24} {rows:5d} rows -> {path.name}")


# ---------------------------------------------------------------- stage 3
def stage_train() -> None:
    """Per tier: rank the nine on dev, then fit all nine on train+dev."""
    from config import RANDOM_STATE
    from data.phrasebank import split_phrasebank
    from models.train import run_development_experiments, run_learning_curve
    from reporting import artifacts, plots

    reconfigure_stdout()
    print("[phrasebank 3/5] train  (4 tiers x 9 candidates, all fitted and saved)")
    PHRASEBANK_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    for tier in _tiers():
        frame, source = _load_tier(tier)
        train, dev, test = split_phrasebank(frame)
        full_train = pd.concat([train, dev], ignore_index=True)

        print(f"\n  === {tier} ({len(frame)} rows, source: {source}) ===")
        print(f"      train {len(train)} / dev {len(dev)} / test {len(test)}")

        dev_results, best = run_development_experiments(
            train["clean_text"], train["label"], dev["clean_text"], dev["label"]
        )

        directory = tier_dir(tier)
        directory.mkdir(parents=True, exist_ok=True)
        dev_results.to_csv(directory / "development_results.csv",
                           index=False, encoding="utf-8-sig")
        plots.save_metric_matrix(
            dev_results, "development_matrix_macro_f1.csv",
            "development_matrix_macro_f1.png", f"{tier}: Development Matrix",
            output_dir=directory,
        )

        # Same learning curve the Twitter pipeline draws: the dev-best candidate
        # refitted on 20/40/60/80/100% of this tier's dev-train rows and scored on
        # its own dev split. For the smaller tiers this answers whether the tier is
        # data-starved rather than label-noisy.
        curve = run_learning_curve(
            best.pipeline, train["clean_text"], train["label"],
            dev["clean_text"], dev["label"],
        )
        curve.to_csv(directory / "learning_curve.csv", index=False, encoding="utf-8-sig")
        plots.save_learning_curve(curve, output_dir=directory)

        print(f"      fitting all 9 on train+dev ({len(full_train)} rows) ...")
        entries = fit_all_on_full(full_train, dev_results, directory / "models")

        best_row = dev_results.iloc[0]
        artifacts.save_json(
            {
                "tier": tier,
                "total_rows": int(len(frame)),
                "train_rows": int(len(train)),
                "dev_rows": int(len(dev)),
                "test_rows": int(len(test)),
                "best_on_dev": str(best_row["candidate"]),
                "dev_macro_f1": float(best_row["macro_f1"]),
                "full_train_rows": int(len(full_train)),
                "random_state": RANDOM_STATE,
                "models_dir": f"outputs/dataset_comparison/{tier}/models",
                "note": "The dev ranking is information only; all nine models are kept.",
                "models": entries,
            },
            manifest_path(tier),
        )
        print(f"      best on dev: {best_row['candidate']} "
              f"(macro-F1={float(best_row['macro_f1']):.4f})")
        print(f"      saved {len(entries)} models -> {directory / 'models'}")

    print(f"\n  manifests -> {PHRASEBANK_MANIFEST_DIR}")


# ---------------------------------------------------------------- stage 4
def stage_test() -> None:
    """Per tier: load the nine models, evaluate all alike, then aggregate."""
    import platform
    import sys

    import sklearn

    from config import RANDOM_STATE
    from data.phrasebank import split_phrasebank
    from reporting import artifacts, plots

    reconfigure_stdout()
    print("[phrasebank 4/5] test  (36 models loaded, zero fitting)")
    PHRASEBANK_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    all_results: list[pd.DataFrame] = []

    for tier in _tiers():
        mpath = manifest_path(tier)
        if not mpath.exists():
            raise FileNotFoundError(
                f"no manifest for {tier} at {mpath}\n"
                f"run `python -m pipeline phrasebank train` first"
            )
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

        frame, _ = _load_tier(tier)
        train, dev, test = split_phrasebank(frame)
        directory = tier_dir(tier)

        print(f"\n  === {tier} ({len(test)} test rows) ===")
        results, predictions = evaluate_all(
            manifest["models"], directory / "models", test, directory / "reports"
        )
        results.to_csv(directory / "test_results_all_9.csv",
                       index=False, encoding="utf-8-sig")
        plots.save_metric_matrix(
            results, "test_matrix_macro_f1.csv", "test_matrix_macro_f1.png",
            f"{tier}: Held-out Test Matrix", output_dir=directory,
        )
        write_combined_predictions(test, predictions,
                                   directory / "test_predictions_all_9.csv")

        counts = frame["label"].value_counts().reindex([0, 1, 2], fill_value=0)
        dev_best = manifest["best_on_dev"]
        dev_best_row = results.loc[results["candidate"] == dev_best].iloc[0]
        # `results` is sorted by candidate name, not by score, so take the actual
        # maximum instead of the first row.
        test_best = results.loc[results["macro_f1"].idxmax()]
        summary_rows.append(
            {
                "config_name": tier,
                "total_rows": int(len(frame)),
                "train_rows": int(len(train)),
                "dev_rows": int(len(dev)),
                "test_rows": int(len(test)),
                "bearish_rows": int(counts[0]),
                "bullish_rows": int(counts[1]),
                "neutral_rows": int(counts[2]),
                "neutral_percent": float(counts[2] / len(frame)),
                "dev_selected_candidate": dev_best,
                "dev_selected_macro_f1": float(manifest["dev_macro_f1"]),
                "selected_model_test_accuracy": float(dev_best_row["accuracy"]),
                "selected_model_test_macro_f1": float(dev_best_row["macro_f1"]),
                "descriptive_best_test_candidate": str(test_best["candidate"]),
                "descriptive_best_test_accuracy": float(test_best["accuracy"]),
                "descriptive_best_test_macro_f1": float(test_best["macro_f1"]),
            }
        )

        tagged = results.copy()
        tagged.insert(0, "dataset", "financial_phrasebank")
        tagged.insert(1, "config_name", tier)
        all_results.append(tagged)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(PHRASEBANK_DIR / "phrasebank_summary.csv",
                   index=False, encoding="utf-8-sig")
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(PHRASEBANK_DIR / "phrasebank_all_36_test_results.csv",
                    index=False, encoding="utf-8-sig")
    plots.save_agreement_plot(summary, PHRASEBANK_DIR)

    twitter_path = PHRASEBANK_DIR.parent / "official_test_results_all_9.csv"
    if twitter_path.exists():
        twitter_results = pd.read_csv(twitter_path, encoding="utf-8-sig")
        twitter_results.insert(0, "dataset", "twitter_financial_news")
        twitter_results.insert(1, "config_name", "official_split")
        pd.concat([twitter_results, combined], ignore_index=True, sort=False).to_csv(
            PHRASEBANK_DIR / "twitter_vs_phrasebank_all_results.csv",
            index=False, encoding="utf-8-sig",
        )
    else:
        print("  (twitter results not found; the cross-dataset CSV needs "
              "`python -m pipeline twitter test` to have run)")

    artifacts.save_json(
        {
            "dataset": "Financial PhraseBank v1.0",
            "source": "takala/financial_phrasebank",
            "license": "CC BY-NC-SA 3.0",
            "split": "stratified 70% train / 15% dev / 15% test, per tier",
            "random_state": RANDOM_STATE,
            "models_total": int(sum(len(json.loads(manifest_path(t).read_text(
                encoding="utf-8"))["models"]) for t in _tiers())),
            "note": ("The four agreement configurations overlap and are evaluated "
                     "separately; scores must not be read as independent samples. "
                     "All nine candidates are kept per tier."),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        PHRASEBANK_DIR / "phrasebank_experiment_metadata.json",
    )

    print("\n  summary")
    print(summary.to_string(index=False))
    print(f"  outputs -> {PHRASEBANK_DIR}")


# ---------------------------------------------------------------- stage 5
def stage_plots() -> None:
    """Redraw every PhraseBank figure from the CSVs alone."""
    from reporting import plots

    reconfigure_stdout()
    print("[phrasebank 5/5] plots")

    redrawn = 0
    for tier in _tiers():
        directory = tier_dir(tier)
        dev_csv = directory / "development_results.csv"
        test_csv = directory / "test_results_all_9.csv"
        if dev_csv.exists():
            plots.save_metric_matrix(
                pd.read_csv(dev_csv, encoding="utf-8-sig"),
                "development_matrix_macro_f1.csv", "development_matrix_macro_f1.png",
                f"{tier}: Development Matrix", output_dir=directory,
            )
        if test_csv.exists():
            plots.save_metric_matrix(
                pd.read_csv(test_csv, encoding="utf-8-sig"),
                "test_matrix_macro_f1.csv", "test_matrix_macro_f1.png",
                f"{tier}: Held-out Test Matrix", output_dir=directory,
            )

        curve_csv = directory / "learning_curve.csv"
        if curve_csv.exists():
            plots.save_learning_curve(
                pd.read_csv(curve_csv, encoding="utf-8-sig"), output_dir=directory
            )

        reports = directory / "reports"
        if reports.exists():
            for report_dir in sorted(p for p in reports.iterdir() if p.is_dir()):
                matrix_csv = report_dir / "confusion_matrix.csv"
                if matrix_csv.exists():
                    plots.save_confusion_matrix(
                        pd.read_csv(matrix_csv, index_col=0,
                                    encoding="utf-8-sig").to_numpy(),
                        output_dir=report_dir,
                    )
                    redrawn += 1

    summary_csv = PHRASEBANK_DIR / "phrasebank_summary.csv"
    if summary_csv.exists():
        plots.save_agreement_plot(
            pd.read_csv(summary_csv, encoding="utf-8-sig"), PHRASEBANK_DIR
        )

    print(f"  outputs/dataset_comparison/<tier>/*.png")
    print(f"  outputs/dataset_comparison/*/reports/*/confusion_matrix.png  (x{redrawn})")
    print("  outputs/dataset_comparison/phrasebank_agreement_comparison.png")


# ---------------------------------------------------------------- helpers
STAGE_ORDER = ("download", "process", "train", "test", "plots")

# `all` stops after `test`: the tier matrices and the agreement plot are already
# written by train/test, so running `plots` in the same sweep would only rewrite
# identical files. `plots` remains a standalone maintenance command.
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
    print(f"done. outputs -> {PHRASEBANK_DIR}")
    print("figures were rendered by train/test; run `plots` only to re-render")