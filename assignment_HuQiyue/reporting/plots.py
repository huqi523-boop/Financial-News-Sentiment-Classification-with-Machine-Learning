"""Stage 5: every figure the experiment produces.

`matplotlib.use("Agg")` must run before pyplot is imported for the first time;
importing this module is what makes that happen, so no other module may import
pyplot earlier.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import LABEL_NAMES, LABEL_ORDER, OUTPUT_DIR

FEATURE_ORDER = ["word_1_1", "word_1_2", "char_3_5"]
CLASSIFIER_ORDER = ["linear_svm", "logistic_regression", "multinomial_nb"]


def save_metric_matrix(
    results: pd.DataFrame,
    csv_filename: str,
    png_filename: str,
    title: str,
    output_dir=OUTPUT_DIR,
) -> None:
    matrix = results.pivot(
        index="classifier", columns="feature", values="macro_f1"
    ).reindex(index=CLASSIFIER_ORDER, columns=FEATURE_ORDER)
    matrix.to_csv(output_dir / csv_filename, index_label="classifier", encoding="utf-8-sig")

    feature_labels = ["Word uni", "Word uni+bi", "Char 3-5"]
    classifier_labels = ["Linear SVM", "Logistic Reg.", "Multinomial NB"]
    values = matrix.to_numpy()

    low, high = float(values.min()), float(values.max())
    padding = max((high - low) * 0.05, 0.01)
    plt.figure(figsize=(7.2, 5.2))
    image = plt.imshow(values, cmap="YlGnBu", vmin=low - padding, vmax=high + padding)
    plt.colorbar(image, label="Macro-F1")
    plt.xticks(range(len(feature_labels)), feature_labels)
    plt.yticks(range(len(classifier_labels)), classifier_labels)
    plt.title(title)

    middle = (low + high) / 2
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            plt.text(
                column,
                row,
                f"{values[row, column]:.4f}",
                ha="center",
                va="center",
                color="white" if values[row, column] > middle else "black",
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(output_dir / png_filename, dpi=180)
    plt.close()


def save_learning_curve(frame: pd.DataFrame, output_dir=OUTPUT_DIR) -> None:
    plt.figure(figsize=(7, 4.5))
    plt.plot(frame["train_samples"], frame["macro_f1"], marker="o", linewidth=2, label="Macro-F1")
    plt.plot(frame["train_samples"], frame["accuracy"], marker="s", linewidth=2, label="Accuracy")
    plt.xlabel("Training samples")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.title("Learning Curve on Development Set")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve.png", dpi=180)
    plt.close()


def save_confusion_matrix(matrix, output_dir=OUTPUT_DIR) -> None:
    labels = [LABEL_NAMES[index] for index in LABEL_ORDER]
    plt.figure(figsize=(6, 5))
    image = plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.colorbar(image)
    positions = range(len(labels))
    plt.xticks(positions, labels, rotation=20)
    plt.yticks(positions, labels)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion Matrix on Official Validation Set")

    middle = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > middle else "black",
            )
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close()


def save_agreement_plot(summary: pd.DataFrame, output_dir) -> None:
    ordered = summary.sort_values("total_rows")
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(
        ordered["total_rows"],
        ordered["selected_model_test_macro_f1"],
        marker="o",
        linewidth=2,
        label="Dev-selected model",
    )
    plt.plot(
        ordered["total_rows"],
        ordered["descriptive_best_test_macro_f1"],
        marker="s",
        linewidth=2,
        label="Best test cell (descriptive)",
    )
    for row in ordered.itertuples():
        plt.annotate(
            row.config_name.replace("sentences_", ""),
            (row.total_rows, row.selected_model_test_macro_f1),
            xytext=(5, -14),
            textcoords="offset points",
            fontsize=8,
        )
    plt.xlabel("Financial PhraseBank samples")
    plt.ylabel("Macro-F1 on held-out test split")
    plt.ylim(0, 1)
    plt.title("PhraseBank Agreement/Size Comparison")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "phrasebank_agreement_comparison.png", dpi=180)
    plt.close()