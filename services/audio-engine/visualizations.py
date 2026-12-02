"""Evaluation plots saved locally and attached to MLflow training runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Training can run in Docker without a graphical display.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


FIGURES_DIR = Path(__file__).parent / "figures"
METRICS = ("accuracy", "pathological_recall", "normal_recall")
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "pathological_recall": "Abnormal recall",
    "normal_recall": "Normal recall",
}


def _output_path(model_name: str, figure_name: str) -> Path:
    output = FIGURES_DIR / model_name / figure_name
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def create_fold_metrics_figure(
    model_name: str, fold_names: list[str], fold_metrics: list[dict[str, float]]
) -> Path:
    """Draw each evaluation metric across the held-out validation folds."""
    output = _output_path(model_name, "fold_metrics.png")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for metric in METRICS:
        axis.plot(
            fold_names,
            [metrics[metric] for metrics in fold_metrics],
            marker="o",
            linewidth=2,
            label=METRIC_LABELS[metric],
        )
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title(f"{model_name}: patient-grouped validation folds")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


def create_confusion_matrix_figure(
    model_name: str, y_true: np.ndarray, y_pred: np.ndarray
) -> Path:
    """Draw a confusion matrix over the concatenated held-out predictions."""
    output = _output_path(model_name, "confusion_matrix.png")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["Normal", "Abnormal"]
    ).plot(ax=axis, colorbar=False, cmap="Blues", values_format="d")
    axis.set_title(f"{model_name}: held-out predictions")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


def create_model_comparison_figure(model_metrics: dict[str, dict[str, float]]) -> Path:
    """Draw the final mean cross-validation comparison for all models."""
    output = FIGURES_DIR / "model_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    model_names = list(model_metrics)
    positions = np.arange(len(model_names))
    width = 0.24
    figure, axis = plt.subplots(figsize=(10, 5))
    for index, metric in enumerate(METRICS):
        bars = axis.bar(
            positions + (index - 1) * width,
            [model_metrics[name][metric] for name in model_names],
            width,
            label=METRIC_LABELS[metric],
        )
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    axis.set_xticks(positions, model_names)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Mean score across folds")
    axis.set_title("Patient-grouped cross-validation comparison")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output
