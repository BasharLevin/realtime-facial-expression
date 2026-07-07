"""Evaluation metrics and reporting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from facial_expression_classifier.labels import LABELS


def compute_classification_metrics(
    targets: list[int],
    predictions: list[int],
    labels: tuple[str, ...] = LABELS,
) -> dict[str, Any]:
    """Compute accuracy, macro F1, per-class metrics, and confusion matrix."""
    label_indices = list(range(len(labels)))
    report = classification_report(
        targets,
        predictions,
        labels=label_indices,
        target_names=list(labels),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=label_indices)
    return {
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets,
            predictions,
            labels=label_indices,
            average="macro",
            zero_division=0,
        ),
        "per_class": {label: report[label] for label in labels},
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": list(labels),
    }


def save_evaluation_outputs(
    metrics: dict[str, Any],
    output_dir: str | Path,
    prefix: str = "evaluation",
) -> None:
    """Save metrics JSON plus confusion-matrix and per-class F1 plots."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    metrics_file = output_path / f"{prefix}_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    labels = metrics["labels"]
    matrix = np.array(metrics["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path / f"{prefix}_confusion_matrix.png", dpi=160)
    plt.close(fig)

    f1_scores = [metrics["per_class"][label]["f1-score"] for label in labels]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, f1_scores, color="#3b82f6")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-Class F1 Score")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_path / f"{prefix}_per_class_f1.png", dpi=160)
    plt.close(fig)


def save_training_curves(
    history: list[dict[str, float | int]],
    output_dir: str | Path,
) -> None:
    """Save loss, validation-accuracy, and macro-F1 training curves."""
    if not history:
        return

    import matplotlib.pyplot as plt

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    epochs = [int(row["epoch"]) for row in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [float(row["train_loss"]) for row in history], label="train loss")
    ax.plot(epochs, [float(row["validation_loss"]) for row in history], label="validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and Validation Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "training_loss.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        epochs,
        [float(row["validation_accuracy"]) for row in history],
        label="validation accuracy",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Validation Accuracy")
    fig.tight_layout()
    fig.savefig(output_path / "validation_accuracy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [float(row["validation_macro_f1"]) for row in history], label="macro F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Validation Macro F1")
    fig.tight_layout()
    fig.savefig(output_path / "validation_macro_f1.png", dpi=160)
    plt.close(fig)
