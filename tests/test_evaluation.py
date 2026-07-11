from __future__ import annotations

from pathlib import Path

import pytest
import torch

from facial_expression_classifier.checkpoint import (
    build_model_from_checkpoint,
    load_checkpoint,
    verify_mobilenetv3_checkpoint,
)
from facial_expression_classifier.evaluation import (
    compute_classification_metrics,
    save_evaluation_outputs,
)
from facial_expression_classifier.labels import LABELS
from facial_expression_classifier.models.factory import build_model


def test_compute_classification_metrics_contains_required_outputs() -> None:
    targets = [0, 1, 1, 2]
    predictions = [0, 1, 2, 2]

    metrics = compute_classification_metrics(targets, predictions)

    assert metrics["accuracy"] == 0.75
    assert "macro_f1" in metrics
    assert "angry" in metrics["per_class"]
    assert len(metrics["confusion_matrix"]) == len(LABELS)


def test_save_evaluation_outputs_writes_json_and_plots(tmp_path: Path) -> None:
    metrics = compute_classification_metrics([0, 1, 2], [0, 2, 2])

    save_evaluation_outputs(metrics, tmp_path)

    assert (tmp_path / "evaluation_metrics.json").exists()
    assert (tmp_path / "evaluation_report.txt").exists()
    assert (tmp_path / "evaluation_confusion_matrix.png").exists()
    assert (tmp_path / "evaluation_per_class_f1.png").exists()


def test_build_model_from_checkpoint_loads_saved_model(tmp_path: Path) -> None:
    config = {
        "dataset": {"grayscale": True, "image_size": 48},
        "model": {"name": "lightweight_cnn", "dropout": 0.25},
    }
    model = build_model("lightweight_cnn", num_classes=len(LABELS), input_channels=1)
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": 1,
            "validation_accuracy": 0.5,
            "labels": LABELS,
        },
        checkpoint_path,
    )

    loaded_model, checkpoint = build_model_from_checkpoint(checkpoint_path, torch.device("cpu"))

    logits = loaded_model(torch.randn(1, 1, 48, 48))
    assert logits.shape == (1, len(LABELS))
    assert checkpoint["epoch"] == 1


def test_verify_mobilenetv3_checkpoint_accepts_mobilenet_config() -> None:
    checkpoint = {
        "model_state_dict": {},
        "config": {
            "dataset": {"grayscale": False, "image_size": 224},
            "model": {"name": "mobilenetv3_small"},
        },
        "labels": LABELS,
    }

    verify_mobilenetv3_checkpoint(checkpoint)


def test_verify_mobilenetv3_checkpoint_rejects_lightweight_cnn() -> None:
    checkpoint = {
        "model_state_dict": {},
        "config": {
            "dataset": {"grayscale": True, "image_size": 48},
            "model": {"name": "lightweight_cnn"},
        },
        "labels": LABELS,
    }

    with pytest.raises(ValueError, match="MobileNetV3-Small"):
        verify_mobilenetv3_checkpoint(checkpoint)


def test_load_checkpoint_rejects_wrong_label_order(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "wrong-labels.pt"
    torch.save(
        {"model_state_dict": {}, "config": {}, "labels": tuple(reversed(LABELS))},
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="label order"):
        load_checkpoint(checkpoint_path, torch.device("cpu"))
