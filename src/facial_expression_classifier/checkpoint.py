"""Checkpoint loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from facial_expression_classifier.data.transforms import infer_input_settings
from facial_expression_classifier.labels import LABELS
from facial_expression_classifier.models.factory import build_model

MOBILENETV3_NAMES = {"mobilenetv3_small", "mobilenet_v3_small", "mobilenetv3"}


def verify_checkpoint_labels(checkpoint: dict[str, Any]) -> None:
    """Reject checkpoints whose output indices do not match the canonical labels."""
    checkpoint_labels = tuple(checkpoint.get("labels", ()))
    if checkpoint_labels != LABELS:
        raise ValueError(
            "Checkpoint label order does not match the application label order. "
            f"Expected {LABELS}, found {checkpoint_labels}."
        )


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load a PyTorch checkpoint on the requested device."""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    required_keys = {"model_state_dict", "config", "labels"}
    missing_keys = required_keys.difference(checkpoint)
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(f"Invalid checkpoint. Missing keys: {missing}")
    verify_checkpoint_labels(checkpoint)
    return checkpoint


def checkpoint_model_name(checkpoint: dict[str, Any]) -> str:
    """Return the normalized model name stored in a checkpoint."""
    return str(checkpoint["config"]["model"]["name"]).lower().replace("-", "_")


def verify_mobilenetv3_checkpoint(checkpoint: dict[str, Any]) -> None:
    """Validate that a checkpoint is compatible with MobileNetV3 webcam inference."""
    model_name = checkpoint_model_name(checkpoint)
    if model_name not in MOBILENETV3_NAMES:
        raise ValueError(
            "Webcam inference requires a MobileNetV3-Small checkpoint. "
            f"Found model_name={model_name!r}."
        )

    input_settings = infer_input_settings(checkpoint["config"])
    if int(input_settings["image_size"]) != 224 or bool(input_settings["grayscale"]):
        raise ValueError("MobileNetV3-Small checkpoint must use RGB 224x224 preprocessing.")


def build_model_from_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate a model and load its state from a saved training checkpoint."""
    checkpoint = load_checkpoint(path, device)
    config = checkpoint["config"]
    model_cfg = config["model"]
    input_settings = infer_input_settings(config)
    input_channels = 1 if bool(input_settings["grayscale"]) else 3

    model = build_model(
        model_name=str(model_cfg["name"]),
        num_classes=len(checkpoint.get("labels", LABELS)),
        input_channels=input_channels,
        dropout=float(model_cfg.get("dropout", 0.25)),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
