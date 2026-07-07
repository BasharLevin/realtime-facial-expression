"""Checkpoint loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from facial_expression_classifier.data.transforms import infer_input_settings
from facial_expression_classifier.labels import LABELS
from facial_expression_classifier.models.factory import build_model


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load a PyTorch checkpoint on the requested device."""
    return torch.load(Path(path), map_location=device)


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
