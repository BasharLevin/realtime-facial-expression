"""Model construction utilities."""

from __future__ import annotations

from torch import nn

from facial_expression_classifier.models.lightweight_cnn import LightweightExpressionCNN
from facial_expression_classifier.models.mobilenetv3 import build_mobilenetv3_small


def build_model(
    model_name: str,
    num_classes: int = 7,
    input_channels: int = 1,
    dropout: float = 0.25,
    pretrained: bool = False,
) -> nn.Module:
    """Build a supported classifier model."""
    normalized_name = model_name.lower().replace("-", "_")
    if normalized_name in {"lightweight_cnn", "cnn"}:
        return LightweightExpressionCNN(
            num_classes=num_classes,
            input_channels=input_channels,
            dropout=dropout,
        )
    if normalized_name in {"mobilenetv3_small", "mobilenet_v3_small", "mobilenetv3"}:
        if input_channels != 3:
            raise ValueError("MobileNetV3-Small requires RGB input_channels=3.")
        return build_mobilenetv3_small(
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    """Count all model parameters."""
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable model parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
