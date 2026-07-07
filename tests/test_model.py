from __future__ import annotations

import torch
from torch import nn

from facial_expression_classifier.models.factory import build_model, count_parameters


def test_lightweight_cnn_forward_shape() -> None:
    model = build_model("lightweight_cnn", num_classes=7, input_channels=1)
    batch = torch.randn(2, 1, 48, 48)

    logits = model(batch)

    assert logits.shape == (2, 7)


def test_mobilenetv3_factory_replaces_classifier_without_downloading_weights() -> None:
    model = build_model(
        "mobilenetv3_small",
        num_classes=7,
        input_channels=3,
        pretrained=False,
    )

    assert isinstance(model.classifier[-1], nn.Linear)
    assert model.classifier[-1].out_features == 7
    assert count_parameters(model) > 0


def test_mobilenetv3_requires_rgb_input() -> None:
    try:
        build_model("mobilenetv3_small", input_channels=1, pretrained=False)
    except ValueError as error:
        assert "requires RGB" in str(error)
    else:
        raise AssertionError("Expected ValueError for non-RGB MobileNetV3 input.")
