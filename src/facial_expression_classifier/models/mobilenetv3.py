"""MobileNetV3 transfer-learning model for expression classification."""

from __future__ import annotations

from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_mobilenetv3_small(
    num_classes: int = 7,
    dropout: float = 0.2,
    pretrained: bool = True,
) -> nn.Module:
    """Build MobileNetV3-Small with a FER2013-sized classifier head."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    last_layer = model.classifier[-1]
    if not isinstance(last_layer, nn.Linear):
        raise TypeError("Expected MobileNetV3 classifier to end with nn.Linear.")

    model.classifier[-1] = nn.Linear(last_layer.in_features, num_classes)
    for module in model.classifier:
        if isinstance(module, nn.Dropout):
            module.p = dropout
    return model


def freeze_mobilenetv3_backbone(model: nn.Module) -> None:
    """Freeze all MobileNetV3 feature layers and keep the classifier trainable."""
    if not hasattr(model, "features"):
        return

    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def unfreeze_mobilenetv3_last_blocks(model: nn.Module, last_blocks: int = 3) -> None:
    """Unfreeze the last MobileNetV3 feature blocks plus classifier."""
    if not hasattr(model, "features"):
        return

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    feature_blocks = list(model.features.children())
    for block in feature_blocks[-last_blocks:]:
        for parameter in block.parameters():
            parameter.requires_grad = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
