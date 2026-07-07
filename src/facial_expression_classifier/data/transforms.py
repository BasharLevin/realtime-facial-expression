"""Torchvision transforms for training and validation datasets."""

from __future__ import annotations

from typing import Any

from torchvision import transforms


def infer_input_settings(config: dict[str, Any]) -> dict[str, int | bool]:
    """Resolve input size and color mode from model/config settings."""
    model_name = str(config["model"]["name"]).lower().replace("-", "_")
    if model_name in {"mobilenetv3_small", "mobilenet_v3_small", "mobilenetv3"}:
        return {"image_size": 224, "grayscale": False}

    dataset_cfg = config["dataset"]
    return {
        "image_size": int(dataset_cfg.get("image_size", 48)),
        "grayscale": bool(dataset_cfg.get("grayscale", True)),
    }


def build_train_transform(image_size: int = 48, grayscale: bool = True) -> transforms.Compose:
    """Build augmentation and normalization for training images."""
    steps: list[object] = [
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    ]
    if grayscale:
        steps.append(transforms.Grayscale(num_output_channels=1))
        mean = (0.5,)
        std = (0.5,)
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

    steps.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(steps)


def build_eval_transform(image_size: int = 48, grayscale: bool = True) -> transforms.Compose:
    """Build deterministic preprocessing for validation and testing images."""
    steps: list[object] = [transforms.Resize((image_size, image_size))]
    if grayscale:
        steps.append(transforms.Grayscale(num_output_channels=1))
        mean = (0.5,)
        std = (0.5,)
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

    steps.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(steps)


def build_transforms_from_config(
    config: dict[str, Any],
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train/eval transforms using model-specific input requirements."""
    input_settings = infer_input_settings(config)
    image_size = int(input_settings["image_size"])
    grayscale = bool(input_settings["grayscale"])
    return (
        build_train_transform(image_size=image_size, grayscale=grayscale),
        build_eval_transform(image_size=image_size, grayscale=grayscale),
    )
