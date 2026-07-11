"""Torchvision transforms for training and validation datasets."""

from __future__ import annotations

from typing import Any

import torch
from torchvision import transforms


class AddGaussianNoise:
    """Add mild sensor-like noise to a tensor with configurable probability."""

    def __init__(self, standard_deviation: float = 0.015, probability: float = 0.2) -> None:
        self.standard_deviation = standard_deviation
        self.probability = probability

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.probability:
            return tensor
        return (tensor + torch.randn_like(tensor) * self.standard_deviation).clamp(0.0, 1.0)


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


def build_train_transform(
    image_size: int = 48,
    grayscale: bool = True,
    augmentation: dict[str, Any] | None = None,
) -> transforms.Compose:
    """Build augmentation and normalization for training images."""
    cfg = augmentation or {}
    steps: list[object] = [
        transforms.RandomResizedCrop(
            image_size,
            scale=tuple(cfg.get("crop_scale", (0.88, 1.0))),
            ratio=tuple(cfg.get("crop_ratio", (0.92, 1.08))),
        ),
        transforms.RandomHorizontalFlip(p=float(cfg.get("horizontal_flip", 0.5))),
        transforms.RandomRotation(degrees=float(cfg.get("rotation_degrees", 12))),
        transforms.ColorJitter(
            brightness=float(cfg.get("brightness", 0.25)),
            contrast=float(cfg.get("contrast", 0.25)),
            saturation=float(cfg.get("saturation", 0.08)) if not grayscale else 0.0,
        ),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
            p=float(cfg.get("blur_probability", 0.15)),
        ),
    ]
    if grayscale:
        steps.append(transforms.Grayscale(num_output_channels=1))
        mean = (0.5,)
        std = (0.5,)
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

    steps.extend(
        [
            transforms.ToTensor(),
            AddGaussianNoise(
                standard_deviation=float(cfg.get("noise_standard_deviation", 0.015)),
                probability=float(cfg.get("noise_probability", 0.15)),
            ),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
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
    augmentation = config.get("augmentation", {})
    image_size = int(input_settings["image_size"])
    grayscale = bool(input_settings["grayscale"])
    return (
        build_train_transform(
            image_size=image_size, grayscale=grayscale, augmentation=augmentation
        ),
        build_eval_transform(image_size=image_size, grayscale=grayscale),
    )
