"""Inference preprocessing utilities for cropped face images."""

from __future__ import annotations

import cv2
import numpy as np
import torch


def crop_bbox(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: float = 0.15,
) -> np.ndarray:
    """Crop an image using an ``(x, y, width, height)`` bounding box."""
    if image.ndim not in {2, 3}:
        raise ValueError("image must be a 2D grayscale or 3D color array.")

    x, y, width, height = bbox
    if width <= 0 or height <= 0:
        raise ValueError("Bounding box width and height must be positive.")

    image_height, image_width = image.shape[:2]
    pad_x = int(width * padding)
    pad_y = int(height * padding)

    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(image_width, x + width + pad_x)
    bottom = min(image_height, y + height + pad_y)

    if right <= left or bottom <= top:
        raise ValueError("Bounding box does not overlap the image.")
    return image[top:bottom, left:right]


def preprocess_face(
    face_image: np.ndarray,
    image_size: int = 48,
    grayscale: bool = True,
) -> torch.Tensor:
    """Convert a cropped face image into a normalized model input tensor.

    Returns a tensor shaped ``(1, C, H, W)`` with values normalized using
    ``(value - 0.5) / 0.5`` for grayscale and ImageNet normalization for RGB.
    """
    if face_image.size == 0:
        raise ValueError("face_image must not be empty.")

    resized = cv2.resize(face_image, (image_size, image_size), interpolation=cv2.INTER_AREA)

    if grayscale:
        if resized.ndim == 3:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        array = resized.astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).unsqueeze(0)
        tensor = (tensor - 0.5) / 0.5
    else:
        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        else:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        array = resized.astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std

    return tensor.unsqueeze(0).contiguous()
