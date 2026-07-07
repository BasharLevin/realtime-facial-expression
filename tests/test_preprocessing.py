from __future__ import annotations

import numpy as np
import pytest

from facial_expression_classifier.inference.preprocessing import crop_bbox, preprocess_face


def test_preprocess_face_grayscale_shape_and_range() -> None:
    image = np.full((80, 64, 3), 128, dtype=np.uint8)

    tensor = preprocess_face(image, image_size=48, grayscale=True)

    assert tensor.shape == (1, 1, 48, 48)
    assert tensor.dtype.is_floating_point
    assert float(tensor.min()) >= -1.0
    assert float(tensor.max()) <= 1.0


def test_crop_bbox_clips_to_image_bounds() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    crop = crop_bbox(image, bbox=(-10, -10, 50, 50), padding=0.2)

    assert crop.shape[0] > 0
    assert crop.shape[1] > 0
    assert crop.shape[0] <= image.shape[0]
    assert crop.shape[1] <= image.shape[1]


def test_crop_bbox_rejects_invalid_size() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="positive"):
        crop_bbox(image, bbox=(10, 10, 0, 20))
