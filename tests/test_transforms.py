from __future__ import annotations

from facial_expression_classifier.data.transforms import infer_input_settings


def test_lightweight_cnn_uses_configured_grayscale_48_input() -> None:
    config = {
        "dataset": {"image_size": 48, "grayscale": True},
        "model": {"name": "lightweight_cnn"},
    }

    settings = infer_input_settings(config)

    assert settings == {"image_size": 48, "grayscale": True}


def test_mobilenetv3_uses_rgb_224_input_regardless_of_dataset_defaults() -> None:
    config = {
        "dataset": {"image_size": 48, "grayscale": True},
        "model": {"name": "mobilenetv3_small"},
    }

    settings = infer_input_settings(config)

    assert settings == {"image_size": 224, "grayscale": False}
