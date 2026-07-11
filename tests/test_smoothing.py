from __future__ import annotations

import numpy as np
import pytest

from facial_expression_classifier.inference.smoothing import ProbabilitySmoother, select_label


def test_probability_smoother_averages_recent_probabilities() -> None:
    smoother = ProbabilitySmoother(window_size=2)

    first = smoother.update(np.array([0.8, 0.2], dtype=np.float32))
    second = smoother.update(np.array([0.2, 0.8], dtype=np.float32))

    np.testing.assert_allclose(first, np.array([0.8, 0.2], dtype=np.float32))
    np.testing.assert_allclose(second, np.array([0.5, 0.5], dtype=np.float32))


def test_probability_smoother_uses_fixed_window() -> None:
    smoother = ProbabilitySmoother(window_size=2)

    smoother.update(np.array([1.0, 0.0], dtype=np.float32))
    smoother.update(np.array([0.0, 1.0], dtype=np.float32))
    smoothed = smoother.update(np.array([0.0, 1.0], dtype=np.float32))

    np.testing.assert_allclose(smoothed, np.array([0.0, 1.0], dtype=np.float32))
    assert len(smoother) == 2


def test_probability_smoother_rejects_invalid_probabilities() -> None:
    smoother = ProbabilitySmoother(window_size=10)

    with pytest.raises(ValueError, match="sum to 1"):
        smoother.update(np.array([0.2, 0.2], dtype=np.float32))


def test_select_label_rejects_low_confidence_prediction() -> None:
    label, confidence = select_label(
        np.array([0.45, 0.40, 0.15], dtype=np.float32),
        ("angry", "happy", "neutral"),
        confidence_threshold=0.5,
    )

    assert label == "uncertain"
    assert confidence == pytest.approx(0.45)
