"""Prediction smoothing helpers for real-time inference."""

from __future__ import annotations

from collections import deque

import numpy as np


def select_label(
    probabilities: np.ndarray,
    labels: tuple[str, ...],
    confidence_threshold: float,
) -> tuple[str, float]:
    """Select the maximum-probability label or reject it as uncertain."""
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    array = np.asarray(probabilities, dtype=np.float32)
    if array.shape != (len(labels),):
        raise ValueError("probabilities and labels must have the same length.")
    label_index = int(np.argmax(array))
    confidence = float(array[label_index])
    label = labels[label_index] if confidence >= confidence_threshold else "uncertain"
    return label, confidence


class ProbabilitySmoother:
    """Average class probabilities over a fixed number of recent frames."""

    def __init__(self, window_size: int = 10) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        self.window_size = window_size
        self._history: deque[np.ndarray] = deque(maxlen=window_size)

    def update(self, probabilities: np.ndarray) -> np.ndarray:
        """Add one probability vector and return the smoothed probabilities."""
        array = np.asarray(probabilities, dtype=np.float32)
        if array.ndim != 1:
            raise ValueError("probabilities must be a 1D array.")
        if not np.isclose(array.sum(), 1.0, atol=1e-3):
            raise ValueError("probabilities must sum to 1.")

        self._history.append(array)
        return np.mean(np.stack(tuple(self._history), axis=0), axis=0)

    def reset(self) -> None:
        """Clear accumulated probabilities."""
        self._history.clear()

    def __len__(self) -> int:
        return len(self._history)
