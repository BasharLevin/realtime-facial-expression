from __future__ import annotations

from collections import deque

import numpy as np

from scripts.run_webcam import (
    DASHBOARD_SIZE,
    DashboardLayout,
    DashboardState,
    handle_dashboard_key,
    point_in_rect,
    render_dashboard,
)


def test_render_dashboard_fits_1280_by_720() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    probabilities = np.array([0.1, 0.05, 0.1, 0.4, 0.1, 0.15, 0.1], dtype=np.float32)

    dashboard = render_dashboard(
        frame,
        bbox=(400, 100, 300, 400),
        label="uncertain",
        confidence=0.4,
        probabilities=probabilities,
        fps=30.0,
        model_name="Mobilenetv3 Small",
        device_name="Webcam",
        logs=deque([("12:00:00", "Face detected")]),
        is_live=True,
        detector_name="mediapipe",
        confidence_threshold=0.5,
        smoothing_window=5,
        camera_source=0,
        state=DashboardState(),
        layout=DashboardLayout(),
    )

    assert dashboard.shape == (DASHBOARD_SIZE[1], DASHBOARD_SIZE[0], 3)


def test_keyboard_controls_update_only_dashboard_state() -> None:
    state = DashboardState()
    logs: deque[tuple[str, str]] = deque(maxlen=8)

    assert not handle_dashboard_key(ord("d"), state, logs)
    assert state.show_top_k
    assert not handle_dashboard_key(ord("p"), state, logs)
    assert not state.show_probabilities
    assert not handle_dashboard_key(ord(" "), state, logs)
    assert state.paused
    assert handle_dashboard_key(ord("q"), state, logs)


def test_point_in_rect_includes_control_edges() -> None:
    assert point_in_rect(10, 20, (10, 20, 100, 30))
    assert point_in_rect(110, 50, (10, 20, 100, 30))
    assert not point_in_rect(111, 50, (10, 20, 100, 30))
