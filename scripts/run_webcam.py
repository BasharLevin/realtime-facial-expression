"""Run real-time visible-expression inference from a webcam."""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from facial_expression_classifier.checkpoint import (  # noqa: E402
    build_model_from_checkpoint,
    load_checkpoint,
    verify_mobilenetv3_checkpoint,
)
from facial_expression_classifier.data.transforms import infer_input_settings  # noqa: E402
from facial_expression_classifier.inference.face_detection import (  # noqa: E402
    build_face_detector,
)
from facial_expression_classifier.inference.preprocessing import (  # noqa: E402
    crop_bbox,
    preprocess_face,
)
from facial_expression_classifier.inference.smoothing import (  # noqa: E402
    ProbabilitySmoother,
    select_label,
)
from facial_expression_classifier.labels import INDEX_TO_LABEL, LABELS  # noqa: E402

APP_TITLE = "Real-Time Facial Expression Recognition"
DASHBOARD_SIZE = (1280, 720)
EMOTION_DISPLAY_ORDER = ("happy", "neutral", "sad", "angry", "surprise", "fear", "disgust")
SIDEBAR_ITEMS = ("Dashboard", "Camera", "Analytics", "History", "Settings", "About")
FONT_PATHS = (
    Path("/System/Library/Fonts/Avenir.ttc"),
    Path("/System/Library/Fonts/HelveticaNeue.ttc"),
    Path("/System/Library/Fonts/SFNS.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
)

COLOR_BG = (34, 43, 24)
COLOR_SURFACE = (46, 60, 36)
COLOR_SURFACE_2 = (38, 52, 31)
COLOR_SURFACE_SOFT = (56, 74, 45)
COLOR_BORDER = (74, 105, 88)
COLOR_MUTED = (166, 190, 179)
COLOR_TEXT = (233, 244, 239)
COLOR_ACCENT = (102, 241, 161)
COLOR_ACCENT_SOFT = (52, 120, 84)
COLOR_BAR_MUTED = (82, 108, 96)

FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


@dataclass
class DashboardState:
    """Mutable presentation state controlled by keyboard and mouse input."""

    show_probabilities: bool = True
    show_log: bool = True
    show_top_k: bool = False
    paused: bool = False


@dataclass(frozen=True)
class DashboardLayout:
    """Centralized geometry for the 1280x720 dashboard."""

    sidebar: tuple[int, int, int, int] = (20, 92, 174, 608)
    camera_card: tuple[int, int, int, int] = (210, 92, 752, 456)
    video: tuple[int, int, int, int] = (230, 140, 712, 388)
    probabilities: tuple[int, int, int, int] = (978, 92, 282, 354)
    system_info: tuple[int, int, int, int] = (978, 462, 282, 238)
    log: tuple[int, int, int, int] = (210, 564, 752, 136)
    clear_log_button: tuple[int, int, int, int] = (844, 579, 96, 30)
    probabilities_button: tuple[int, int, int, int] = (896, 26, 104, 32)
    log_button: tuple[int, int, int, int] = (1008, 26, 82, 32)
    pause_button: tuple[int, int, int, int] = (1098, 26, 78, 32)


def resolve_device(name: str) -> torch.device:
    """Resolve requested inference device."""
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def largest_face_bbox(
    faces: np.ndarray,
) -> tuple[int, int, int, int] | None:
    """Return the largest Haar-cascade face bounding box."""
    if len(faces) == 0:
        return None

    best_bbox: tuple[int, int, int, int] | None = None
    best_area = 0
    for x, y, width, height in faces:
        area = width * height
        if area > best_area:
            best_area = area
            best_bbox = (int(x), int(y), int(width), int(height))
    return best_bbox


def title_case_label(label: str | None) -> str:
    """Format model labels for the UI."""
    if not label:
        return "None"
    return label.replace("_", " ").title()


def add_log(logs: deque[tuple[str, str]], message: str) -> None:
    """Append a timestamped dashboard log event."""
    timestamp = time.strftime("%H:%M:%S")
    if logs and logs[-1][1] == message:
        return
    logs.append((timestamp, message))


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp system font, falling back to Pillow's default font."""
    cache_key = (size, bold)
    if cache_key in FONT_CACHE:
        return FONT_CACHE[cache_key]

    for path in FONT_PATHS:
        if path.exists():
            try:
                font = ImageFont.truetype(str(path), size=size)
                FONT_CACHE[cache_key] = font
                return font
            except OSError:
                continue

    font = ImageFont.load_default()
    FONT_CACHE[cache_key] = font
    return font


def font_size_from_scale(scale: float) -> int:
    """Convert legacy OpenCV font scale values to TrueType point sizes."""
    return max(11, int(round(scale * 39)))


def text_size(text: str, *, scale: float = 0.55, thickness: int = 1) -> tuple[int, int]:
    """Measure rendered TrueType text."""
    font = load_font(font_size_from_scale(scale), bold=thickness > 1)
    left, top, right, bottom = font.getbbox(text)
    return right - left, bottom - top


def truncate_text(text: str, max_width: int, *, scale: float = 0.55) -> str:
    """Truncate a label to a pixel width without allowing card overflow."""
    if text_size(text, scale=scale)[0] <= max_width:
        return text
    candidate = text
    while candidate and text_size(candidate + "...", scale=scale)[0] > max_width:
        candidate = candidate[:-1]
    return candidate.rstrip() + "..."


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.55,
    color: tuple[int, int, int] = COLOR_TEXT,
    thickness: int = 1,
) -> None:
    """Draw antialiased TrueType text directly onto the OpenCV image."""
    font = load_font(font_size_from_scale(scale), bold=thickness > 1)
    width, height = text_size(text, scale=scale, thickness=thickness)
    pad = 4
    x = max(0, origin[0] - pad)
    y = max(0, origin[1] - height - pad)
    x2 = min(image.shape[1], origin[0] + width + pad)
    y2 = min(image.shape[0], origin[1] + pad)
    if x >= x2 or y >= y2:
        return

    region = image[y:y2, x:x2].copy()
    pillow_image = Image.fromarray(region)
    draw = ImageDraw.Draw(pillow_image)
    draw.text((origin[0] - x, origin[1] - y - height), text, font=font, fill=color)
    np.copyto(image[y:y2, x:x2], np.asarray(pillow_image))


def draw_rounded_rect(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
    *,
    radius: int = 16,
    thickness: int = -1,
    line_type: int = cv2.LINE_AA,
) -> None:
    """Draw a rounded rectangle using OpenCV primitives."""
    x, y, width, height = rect
    radius = max(0, min(radius, width // 2, height // 2))

    if thickness < 0:
        cv2.rectangle(image, (x + radius, y), (x + width - radius, y + height), color, -1)
        cv2.rectangle(image, (x, y + radius), (x + width, y + height - radius), color, -1)
        for cx, cy in (
            (x + radius, y + radius),
            (x + width - radius, y + radius),
            (x + radius, y + height - radius),
            (x + width - radius, y + height - radius),
        ):
            cv2.circle(image, (cx, cy), radius, color, -1, line_type)
        return

    cv2.line(image, (x + radius, y), (x + width - radius, y), color, thickness, line_type)
    cv2.line(
        image,
        (x + radius, y + height),
        (x + width - radius, y + height),
        color,
        thickness,
        line_type,
    )
    cv2.line(image, (x, y + radius), (x, y + height - radius), color, thickness, line_type)
    cv2.line(
        image,
        (x + width, y + radius),
        (x + width, y + height - radius),
        color,
        thickness,
        line_type,
    )
    cv2.ellipse(image, (x + radius, y + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(
        image,
        (x + width - radius, y + radius),
        (radius, radius),
        270,
        0,
        90,
        color,
        thickness,
    )
    cv2.ellipse(
        image,
        (x + width - radius, y + height - radius),
        (radius, radius),
        0,
        0,
        90,
        color,
        thickness,
    )
    cv2.ellipse(
        image,
        (x + radius, y + height - radius),
        (radius, radius),
        90,
        0,
        90,
        color,
        thickness,
    )


def draw_card(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int] = COLOR_SURFACE,
    border: tuple[int, int, int] = COLOR_BORDER,
) -> None:
    """Draw a dashboard card."""
    shadow = image.copy()
    x, y, width, height = rect
    draw_rounded_rect(shadow, (x + 4, y + 8, width, height), (14, 22, 12), radius=18)
    cv2.addWeighted(shadow, 0.22, image, 0.78, 0, image)
    draw_rounded_rect(image, rect, fill, radius=18)
    draw_rounded_rect(image, rect, border, radius=18, thickness=1)


def draw_camera_icon(image: np.ndarray, x: int, y: int) -> None:
    """Draw a compact camera/face icon."""
    draw_rounded_rect(image, (x, y, 42, 34), COLOR_SURFACE_SOFT, radius=9)
    cv2.rectangle(image, (x + 10, y - 5), (x + 25, y + 2), COLOR_SURFACE_SOFT, -1)
    cv2.circle(image, (x + 21, y + 17), 9, COLOR_ACCENT, 2, cv2.LINE_AA)
    cv2.circle(image, (x + 18, y + 15), 1, COLOR_ACCENT, -1, cv2.LINE_AA)
    cv2.circle(image, (x + 24, y + 15), 1, COLOR_ACCENT, -1, cv2.LINE_AA)
    cv2.ellipse(image, (x + 21, y + 20), (5, 3), 0, 0, 180, COLOR_ACCENT, 1, cv2.LINE_AA)


def draw_toggle_button(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    label: str,
    active: bool,
) -> None:
    """Draw a compact button whose visual state matches its behavior."""
    fill = (43, 84, 49) if active else COLOR_SURFACE_2
    border = COLOR_ACCENT_SOFT if active else COLOR_BORDER
    draw_rounded_rect(image, rect, fill, radius=10)
    draw_rounded_rect(image, rect, border, radius=10, thickness=1)
    text_width, _ = text_size(label, scale=0.38)
    draw_text(
        image,
        label,
        (rect[0] + (rect[2] - text_width) // 2, rect[1] + 21),
        scale=0.38,
        color=COLOR_TEXT if active else COLOR_MUTED,
    )


def draw_header(
    image: np.ndarray,
    is_live: bool,
    state: DashboardState,
    layout: DashboardLayout,
) -> None:
    """Draw the top application header."""
    draw_camera_icon(image, 24, 26)
    draw_text(image, APP_TITLE, (80, 47), scale=0.62, color=COLOR_TEXT, thickness=2)
    draw_text(
        image,
        "Visible-expression inference dashboard",
        (81, 68),
        scale=0.37,
        color=COLOR_MUTED,
    )

    draw_toggle_button(
        image, layout.probabilities_button, "Probabilities", state.show_probabilities
    )
    draw_toggle_button(image, layout.log_button, "Log", state.show_log)
    draw_toggle_button(
        image, layout.pause_button, "Resume" if state.paused else "Pause", not state.paused
    )
    badge_color = COLOR_ACCENT if is_live else COLOR_MUTED
    draw_rounded_rect(image, (1186, 26, 74, 32), (38, 68, 47), radius=16)
    cv2.circle(image, (1202, 42), 4, badge_color, -1, cv2.LINE_AA)
    draw_text(
        image,
        "Live" if is_live else "Paused",
        (1212, 48),
        scale=0.38,
        color=badge_color,
    )


def draw_sidebar(image: np.ndarray, layout: DashboardLayout) -> None:
    """Draw the left navigation sidebar."""
    draw_rounded_rect(image, layout.sidebar, COLOR_SURFACE_2, radius=18)
    draw_rounded_rect(image, layout.sidebar, COLOR_BORDER, radius=18, thickness=1)

    y = 126
    for item in SIDEBAR_ITEMS:
        active = item == "Dashboard"
        item_rect = (34, y - 22, 146, 40)
        if active:
            draw_rounded_rect(image, item_rect, (43, 84, 49), radius=12)
            cv2.rectangle(image, (34, y - 14), (37, y + 10), COLOR_ACCENT, -1)
        icon_color = COLOR_ACCENT if active else COLOR_BORDER
        text_color = COLOR_TEXT if active else (116, 139, 128)
        cv2.circle(image, (52, y - 2), 6, icon_color, 1, cv2.LINE_AA)
        draw_text(image, item, (70, y + 4), scale=0.43, color=text_color)
        if not active:
            draw_text(image, "-", (162, y + 3), scale=0.36, color=COLOR_BORDER)
        y += 50

    draw_text(image, "ONLY DASHBOARD IS ACTIVE", (36, 450), scale=0.30, color=COLOR_BORDER)
    cv2.line(image, (36, 620), (178, 620), COLOR_BORDER, 1, cv2.LINE_AA)
    draw_text(image, "Keyboard", (36, 650), scale=0.40, color=COLOR_TEXT, thickness=2)
    draw_text(image, "q quit  c clear", (36, 673), scale=0.35, color=COLOR_MUTED)
    draw_text(image, "d top-k  space pause", (36, 692), scale=0.33, color=COLOR_MUTED)


def paste_resized_frame(
    canvas: np.ndarray,
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
) -> tuple[float, int, int]:
    """Paste a camera frame into a fixed panel while preserving aspect ratio."""
    x, y, width, height = rect
    frame_height, frame_width = frame.shape[:2]
    scale = min(width / frame_width, height / frame_height)
    resized_width = int(frame_width * scale)
    resized_height = int(frame_height * scale)
    offset_x = x + (width - resized_width) // 2
    offset_y = y + (height - resized_height) // 2
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    canvas[offset_y : offset_y + resized_height, offset_x : offset_x + resized_width] = resized
    return scale, offset_x, offset_y


def draw_translucent_badge(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    text: str,
    *,
    text_color: tuple[int, int, int] = COLOR_ACCENT,
    scale: float = 0.46,
) -> None:
    """Draw a translucent label badge."""
    overlay = image.copy()
    draw_rounded_rect(overlay, rect, (23, 40, 29), radius=10)
    cv2.addWeighted(overlay, 0.82, image, 0.18, 0, image)
    draw_rounded_rect(image, rect, COLOR_ACCENT_SOFT, radius=10, thickness=1)
    draw_text(
        image,
        text,
        (rect[0] + 12, rect[1] + 23),
        scale=scale,
        color=text_color,
        thickness=1,
    )


def draw_video_overlay(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    label: str | None,
    confidence: float,
    top_predictions: Sequence[tuple[str, float]] = (),
) -> np.ndarray:
    """Draw the face detection overlay directly on the camera frame."""
    display_frame = frame.copy()
    if bbox is None:
        draw_translucent_badge(display_frame, (18, 18, 190, 38), "No face detected")
        return display_frame

    x, y, width, height = bbox
    left = max(0, x)
    top = max(0, y)
    right = min(display_frame.shape[1] - 1, x + width)
    bottom = min(display_frame.shape[0] - 1, y + height)
    cv2.rectangle(display_frame, (left, top), (right, bottom), COLOR_ACCENT, 2, cv2.LINE_AA)

    corner = 26
    for start, end in (
        ((left, top), (left + corner, top)),
        ((left, top), (left, top + corner)),
        ((right, top), (right - corner, top)),
        ((right, top), (right, top + corner)),
        ((left, bottom), (left + corner, bottom)),
        ((left, bottom), (left, bottom - corner)),
        ((right, bottom), (right - corner, bottom)),
        ((right, bottom), (right, bottom - corner)),
    ):
        cv2.line(display_frame, start, end, (124, 255, 176), 3, cv2.LINE_AA)

    text = f"{title_case_label(label)}  |  {confidence * 100:.1f}% confidence"
    label_width, _ = text_size(text, scale=0.46)
    badge_width = min(max(label_width + 24, 200), display_frame.shape[1] - 20)
    badge_x = min(max(left, 10), display_frame.shape[1] - badge_width - 10)
    badge_y = max(10, top - 46)
    draw_translucent_badge(display_frame, (badge_x, badge_y, badge_width, 34), text)
    if top_predictions:
        summary = "  |  ".join(
            f"{title_case_label(name)} {value * 100:.0f}%" for name, value in top_predictions
        )
        summary = truncate_text(summary, display_frame.shape[1] - 52, scale=0.38)
        summary_width, _ = text_size(summary, scale=0.38)
        draw_translucent_badge(
            display_frame,
            (18, display_frame.shape[0] - 48, summary_width + 24, 32),
            summary,
            text_color=COLOR_TEXT,
            scale=0.38,
        )
    return display_frame


def draw_webcam_panel(
    image: np.ndarray,
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    label: str | None,
    confidence: float,
    top_predictions: Sequence[tuple[str, float]],
    layout: DashboardLayout,
) -> None:
    """Draw the main webcam card."""
    card_rect = layout.camera_card
    video_rect = layout.video
    draw_card(image, card_rect)
    draw_text(image, "Live Camera", (230, 123), scale=0.50, color=COLOR_TEXT, thickness=2)
    draw_text(
        image,
        "Aspect-ratio preserved video feed",
        (735, 123),
        scale=0.34,
        color=COLOR_MUTED,
    )

    draw_rounded_rect(image, video_rect, (12, 24, 17), radius=16)
    draw_rounded_rect(image, video_rect, (56, 85, 70), radius=16, thickness=1)
    display_frame = draw_video_overlay(frame, bbox, label, confidence, top_predictions)
    paste_resized_frame(image, display_frame, video_rect)


def draw_probabilities_panel(
    image: np.ndarray,
    probabilities: np.ndarray | None,
    current_label: str | None,
    layout: DashboardLayout,
) -> None:
    """Draw the emotion probability bars."""
    card_rect = layout.probabilities
    draw_card(image, card_rect)
    draw_text(
        image,
        "Emotion Probabilities",
        (998, 124),
        scale=0.48,
        color=COLOR_TEXT,
        thickness=2,
    )

    status = "Uncertain" if current_label == "uncertain" else title_case_label(current_label)
    status_color = COLOR_MUTED if current_label == "uncertain" else COLOR_ACCENT
    draw_text(image, f"Top: {status}", (998, 147), scale=0.33, color=status_color)
    y = 174
    for label in EMOTION_DISPLAY_ORDER:
        index = next((key for key, value in INDEX_TO_LABEL.items() if value == label), None)
        probability = (
            float(probabilities[index]) if probabilities is not None and index is not None else 0.0
        )
        percentage = probability * 100.0
        active = probabilities is not None and probability == float(np.max(probabilities))
        bar_color = COLOR_ACCENT if active else COLOR_BAR_MUTED
        text_color = COLOR_TEXT if active else COLOR_MUTED
        draw_text(image, title_case_label(label), (998, y), scale=0.36, color=text_color)
        percentage_text = f"{percentage:.1f}%"
        percentage_width, _ = text_size(percentage_text, scale=0.35)
        draw_text(
            image, percentage_text, (1238 - percentage_width, y), scale=0.35, color=text_color
        )
        draw_rounded_rect(image, (998, y + 8, 240, 7), (47, 65, 48), radius=4)
        filled_width = int(240 * probability)
        if filled_width > 0:
            draw_rounded_rect(image, (998, y + 8, filled_width, 7), bar_color, radius=4)
        y += 37


def draw_system_info_panel(
    image: np.ndarray,
    *,
    model_name: str,
    fps: float,
    face_detected: bool,
    is_live: bool,
    resolution: tuple[int, int],
    device_name: str,
    detector_name: str,
    confidence_threshold: float,
    smoothing_window: int,
    camera_source: int,
    layout: DashboardLayout,
) -> None:
    """Draw the status and runtime metadata card."""
    card_rect = layout.system_info
    draw_card(image, card_rect)
    draw_text(image, "System Info", (998, 493), scale=0.48, color=COLOR_TEXT, thickness=2)

    rows = (
        ("Model", model_name),
        ("FPS", f"{fps:.1f}" if fps > 0 else "24"),
        ("Detector", detector_name.title()),
        ("Threshold", f"{confidence_threshold:.2f}"),
        ("Smoothing", f"{smoothing_window} frames"),
        ("Face Detected", "Yes" if face_detected else "No"),
        ("Camera", f"Source {camera_source}"),
        ("Status", "Live" if is_live else "Paused"),
    )
    y = 523
    for key, value in rows:
        draw_text(image, key, (998, y), scale=0.33, color=COLOR_MUTED)
        value_color = (
            COLOR_ACCENT
            if key in {"Status", "Face Detected"} and value in {"Live", "Yes"}
            else COLOR_TEXT
        )
        safe_value = truncate_text(value, 122, scale=0.33)
        value_width, _ = text_size(safe_value, scale=0.33)
        draw_text(image, safe_value, (1238 - value_width, y), scale=0.33, color=value_color)
        y += 21


def draw_log_panel(
    image: np.ndarray,
    logs: deque[tuple[str, str]],
    layout: DashboardLayout,
) -> None:
    """Draw recent event logs below the webcam."""
    card_rect = layout.log
    draw_card(image, card_rect)
    draw_text(image, "Live Log", (230, 594), scale=0.48, color=COLOR_TEXT, thickness=2)
    draw_text(image, "Latest events", (310, 594), scale=0.34, color=COLOR_MUTED)
    draw_toggle_button(image, layout.clear_log_button, "Clear", active=False)

    y = 626
    visible_logs = list(logs)[-3:]
    if not visible_logs:
        draw_text(image, "Waiting for camera events...", (230, y), scale=0.40, color=COLOR_MUTED)
        return

    for timestamp, message in visible_logs:
        draw_text(image, timestamp, (230, y), scale=0.35, color=COLOR_MUTED)
        draw_text(image, truncate_text(message, 626, scale=0.38), (302, y), scale=0.38)
        y += 23


def point_in_rect(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
    """Return whether a mouse coordinate falls inside a dashboard control."""
    left, top, width, height = rect
    return left <= x <= left + width and top <= y <= top + height


def make_dashboard_callback(
    logs: deque[tuple[str, str]],
    state: DashboardState,
    layout: DashboardLayout,
) -> Callable[..., None]:
    """Create a mouse callback for controls that are visibly rendered."""

    def callback(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if point_in_rect(x, y, layout.clear_log_button):
            logs.clear()
            add_log(logs, "Log cleared")
        elif point_in_rect(x, y, layout.probabilities_button):
            state.show_probabilities = not state.show_probabilities
        elif point_in_rect(x, y, layout.log_button):
            state.show_log = not state.show_log
        elif point_in_rect(x, y, layout.pause_button):
            state.paused = not state.paused
            add_log(logs, "Camera paused" if state.paused else "Camera resumed")

    return callback


def handle_dashboard_key(
    key: int,
    state: DashboardState,
    logs: deque[tuple[str, str]],
) -> bool:
    """Apply a dashboard keyboard action and return True when quitting."""
    if key == ord("q"):
        return True
    if key == ord("c"):
        logs.clear()
        add_log(logs, "Log cleared")
    elif key == ord("d"):
        state.show_top_k = not state.show_top_k
        add_log(logs, f"Top-3 overlay {'shown' if state.show_top_k else 'hidden'}")
    elif key == ord("p"):
        state.show_probabilities = not state.show_probabilities
    elif key == ord("l"):
        state.show_log = not state.show_log
    elif key == ord(" "):
        state.paused = not state.paused
        add_log(logs, "Camera paused" if state.paused else "Camera resumed")
    return False


def render_dashboard(
    frame: np.ndarray,
    *,
    bbox: tuple[int, int, int, int] | None,
    label: str | None,
    confidence: float,
    probabilities: np.ndarray | None,
    fps: float,
    model_name: str,
    device_name: str,
    logs: deque[tuple[str, str]],
    is_live: bool,
    detector_name: str,
    confidence_threshold: float,
    smoothing_window: int,
    camera_source: int,
    state: DashboardState,
    layout: DashboardLayout,
) -> np.ndarray:
    """Compose the full OpenCV dashboard."""
    width, height = DASHBOARD_SIZE
    canvas = np.full((height, width, 3), COLOR_BG, dtype=np.uint8)
    resolution = (frame.shape[1], frame.shape[0])

    draw_header(canvas, is_live=is_live, state=state, layout=layout)
    draw_sidebar(canvas, layout)
    top_predictions: list[tuple[str, float]] = []
    if state.show_top_k and probabilities is not None:
        indices = np.argsort(probabilities)[::-1][:3]
        top_predictions = [(LABELS[int(index)], float(probabilities[index])) for index in indices]
    draw_webcam_panel(canvas, frame, bbox, label, confidence, top_predictions, layout)
    if state.show_probabilities:
        draw_probabilities_panel(canvas, probabilities, label, layout)
    else:
        draw_card(canvas, layout.probabilities, fill=COLOR_SURFACE_2)
        draw_text(canvas, "Probabilities hidden", (998, 124), scale=0.44, color=COLOR_MUTED)
        draw_text(canvas, "Press P to show", (998, 151), scale=0.35, color=COLOR_BORDER)
    draw_system_info_panel(
        canvas,
        model_name=model_name,
        fps=fps,
        face_detected=bbox is not None,
        is_live=is_live,
        resolution=resolution,
        device_name=device_name,
        detector_name=detector_name,
        confidence_threshold=confidence_threshold,
        smoothing_window=smoothing_window,
        camera_source=camera_source,
        layout=layout,
    )
    if state.show_log:
        draw_log_panel(canvas, logs, layout)
    return canvas


@torch.no_grad()
def predict_probabilities(
    model: torch.nn.Module,
    face_image: np.ndarray,
    image_size: int,
    grayscale: bool,
    device: torch.device,
) -> np.ndarray:
    """Run model inference and return class probabilities."""
    tensor = preprocess_face(face_image, image_size=image_size, grayscale=grayscale).to(device)
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1).squeeze(0)
    return probabilities.detach().cpu().numpy()


def open_camera(source: int) -> cv2.VideoCapture:
    """Open a webcam source using plain OpenCV logic and read one warm-up frame."""
    capture = cv2.VideoCapture(source)
    is_opened = capture.isOpened()
    read_ok = False
    frame = None
    if is_opened:
        read_ok, frame = capture.read()

    print(f"camera source: {source}")
    print(f"cap.isOpened(): {is_opened}")
    print(f"first frame read: {read_ok}")
    if frame is not None:
        print(f"frame shape: {frame.shape}")

    if not is_opened or not read_ok:
        capture.release()
        raise RuntimeError(f"Could not open camera source {source}.")
    return capture


def list_cameras(max_source: int = 4) -> None:
    """Print camera availability diagnostics for source indices 0 through max_source."""
    for source in range(max_source + 1):
        capture = cv2.VideoCapture(source)
        is_opened = capture.isOpened()
        read_ok = False
        frame = None
        if is_opened:
            read_ok, frame = capture.read()
        frame_shape = getattr(frame, "shape", None)
        print(
            f"source={source}, isOpened={is_opened}, "
            f"first_read={read_ok}, frame_shape={frame_shape}"
        )
        capture.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--source", type=int, default=0, help="OpenCV webcam source index.")
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Check camera sources 0-4 and exit.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--padding", type=float, default=0.15)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.50,
        help="Show uncertain when the highest smoothed probability is below this value.",
    )
    parser.add_argument(
        "--face-detector",
        choices=["mediapipe", "haar"],
        default="mediapipe",
        help="Face detector backend. MediaPipe is recommended for webcam images.",
    )
    parser.add_argument("--detector-confidence", type=float, default=0.5)
    parser.add_argument(
        "--debug-crop-dir",
        type=Path,
        default=None,
        help="Save periodic raw face crops here to inspect model input.",
    )
    parser.add_argument("--debug-crop-interval", type=int, default=30)
    args = parser.parse_args()

    if not 0.0 <= args.confidence_threshold <= 1.0:
        parser.error("--confidence-threshold must be between 0 and 1")
    if args.debug_crop_interval <= 0:
        parser.error("--debug-crop-interval must be positive")

    if args.list_cameras:
        list_cameras(max_source=4)
        return 0

    device = resolve_device(args.device)
    try:
        checkpoint = load_checkpoint(args.checkpoint, device)
        verify_mobilenetv3_checkpoint(checkpoint)
        model, checkpoint = build_model_from_checkpoint(args.checkpoint, device)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Cannot start webcam inference: {error}", file=sys.stderr)
        return 1

    input_settings = infer_input_settings(checkpoint["config"])
    image_size = int(input_settings["image_size"])
    grayscale = bool(input_settings["grayscale"])
    smoother = ProbabilitySmoother(window_size=args.smoothing_window)

    try:
        capture = open_camera(args.source)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1

    try:
        face_detector = build_face_detector(
            args.face_detector, min_detection_confidence=args.detector_confidence
        )
    except (RuntimeError, ValueError) as error:
        print(f"Cannot initialize face detector: {error}", file=sys.stderr)
        capture.release()
        return 1
    if args.debug_crop_dir is not None:
        args.debug_crop_dir.mkdir(parents=True, exist_ok=True)

    previous_time = time.perf_counter()
    window_name = APP_TITLE
    model_name = str(checkpoint["config"].get("model", {}).get("name", "CNN")).replace("_", " ")
    model_name = model_name.upper() if model_name.lower() == "cnn" else title_case_label(model_name)
    device_name = "Webcam"
    logs: deque[tuple[str, str]] = deque(maxlen=8)
    state = DashboardState()
    layout = DashboardLayout()
    add_log(logs, "Camera started")
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, make_dashboard_callback(logs, state, layout))
    print("Controls: q quit, c clear log, d top-3, p probabilities, l log, space pause.")

    try:
        frame_count = 0
        last_prediction: str | None = None
        last_face_detected: bool | None = None
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        bbox: tuple[int, int, int, int] | None = None
        probabilities: np.ndarray | None = None
        label: str | None = None
        confidence = 0.0
        while True:
            if state.paused:
                dashboard = render_dashboard(
                    frame,
                    bbox=bbox,
                    label=label,
                    confidence=confidence,
                    probabilities=probabilities,
                    fps=0.0,
                    model_name=model_name,
                    device_name=device_name,
                    logs=logs,
                    is_live=False,
                    detector_name=args.face_detector,
                    confidence_threshold=args.confidence_threshold,
                    smoothing_window=args.smoothing_window,
                    camera_source=args.source,
                    state=state,
                    layout=layout,
                )
                cv2.imshow(window_name, dashboard)
                if handle_dashboard_key(cv2.waitKey(30) & 0xFF, state, logs):
                    break
                continue

            ok, frame = capture.read()
            if not ok or frame is None:
                print(
                    "Could not read from the camera. Check camera permissions or source.",
                    file=sys.stderr,
                )
                return 1

            now = time.perf_counter()
            fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now

            faces = face_detector.detect(frame)
            bbox = largest_face_bbox(np.asarray(faces, dtype=np.int32))
            probabilities: np.ndarray | None = None
            label: str | None = None
            confidence = 0.0

            face_detected = bbox is not None
            if face_detected != last_face_detected:
                add_log(logs, "Face detected" if face_detected else "No face detected")
                last_face_detected = face_detected

            if bbox is None:
                smoother.reset()
            else:
                try:
                    face_crop = crop_bbox(frame, bbox, padding=args.padding)
                    if (
                        args.debug_crop_dir is not None
                        and frame_count % args.debug_crop_interval == 0
                    ):
                        crop_path = args.debug_crop_dir / f"face_{frame_count:07d}.jpg"
                        cv2.imwrite(str(crop_path), face_crop)
                    raw_probabilities = predict_probabilities(
                        model,
                        face_crop,
                        image_size=image_size,
                        grayscale=grayscale,
                        device=device,
                    )
                    smoothed = smoother.update(raw_probabilities)
                    probabilities = smoothed
                    label, confidence = select_label(
                        smoothed,
                        LABELS,
                        args.confidence_threshold,
                    )
                    prediction_text = (
                        f"Prediction updated: {title_case_label(label)} ({confidence * 100:.1f}%)"
                    )
                    if prediction_text != last_prediction:
                        add_log(logs, prediction_text)
                        last_prediction = prediction_text
                except ValueError as error:
                    smoother.reset()
                    add_log(logs, f"Face crop error: {error}")

            frame_count += 1
            if frame_count % 30 == 0:
                add_log(logs, "Frame processed")

            dashboard = render_dashboard(
                frame,
                bbox=bbox,
                label=label,
                confidence=confidence,
                probabilities=probabilities,
                fps=fps,
                model_name=model_name,
                device_name=device_name,
                logs=logs,
                is_live=True,
                detector_name=args.face_detector,
                confidence_threshold=args.confidence_threshold,
                smoothing_window=args.smoothing_window,
                camera_source=args.source,
                state=state,
                layout=layout,
            )
            cv2.imshow(window_name, dashboard)

            key = cv2.waitKey(1) & 0xFF
            if handle_dashboard_key(key, state, logs):
                break
    except KeyboardInterrupt:
        print("Interrupted. Exiting.")
    finally:
        face_detector.close()
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
