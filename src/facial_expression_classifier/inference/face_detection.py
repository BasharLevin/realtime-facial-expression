"""Interchangeable face detectors for webcam inference."""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

BoundingBox = tuple[int, int, int, int]


class FaceDetector(Protocol):
    """Common detector interface returning ``(x, y, width, height)`` boxes."""

    def detect(self, frame: np.ndarray) -> list[BoundingBox]: ...

    def close(self) -> None: ...


class HaarFaceDetector:
    """OpenCV Haar-cascade detector retained as a dependency-free fallback."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(cascade_path)
        if self._detector.empty():
            raise RuntimeError(f"Cannot load Haar cascade: {cascade_path}")

    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(
            grayscale, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return [tuple(int(value) for value in face) for face in faces]

    def close(self) -> None:
        """Haar detector owns no external resources."""


class MediaPipeFaceDetector:
    """MediaPipe face detector with boxes clipped to the input frame."""

    def __init__(self, min_detection_confidence: float = 0.5) -> None:
        try:
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError(
                "MediaPipe is not installed. Run `pip install mediapipe` or use "
                "`--face-detector haar`."
            ) from error
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence,
        )

    def detect(self, frame: np.ndarray) -> list[BoundingBox]:
        height, width = frame.shape[:2]
        results = self._detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes: list[BoundingBox] = []
        for detection in results.detections or ():
            relative = detection.location_data.relative_bounding_box
            left = max(0, int(relative.xmin * width))
            top = max(0, int(relative.ymin * height))
            right = min(width, int((relative.xmin + relative.width) * width))
            bottom = min(height, int((relative.ymin + relative.height) * height))
            if right > left and bottom > top:
                boxes.append((left, top, right - left, bottom - top))
        return boxes

    def close(self) -> None:
        self._detector.close()


def build_face_detector(
    name: str,
    min_detection_confidence: float = 0.5,
) -> FaceDetector:
    """Build a face detector by command-line name."""
    if name == "haar":
        return HaarFaceDetector()
    if name == "mediapipe":
        return MediaPipeFaceDetector(min_detection_confidence=min_detection_confidence)
    raise ValueError(f"Unsupported face detector: {name}")
