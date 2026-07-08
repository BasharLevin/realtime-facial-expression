"""Run real-time visible-expression inference from a webcam."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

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
from facial_expression_classifier.inference.preprocessing import (  # noqa: E402
    crop_bbox,
    preprocess_face,
)
from facial_expression_classifier.inference.smoothing import ProbabilitySmoother  # noqa: E402
from facial_expression_classifier.labels import INDEX_TO_LABEL  # noqa: E402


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


def draw_label(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    confidence: float,
) -> None:
    """Draw bounding box and visible-expression label."""
    x, y, width, height = bbox
    left = max(0, x)
    top = max(0, y)
    right = min(frame.shape[1] - 1, x + width)
    bottom = min(frame.shape[0] - 1, y + height)

    cv2.rectangle(frame, (left, top), (right, bottom), (30, 180, 90), 2)
    text = f"visible expression: {label} ({confidence:.2f})"
    text_y = max(24, top - 10)
    cv2.putText(
        frame,
        text,
        (left, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (30, 180, 90),
        2,
        cv2.LINE_AA,
    )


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
    parser.add_argument("--smoothing-window", type=int, default=10)
    args = parser.parse_args()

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

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(str(cascade_path))
    if face_detector.empty():
        print(f"Cannot load Haar cascade: {cascade_path}", file=sys.stderr)
        capture.release()
        return 1

    previous_time = time.perf_counter()
    window_name = "Visible Expression Classifier"
    print("Press q to quit.")

    try:
        while True:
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

            grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(
                grayscale_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )
            bbox = largest_face_bbox(faces)

            if bbox is None:
                smoother.reset()
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 180, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                try:
                    face_crop = crop_bbox(frame, bbox, padding=args.padding)
                    probabilities = predict_probabilities(
                        model,
                        face_crop,
                        image_size=image_size,
                        grayscale=grayscale,
                        device=device,
                    )
                    smoothed = smoother.update(probabilities)
                    label_index = int(np.argmax(smoothed))
                    label = INDEX_TO_LABEL[label_index]
                    confidence = float(smoothed[label_index])
                    draw_label(frame, bbox, label, confidence)
                except ValueError as error:
                    smoother.reset()
                    cv2.putText(
                        frame,
                        f"Face crop error: {error}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 180, 255),
                        2,
                        cv2.LINE_AA,
                    )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    except KeyboardInterrupt:
        print("Interrupted. Exiting.")
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
