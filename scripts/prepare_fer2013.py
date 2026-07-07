"""Prepare FER2013 data into the class-folder layout used by this project."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from facial_expression_classifier.labels import LABELS  # noqa: E402

FER2013_INDEX_TO_LABEL = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}

FER2013_USAGE_TO_SPLIT = {
    "Training": "train",
    "PublicTest": "valid",
    "PrivateTest": "test",
}


def prepare_from_csv(csv_path: Path, output_dir: Path, split: str) -> int:
    """Convert FER2013 CSV rows into PNG files under class folders."""
    if split != "auto":
        for label in LABELS:
            (output_dir / split / label).mkdir(parents=True, exist_ok=True)

    count = 0
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"emotion", "pixels"}
        if not required_columns.issubset(reader.fieldnames or set()):
            raise ValueError("CSV must contain FER2013 columns: emotion, pixels")

        for row_index, row in enumerate(tqdm(reader, desc=f"csv->{split}"), start=1):
            label = FER2013_INDEX_TO_LABEL[int(row["emotion"])]
            row_split = split
            if split == "auto":
                usage = row.get("Usage", "Training")
                row_split = FER2013_USAGE_TO_SPLIT.get(usage, "train")

            pixels = np.fromstring(row["pixels"], dtype=np.uint8, sep=" ")
            if pixels.size != 48 * 48:
                raise ValueError(f"Row {row_index} has {pixels.size} pixels, expected 2304.")

            output_root = output_dir / row_split / label
            output_root.mkdir(parents=True, exist_ok=True)
            image = Image.fromarray(pixels.reshape(48, 48))
            image.save(output_root / f"{row_index:07d}.png")
            count += 1
    return count


def prepare_from_image_folders(input_dir: Path, output_dir: Path, split: str) -> int:
    """Copy an existing FER2013 image-folder export into canonical label folders."""
    output_root = output_dir / split
    count = 0
    for label in LABELS:
        source_dir = input_dir / label
        target_dir = output_root / label
        target_dir.mkdir(parents=True, exist_ok=True)
        if not source_dir.exists():
            continue

        for source_path in tqdm(sorted(source_dir.rglob("*")), desc=f"{split}/{label}"):
            if not source_path.is_file():
                continue
            suffix = source_path.suffix.lower()
            if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            target_path = target_dir / f"{count:07d}{suffix}"
            shutil.copy2(source_path, target_path)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="FER2013 CSV or image-folder path.",
    )
    parser.add_argument("--output", type=Path, default=Path("data/fer2013_prepared"))
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "valid", "test", "auto"],
        help="Output split. Use auto with FER2013 CSV files that include Usage.",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "csv", "folders"],
        default="auto",
        help="Input format. Auto treats .csv as CSV and directories as image folders.",
    )
    args = parser.parse_args()

    input_path = args.input
    if args.format == "auto":
        input_format = "csv" if input_path.suffix.lower() == ".csv" else "folders"
    else:
        input_format = args.format

    if input_format == "csv":
        count = prepare_from_csv(input_path, args.output, args.split)
    else:
        if args.split == "auto":
            raise ValueError("--split auto is only supported for CSV input.")
        count = prepare_from_image_folders(input_path, args.output, args.split)

    print(f"Prepared {count} images in {args.output / args.split}")


if __name__ == "__main__":
    main()
