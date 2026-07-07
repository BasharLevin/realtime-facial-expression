"""Folder-based facial-expression dataset interface."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset, random_split

from facial_expression_classifier.labels import LABEL_TO_INDEX, LABELS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FacialExpressionDataset(Dataset[tuple[Tensor, int]]):
    """Load facial-expression images from a class-per-folder directory.

    Expected layout:
        root/
            angry/*.png
            disgust/*.png
            fear/*.png
            happy/*.png
            sad/*.png
            surprise/*.png
            neutral/*.png
    """

    def __init__(
        self,
        root: str | Path,
        transform: Callable[[Image.Image], Tensor] | None = None,
        labels: tuple[str, ...] = LABELS,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.labels = labels
        self.samples = self._discover_samples()

        if not self.samples:
            msg = f"No images found under {self.root}. Expected class folders: {', '.join(labels)}"
            raise ValueError(msg)

    def _discover_samples(self) -> list[tuple[Path, int]]:
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        samples: list[tuple[Path, int]] = []
        for label in self.labels:
            class_dir = self.root / label
            if not class_dir.exists():
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append((path, LABEL_TO_INDEX[label]))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            msg = "A transform is required to convert PIL images into tensors."
            raise RuntimeError(msg)
        return image_tensor, label


def split_dataset(
    dataset: Dataset[tuple[Tensor, int]],
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[Dataset[tuple[Tensor, int]], Dataset[tuple[Tensor, int]]]:
    """Create deterministic train/validation subsets."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")

    validation_size = max(1, int(len(dataset) * validation_fraction))
    train_size = len(dataset) - validation_size
    if train_size <= 0:
        raise ValueError("Dataset is too small to create a non-empty train split.")

    import torch

    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_size, validation_size], generator=generator)
