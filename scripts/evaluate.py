"""Evaluate a saved facial-expression classifier checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from facial_expression_classifier.checkpoint import build_model_from_checkpoint  # noqa: E402
from facial_expression_classifier.data.dataset import FacialExpressionDataset  # noqa: E402
from facial_expression_classifier.data.transforms import (  # noqa: E402
    build_eval_transform,
    infer_input_settings,
)
from facial_expression_classifier.evaluation import (  # noqa: E402
    compute_classification_metrics,
    save_evaluation_outputs,
)
from facial_expression_classifier.labels import LABELS  # noqa: E402
from facial_expression_classifier.models.factory import count_parameters  # noqa: E402


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    predictions: list[int] = []
    targets: list[int] = []
    for images, labels in tqdm(dataloader, desc="evaluate", leave=False):
        images = images.to(device)
        logits = model(images)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())
    return targets, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, checkpoint = build_model_from_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    input_settings = infer_input_settings(config)

    transform = build_eval_transform(
        image_size=int(input_settings["image_size"]),
        grayscale=bool(input_settings["grayscale"]),
    )
    dataset = FacialExpressionDataset(args.dataset_root, transform=transform)
    if dataset.labels != LABELS:
        raise ValueError(f"Evaluation label order must be {LABELS}, found {dataset.labels}.")
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    targets, predictions = collect_predictions(model, dataloader, device)
    metrics = compute_classification_metrics(targets, predictions)
    per_class_f1 = {
        label: class_metrics["f1-score"] for label, class_metrics in metrics["per_class"].items()
    }
    metrics["model"] = {
        "name": config["model"]["name"],
        "input_size": int(input_settings["image_size"]),
        "grayscale": bool(input_settings["grayscale"]),
        "parameter_count": count_parameters(model),
    }
    metrics["summary"] = {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class_f1": per_class_f1,
    }
    save_evaluation_outputs(metrics, args.output_dir)

    print(f"accuracy={metrics['accuracy']:.4f}")
    print(f"macro_f1={metrics['macro_f1']:.4f}")
    for label in LABELS:
        row = metrics["per_class"][label]
        print(
            f"{label}: precision={row['precision']:.4f} recall={row['recall']:.4f} "
            f"f1={row['f1-score']:.4f} support={int(row['support'])}"
        )
    print(f"Saved evaluation outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
