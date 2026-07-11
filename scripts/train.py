"""Train a visible facial-expression classifier."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from facial_expression_classifier.data.dataset import (  # noqa: E402
    FacialExpressionDataset,
    split_dataset,
)
from facial_expression_classifier.data.transforms import (  # noqa: E402
    build_transforms_from_config,
    infer_input_settings,
)
from facial_expression_classifier.evaluation import (  # noqa: E402
    compute_classification_metrics,
    save_training_curves,
)
from facial_expression_classifier.labels import LABELS  # noqa: E402
from facial_expression_classifier.models.factory import (  # noqa: E402
    build_model,
    count_parameters,
    count_trainable_parameters,
)
from facial_expression_classifier.models.mobilenetv3 import (  # noqa: E402
    freeze_mobilenetv3_backbone,
    unfreeze_mobilenetv3_last_blocks,
)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    predictions: list[int] = []
    targets: list[int] = []

    for images, labels in tqdm(dataloader, desc="train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    return total_loss / len(dataloader.dataset), accuracy_score(targets, predictions)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    predictions: list[int] = []
    targets: list[int] = []

    for images, labels in tqdm(dataloader, desc="valid", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    metrics = compute_classification_metrics(targets, predictions)
    return total_loss / len(dataloader.dataset), metrics


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: dict[str, Any],
    epoch: int,
    validation_accuracy: float,
    validation_macro_f1: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "validation_accuracy": validation_accuracy,
            "validation_macro_f1": validation_macro_f1,
            "labels": LABELS,
        },
        path,
    )


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Build AdamW over currently trainable parameters."""
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    return torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )


def compute_class_weights(
    dataset: FacialExpressionDataset,
    indices: list[int],
    num_classes: int,
) -> torch.Tensor:
    """Return inverse-frequency weights normalized to mean one."""
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for index in indices:
        counts[dataset.samples[index][1]] += 1
    if torch.any(counts == 0):
        missing = [LABELS[index] for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"Training split has no samples for classes: {missing}")
    weights = counts.sum() / (num_classes * counts)
    return weights / weights.mean()


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
) -> torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    """Build an optional learning-rate scheduler."""
    normalized_name = scheduler_name.lower()
    if normalized_name in {"none", ""}:
        return None
    if normalized_name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def current_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Return the first optimizer param-group learning rate."""
    return float(optimizer.param_groups[0]["lr"])


def configure_trainable_layers(
    model: nn.Module,
    model_name: str,
    epoch: int,
    training_cfg: dict[str, Any],
) -> bool:
    """Configure staged MobileNetV3 freezing. Returns True when trainability changed."""
    normalized_name = model_name.lower().replace("-", "_")
    if normalized_name not in {"mobilenetv3_small", "mobilenet_v3_small", "mobilenetv3"}:
        return False

    freeze_epochs = int(training_cfg.get("freeze_backbone_epochs", 0))
    if epoch == 1 and freeze_epochs > 0:
        freeze_mobilenetv3_backbone(model)
        return True

    if epoch == freeze_epochs + 1 and freeze_epochs > 0:
        unfreeze_mobilenetv3_last_blocks(
            model,
            last_blocks=int(training_cfg.get("unfreeze_last_blocks", 3)),
        )
        return True

    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lightweight_cnn.yaml"))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.dataset_root is not None:
        config["dataset"]["root"] = str(args.dataset_root)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    set_seed(int(config["training"]["seed"]))

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    dataset_cfg = config["dataset"]
    training_cfg = config["training"]
    model_cfg = config["model"]

    train_transform, eval_transform = build_transforms_from_config(config)
    input_settings = infer_input_settings(config)

    train_base_dataset = FacialExpressionDataset(dataset_cfg["root"], transform=train_transform)
    eval_base_dataset = FacialExpressionDataset(dataset_cfg["root"], transform=eval_transform)
    train_subset, validation_subset = split_dataset(
        train_base_dataset,
        validation_fraction=float(dataset_cfg["validation_fraction"]),
        seed=int(training_cfg["seed"]),
    )
    train_dataset = train_subset
    validation_dataset = Subset(eval_base_dataset, validation_subset.indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(dataset_cfg["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(dataset_cfg["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    input_channels = 1 if bool(input_settings["grayscale"]) else 3
    model = build_model(
        model_name=str(model_cfg["name"]),
        num_classes=len(LABELS),
        input_channels=input_channels,
        dropout=float(model_cfg["dropout"]),
        pretrained=bool(model_cfg.get("pretrained", False)),
    ).to(device)

    if bool(training_cfg.get("class_balanced_loss", True)):
        class_weights = compute_class_weights(
            train_base_dataset,
            list(train_subset.indices),
            len(LABELS),
        ).to(device)
        print(
            "class_weights="
            + json.dumps(
                {label: round(float(weight), 4) for label, weight in zip(LABELS, class_weights)}
            )
        )
    else:
        class_weights = None
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = build_optimizer(
        model,
        learning_rate=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    scheduler = build_scheduler(optimizer, str(training_cfg.get("scheduler", "none")))

    best_macro_f1 = 0.0
    checkpoint_dir = Path(training_cfg["checkpoint_dir"])
    metrics_path = checkpoint_dir / "training_metrics.json"
    history: list[dict[str, float | int]] = []

    print(
        f"Training on {device} with {len(train_dataset)} train "
        f"and {len(validation_dataset)} valid images."
    )
    for epoch in range(1, int(training_cfg["epochs"]) + 1):
        trainability_changed = configure_trainable_layers(
            model,
            model_name=str(model_cfg["name"]),
            epoch=epoch,
            training_cfg=training_cfg,
        )
        if trainability_changed:
            learning_rate = float(
                training_cfg["learning_rate"]
                if epoch <= int(training_cfg.get("freeze_backbone_epochs", 0))
                else training_cfg.get("fine_tune_learning_rate", training_cfg["learning_rate"])
            )
            optimizer = build_optimizer(
                model,
                learning_rate=learning_rate,
                weight_decay=float(training_cfg["weight_decay"]),
            )
            scheduler = build_scheduler(optimizer, str(training_cfg.get("scheduler", "none")))
            print(
                f"epoch={epoch} trainable_parameters="
                f"{count_trainable_parameters(model)}/{count_parameters(model)}"
            )

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        validation_loss, validation_metrics = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )
        validation_accuracy = float(validation_metrics["accuracy"])
        validation_macro_f1 = float(validation_metrics["macro_f1"])
        learning_rate = current_learning_rate(optimizer)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "validation_macro_f1": validation_macro_f1,
                "learning_rate": learning_rate,
            }
        )
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"valid_loss={validation_loss:.4f} valid_acc={validation_accuracy:.4f} "
            f"valid_macro_f1={validation_macro_f1:.4f} lr={learning_rate:.6f}"
        )
        print(json.dumps(validation_metrics["per_class"], indent=2))

        save_checkpoint(
            checkpoint_dir / "latest.pt",
            model,
            config,
            epoch,
            validation_accuracy,
            validation_macro_f1,
        )
        if validation_macro_f1 >= best_macro_f1:
            best_macro_f1 = validation_macro_f1
            save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                config,
                epoch,
                validation_accuracy,
                validation_macro_f1,
            )

        if scheduler is not None:
            scheduler.step(validation_macro_f1)

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_training_curves(history, checkpoint_dir)

    print(f"Best validation macro F1: {best_macro_f1:.4f}")
    print(f"Saved checkpoints to: {checkpoint_dir}")


if __name__ == "__main__":
    main()
