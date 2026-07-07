"""Compare baseline CNN and MobileNetV3 evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def format_row(name: str, metrics: dict[str, Any]) -> str:
    model = metrics.get("model", {})
    return (
        f"| {name} | {model.get('name', 'unknown')} | "
        f"{model.get('input_size', 'unknown')} | "
        f"{model.get('parameter_count', 'unknown')} | "
        f"{metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--mobilenet", type=Path, required=True)
    args = parser.parse_args()

    baseline_metrics = load_metrics(args.baseline)
    mobilenet_metrics = load_metrics(args.mobilenet)

    print("| Run | Model | Input size | Parameters | Accuracy | Macro F1 |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    print(format_row("Baseline", baseline_metrics))
    print(format_row("MobileNetV3", mobilenet_metrics))


if __name__ == "__main__":
    main()
