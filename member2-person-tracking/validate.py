"""Validate the fine-tuned person detector on the held-out test split."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "person_detection" / "fine_tuned_yolov8" / "weights" / "best.pt"
DATA = ROOT / "configs" / "data.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a detector on an independent YOLO test split.")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset config not found: {args.data}")
    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not config.get("test"):
        raise ValueError(
            f"{args.data} does not define a separate test split; refusing to report validation as test."
        )

    model = YOLO(str(args.weights))
    metrics = model.val(data=str(args.data), split="test", imgsz=args.imgsz)
    print(f"weights={args.weights}")
    print("split=test")
    print(metrics)


if __name__ == "__main__":
    main()
