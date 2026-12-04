"""Fine-tune pretrained YOLOv8n on Dataset/yolo (images only)."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n on the custom person dataset.")
    parser.add_argument("--data", type=Path, default=ROOT / "configs" / "data.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="Auto-select CUDA only when it is available; otherwise CPU")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--export", type=Path, default=None, help="Optional new path to copy best.pt")
    args = parser.parse_args()
    if not args.data.exists():
        raise FileNotFoundError("Run prepare_person_dataset.py first.")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {args.weights}")
    if args.export is not None and args.export.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {args.export}")

    if args.device is None:
        device: str | int = 0 if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if str(device).lower() != "cpu" and not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {device!r} was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build in this virtual environment or use --device cpu."
            )

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        pretrained=True,
        single_cls=True,
        project=str(ROOT / "runs" / "person_detection"),
        name="fine_tuned_yolov8",
        exist_ok=False,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training finished but {best} was not written")
    if args.export is not None:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, args.export)
        print(f"copied {best} -> {args.export}")
    print(f"best={best}")
    print(f"last={Path(results.save_dir) / 'weights' / 'last.pt'}")
    print(f"device={device}")


if __name__ == "__main__":
    main()
