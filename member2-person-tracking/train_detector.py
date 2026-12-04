"""Fine-tune YOLOv8 person detection for crowded retail tracking.

For higher recall on small/occluded shoppers, point ``--data`` at a YOLO yaml
built from CrowdHuman, MOT20 pedestrians (class 0), or extra labelled CCTV
frames, and keep mosaic/mixup/multi-scale on. Crowd-oriented example::

    python train_detector.py --data configs/data.yaml --imgsz 640 --epochs 100 --batch 8
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "configs" / "data.yaml"
DEFAULT_WEIGHTS = ROOT / "models" / "yolov8n.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the YOLOv8 person detector for Component 2 tracking.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="Auto-select CUDA only when it is available; otherwise CPU")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Optional new path to copy best.pt; existing files are not overwritten",
    )
    args = parser.parse_args()
    if not args.data.exists():
        raise FileNotFoundError("Run prepare_person_dataset.py before training.")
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
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        project=str(ROOT / "runs" / "detect"),
        name="person_bytetrack",
        exist_ok=False,
        patience=args.patience,
        workers=args.workers,
        pretrained=True,
        single_cls=True,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,
        multi_scale=0.5,
        close_mosaic=10,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        plots=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished but {best} was not written")
    if args.export is not None:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, args.export)
        print(f"copied {best} -> {args.export}")
    print(f"device={device}")
    print(f"best={best}")
    print(f"last={Path(results.save_dir) / 'weights' / 'last.pt'}")


if __name__ == "__main__":
    main()
