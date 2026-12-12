"""Stage 1: fine-tune YOLO26n on CrowdHuman (person only) -> outputs/yolotunev1/weights/{best,last}.pt

Run from the member2-person-tracking folder with the project .venv:
    .venv\\Scripts\\python.exe scripts\\train_yolotunev1.py            # real run
    .venv\\Scripts\\python.exe scripts\\train_yolotunev1.py --smoke    # 1 epoch on ~3% of train, scratch output
    .venv\\Scripts\\python.exe scripts\\train_yolotunev1.py --resume   # continue an interrupted run

Only the train and val splits are used. The test split is never referenced here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ultralytics_settings import configure_ultralytics_settings  # noqa: E402

configure_ultralytics_settings()
# Windows commit-memory limit: pinned-memory shared mappings fail (WinError 1455) with several workers.
os.environ.setdefault("PIN_MEMORY", "False")
os.chdir(ROOT)

DATA = "C:/Dataset/CrowdHuman/yolo640/data.yaml"  # train/val only, long edge capped at 640 (see scripts/make_crowdhuman_640.py)
START = "models/yolo26n.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA not available: refusing to train on CPU"
    logs = ROOT / "outputs" / "yolotunev1" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        (logs / "train.pid").write_text(str(os.getpid()), encoding="utf-8")

    if args.resume:
        model = YOLO(str(ROOT / "outputs/yolotunev1/weights/last.pt"))
        model.train(resume=True)
        return

    cfg = dict(
        data=DATA,
        epochs=1 if args.smoke else args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        seed=0,
        deterministic=True,
        optimizer="auto",
        patience=20,
        cache=False,
        amp=True,
        plots=True,
        save=True,
        save_period=-1,
        close_mosaic=10,
        pretrained=True,
        project=str(ROOT / "outputs" / "_smoke_yolotunev1") if args.smoke else str(ROOT / "outputs"),
        name="smoke" if args.smoke else "yolotunev1",
        exist_ok=True,
        verbose=True,
    )
    if args.smoke:
        cfg["fraction"] = 0.03
    (logs / ("smoke_config.json" if args.smoke else "train_config.json")).write_text(
        json.dumps({**cfg, "start_weights": START, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2),
        encoding="utf-8",
    )
    model = YOLO(START)
    model.train(**cfg)


if __name__ == "__main__":
    main()
