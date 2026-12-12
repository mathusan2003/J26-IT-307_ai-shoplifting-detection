"""Stage 2: fine-tune yolotunev1 on CrowdHuman + user-attested project images -> outputs/combinefinev1/weights.

Starts from outputs/yolotunev1/weights/best.pt (NOT from the original pretrained yolo26n.pt).
Differences from Stage 1 (documented): lower learning rate (fine-tuning, not first training), fewer epochs,
shorter mosaic-off tail. Test lists are never referenced here.

    .venv\\Scripts\\python.exe scripts\\train_combinefinev1.py            # real run
    .venv\\Scripts\\python.exe scripts\\train_combinefinev1.py --resume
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
os.environ.setdefault("PIN_MEMORY", "False")  # Windows commit-memory limit (WinError 1455)
os.chdir(ROOT)

DATA = "C:/Dataset/Combined/combinefinev1/data.yaml"
START = ROOT / "outputs" / "yolotunev1" / "weights" / "best.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA not available: refusing to train on CPU"
    logs = ROOT / "outputs" / "combinefinev1" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "train.pid").write_text(str(os.getpid()), encoding="utf-8")

    if args.resume:
        YOLO(str(ROOT / "outputs/combinefinev1/weights/last.pt")).train(resume=True)
        return
    assert START.is_file(), f"Stage 1 checkpoint missing: {START}"
    cfg = dict(
        data=DATA, epochs=args.epochs, imgsz=640, batch=args.batch, device=0, workers=args.workers,
        seed=0, deterministic=True, optimizer="AdamW", lr0=0.0005, lrf=0.1, warmup_epochs=1, patience=8,
        cache=False, amp=True, plots=True, save=True, close_mosaic=3, pretrained=True,
        project=str(ROOT / "outputs"), name="combinefinev1", exist_ok=True, verbose=True,
    )
    (logs / "train_config.json").write_text(
        json.dumps({**cfg, "start_weights": str(START), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2),
        encoding="utf-8",
    )
    YOLO(str(START)).train(**cfg)


if __name__ == "__main__":
    main()
