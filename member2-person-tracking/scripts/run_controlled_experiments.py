"""Run ONE prepared fine-tuning experiment from configs/experiments/<name>.json.

NOT executed in the preparation phase. Training only starts when this is run with --approved, which you
should pass only after approving the plan in outputs/project_test_v2/experiment_plan.md.
It never writes into an existing output folder, so no checkpoint can be overwritten.

    .venv\\Scripts\\python.exe scripts\\run_controlled_experiments.py --name B_lr0.0001 --approved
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
os.environ.setdefault("PIN_MEMORY", "False")
os.chdir(ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--approved", action="store_true", help="confirm the plan was approved")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "configs" / "experiments" / f"{args.name}.json").read_text())
    if not args.approved:
        raise SystemExit("Refusing to train: pass --approved only after the experiment plan has been approved.")
    if cfg.get("reuse_existing_run"):
        raise SystemExit(f"{args.name} reuses the existing run {cfg['reuse_existing_run']}; nothing to train.")
    out = ROOT / "outputs" / "experiments_v2" / args.name
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite.")
    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA not available: refusing to train on CPU"
    train_args = {k: cfg[k] for k in ("data", "epochs", "imgsz", "batch", "workers", "seed", "deterministic", "optimizer", "lr0",
                                      "lrf", "warmup_epochs", "patience", "close_mosaic", "amp", "device", "cache")}
    if cfg.get("freeze"):
        train_args["freeze"] = cfg["freeze"]
    train_args.update(project=str(out.parent), name=args.name, exist_ok=False, pretrained=True, plots=True, save=True, verbose=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    print("starting", args.name, time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    YOLO(str(ROOT / cfg["start_weights"])).train(**train_args)


if __name__ == "__main__":
    main()
