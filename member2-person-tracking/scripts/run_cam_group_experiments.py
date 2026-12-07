"""Evaluate detector checkpoints and train a candidate on the camera-group split.

Modes:
  evaluate  Run Ultralytics validation on a split (default: test) for each --weights,
            recording P/R/mAP50/mAP50-95, latency and peak VRAM into a new JSON file.
  train     Fine-tune --base-weights on the train split (validation split used for
            checkpoint selection). Never touches the test split. Refuses to overwrite
            an existing run directory.

All metrics are against AI/candidate labels, not human-verified ground truth.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

EXPERIMENT = ROOT / "outputs" / "cam_group_experiment_20261207"
DATA_YAML = EXPERIMENT / "split" / "data.yaml"


def _require_cuda() -> int:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run on an unverified CPU fallback.")
    # Initialise the CUDA context before memory-statistics calls, which fail otherwise.
    torch.zeros(1, device="cuda")
    return 0


def _metrics(result) -> dict:
    box = result.box
    speed = getattr(result, "speed", {}) or {}
    return {
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "preprocess_ms": round(float(speed.get("preprocess", 0.0)), 3),
        "inference_ms": round(float(speed.get("inference", 0.0)), 3),
        "postprocess_ms": round(float(speed.get("postprocess", 0.0)), 3),
    }


def evaluate(weights: list[Path], split: str, imgsz: int, batch: int, out_name: str) -> Path:
    import torch
    from ultralytics import YOLO

    _require_cuda()
    out_path = EXPERIMENT / f"{out_name}.json"
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite {out_path}")
    rows = []
    for w in weights:
        model = YOLO(str(w))
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        res = model.val(data=str(DATA_YAML), split=split, imgsz=imgsz, batch=batch, device=0,
                        workers=0, plots=False, verbose=False,
                        project=str(EXPERIMENT / "eval_runs"), name=f"{out_name}_{w.stem}_{split}",
                        exist_ok=False)
        elapsed = time.perf_counter() - t0
        m = _metrics(res)
        m.update({
            "weights": str(w),
            "split": split,
            "eval_wall_seconds": round(elapsed, 2),
            "vram_peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
            "model_size_mb": round(w.stat().st_size / 1024**2, 2),
        })
        rows.append(m)
        print(json.dumps(m, indent=2))
    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "label_type": "AI/candidate pseudo-labels (not human-verified)",
        "data_yaml": str(DATA_YAML),
        "imgsz": imgsz,
        "batch": batch,
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out_path


def train(base: Path, run_name: str, epochs: int, batch: int, imgsz: int, patience: int, lr0: float) -> None:
    import torch
    from ultralytics import YOLO

    _require_cuda()
    run_dir = EXPERIMENT / "runs" / run_name
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {run_dir}")
    free, total = torch.cuda.mem_get_info(0)
    if free < 3 * 1024**3:
        raise RuntimeError(f"Only {free / 1024**3:.2f} GiB VRAM free; free memory first.")
    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    model = YOLO(str(base))
    model.train(data=str(DATA_YAML), epochs=epochs, batch=batch, imgsz=imgsz, device=0,
                project=str(EXPERIMENT / "runs"), name=run_name, exist_ok=False,
                patience=patience, workers=0, seed=42, deterministic=True, amp=True,
                cache=False, plots=True, lr0=lr0, close_mosaic=3)
    elapsed = time.perf_counter() - t0
    meta = {
        "base_weights": str(base),
        "run_dir": str(run_dir),
        "epochs_requested": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "patience": patience,
        "lr0": lr0,
        "train_wall_seconds": round(elapsed, 1),
        "vram_peak_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 1024**3, 3),
        "label_type": "AI/candidate pseudo-labels (not human-verified)",
        "validation_used_for_checkpoint_selection": True,
        "test_split_used": False,
        "gpu_total_gib": round(total / 1024**3, 2),
    }
    (EXPERIMENT / f"{run_name}_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    e = sub.add_parser("evaluate")
    e.add_argument("--weights", type=Path, nargs="+", required=True)
    e.add_argument("--split", default="test", choices=["val", "test"])
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--out-name", required=True)

    t = sub.add_parser("train")
    t.add_argument("--base-weights", type=Path, required=True)
    t.add_argument("--run-name", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--patience", type=int, default=6)
    t.add_argument("--lr0", type=float, default=0.01)

    a = p.parse_args()
    if a.mode == "evaluate":
        evaluate([w.resolve() for w in a.weights], a.split, a.imgsz, a.batch, a.out_name)
    else:
        train(a.base_weights.resolve(), a.run_name, a.epochs, a.batch, a.imgsz, a.patience, a.lr0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
