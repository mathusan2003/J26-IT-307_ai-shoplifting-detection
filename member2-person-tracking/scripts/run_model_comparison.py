"""Compare ONE approved checkpoint on the pseudo-label test split and one recorded clip.

Run it once per model (separate process each time). Nothing is run automatically.

  python scripts/run_model_comparison.py --model models/yolov8n.pt

Writes only into a NEW folder: outputs/model_comparison_20261208/<model>/ (refuses to overwrite):
  offline_pseudo_test.json   Ultralytics val on the pseudo-label test split (labelled as such)
  tracking/                  ByteTrack run on the recorded clip (same pipeline as the eval script)
  comparison_entry.json      one combined record the dashboard reads

Metric scope:
- Precision / recall / mAP50 / mAP50-95 come only from the AI-generated pseudo-label test split.
  They are not ground-truth accuracy.
- Tracking figures are live diagnostics from the recorded clip (label-free proxies).
- IDF1, HOTA, MOTA and true ID switches are not computed (no tracking ground truth).
- Inference time, FPS and GPU memory are measured here, not copied from anywhere.

Only the person class is used. Person must be class 0 in the checkpoint, because the pseudo-label
test labels use class 0. Other checkpoints are refused with a clear message.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ultralytics_settings import configure_ultralytics_settings  # noqa: E402

configure_ultralytics_settings()

from src.model_comparison import OFFLINE_LABEL_BASIS, RESULTS_REL, TRACKING_LABEL_BASIS  # noqa: E402

PSEUDO_DATA = ROOT / "outputs" / "ai_pseudo_audit_20261201" / "experimental_dataset" / "data.yaml"
PSEUDO_TEST_IMAGES = ROOT / "outputs" / "ai_pseudo_audit_20261201" / "experimental_dataset" / "images" / "test"
VIDEO_DIR = ROOT / "Dataset" / "videos"
DEFAULT_VIDEO = "not_shoplifting1.mp4"
DEFAULT_OUTPUT_ROOT = ROOT / RESULTS_REL
MIB = 1024 ** 2


def safe_name(rel_path: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(rel_path).stem).strip("_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_memory_mib() -> dict[str, float | None]:
    import torch

    if not torch.cuda.is_available():
        return {"allocated_peak_mib": None, "reserved_peak_mib": None}
    return {
        "allocated_peak_mib": round(torch.cuda.max_memory_allocated() / MIB, 1),
        "reserved_peak_mib": round(torch.cuda.max_memory_reserved() / MIB, 1),
    }


def run_offline(weights: Path, device: str, imgsz: int) -> dict[str, Any]:
    """Ultralytics val on the held-out pseudo-label test split, person class only."""
    from ultralytics import YOLO

    images = sorted(PSEUDO_TEST_IMAGES.glob("*.jpg"))
    cache = PSEUDO_TEST_IMAGES.parent.parent / "labels" / "test.cache"
    cache_existed = cache.exists()
    model = YOLO(str(weights))
    try:
        results = model.val(
            data=str(PSEUDO_DATA), split="test", imgsz=imgsz, device=device, batch=4, workers=0,
            classes=[0], plots=False, verbose=False,
        )
    finally:
        # Ultralytics writes a label cache next to the dataset. Remove only the one this run
        # created, so the dataset folder ends up as it started.
        if not cache_existed and cache.exists():
            cache.unlink()
    box = results.box
    speed = getattr(results, "speed", {}) or {}
    return {
        "label_basis": OFFLINE_LABEL_BASIS,
        "split": "test",
        "image_count": len(images),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "inference_ms_per_image": round(float(speed.get("inference", 0.0)), 2),
        "class_filter": "person (class 0) only",
        "imgsz": imgsz,
        "conf_thresholds": "Ultralytics val defaults",
    }


def run_tracking(weights: Path, video: Path, out: Path, device: str) -> dict[str, Any]:
    """ByteTrack on the recorded clip, using the existing eval script's per-video pipeline."""
    import run_detector_bytetrack_eval as bt  # scripts/ is on sys.path

    for sub in ("videos", "json", "metadata", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(tracker="bytetrack.yaml", conf=0.15, iou=0.5, imgsz=640,
                              device=device, frame_reader="ultralytics", label="comparison")
    stats = bt.process_video(video, weights, out, bt.safe_name(video), args)
    keep = {
        "video": video.name,
        "label_basis": TRACKING_LABEL_BASIS,
        "frames_processed": stats["frames_processed"],
        "processing_fps": stats["processing_fps"],
        "mean_inference_ms": stats["mean_inference_ms"],
        "total_detections": stats["track_observations"],
        "mean_detection_confidence": stats["mean_detection_confidence"],
        "unique_track_ids": stats["unique_track_ids"],
        "max_simultaneous_persons": stats["max_simultaneous_persons"],
        "frames_no_detections": stats["frames_no_detections"],
        "track_interruptions": stats["track_interruptions"],
        "short_tracklets_le_5_frames": stats["short_tracklets_le_5_frames"],
        "frames_with_duplicate_boxes": stats["frames_with_duplicate_boxes_iou_ge_0.7"],
        "id_switch_count": "unavailable (needs tracking ground truth)",
        "idf1_hota_mota": "unavailable (needs tracking ground truth)",
    }
    return keep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Approved checkpoint, e.g. models/yolov8n.pt")
    parser.add_argument("--video", default=DEFAULT_VIDEO, help=f"Recorded clip in Dataset/videos (default {DEFAULT_VIDEO})")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-offline", action="store_true")
    parser.add_argument("--skip-tracking", action="store_true")
    args = parser.parse_args()

    import torch
    from src.model_registry import ModelRejected, validate_selection

    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback.")

    try:
        info = validate_selection(args.model, ROOT)
    except ModelRejected as exc:
        print(f"REJECTED: {exc}")
        return 2
    weights = Path(info["abs_path"])
    if info.get("person_class_id") != 0:
        print(f"REJECTED: person is class {info.get('person_class_id')} in this checkpoint. "
              "The pseudo-label test labels use class 0, so the comparison would be wrong.")
        return 2

    video = VIDEO_DIR / args.video
    if not args.skip_tracking and not video.is_file():
        raise FileNotFoundError(video)

    out = (args.output_root / safe_name(args.model)).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing comparison: {out}")
    out.mkdir(parents=True)

    entry: dict[str, Any] = {
        "model": {
            "path": args.model,
            "file": weights.name,
            "sha256": sha256_file(weights),
            "architecture": info.get("architecture"),
            "class_count": info.get("class_count"),
            "person_class_id": info.get("person_class_id"),
        },
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device != "cpu" else None,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "offline": None,
        "tracking": None,
        "gpu_memory": None,
        "errors": [],
    }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if not args.skip_offline:
        try:
            entry["offline"] = run_offline(weights, args.device, args.imgsz)
            (out / "offline_pseudo_test.json").write_text(json.dumps(entry["offline"], indent=2), encoding="utf-8")
        except Exception as exc:  # record and continue
            entry["errors"].append(f"offline: {type(exc).__name__}: {exc}")
            (out / "offline_ERROR.log").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"offline FAILED: {exc}", flush=True)
    if not args.skip_tracking:
        try:
            entry["tracking"] = run_tracking(weights, video, out / "tracking", args.device)
        except Exception as exc:
            entry["errors"].append(f"tracking: {type(exc).__name__}: {exc}")
            (out / "tracking_ERROR.log").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"tracking FAILED: {exc}", flush=True)

    entry["gpu_memory"] = gpu_memory_mib()
    entry["finished_at"] = datetime.now().isoformat(timespec="seconds")
    entry["status"] = "completed" if not entry["errors"] else (
        "partial" if (entry["offline"] or entry["tracking"]) else "failed")
    (out / "comparison_entry.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
    print(f"status={entry['status']} folder={out}", flush=True)
    return 0 if entry["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
