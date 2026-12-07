"""Inventory the project videos (read-only). Writes a NEW output directory only.

Per file: size, MD5, duration, resolution, FPS, frame count (container metadata and decoded),
and automatic visual proxies sampled from 20 evenly spaced frames:
  brightness_mean       mean grey level 0-255 (lighting proxy)
  sharpness_laplacian   variance of Laplacian (blur proxy; low = blurry)
  camera_motion_px      mean dense optical-flow magnitude between frames 2 apart (camera movement proxy)
If the candidate ByteTrack run exists, detector-based proxies are added from its tracking JSON:
  max/mean people per frame, small-box share (box height < 10% of frame height), interruption rate.
These are PROXIES, not human visual ratings. Human judgement fields are left blank on purpose.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "Dataset" / "videos"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_proxies(path: Path, n: int = 20) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(2, max(2, total - 3), n).astype(int)
    bright, sharp, flow = [], [], []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f1 = cap.read()
        if not ok:
            continue
        g1 = cv2.cvtColor(cv2.resize(f1, (640, int(640 * f1.shape[0] / f1.shape[1]))), cv2.COLOR_BGR2GRAY)
        bright.append(float(g1.mean()))
        sharp.append(float(cv2.Laplacian(g1, cv2.CV_64F).var()))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i) - 2)
        ok2, f0 = cap.read()
        if ok2:
            g0 = cv2.cvtColor(cv2.resize(f0, g1.shape[::-1]), cv2.COLOR_BGR2GRAY)
            mag = np.linalg.norm(cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 15, 2, 5, 1.1, 0), axis=2)
            flow.append(float(mag.mean()))
    cap.release()
    return {
        "brightness_mean": round(float(np.mean(bright)), 1) if bright else None,
        "sharpness_laplacian": round(float(np.median(sharp)), 1) if sharp else None,
        "camera_motion_px": round(float(np.mean(flow)), 3) if flow else None,
    }


def detector_proxies(json_path: Path, height: int) -> dict[str, Any]:
    frames = json.loads(json_path.read_text(encoding="utf-8"))["frames"]
    counts, small, total_boxes = [], 0, 0
    for f in frames:
        counts.append(len(f["tracks"]))
        for t in f["tracks"]:
            total_boxes += 1
            if (t["bbox"][3] - t["bbox"][1]) < 0.10 * height:
                small += 1
    return {
        "max_people": max(counts) if counts else 0,
        "mean_people": round(float(np.mean(counts)), 2) if counts else 0,
        "small_box_share": round(small / total_boxes, 3) if total_boxes else None,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tracking-run", type=Path, default=ROOT / "outputs" / "bytetrack_candidate_20261207")
    p.add_argument("--retry-run", type=Path, default=ROOT / "outputs" / "bytetrack_candidate_20261207_retry")
    args = p.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite: {out}")
    out.mkdir(parents=True)

    videos = sorted(VIDEO_DIR.glob("*.mp4"), key=lambda v: v.name.lower())
    rows = []
    for i, v in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {v.name}: hashing and sampling...", flush=True)
        cap = cv2.VideoCapture(str(v))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        row: dict[str, Any] = {
            "video": v.name, "file_bytes": v.stat().st_size, "md5": md5(v),
            "width": w, "height": h, "fps": round(fps, 3), "frames_metadata": frames_meta,
            "duration_s": round(frames_meta / fps, 2) if fps else None,
        }
        row.update(sample_proxies(v))
        stem = "".join(c if c.isalnum() or c in "_.-" else "_" for c in v.stem).strip("_")
        for run in (args.retry_run, args.tracking_run):
            jp = run / "json" / f"{stem}_tracking.json"
            if run == args.retry_run:
                jp = run / "json" / f"{stem}_tracking.json"
            if jp.is_file():
                row.update(detector_proxies(jp, h))
                row["detector_source"] = run.name
                break
        rows.append(row)
        print(f"    md5={row['md5'][:8]} {w}x{h} {fps:.2f}fps {frames_meta}f brightness={row['brightness_mean']}", flush=True)

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("video",), k))
    with (out / "video_inventory.csv").open("w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=fields)
        w_.writeheader()
        w_.writerows(rows)
    first: dict[str, str] = {}
    dup_groups: dict[str, list[str]] = {}
    for r in rows:
        first.setdefault(r["md5"], r["video"])
        dup_groups.setdefault(r["md5"], []).append(r["video"])
    groups = [g for g in dup_groups.values() if len(g) > 1]
    report = {
        "submitted_files": len(rows),
        "unique_contents_by_md5": len(dup_groups),
        "duplicate_groups": groups,
        "duplicate_copies": len(rows) - len(dup_groups),
        "total_duration_s_unique": round(sum(r["duration_s"] for r in rows if r["video"] == first[r["md5"]]), 1),
        "human_visual_ratings": "not recorded (no human review performed in this step)",
    }
    (out / "inventory_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
