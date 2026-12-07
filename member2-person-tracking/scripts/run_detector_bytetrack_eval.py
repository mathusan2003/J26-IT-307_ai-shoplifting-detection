"""Run a YOLOv8 person detector with Ultralytics ByteTrack on project videos.

Writes only into a NEW output directory (refuses to overwrite). For every video it saves:
  videos/<name>_tracked.mp4      annotated MP4 (boxes + ID + confidence)
  json/<name>_tracking.json      per-frame frame index, timestamp, person_id, bbox, confidence
  metadata/<name>_metadata.json  video resolution, FPS, frame count, processing stats
  logs/<name>.log                per-video processing log (errors recorded, run continues)
and at the end summary.csv / summary.json / report.md.

Tracking metrics that need ground truth (IDF1, HOTA, MOTA, true ID switches) are NOT computed.
Only label-free proxies are reported (interruptions, short tracklets, duplicate boxes).
Detector metrics on this data are AI/candidate-label based, not human-verified.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
DUPLICATE_IOU = 0.7
SHORT_TRACKLET_FRAMES = 5


def box_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def safe_name(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_")


def read_metadata(video: Path) -> dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video}")
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 3),
        "frame_count_metadata": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "file_bytes": video.stat().st_size,
    }
    cap.release()
    if meta["fps"] <= 0 or meta["width"] <= 0 or meta["height"] <= 0:
        raise RuntimeError(f"Invalid video metadata: {meta}")
    return meta


def _opencv_track_frames(model: Any, video: Path, track_kwargs: dict[str, Any]):
    """Yield Ultralytics track results frame by frame, decoding with OpenCV directly.

    Used for retries only: Ultralytics' internal stream loader stopped early or ran out of
    memory on some 4K videos. Tracking settings are identical; the tracker state persists
    across calls via persist=True.
    """
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield model.track(frame, **track_kwargs)[0]
    finally:
        cap.release()


def process_video(video: Path, weights: Path, out: Path, name: str, args: argparse.Namespace) -> dict[str, Any]:
    import cv2
    from ultralytics import YOLO

    log_path = out / "logs" / f"{name}.log"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        stamped = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
        log_lines.append(stamped)
        print(f"[{name}] {msg}", flush=True)

    meta = read_metadata(video)
    log(f"metadata {meta}")
    video_out = out / "videos" / f"{name}_tracked.mp4"
    json_out = out / "json" / f"{name}_tracking.json"
    meta_out = out / "metadata" / f"{name}_metadata.json"

    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), meta["fps"],
                             (meta["width"], meta["height"]))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {video_out}")

    model = YOLO(str(weights))
    frames: list[dict[str, Any]] = []
    inference_ms: list[float] = []
    started = time.perf_counter()
    track_kwargs = dict(persist=True, tracker=args.tracker, conf=args.conf, iou=args.iou,
                        classes=[0], imgsz=args.imgsz, device=args.device, verbose=False)
    try:
        if args.frame_reader == "ultralytics":
            results = model.track(source=str(video), stream=True, **track_kwargs)
        else:
            results = _opencv_track_frames(model, video, track_kwargs)
        for index, result in enumerate(results):
            frame = result.orig_img.copy()
            tracks: list[dict[str, Any]] = []
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.round().int().cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                for person_id, box, conf in zip(ids, xyxy, confs):
                    x1, y1, x2, y2 = (int(v) for v in box)
                    tracks.append({"person_id": int(person_id), "bbox": [x1, y1, x2, y2],
                                   "confidence": round(float(conf), 4)})
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID {person_id} {conf:.2f}", (x1, max(15, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if result.speed and "inference" in result.speed:
                inference_ms.append(float(result.speed["inference"]))
            frames.append({"frame_index": index, "timestamp_s": round(index / meta["fps"], 3),
                           "tracks": tracks})
            writer.write(frame)
            if (index + 1) % 500 == 0:
                log(f"processed {index + 1} frames")
    finally:
        writer.release()
    total_seconds = time.perf_counter() - started
    if not frames:
        raise RuntimeError("Model returned no frames")
    if len(frames) != meta["frame_count_metadata"]:
        # Earlier runs stopped silently (e.g. 2 of 324 frames) and were recorded as completed.
        # Never accept an incomplete decode as a valid tracking result.
        raise RuntimeError(
            f"incomplete decode: processed {len(frames)} of {meta['frame_count_metadata']} frames"
        )

    json_out.write_text(json.dumps({"video": video.name, "fps": meta["fps"], "frames": frames}, indent=1),
                        encoding="utf-8")
    stats = analyse(frames, meta["fps"])
    stats.update({
        "total_processing_seconds": round(total_seconds, 2),
        "processing_fps": round(len(frames) / total_seconds, 3),
        "mean_inference_ms": round(sum(inference_ms) / len(inference_ms), 3) if inference_ms else None,
        "frames_metadata": meta["frame_count_metadata"],
    })
    meta_out.write_text(json.dumps({"video": video.name, "weights": str(weights), **meta, **stats,
                                    "tracker": args.tracker, "conf": args.conf, "iou": args.iou,
                                    "imgsz": args.imgsz}, indent=2), encoding="utf-8")
    log(f"done frames={stats['frames_processed']} ids={stats['unique_track_ids']} fps={stats['processing_fps']}")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return stats


def analyse(frames: list[dict[str, Any]], fps: float) -> dict[str, Any]:
    occ: dict[int, list[int]] = {}
    per_frame_counts = []
    confs = []
    duplicate_frames = 0
    for frame in frames:
        tracks = frame["tracks"]
        per_frame_counts.append(len(tracks))
        boxes = []
        for t in tracks:
            occ.setdefault(t["person_id"], []).append(frame["frame_index"])
            confs.append(t["confidence"])
            boxes.append(t["bbox"])
        found = any(box_iou(boxes[i], boxes[j]) >= DUPLICATE_IOU
                    for i in range(len(boxes)) for j in range(i + 1, len(boxes)))
        duplicate_frames += int(found)
    interruptions = 0
    ids_with_gaps = 0
    short = 0
    for frames_seen in occ.values():
        gaps = sum(1 for a, b in zip(frames_seen, frames_seen[1:]) if b - a > 1)
        interruptions += gaps
        ids_with_gaps += int(gaps > 0)
        short += int(len(frames_seen) <= SHORT_TRACKLET_FRAMES)
    n = len(frames)
    return {
        "frames_processed": n,
        "frames_no_detections": sum(1 for c in per_frame_counts if c == 0),
        "unique_track_ids": len(occ),
        "max_simultaneous_persons": max(per_frame_counts) if per_frame_counts else 0,
        "mean_simultaneous_persons": round(sum(per_frame_counts) / n, 3),
        "track_observations": sum(per_frame_counts),
        "mean_detection_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "track_interruptions": interruptions,
        "ids_with_interruptions": ids_with_gaps,
        "short_tracklets_le_5_frames": short,
        "frames_with_duplicate_boxes_iou_ge_0.7": duplicate_frames,
        "id_switch_count": "unavailable (needs tracking ground truth)",
        "idf1_hota_mota": "unavailable (needs tracking ground truth)",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--video-dir", type=Path, default=ROOT / "Dataset" / "videos")
    p.add_argument("--videos", nargs="*", default=None, help="Only these video file names (default: all)")
    p.add_argument("--output", type=Path, required=True, help="New output directory (must not exist)")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--label", default="candidate")
    p.add_argument("--frame-reader", choices=["ultralytics", "opencv"], default="ultralytics",
                   help="ultralytics = original full-run path; opencv = retry path for failed decodes")
    args = p.parse_args()

    import torch

    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback.")
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    for sub in ("videos", "json", "metadata", "logs"):
        (out / sub).mkdir(parents=True)

    videos = sorted(v for v in args.video_dir.resolve().iterdir()
                    if v.suffix.lower() in VIDEO_SUFFIXES)
    if args.videos:
        videos = [v for v in videos if v.name in set(args.videos)]
    if not videos:
        raise FileNotFoundError("No matching videos")

    rows = []
    for v in videos:
        name = safe_name(v)
        row: dict[str, Any] = {"video": v.name, "model": args.label, "status": "failed", "error": ""}
        try:
            stats = process_video(v, weights, out, name, args)
            row.update(stats)
            row["status"] = "completed"
        except Exception as exc:  # record and continue
            row["error"] = f"{type(exc).__name__}: {exc}"
            (out / "logs" / f"{name}_ERROR.log").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"[{name}] FAILED {row['error']}", flush=True)
        rows.append(row)
        # Release GPU cache between videos.
        torch.cuda.empty_cache()

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("video", "model", "status"), k))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    done = [r for r in rows if r["status"] == "completed"]
    lines = [
        f"# ByteTrack run: {args.label}",
        "",
        f"- Weights: `{weights}`",
        f"- Tracker: `{args.tracker}`, conf={args.conf}, iou={args.iou}, imgsz={args.imgsz}",
        f"- Videos: {len(rows)}; completed: {len(done)}; failed: {len(rows) - len(done)}",
        "- Label basis for any detector metric: AI/candidate labels (not human-verified).",
        "- IDF1/HOTA/MOTA and true ID switches: unavailable (no tracking ground truth).",
        "",
        "| Video | Status | Frames | IDs | Max people | Mean conf | No-det frames | Interruptions | FPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["status"] == "completed":
            lines.append(f"| {r['video']} | completed | {r['frames_processed']} | {r['unique_track_ids']} | "
                         f"{r['max_simultaneous_persons']} | {r['mean_detection_confidence']} | "
                         f"{r['frames_no_detections']} | {r['track_interruptions']} | {r['processing_fps']} |")
        else:
            lines.append(f"| {r['video']} | FAILED: {r['error']} | | | | | | | |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
