"""Build the consolidated 38-file ByteTrack report (read-only on run folders).

Inputs:
  --main   the full candidate run folder (summary.json)
  --retry  retry folder whose entries REPLACE failed/incomplete videos in the main run
  --validation  validation folder for the main run (validation.json) used to confirm validity
  --duplicates  MD5-verified duplicate pairs (JSON mapping duplicate name -> original name)
Outputs (new directory only): per_video.csv, unique_summary.json, report.md, failures.md

Metric definitions (computed by run_detector_bytetrack_eval.py, from the tracking JSON):
  frames_processed        frames written to the JSON/MP4 (must equal the source frame count)
  unique_track_ids        distinct person_id values in the video
  max/mean simultaneous   max and mean number of tracked boxes per frame
  mean_detection_confidence  mean of the detector confidence over all tracked boxes
  frames_no_detections    frames with zero tracked boxes
  track_interruptions     number of gaps (frame difference > 1) inside an ID's observation list
  processing_fps          frames / wall-clock time for model inference + tracking + drawing
  id_switch / IDF1 / HOTA / MOTA  unavailable: need human-verified persistent-ID ground truth
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Explicit, pre-declared flag thresholds (reported; not used to tune anything).
FLAG_NO_DET_FRACTION = 0.5
FLAG_INTERRUPTIONS = 20
FLAG_LOW_CONFIDENCE = 0.30
FLAG_CROWDED_MAX_PEOPLE = 5


def load(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def flags_for(r: dict[str, Any]) -> list[str]:
    out = []
    n = r["frames_processed"] or 1
    if r["status"] != "completed":
        return [f"failed: {r['error']}"]
    if r["frames_no_detections"] == r["frames_processed"]:
        out.append("no detections in whole video")
    elif r["frames_no_detections"] / n >= FLAG_NO_DET_FRACTION:
        out.append(f"no detections in {r['frames_no_detections'] / n:.0%} of frames")
    if (r["track_interruptions"] or 0) >= FLAG_INTERRUPTIONS:
        out.append(f"{r['track_interruptions']} tracking interruptions")
    conf = r["mean_detection_confidence"]
    if conf is not None and conf < FLAG_LOW_CONFIDENCE:
        out.append(f"low mean confidence {conf}")
    if (r["max_simultaneous_persons"] or 0) >= FLAG_CROWDED_MAX_PEOPLE:
        out.append(f"crowded (max {r['max_simultaneous_persons']} people)")
    if r["frames_with_duplicate_boxes_iou_ge_0.7"]:
        out.append(f"{r['frames_with_duplicate_boxes_iou_ge_0.7']} frames with near-duplicate boxes")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--retry", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--duplicates", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite: {out}")
    out.mkdir(parents=True)

    main_rows = {r["video"]: r for r in load(args.main.resolve() / "summary.json")}
    retry_rows = {r["video"]: r for r in load(args.retry.resolve() / "summary.json")}
    validation = {v["video"]: v for v in load(args.validation.resolve() / "validation.json")}
    dup_map: dict[str, str] = json.loads(args.duplicates.read_text(encoding="utf-8"))

    rows = []
    for video in sorted(main_rows, key=str.lower):
        base = main_rows[video]
        source = "main"
        row = dict(base)
        if video in retry_rows:
            row = dict(retry_rows[video])
            source = "retry_opencv (main run failed or incomplete)"
        v = validation.get(video, {})
        if source == "main" and v and not v.get("valid", False):
            # Main-run entry that fails validation and has no retry: keep it as failed.
            row["status"] = "failed"
            row["error"] = "; ".join(v.get("issues", []))
        row["run_source"] = source
        row["duplicate_of"] = dup_map.get(video, "")
        row["validation_valid"] = v.get("valid", None) if source == "main" else "see retry_validation"
        row["flags"] = "; ".join(flags_for(row)) if row["status"] == "completed" else flags_for(row)[0]
        rows.append(row)

    fields = ["video", "run_source", "status", "error", "duplicate_of", "frames_metadata", "frames_processed",
              "width", "height", "fps", "unique_track_ids", "max_simultaneous_persons",
              "mean_simultaneous_persons", "mean_detection_confidence", "frames_no_detections",
              "track_interruptions", "short_tracklets_le_5_frames", "frames_with_duplicate_boxes_iou_ge_0.7",
              "total_processing_seconds", "processing_fps", "mean_inference_ms", "validation_valid", "flags"]
    with (out / "per_video.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # Unique-content aggregate: skip duplicate copies so each clip counts once.
    unique = [r for r in rows if not r["duplicate_of"]]
    completed = [r for r in unique if r["status"] == "completed"]
    agg = {
        "submitted_files": len(rows),
        "duplicate_copies": len(rows) - len(unique),
        "unique_video_contents": len(unique),
        "completed_unique": len(completed),
        "failed_unique": [r["video"] for r in unique if r["status"] != "completed"],
        "total_frames_unique_completed": sum(r["frames_processed"] for r in completed),
        "total_processing_seconds_unique_completed": round(sum(r["total_processing_seconds"] for r in completed), 1),
        "overall_processing_fps_unique_completed": round(
            sum(r["frames_processed"] for r in completed) / sum(r["total_processing_seconds"] for r in completed), 3),
        "mean_detection_confidence_unique_completed": round(
            sum(r["mean_detection_confidence"] * r["track_observations"] for r in completed if r["mean_detection_confidence"] is not None)
            / max(1, sum(r["track_observations"] for r in completed)), 4),
        "tracked_observations_unique_completed": sum(r["track_observations"] for r in completed),
        "ids_summed_across_unique_videos": sum(r["unique_track_ids"] for r in completed),
        "note": "IDs are per video (tracker restarts per file); summing them is not a person count.",
        "id_switches_idf1_hota_mota": "unavailable - no human-verified persistent-ID tracking ground truth",
    }
    (out / "unique_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")

    lines = [
        "# Consolidated candidate ByteTrack report (38 submitted files)",
        "",
        f"- Submitted files: {agg['submitted_files']}; duplicate copies (MD5-identical): {agg['duplicate_copies']}; "
        f"unique video contents: {agg['unique_video_contents']}.",
        f"- Completed unique contents: {agg['completed_unique']}; failed: {agg['failed_unique'] or 'none'}.",
        "- Detector: candidate YOLOv8n fine-tuned on AI/candidate labels (not human-verified).",
        "- Tracker: Ultralytics ByteTrack (`bytetrack.yaml`), conf=0.15, iou=0.5, imgsz=640, classes=[0].",
        "- Track IDs are per-video tracker outputs, not real-world identities.",
        "- ID switches, IDF1, HOTA and MOTA: unavailable (no tracking ground truth).",
        "",
        "| Video | Source | Frames | Unique IDs | Max people | Mean conf | No-det frames | Interruptions | FPS | Total s | Flags |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        dup = f" (copy of {r['duplicate_of']})" if r["duplicate_of"] else ""
        if r["status"] == "completed":
            lines.append(f"| {r['video']}{dup} | {r['run_source']} | {r['frames_processed']} | {r['unique_track_ids']} | "
                         f"{r['max_simultaneous_persons']} | {r['mean_detection_confidence']} | {r['frames_no_detections']} | "
                         f"{r['track_interruptions']} | {r['processing_fps']} | {r['total_processing_seconds']} | {r['flags'] or 'none'} |")
        else:
            lines.append(f"| {r['video']}{dup} | {r['run_source']} | - | - | - | - | - | - | - | - | {r['flags']} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    flagged = [r for r in rows if r["flags"] and r["flags"] != "none" and not r["duplicate_of"]]
    fl = ["# Failure and suspicion flags (unique contents only)", "",
          f"Thresholds (declared before analysis): no-detection >= {FLAG_NO_DET_FRACTION:.0%} of frames; "
          f"interruptions >= {FLAG_INTERRUPTIONS}; mean confidence < {FLAG_LOW_CONFIDENCE}; "
          f"max people >= {FLAG_CROWDED_MAX_PEOPLE} (crowded). Flags are prompts for inspection, not verdicts.", ""]
    fl += [f"- **{r['video']}**: {r['flags']}" for r in flagged]
    (out / "failures.md").write_text("\n".join(fl) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
