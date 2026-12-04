"""Run the trained detector with ByteTrack on existing project videos only."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".webm", ".m4v"}


def _analyse_tracking_json(path: Path) -> dict[str, Any]:
    frames = json.loads(path.read_text(encoding="utf-8"))
    observations: dict[int, list[int]] = {}
    total_observations = 0
    for frame in frames:
        frame_id = int(frame["frame_id"])
        ids = [int(track["person_id"]) for track in frame.get("tracks", [])]
        observations[frame_id] = ids
        total_observations += len(ids)
    lengths: dict[int, int] = {}
    for ids in observations.values():
        for person_id in ids:
            lengths[person_id] = lengths.get(person_id, 0) + 1
    return {
        "frames": len(frames),
        "track_observations": total_observations,
        "unique_track_ids": len(lengths),
        "mean_observations_per_id": (
            round(sum(lengths.values()) / len(lengths), 2) if lengths else 0
        ),
        "median_observations_per_id": (
            sorted(lengths.values())[(len(lengths) - 1) // 2] if lengths else 0
        ),
        "track_lengths": lengths,
    }


def run_tracking(video_dir: Path, weights: Path, output_root: Path, device: str = "0") -> list[dict[str, Any]]:
    video_dir, weights, output_root = video_dir.resolve(), weights.resolve(), output_root.resolve()
    if not video_dir.is_dir():
        raise FileNotFoundError(f"Existing video directory not found: {video_dir}")
    if not weights.is_file():
        raise FileNotFoundError(f"Trained model not found: {weights}")
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite tracking output: {output_root}")
    videos = sorted(
        path for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    if not videos:
        raise FileNotFoundError(f"No existing videos found under {video_dir}")
    script = ROOT / "demo_track.py"
    output_root.mkdir(parents=True)
    rows = []
    for index, video in enumerate(videos, start=1):
        relative = video.relative_to(video_dir)
        name = relative.with_suffix("").as_posix().replace("/", "__").replace("\\", "__")
        video_output = output_root / "videos" / f"{name}_tracked.mp4"
        json_output = output_root / "json" / f"{name}_tracking.json"
        outcomes_output = output_root / "outcomes" / f"{name}_outcomes.json"
        log_output = output_root / "logs" / f"{name}.log"
        for path in (video_output, json_output, outcomes_output, log_output):
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite tracking artifact: {path}")
        command = [
            sys.executable,
            str(script),
            "--video", str(video),
            "--weights", str(weights),
            "--ultralytics-track",
            "--tracker", "bytetrack.yaml",
            "--conf", "0.15",
            "--iou", "0.50",
            "--device", device,
            "--no-zones",
            "--output-video", str(video_output),
            "--output-json", str(json_output),
            "--outcomes", str(outcomes_output),
        ]
        started = time.perf_counter()
        with log_output.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                text=True,
            )
        elapsed = time.perf_counter() - started
        row: dict[str, Any] = {
            "video": str(relative),
            "status": "completed" if completed.returncode == 0 else "failed",
            "return_code": completed.returncode,
            "elapsed_seconds": round(elapsed, 2),
            "processing_fps": None,
            "frames": 0,
            "track_observations": 0,
            "unique_track_ids": 0,
            "mean_observations_per_id": 0,
            "median_observations_per_id": 0,
            "video_output": str(video_output) if video_output.exists() else "",
            "tracking_json": str(json_output) if json_output.exists() else "",
            "outcomes_json": str(outcomes_output) if outcomes_output.exists() else "",
            "log": str(log_output),
            "note": "",
        }
        if completed.returncode == 0:
            analysis = _analyse_tracking_json(json_output)
            row.update(analysis)
            row["processing_fps"] = round(analysis["frames"] / elapsed, 3) if elapsed else 0.0
            row["note"] = "Track IDs are model outputs; ID switches cannot be measured without ground-truth tracks."
            row.pop("track_lengths", None)
            print(
                f"[{index}/{len(videos)}] {relative}: {analysis['frames']} frames, "
                f"{analysis['unique_track_ids']} IDs, {row['processing_fps']} FPS",
                flush=True,
            )
        else:
            print(f"[{index}/{len(videos)}] FAILED {relative}; see {log_output}", flush=True)
        rows.append(row)

    summary_path = output_root / "tracking_summary.csv"
    fields = [
        "video", "status", "return_code", "frames", "track_observations",
        "unique_track_ids", "mean_observations_per_id", "median_observations_per_id",
        "elapsed_seconds", "processing_fps", "video_output", "tracking_json",
        "outcomes_json", "log", "note",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report_lines = [
        "# Pseudo-trained detector + ByteTrack video run",
        "",
        f"- Input videos: {len(videos)} from `{video_dir}`",
        f"- Completed: {sum(row['status'] == 'completed' for row in rows)}",
        f"- Failed: {sum(row['status'] == 'failed' for row in rows)}",
        f"- Detector: `{weights}`",
        "- Tracking: Ultralytics persistent ByteTrack",
        "- Tracking IDs are not real-world identities.",
        "- ID switches, IDF1, HOTA, and MOTA are not reported because tracking ground truth is unavailable.",
        "- Videos were used only for tracking, not added to training.",
        "",
        "| Video | Status | Frames | IDs | Observations | FPS |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        report_lines.append(
            f"| {row['video']} | {row['status']} | {row['frames']} | "
            f"{row['unique_track_ids']} | {row['track_observations']} | "
            f"{row['processing_fps'] if row['processing_fps'] is not None else '—'} |"
        )
    (output_root / "tracking_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    (output_root / "tracking_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, default=ROOT / "Dataset" / "videos")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "ai_pseudo_audit_20261201" / "bytetrack",
    )
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run_tracking(args.video_dir, args.weights, args.output, args.device)


if __name__ == "__main__":
    main()
