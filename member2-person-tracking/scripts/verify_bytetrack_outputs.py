"""Verify completed ByteTrack outputs and export representative visual samples."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".webm", ".m4v"}
ERROR_PATTERN = re.compile(
    r"traceback|runtimeerror|\berror\b|\bexception\b|failed to|could not",
    re.IGNORECASE,
)


def _read_video_sample(path: Path) -> tuple[bool, int, int, list[Image.Image]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return False, 0, 0, []
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    positions = sorted({0, max(0, frame_count // 2), max(0, frame_count - 1)})
    samples = []
    for frame_index in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if ok and frame is not None:
            samples.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    capture.release()
    return bool(frame_count and samples), frame_count, width * height, samples


def _read_input_metadata(path: Path) -> tuple[bool, int, float, int, int]:
    capture = cv2.VideoCapture(str(path))
    opened = capture.isOpened()
    if not opened:
        return False, 0, 0, 0, 0
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, _ = capture.read()
    capture.release()
    return bool(ok), frames, fps, width, height


def _analyse_tracking_json(path: Path) -> dict[str, Any]:
    frames = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(frames, list):
        raise ValueError(f"Expected a list of frames in {path}")
    observations: dict[int, list[int]] = {}
    lengths: dict[int, list[int]] = {}
    duplicate_id_frames = 0
    counts = []
    frame_ids = []
    for index, frame in enumerate(frames):
        frame_id = int(frame["frame_id"])
        frame_ids.append(frame_id)
        ids = [int(track["person_id"]) for track in frame.get("tracks", [])]
        observations[index] = ids
        counts.append(len(ids))
        if len(ids) != len(set(ids)):
            duplicate_id_frames += 1
        for person_id in ids:
            lengths.setdefault(person_id, []).append(index)
    if len(frame_ids) != len(set(frame_ids)) or any(
        later <= earlier for earlier, later in zip(frame_ids, frame_ids[1:])
    ):
        raise ValueError(f"Frame IDs are duplicated or out of order in {path}")
    gap_events = sum(
        1
        for positions in lengths.values()
        for earlier, later in zip(positions, positions[1:])
        if later - earlier > 1
    )
    return {
        "frames": len(frames),
        "track_observations": sum(counts),
        "unique_track_ids": len(lengths),
        "max_people_per_frame": max(counts, default=0),
        "mean_people_per_frame": round(sum(counts) / len(counts), 3) if counts else 0,
        "short_track_ids_le_2_observations": sum(
            len(positions) <= 2 for positions in lengths.values()
        ),
        "track_gap_events_gt_1_frame": gap_events,
        "duplicate_id_frames": duplicate_id_frames,
        "frame_counts": counts,
    }


def _verify_rows(video_dir: Path, output_root: Path) -> list[dict[str, Any]]:
    summary_path = output_root / "tracking_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Tracking job has not produced its summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, list):
        raise ValueError(f"Expected a list of video results in {summary_path}")
    videos = sorted(
        path for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    expected = {path.relative_to(video_dir).as_posix() for path in videos}
    by_video = {Path(row["video"]).as_posix(): row for row in summary}
    if len(by_video) != len(summary):
        raise ValueError("Tracking summary contains duplicate input-video records")
    missing = expected - by_video.keys()
    unexpected = by_video.keys() - expected
    if missing or unexpected:
        raise ValueError(
            f"Tracking summary does not cover the inputs; missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )

    verified = []
    for video in videos:
        relative = video.relative_to(video_dir).as_posix()
        row = by_video[relative]
        output_video = Path(row["video_output"]) if row.get("video_output") else None
        tracking_json = Path(row["tracking_json"]) if row.get("tracking_json") else None
        log_path = Path(row["log"]) if row.get("log") else None
        issues = []
        if not video.is_file():
            issues.append("input video missing")
        if row.get("status") != "completed":
            issues.append(f"tracking status={row.get('status')}")
        input_readable, input_frames, input_fps, input_width, input_height = (
            _read_input_metadata(video) if video.is_file() else (False, 0, 0, 0, 0)
        )
        if not input_readable:
            issues.append("input video failed metadata/first-frame decode")
        video_ok = False
        output_frames = 0
        output_pixels = 0
        samples: list[Image.Image] = []
        if output_video is None or not output_video.is_file() or output_video.stat().st_size == 0:
            issues.append("tracked output missing or empty")
        else:
            video_ok, output_frames, output_pixels, samples = _read_video_sample(output_video)
            if not video_ok:
                issues.append("tracked output failed sampled decode")
        analysis: dict[str, Any] = {}
        json_ok = False
        if tracking_json is None or not tracking_json.is_file():
            issues.append("tracking JSON missing")
        else:
            try:
                analysis = _analyse_tracking_json(tracking_json)
                json_ok = True
            except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError) as error:
                issues.append(f"tracking JSON invalid: {error}")
        summary_frames = int(row.get("frames", 0))
        if json_ok and analysis["frames"] != summary_frames:
            issues.append(
                f"summary/JSON frame mismatch ({summary_frames}/{analysis['frames']})"
            )
        if json_ok and input_frames and analysis["frames"] != input_frames:
            issues.append(
                f"processed/input-metadata frame mismatch ({analysis['frames']}/{input_frames})"
            )
        if json_ok and output_frames and analysis["frames"] != output_frames:
            issues.append(
                f"JSON/output frame count mismatch ({analysis['frames']}/{output_frames})"
            )
        if analysis.get("duplicate_id_frames", 0):
            issues.append(f"duplicate track IDs in {analysis['duplicate_id_frames']} frames")
        log_error_lines = []
        if log_path and log_path.is_file():
            log_error_lines = [
                line.strip()[:500]
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ERROR_PATTERN.search(line)
            ]
        if log_error_lines:
            issues.append(f"{len(log_error_lines)} log line(s) matched error patterns")
        result = {
            "video": relative,
            "status": row.get("status", "missing"),
            "input_exists": video.is_file(),
            "input_readable": input_readable,
            "input_expected_frames": input_frames,
            "input_fps": round(input_fps, 3),
            "input_width": input_width,
            "input_height": input_height,
            "possible_unprocessed_frames_vs_metadata": max(
                0, input_frames - analysis.get("frames", 0)
            ),
            "output_video": str(output_video) if output_video else "",
            "output_exists": bool(output_video and output_video.is_file()),
            "output_sample_decode_ok": video_ok,
            "output_frames": output_frames,
            "output_resolution_pixels": output_pixels,
            "tracking_json": str(tracking_json) if tracking_json else "",
            "tracking_json_valid": json_ok,
            "frames": analysis.get("frames", summary_frames),
            "track_observations": analysis.get("track_observations", int(row.get("track_observations", 0))),
            "unique_track_ids": analysis.get("unique_track_ids", int(row.get("unique_track_ids", 0))),
            "max_people_per_frame": analysis.get("max_people_per_frame", 0),
            "mean_people_per_frame": analysis.get("mean_people_per_frame", 0),
            "short_track_ids_le_2_observations": analysis.get("short_track_ids_le_2_observations", 0),
            "track_gap_events_gt_1_frame": analysis.get("track_gap_events_gt_1_frame", 0),
            "duplicate_id_frames": analysis.get("duplicate_id_frames", 0),
            "elapsed_seconds": float(row.get("elapsed_seconds", 0)),
            "processing_fps": float(row.get("processing_fps") or 0),
            "log": str(log_path) if log_path else "",
            "log_error_lines": log_error_lines,
            "issues": issues,
            "_frame_counts": analysis.get("frame_counts", []),
            "_samples": samples,
        }
        verified.append(result)
    return verified


def _make_contact_sheet(rows: list[dict[str, Any]], output_dir: Path) -> Path:
    candidates = [row for row in rows if row["_samples"] and row["_frame_counts"]]
    if not candidates:
        raise ValueError("No readable tracked videos are available for the contact sheet")
    global_crowd = max(candidates, key=lambda row: row["max_people_per_frame"])
    sparse = min(
        (row for row in candidates if 0 < row["max_people_per_frame"] <= 3),
        key=lambda row: row["mean_people_per_frame"],
        default=min(candidates, key=lambda row: row["mean_people_per_frame"]),
    )
    multi = max(
        (row for row in candidates if row["max_people_per_frame"] >= 4 and row is not global_crowd),
        key=lambda row: row["max_people_per_frame"],
        default=global_crowd,
    )
    changing = max(
        candidates,
        key=lambda row: max(row["_frame_counts"], default=0) - min(row["_frame_counts"], default=0),
    )
    difficult = max(
        candidates,
        key=lambda row: row["short_track_ids_le_2_observations"]
        + row["track_gap_events_gt_1_frame"],
    )
    selections = [
        ("Sparse scene (track-count heuristic)", sparse, next(
            (i for i, count in enumerate(sparse["_frame_counts"]) if count > 0), 0
        )),
        ("Multiple tracks", multi, max(
            range(len(multi["_frame_counts"])), key=multi["_frame_counts"].__getitem__
        )),
        ("Highest concurrent track count", global_crowd, max(
            range(len(global_crowd["_frame_counts"])), key=global_crowd["_frame_counts"].__getitem__
        )),
        ("Scene variation — early populated frame", changing, next(
            (i for i, count in enumerate(changing["_frame_counts"]) if count > 0), 0
        )),
        ("Scene variation — late populated frame", changing, next(
            (i for i in range(len(changing["_frame_counts"]) - 1, -1, -1)
             if changing["_frame_counts"][i] > 0), 0
        )),
        ("Track-gap / short-track heuristic", difficult, max(
            range(len(difficult["_frame_counts"])), key=difficult["_frame_counts"].__getitem__
        )),
    ]
    tile_width, image_height, caption_height = 520, 292, 62
    columns, rows_count = 3, math.ceil(len(selections) / 3)
    sheet = Image.new("RGB", (columns * tile_width, rows_count * (image_height + caption_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (label, record, frame_index) in enumerate(selections):
        output_path = Path(record["output_video"])
        capture = cv2.VideoCapture(str(output_path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            continue
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((tile_width - 12, image_height - 10))
        x = (index % columns) * tile_width
        y = (index // columns) * (image_height + caption_height)
        sheet.paste(image, (x + (tile_width - image.width) // 2, y + 5))
        count = record["_frame_counts"][min(frame_index, len(record["_frame_counts"]) - 1)]
        draw.text(
            (x + 8, y + image_height + 4),
            f"{label}\n{Path(record['video']).name} | frame {frame_index + 1} | tracks: {count}",
            fill="black",
            font=font,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "tracking_contact_sheet.jpg"
    version = 2
    while destination.exists():
        destination = output_dir / f"tracking_contact_sheet_v{version}.jpg"
        version += 1
    sheet.save(destination, quality=90)
    return destination


def verify_run(video_dir: Path, output_root: Path) -> Path:
    video_dir, output_root = video_dir.resolve(), output_root.resolve()
    records = _verify_rows(video_dir, output_root)
    visual_dir = output_root / "visualizations"
    contact_sheet = _make_contact_sheet(records, visual_dir)
    public_rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in records]
    summary = {
        "input_video_count": len(records),
        "tracking_completed_count": sum(row["status"] == "completed" for row in records),
        "tracking_failed_count": sum(row["status"] != "completed" for row in records),
        "outputs_sample_decode_ok": sum(row["output_sample_decode_ok"] for row in records),
        "valid_tracking_json_count": sum(row["tracking_json_valid"] for row in records),
        "videos_with_issues": sum(bool(row["issues"]) for row in records),
        "total_frames": sum(row["frames"] for row in records),
        "total_track_observations": sum(row["track_observations"] for row in records),
        "total_per_video_unique_track_ids": sum(row["unique_track_ids"] for row in records),
        "aggregate_fps": round(
            sum(row["frames"] for row in records) / sum(row["elapsed_seconds"] for row in records), 3
        ) if sum(row["elapsed_seconds"] for row in records) else 0,
        "duplicate_id_frames": sum(row["duplicate_id_frames"] for row in records),
        "short_track_ids_le_2_observations": sum(
            row["short_track_ids_le_2_observations"] for row in records
        ),
        "track_gap_events_gt_1_frame": sum(
            row["track_gap_events_gt_1_frame"] for row in records
        ),
        "id_switches_mota_hota_idf1": "Not measurable reliably without tracking ground truth.",
        "input_frame_mismatch_count": sum(
            row["frames"] != row["input_expected_frames"] for row in records
        ),
        "possible_unprocessed_frames_vs_metadata": sum(
            row["possible_unprocessed_frames_vs_metadata"] for row in records
        ),
        "quality_note": (
            "Short tracks and observation gaps are diagnostic heuristics, not confirmed "
            "false positives, track fragmentation, or identity switches. Sampled video "
            "decoding checks first/middle/last frames only. Input frame totals come from "
            "video-container metadata and can be approximate."
        ),
        "contact_sheet": str(contact_sheet),
        "per_video": public_rows,
    }
    json_path = output_root / "tracking_verification.json"
    csv_path = output_root / "tracking_verification.csv"
    version = 2
    while json_path.exists() or csv_path.exists():
        json_path = output_root / f"tracking_verification_v{version}.json"
        csv_path = output_root / f"tracking_verification_v{version}.csv"
        version += 1
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    columns = [key for key, value in public_rows[0].items() if not isinstance(value, (list, dict))] if public_rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in public_rows)
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, default=ROOT / "Dataset" / "videos")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "ai_pseudo_audit_20261201" / "bytetrack",
    )
    args = parser.parse_args()
    print(verify_run(args.video_dir, args.output))


if __name__ == "__main__":
    main()
