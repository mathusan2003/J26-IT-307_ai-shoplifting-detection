"""Prepare, validate, split, and report manual tracking ground truth."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from src.ground_truth import (
    ACCEPTED_STATUSES,
    create_sequence_template,
    create_split_manifest,
    sequence_progress_summary,
    validate_tracking_sequence,
    validate_sequence_image_paths,
)


def _has_audited_review(record: dict[str, Any]) -> bool:
    status = record.get("review_status")
    reviewer = record.get("reviewer")
    reviewed_at = record.get("reviewed_at")
    if (
        not isinstance(status, str)
        or status not in ACCEPTED_STATUSES
        or not isinstance(reviewer, str)
        or not reviewer.strip()
        or not isinstance(reviewed_at, str)
    ):
        return False
    try:
        timestamp = datetime.fromisoformat(reviewed_at)
    except ValueError:
        return False
    return timestamp.tzinfo is not None


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _sequence_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        sequences = payload
    elif isinstance(payload, dict) and isinstance(payload.get("sequences"), list):
        sequences = payload["sequences"]
    else:
        raise ValueError("input must be a sequence list or an object with a sequences list")
    if any(not isinstance(sequence, dict) for sequence in sequences):
        raise ValueError("every sequence entry must be an object")
    return sequences


def _report_sequences(paths: list[Path]) -> dict[str, Any]:
    totals: dict[str, Any] = {
        "sequence_count": 0,
        "frame_count": 0,
        "person_annotation_count": 0,
        "review_status_counts": {},
        "verified_person_annotations": 0,
        "unverified_frames": 0,
        "corrected_frames": 0,
        "rejected_frames": 0,
        "split_counts": {"train": 0, "val": 0, "test": 0, "unassigned": 0},
        "test_sequences_ready_for_evaluation": 0,
        "sequence_errors": [],
    }
    for path in paths:
        document = _read_json(path)
        if not isinstance(document, dict):
            raise ValueError(f"{path} must contain one sequence object")
        totals["sequence_count"] += 1
        frames = document.get("frames", [])
        if isinstance(frames, list):
            totals["frame_count"] += len(frames)
            for frame in frames:
                if not isinstance(frame, dict):
                    continue
                frame_status_value = frame.get("review_status", "INVALID")
                frame_status = frame_status_value if isinstance(frame_status_value, str) else "INVALID"
                counts = totals["review_status_counts"]
                counts[frame_status] = counts.get(frame_status, 0) + 1
                tracks = frame.get("tracks", [])
                if not isinstance(tracks, list):
                    continue
                for track in tracks:
                    if not isinstance(track, dict):
                        continue
                    totals["person_annotation_count"] += 1
                    status_value = track.get("review_status", "INVALID")
                    status = status_value if isinstance(status_value, str) else "INVALID"
                    counts[status] = counts.get(status, 0) + 1
                    if _has_audited_review(track):
                        totals["verified_person_annotations"] += 1
                if frame.get("review_status") not in {"VERIFIED", "CORRECTED"} or any(
                    not isinstance(track, dict)
                    or track.get("review_status") not in {"VERIFIED", "CORRECTED", "REJECTED"}
                    for track in tracks
                ):
                    totals["unverified_frames"] += 1
                if frame.get("review_status") == "CORRECTED" or any(
                    isinstance(track, dict) and track.get("review_status") == "CORRECTED"
                    for track in tracks
                ):
                    totals["corrected_frames"] += 1
                if frame.get("review_status") == "REJECTED":
                    totals["rejected_frames"] += 1

        errors = validate_tracking_sequence(document, require_evaluable=True)
        split = document.get("split")
        if split in totals["split_counts"]:
            totals["split_counts"][split] += 1
        else:
            totals["split_counts"]["unassigned"] += 1
        if split != "test":
            errors.append("sequence split must be test for evaluation")
        if errors:
            totals["sequence_errors"].append(
                {"path": str(path), "camera_id": document.get("camera_id"),
                 "sequence_id": document.get("sequence_id"), "errors": errors}
            )
        else:
            totals["test_sequences_ready_for_evaluation"] += 1
    return totals


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    template = commands.add_parser("template", help="create an unreviewed sequence template")
    template.add_argument("frame_manifest", type=Path)
    template.add_argument("output", type=Path)
    template.add_argument("--camera-id", required=True)
    template.add_argument("--sequence-id", required=True)

    extract = commands.add_parser(
        "extract-video",
        help="extract an ordered frame sample and create an unreviewed sequence template",
    )
    extract.add_argument("video", type=Path)
    extract.add_argument("output_directory", type=Path)
    extract.add_argument("--camera-id", required=True)
    extract.add_argument("--sequence-id", required=True)
    extract.add_argument("--every-seconds", type=float, default=1.0)

    split = commands.add_parser("split", help="assign whole camera/sequence groups")
    split.add_argument("sequences", type=Path, help="JSON list or object with a sequences list")
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--train-ratio", type=float, default=0.70)
    split.add_argument("--val-ratio", type=float, default=0.15)
    split.add_argument("--test-ratio", type=float, default=0.15)

    validate = commands.add_parser("validate", help="validate one sequence annotation file")
    validate.add_argument("sequence", type=Path)
    validate.add_argument("--for-evaluation", action="store_true")
    validate.add_argument("--check-images", action="store_true")

    report = commands.add_parser("report", help="report verified annotations and GT readiness")
    report.add_argument(
        "--review-package",
        type=Path,
        default=MODULE_ROOT / "annotation_reviews" / "cam-review-seed42",
    )
    report.add_argument("--sequences", type=Path, nargs="*", default=[])
    report.add_argument(
        "--sequence-root",
        type=Path,
        help="summarize all sequence JSON files under this directory, including split assignments",
    )
    report.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "template":
        manifest = _read_json(args.frame_manifest)
        frames = manifest.get("frames") if isinstance(manifest, dict) else manifest
        if not isinstance(frames, list):
            raise ValueError("frame manifest must be a list or contain a frames list")
        template = create_sequence_template(args.camera_id, args.sequence_id, frames)
        _write_new_json(args.output, template)
        print(f"Created unreviewed template for {args.camera_id}/{args.sequence_id}: {args.output}")
        return 0
    if args.command == "extract-video":
        if not args.video.is_file():
            raise FileNotFoundError(f"video does not exist: {args.video}")
        if not math.isfinite(args.every_seconds) or args.every_seconds <= 0:
            raise ValueError("--every-seconds must be a finite positive number")
        if args.output_directory.exists():
            raise FileExistsError(f"refusing to overwrite existing output directory: {args.output_directory}")
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required for extract-video; install this module's requirements") from exc

        args.output_directory.mkdir(parents=True)
        frame_directory = args.output_directory / "frames"
        frame_directory.mkdir()
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"could not open video: {args.video}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError(f"video reports invalid FPS: {fps}")
        interval_frames = max(1, int(round(args.every_seconds * fps)))
        manifest: list[dict[str, Any]] = []
        frame_number = 0
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if frame_number % interval_frames == 0:
                    timestamp_ms = int(round(frame_number * 1000 / fps))
                    hours, remainder = divmod(timestamp_ms, 3_600_000)
                    minutes, remainder = divmod(remainder, 60_000)
                    seconds, milliseconds = divmod(remainder, 1000)
                    filename = f"frame_{frame_number:08d}.jpg"
                    destination = frame_directory / filename
                    if not cv2.imwrite(str(destination), image):
                        raise OSError(f"could not write extracted frame: {destination}")
                    height, width = image.shape[:2]
                    manifest.append(
                        {
                            "frame_number": frame_number,
                            "timestamp": f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}",
                            "image": f"frames/{filename}",
                            "image_width": int(width),
                            "image_height": int(height),
                        }
                    )
                frame_number += 1
        finally:
            capture.release()
        if not manifest:
            raise ValueError(f"video contains no readable frames: {args.video}")
        sequence = create_sequence_template(args.camera_id, args.sequence_id, manifest)
        sequence["source_video_name"] = args.video.name
        sequence["frame_sampling_interval_ms"] = int(round(args.every_seconds * 1000))
        _write_new_json(args.output_directory / "sequence.json", sequence)
        _write_new_json(args.output_directory / "frame_manifest.json", {"frames": manifest})
        print(
            f"Created {len(manifest)} unreviewed frames for "
            f"{args.camera_id}/{args.sequence_id} in {args.output_directory}"
        )
        return 0
    if args.command == "split":
        sequences = _sequence_list(_read_json(args.sequences))
        manifest = create_split_manifest(
            sequences,
            seed=args.seed,
            ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        )
        _write_new_json(args.output, manifest)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "validate":
        document = _read_json(args.sequence)
        errors = validate_tracking_sequence(document, require_evaluable=args.for_evaluation)
        if args.check_images:
            errors.extend(validate_sequence_image_paths(document, args.sequence.parent))
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
        return 0 if not errors else 1
    if args.command == "report":
        from src.ground_truth import review_package_summary

        if args.sequence_root:
            sequences = sequence_progress_summary(args.sequence_root)
        else:
            sequences = _report_sequences(args.sequences)
        result = {
            "legacy_image_review_package": review_package_summary(args.review_package),
            "sequence_tracking_ground_truth": sequences,
        }
        rendered = json.dumps(result, indent=2)
        if args.output:
            _write_new_json(args.output, result)
            print(f"Wrote report: {args.output}")
        else:
            print(rendered)
        return 0
    raise ValueError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
