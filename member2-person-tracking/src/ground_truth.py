"""Validation and reporting helpers for human-reviewed tracking annotations."""
from __future__ import annotations

import csv
import json
import math
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ANNOTATION_STATUSES = {"UNREVIEWED", "VERIFIED", "CORRECTED", "REJECTED"}
ACCEPTED_STATUSES = {"VERIFIED", "CORRECTED"}
DATASET_SPLITS = {"train", "val", "test"}
SEQUENCE_SCHEMA_VERSION = 2
VISIBILITY_STATUSES = {"FULL", "PARTIAL"}
OCCLUSION_STATUSES = {"NONE", "PARTIAL", "HEAVY"}
ELAPSED_TIMESTAMP = re.compile(r"^(\d+):([0-5]\d):([0-5]\d)(?:\.(\d{1,3}))?$")


def _timestamp_seconds(value: Any, label: str, errors: list[str]) -> float | None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{label} must be a non-empty timestamp")
        return None
    match = ELAPSED_TIMESTAMP.fullmatch(value)
    if match:
        hours, minutes, seconds, milliseconds = match.groups()
        return (
            int(hours) * 3600
            + int(minutes) * 60
            + int(seconds)
            + int((milliseconds or "0").ljust(3, "0")) / 1000
        )
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        errors.append(f"{label} must be elapsed HH:MM:SS.mmm or ISO 8601")
        return None
    if parsed.tzinfo is None:
        errors.append(f"{label} ISO 8601 timestamp must include a timezone")
        return None
    return parsed.timestamp()


def _review_errors(record: dict[str, Any], label: str, errors: list[str]) -> str | None:
    status = record.get("review_status")
    if not isinstance(status, str) or status not in ANNOTATION_STATUSES:
        errors.append(f"{label} has unsupported review_status {status!r}")
        return None
    reviewer = record.get("reviewer")
    reviewed_at = record.get("reviewed_at")
    if status == "UNREVIEWED":
        if reviewer or reviewed_at:
            errors.append(f"{label} is UNREVIEWED but has reviewer/timestamp data")
        return status
    if not isinstance(reviewer, str) or not reviewer.strip():
        errors.append(f"{label} {status} decision requires a reviewer")
    if not isinstance(reviewed_at, str) or not reviewed_at.strip():
        errors.append(f"{label} {status} decision requires reviewed_at")
    else:
        try:
            timestamp = datetime.fromisoformat(reviewed_at)
        except ValueError:
            errors.append(f"{label} reviewed_at must be an ISO 8601 timestamp")
        else:
            if timestamp.tzinfo is None:
                errors.append(f"{label} reviewed_at must include a timezone")
    return status


def validate_tracking_sequence(
    document: Any,
    *,
    require_evaluable: bool = False,
) -> list[str]:
    """Return schema, identity, geometry, and review-completeness errors."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["sequence document must be a JSON object"]
    schema_version = document.get("schema_version")
    if type(schema_version) is not int or schema_version not in {1, SEQUENCE_SCHEMA_VERSION}:
        errors.append(f"schema_version must be 1 or {SEQUENCE_SCHEMA_VERSION}")
        return errors
    version_two = schema_version == SEQUENCE_SCHEMA_VERSION
    for field in ("camera_id", "sequence_id"):
        if not isinstance(document.get(field), str) or not document[field].strip():
            errors.append(f"{field} must be a non-empty string")
    split = document.get("split")
    if split is not None and (not isinstance(split, str) or split not in DATASET_SPLITS):
        errors.append(f"split must be one of {sorted(DATASET_SPLITS)} or null")

    identities: set[int] = set()
    if version_two:
        identity_rows = document.get("identities")
        if not isinstance(identity_rows, list):
            errors.append("identities must be a list")
        else:
            for index, identity in enumerate(identity_rows):
                if not isinstance(identity, dict):
                    errors.append(f"identities[{index}] must be an object")
                    continue
                person_id = identity.get("person_id")
                if isinstance(person_id, bool) or not isinstance(person_id, int) or person_id < 1:
                    errors.append(f"identities[{index}].person_id must be a positive integer")
                elif person_id in identities:
                    errors.append(f"duplicate identity person_id {person_id}")
                else:
                    identities.add(person_id)

    frames = document.get("frames")
    if not isinstance(frames, list) or not frames:
        errors.append("frames must be a non-empty list")
        return errors

    seen_frame_ids: set[int] = set()
    previous_frame_id: int | None = None
    previous_timestamp: float | None = None
    for frame_index, frame in enumerate(frames):
        label = f"frames[{frame_index}]"
        if not isinstance(frame, dict):
            errors.append(f"{label} must be an object")
            continue
        frame_id = frame.get("frame_number") if version_two else frame.get("frame_id")
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            frame_key = "frame_number" if version_two else "frame_id"
            errors.append(f"{label}.{frame_key} must be a non-negative integer")
        elif frame_id in seen_frame_ids:
            errors.append(f"duplicate frame_id {frame_id}")
        else:
            seen_frame_ids.add(frame_id)
            if version_two and previous_frame_id is not None and frame_id <= previous_frame_id:
                errors.append(f"{label}.frame_number must be strictly increasing")
            previous_frame_id = frame_id

        frame_status = _review_errors(frame, label, errors)
        if require_evaluable and frame_status not in ACCEPTED_STATUSES:
            errors.append(f"{label} must be VERIFIED or CORRECTED for evaluation")
        image_width = image_height = None
        if version_two:
            timestamp_seconds = _timestamp_seconds(
                frame.get("timestamp"), f"{label}.timestamp", errors
            )
            if timestamp_seconds is not None:
                if previous_timestamp is not None and timestamp_seconds <= previous_timestamp:
                    errors.append(f"{label}.timestamp must be strictly increasing")
                previous_timestamp = timestamp_seconds
            image = frame.get("image")
            if not isinstance(image, str) or not image.strip():
                errors.append(f"{label}.image must be a non-empty relative path")
            image_width, image_height = frame.get("image_width"), frame.get("image_height")
            for field, value in (("image_width", image_width), ("image_height", image_height)):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    errors.append(f"{label}.{field} must be a positive integer")
        tracks = frame.get("tracks")
        if not isinstance(tracks, list):
            errors.append(f"{label}.tracks must be a list")
            continue

        seen_ids: set[int] = set()
        seen_boxes: set[tuple[float, float, float, float]] = set()
        for track_index, track in enumerate(tracks):
            track_label = f"{label}.tracks[{track_index}]"
            if not isinstance(track, dict):
                errors.append(f"{track_label} must be an object")
                continue
            track_status = _review_errors(track, track_label, errors)
            person_id = track.get("person_id")
            if person_id is None and not version_two and track_status not in {"UNREVIEWED", "REJECTED"}:
                errors.append(f"{track_label} requires a positive integer person_id")
            elif person_id is not None:
                if isinstance(person_id, bool) or not isinstance(person_id, int) or person_id < 1:
                    errors.append(f"{track_label}.person_id must be a positive integer or null")
                elif person_id in seen_ids:
                    errors.append(f"{label} has duplicate person_id {person_id}")
                else:
                    seen_ids.add(person_id)

            if version_two:
                if person_id is not None and person_id not in identities:
                    errors.append(f"{track_label}.person_id {person_id} is missing from identities")
                visibility = track.get("visibility_status")
                if not isinstance(visibility, str) or visibility not in VISIBILITY_STATUSES:
                    errors.append(
                        f"{track_label}.visibility_status must be one of {sorted(VISIBILITY_STATUSES)}"
                    )
                occlusion = track.get("occlusion_status")
                if not isinstance(occlusion, str) or occlusion not in OCCLUSION_STATUSES:
                    errors.append(
                        f"{track_label}.occlusion_status must be one of {sorted(OCCLUSION_STATUSES)}"
                    )
                bbox = track.get("bbox_xywh")
                bbox_field = "bbox_xywh"
            else:
                bbox = track.get("bbox")
                bbox_field = "bbox"
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                expected = "[x, y, width, height]" if version_two else "[x1, y1, x2, y2]"
                errors.append(f"{track_label}.{bbox_field} must contain {expected}")
                continue
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in bbox):
                errors.append(f"{track_label}.{bbox_field} coordinates must be finite numbers")
                continue
            first, second, third, fourth = (float(value) for value in bbox)
            if not all(math.isfinite(value) for value in (first, second, third, fourth)):
                errors.append(f"{track_label}.{bbox_field} coordinates must be finite numbers")
            elif version_two:
                if first < 0 or second < 0 or third <= 0 or fourth <= 0:
                    errors.append(f"{track_label}.bbox_xywh must have non-negative origin and positive area")
                elif (
                    isinstance(image_width, int)
                    and isinstance(image_height, int)
                    and (first + third > image_width or second + fourth > image_height)
                ):
                    errors.append(f"{track_label}.bbox_xywh extends outside the frame")
            elif first < 0 or second < 0 or third <= first or fourth <= second:
                errors.append(f"{track_label}.bbox must have non-negative origin and positive area")
            box_key = tuple(float(value) for value in bbox)
            if box_key in seen_boxes:
                errors.append(f"{label} contains duplicate bounding boxes")
            seen_boxes.add(box_key)
            if require_evaluable and track_status == "UNREVIEWED":
                errors.append(f"{track_label} is UNREVIEWED")
    return errors


def sequence_to_evaluation_frames(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Return only human-accepted identities in a completely reviewed sequence."""
    errors = validate_tracking_sequence(document, require_evaluable=True)
    if errors:
        raise ValueError("; ".join(errors))
    version_two = document.get("schema_version") == SEQUENCE_SCHEMA_VERSION
    result: list[dict[str, Any]] = []
    for frame in document["frames"]:
        tracks = []
        for track in frame["tracks"]:
            if track["review_status"] not in ACCEPTED_STATUSES:
                continue
            if version_two:
                x1, y1, width, height = (float(value) for value in track["bbox_xywh"])
                x2, y2 = x1 + width, y1 + height
            else:
                x1, y1, x2, y2 = (float(value) for value in track["bbox"])
            tracks.append(
                {
                    "person_id": track["person_id"],
                    "bbox": [x1, y1, x2, y2],
                    "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                }
            )
        frame_id = frame["frame_number"] if version_two else frame["frame_id"]
        result.append({"frame_id": frame_id, "tracks": tracks})
    return result


def create_sequence_template(
    camera_id: str,
    sequence_id: str,
    frame_manifest: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Create an unreviewed sequence template without candidate labels."""
    if (
        not isinstance(camera_id, str)
        or not camera_id.strip()
        or not isinstance(sequence_id, str)
        or not sequence_id.strip()
    ):
        raise ValueError("camera_id and sequence_id must be non-empty")
    if not frame_manifest:
        raise ValueError("frame manifest must contain at least one frame")
    frames: list[dict[str, Any]] = []
    seen_frame_ids: set[int] = set()
    for index, item in enumerate(frame_manifest):
        if not isinstance(item, dict):
            raise ValueError(f"frame manifest entry {index} must be an object")
        frame_id = item.get("frame_number", item.get("frame_id"))
        image = item.get("image")
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError(f"frame manifest entry {index} has an invalid frame_number")
        if frame_id in seen_frame_ids:
            raise ValueError(f"duplicate frame_number {frame_id}")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"frame manifest entry {index} needs an image path")
        timestamp = item.get("timestamp")
        timestamp_errors: list[str] = []
        if _timestamp_seconds(timestamp, f"frame manifest entry {index}.timestamp", timestamp_errors) is None:
            raise ValueError("; ".join(timestamp_errors))
        image_width, image_height = item.get("image_width"), item.get("image_height")
        if (
            isinstance(image_width, bool)
            or not isinstance(image_width, int)
            or image_width <= 0
            or isinstance(image_height, bool)
            or not isinstance(image_height, int)
            or image_height <= 0
        ):
            raise ValueError(f"frame manifest entry {index} needs positive image_width and image_height")
        seen_frame_ids.add(frame_id)
        frames.append(
            {
                "frame_number": frame_id,
                "timestamp": timestamp,
                "image": image,
                "image_width": image_width,
                "image_height": image_height,
                "review_status": "UNREVIEWED",
                "reviewer": "",
                "reviewed_at": None,
                "tracks": [],
            }
        )
    return {
        "schema_version": SEQUENCE_SCHEMA_VERSION,
        "camera_id": camera_id.strip(),
        "sequence_id": sequence_id.strip(),
        "split": None,
        "identities": [],
        "frames": frames,
    }


def create_split_manifest(
    sequences: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, Any]:
    """Assign whole camera/sequence groups to train, val, or test."""
    if any(not math.isfinite(ratio) or ratio < 0 for ratio in ratios):
        raise ValueError("split ratios must be finite and non-negative")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split ratios must sum to 1")
    if sum(ratio > 0 for ratio in ratios) > 1 and len(sequences) < 3:
        raise ValueError("at least three camera/sequence groups are required for train/val/test splits")
    keys: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    for index, sequence in enumerate(sequences):
        if not isinstance(sequence, dict):
            raise ValueError(f"sequence {index} must be an object")
        camera_id, sequence_id = sequence.get("camera_id"), sequence.get("sequence_id")
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError(f"sequence {index} has no camera_id")
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise ValueError(f"sequence {index} has no sequence_id")
        key = (camera_id.strip(), sequence_id.strip())
        if key in seen:
            raise ValueError(f"duplicate camera/sequence group {key!r}")
        seen.add(key)
        frames = sequence.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError(f"sequence {key!r} must contain a non-empty frames list")
        keys.append((key[0], key[1], len(frames)))
    if len(keys) < 3 and sum(ratio > 0 for ratio in ratios) > 1:
        raise ValueError("at least three camera/sequence groups are required for train/val/test splits")
    if not keys:
        raise ValueError("at least one sequence is required")

    split_names = ("train", "val", "test")
    raw_counts = [ratio * len(keys) for ratio in ratios]
    counts = [math.floor(value) for value in raw_counts]
    remainder = len(keys) - sum(counts)
    for index in sorted(range(3), key=lambda item: raw_counts[item] - counts[item], reverse=True)[:remainder]:
        counts[index] += 1
    for index, ratio in enumerate(ratios):
        if ratio > 0 and counts[index] == 0:
            donor = max(
                (candidate for candidate in range(3) if counts[candidate] > 1),
                key=lambda candidate: counts[candidate],
                default=None,
            )
            if donor is None:
                raise ValueError("not enough sequences to populate every non-zero split")
            counts[donor] -= 1
            counts[index] += 1

    ordered = sorted(keys, key=lambda row: (row[0], row[1]))
    generator = random.Random(seed)
    generator.shuffle(ordered)
    assignments: list[dict[str, str | int]] = []
    offset = 0
    for split_name, count in zip(split_names, counts):
        for camera_id, sequence_id, frame_count in ordered[offset : offset + count]:
            assignments.append(
                {
                    "camera_id": camera_id,
                    "sequence_id": sequence_id,
                    "split": split_name,
                    "frame_count": frame_count,
                }
            )
        offset += count
    return {"schema_version": 1, "seed": seed, "assignments": assignments}


def get_split_assignment(manifest: Any, camera_id: str, sequence_id: str) -> str:
    """Find a unique split assignment for one camera/sequence pair."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("split manifest must be an object with schema_version 1")
    assignments = manifest.get("assignments")
    if not isinstance(assignments, list):
        raise ValueError("split manifest assignments must be a list")
    matches = [
        row
        for row in assignments
        if isinstance(row, dict)
        and row.get("camera_id") == camera_id
        and row.get("sequence_id") == sequence_id
    ]
    if len(matches) != 1 or matches[0].get("split") not in DATASET_SPLITS:
        raise ValueError(f"no unique valid split assignment for {camera_id}/{sequence_id}")
    return matches[0]["split"]


def review_package_summary(package: Path) -> dict[str, Any]:
    """Summarize legacy image-review decisions without promoting them to GT."""
    manifest_path = package / "review_manifest.csv"
    decisions_path = package / "review_decisions.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing review manifest: {manifest_path}")
    if not decisions_path.is_file():
        raise FileNotFoundError(f"missing review decisions: {decisions_path}")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    if not isinstance(decisions, dict):
        raise ValueError(f"{decisions_path} must contain a JSON object")

    statuses: dict[str, int] = {}
    eligible_images = 0
    bulk_unverified = 0
    for row in manifest_rows:
        review_id = row.get("review_id", "")
        decision = decisions.get(review_id, {})
        status_value = decision.get("status", "UNREVIEWED") if isinstance(decision, dict) else "UNREVIEWED"
        status = status_value if isinstance(status_value, str) else "INVALID"
        statuses[status] = statuses.get(status, 0) + 1
        if isinstance(decision, dict) and decision.get("bulk_ai_approved"):
            bulk_unverified += 1
            continue
        reviewer = decision.get("reviewer") if isinstance(decision, dict) else None
        reviewed_at = decision.get("updated_at") if isinstance(decision, dict) else None
        if (
            status in {"APPROVED", "CORRECTED"}
            and isinstance(reviewer, str)
            and reviewer.strip()
            and isinstance(reviewed_at, str)
        ):
            try:
                timestamp = datetime.fromisoformat(reviewed_at)
            except (TypeError, ValueError):
                continue
            if timestamp.tzinfo is not None:
                eligible_images += 1
    return {
        "sample_count": len(manifest_rows),
        "legacy_review_status_counts": statuses,
        "reviewed_samples": sum(
            isinstance(decisions.get(row.get("review_id", "")), dict)
            and decisions[row.get("review_id", "")].get("status") in {
                "APPROVED", "CORRECTED", "REJECTED", "NEEDS_REVIEW"
            }
            for row in manifest_rows
        ),
        "bulk_approved_unverified": bulk_unverified,
        "corrected_samples": statuses.get("CORRECTED", 0),
        "rejected_samples": statuses.get("REJECTED", 0),
        "unverified_samples": len(manifest_rows) - eligible_images,
        "verified_image_annotations": eligible_images,
        "reviewer_and_timestamp_attributed_image_decisions": eligible_images,
        "tracking_ground_truth_sequences": 0,
        "note": (
            "Image review labels have no persistent person IDs or sequence-level "
            "tracking annotations and are not tracking ground truth."
        ),
    }


def validate_sequence_image_paths(document: Any, sequence_directory: Path) -> list[str]:
    """Check that every frame image exists inside its sequence directory."""
    errors: list[str] = []
    if not isinstance(document, dict) or not isinstance(document.get("frames"), list):
        return ["sequence document has no frames list"]
    root = sequence_directory.resolve()
    for index, frame in enumerate(document["frames"]):
        if not isinstance(frame, dict):
            continue
        image = frame.get("image")
        if not isinstance(image, str) or not image.strip():
            continue
        relative = Path(image)
        if relative.is_absolute():
            errors.append(f"frames[{index}].image must be relative to the sequence directory")
            continue
        resolved = (root / relative).resolve()
        if root not in resolved.parents:
            errors.append(f"frames[{index}].image escapes the sequence directory")
        elif not resolved.is_file():
            errors.append(f"frames[{index}].image does not exist: {image}")
    return errors


def sequence_progress_summary(sequence_directory: Path) -> dict[str, Any]:
    """Summarize sequence annotation progress without treating drafts as ground truth."""
    split_path = sequence_directory / "split_manifest.json"
    split_manifest: Any = None
    if split_path.is_file():
        try:
            split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            split_manifest = None

    totals: dict[str, Any] = {
        "total_sequences": 0,
        "total_frames": 0,
        "people_annotated": 0,
        "verified_frames": 0,
        "unverified_frames": 0,
        "corrected_frames": 0,
        "rejected_frames": 0,
        "verified_person_annotations": 0,
        "training_sequences": 0,
        "validation_sequences": 0,
        "held_out_test_sequences": 0,
        "test_sequences_ready_for_evaluation": 0,
        "evaluation_ready": False,
        "quality_errors": [],
    }
    if not sequence_directory.is_dir():
        return totals

    seen_groups: set[tuple[str, str]] = set()
    for path in sorted(sequence_directory.rglob("*.json")):
        if path.name == "split_manifest.json":
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            totals["quality_errors"].append({"path": str(path), "errors": [str(exc)]})
            continue
        if not isinstance(document, dict) or not isinstance(document.get("frames"), list):
            continue
        totals["total_sequences"] += 1
        frames = document["frames"]
        totals["total_frames"] += len(frames)
        camera_id, sequence_id = document.get("camera_id"), document.get("sequence_id")
        if isinstance(camera_id, str) and isinstance(sequence_id, str):
            group = (camera_id, sequence_id)
            if group in seen_groups:
                errors = [f"duplicate camera/sequence group {camera_id}/{sequence_id}"]
                totals["quality_errors"].append(
                    {"path": str(path), "camera_id": camera_id, "sequence_id": sequence_id, "errors": errors}
                )
            seen_groups.add(group)

        split = document.get("split")
        if split is None and split_manifest is not None and isinstance(camera_id, str) and isinstance(sequence_id, str):
            try:
                split = get_split_assignment(split_manifest, camera_id, sequence_id)
            except ValueError:
                split = None
        split_counter = {
            "train": "training_sequences",
            "val": "validation_sequences",
            "test": "held_out_test_sequences",
        }
        if split in split_counter:
            totals[split_counter[split]] += 1

        frame_is_unverified = False
        for frame in frames:
            if not isinstance(frame, dict):
                frame_is_unverified = True
                continue
            tracks = frame.get("tracks", [])
            if not isinstance(tracks, list):
                tracks = []
                frame_is_unverified = True
            totals["people_annotated"] += sum(isinstance(track, dict) for track in tracks)
            frame_status = frame.get("review_status")
            track_statuses = [
                track.get("review_status", "UNREVIEWED")
                for track in tracks
                if isinstance(track, dict)
            ]
            if frame_status == "REJECTED":
                totals["rejected_frames"] += 1
            if frame_status == "CORRECTED" or "CORRECTED" in track_statuses:
                totals["corrected_frames"] += 1
            reviewed_frame = frame_status in ACCEPTED_STATUSES and all(
                isinstance(status, str) and status in ACCEPTED_STATUSES | {"REJECTED"}
                for status in track_statuses
            )
            if reviewed_frame:
                totals["verified_frames"] += 1
            else:
                totals["unverified_frames"] += 1
                frame_is_unverified = True
            for track in tracks:
                if isinstance(track, dict) and track.get("review_status") in ACCEPTED_STATUSES:
                    totals["verified_person_annotations"] += 1

        errors = validate_tracking_sequence(document, require_evaluable=True)
        if split != "test":
            errors.append("sequence is not assigned to the held-out test split")
        if errors:
            totals["quality_errors"].append(
                {
                    "path": str(path),
                    "camera_id": camera_id,
                    "sequence_id": sequence_id,
                    "errors": errors,
                }
            )
        elif not frame_is_unverified:
            totals["test_sequences_ready_for_evaluation"] += 1

    totals["evaluation_ready"] = totals["test_sequences_ready_for_evaluation"] > 0
    return totals
