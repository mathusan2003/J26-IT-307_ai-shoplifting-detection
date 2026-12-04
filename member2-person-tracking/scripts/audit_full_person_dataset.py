"""Audit local person-detection image candidates and build a pseudo-label dataset.

The audit compares the local COCO YOLOv8n person detector with the project's
person-only fine-tune. Their outputs are evidence for pseudo-labeling, not
ground truth; the checkpoints share a model family and may share training bias.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CONFIDENCE_THRESHOLD = 0.15
STRONG_CONFIDENCE = 0.60
MATCH_IOU = 0.50
CONSENSUS_IOU = 0.55
DUPLICATE_IOU = 0.85

SOURCES = (
    ("cam multi-person", ROOT / "Dataset" / "cam multi-person", "core_labeled"),
    ("yolo_cam_multiperson", ROOT / "Dataset" / "yolo_cam_multiperson" / "images", "prepared_copy"),
    ("yolo", ROOT / "Dataset" / "yolo", "prepared_unknown_provenance"),
    ("images", ROOT / "Dataset" / "images", "unlabeled"),
    ("someone in camera", ROOT / "Dataset" / "someone in camera", "unlabeled"),
    ("no one in camera", ROOT / "Dataset" / "no one in camera", "unlabeled"),
)
EXCLUDED_SOURCES = {
    "Shoplifting": "7,623 64x64 classification-style images; too small for reliable person boxes.",
    "videos": "Video sources are excluded from this image audit and dataset preparation.",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label_path(image: Path) -> Path | None:
    parts = image.parts
    image_indices = [index for index, part in enumerate(parts) if part.lower() == "images"]
    if image_indices:
        index = image_indices[-1]
        candidate = Path(*parts[:index], "labels", *parts[index + 1 :]).with_suffix(".txt")
        if candidate.is_file():
            return candidate
    adjacent = image.with_suffix(".txt")
    return adjacent if adjacent.is_file() else None


def validate_yolo_labels(text: str) -> list[list[float]]:
    boxes = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        fields = raw.split()
        if len(fields) != 5:
            raise ValueError(f"line {line_number}: expected 5 YOLO fields")
        try:
            values = [float(field) for field in fields]
        except ValueError as exc:
            raise ValueError(f"line {line_number}: non-numeric YOLO value") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"line {line_number}: values must be finite")
        class_id, x_center, y_center, width, height = values
        if class_id != 0:
            raise ValueError(f"line {line_number}: expected person class ID 0")
        if not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
            raise ValueError(f"line {line_number}: coordinates must be normalized")
        if width <= 0 or height <= 0:
            raise ValueError(f"line {line_number}: box width and height must be positive")
        if (
            x_center - width / 2 < -1e-6
            or y_center - height / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center + height / 2 > 1 + 1e-6
        ):
            raise ValueError(f"line {line_number}: box extends outside image")
        boxes.append(values)
    return boxes


def xywhn_to_xyxy(box: list[float], width: int, height: int) -> list[float]:
    _, center_x, center_y, box_width, box_height = box
    return [
        (center_x - box_width / 2) * width,
        (center_y - box_height / 2) * height,
        (center_x + box_width / 2) * width,
        (center_y + box_height / 2) * height,
    ]


def box_iou(first: list[float], second: list[float]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def _greedy_matches(
    first: list[dict[str, Any]], second: list[dict[str, Any]], threshold: float
) -> list[tuple[int, int, float]]:
    pairs = []
    for first_index, a in enumerate(first):
        for second_index, b in enumerate(second):
            overlap = box_iou(a["bbox"], b["bbox"])
            if overlap >= threshold:
                pairs.append((overlap, first_index, second_index))
    pairs.sort(reverse=True)
    used_first: set[int] = set()
    used_second: set[int] = set()
    result = []
    for overlap, first_index, second_index in pairs:
        if first_index not in used_first and second_index not in used_second:
            used_first.add(first_index)
            used_second.add(second_index)
            result.append((first_index, second_index, overlap))
    return result


def _duplicate_pairs(boxes: list[list[float]]) -> list[tuple[int, int]]:
    return [
        (first, second)
        for first in range(len(boxes))
        for second in range(first + 1, len(boxes))
        if box_iou(boxes[first], boxes[second]) >= DUPLICATE_IOU
    ]


def _candidate_id(source: str, image: Path, source_root: Path) -> str:
    relative = image.relative_to(source_root)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", "__".join(relative.with_suffix("").parts))
    digest = hashlib.sha1(f"{source}:{relative.as_posix()}".encode("utf-8")).hexdigest()[:8]
    return f"{re.sub(r'[^A-Za-z0-9]+', '_', source).strip('_')}__{safe}__{digest}"


def _dhash(path: Path) -> str:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    bits = pixels[:, 1:] > pixels[:, :-1]
    return f"{sum(int(bit) << index for index, bit in enumerate(bits.flat)):016x}"


def _camera_and_sequence(stem: str) -> tuple[str, str]:
    match = re.match(r"^(Cam\d+)[_-](\d+)$", stem, re.IGNORECASE)
    if not match:
        return "unknown", "unknown"
    return match.group(1).capitalize(), match.group(2)


def _label_as_yolo(boxes: list[list[float]], width: int, height: int) -> list[str]:
    lines = []
    for x1, y1, x2, y2 in boxes:
        center_x = (x1 + x2) / 2 / width
        center_y = (y1 + y2) / 2 / height
        box_width = (x2 - x1) / width
        box_height = (y2 - y1) / height
        lines.append(
            f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
        )
    return lines


def _model_predictions(result: Any, include_tv: bool = False) -> tuple[list[dict[str, Any]], list[list[float]]]:
    persons = []
    televisions = []
    if result.boxes is None:
        return persons, televisions
    for box in result.boxes:
        class_id = int(box.cls[0])
        bbox = [float(value) for value in box.xyxy[0].tolist()]
        confidence = float(box.conf[0])
        if class_id == 0:
            persons.append({"bbox": bbox, "confidence": confidence})
        elif include_tv and class_id == 62:
            televisions.append(bbox)
    return persons, televisions


def _make_record(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("invalid_image") or record.get("duplicate_of"):
        reason = "exact_duplicate" if record.get("duplicate_of") else "unreadable_or_unsuitable_image"
        flags = [reason]
        if record.get("duplicate_label_conflict"):
            flags.append("duplicate_has_conflicting_labels")
        return {
            **record,
            "status": "REJECTED",
            "annotation_count": len(record.get("label_boxes", [])),
            "matched_count_yolov8n": 0,
            "matched_count_project_finetune": 0,
            "matched_count_both_models": 0,
            "possible_missing_boxes": [],
            "possible_extra_annotation_indices": [],
            "possible_mislocalized_boxes": [],
            "model_disagreement": [],
            "duplicate_annotation_pairs": [],
            "duplicate_prediction_pairs": {"yolov8n": [], "project_finetune": []},
            "possible_display_box_indices": [],
            "empty_label_possible_people": False,
            "consensus_predictions": [],
            "duplicate_label_conflict": bool(record.get("duplicate_label_conflict")),
            "flags": flags,
            "suggested_label_lines": [],
        }
    width, height = record["width"], record["height"]
    labels = [xywhn_to_xyxy(box, width, height) for box in record["label_boxes"]]
    primary = record.get("predictions_primary", [])
    secondary = record.get("predictions_secondary", [])
    matches_a = _greedy_matches(
        [{"bbox": box} for box in labels], primary, MATCH_IOU
    )
    matches_b = _greedy_matches(
        [{"bbox": box} for box in labels], secondary, MATCH_IOU
    )
    matched_a = {a for a, _, _ in matches_a}
    matched_b = {a for a, _, _ in matches_b}
    label_supported = [
        index for index in range(len(labels))
        if index in matched_a and index in matched_b
        and primary[next(p for a, p, _ in matches_a if a == index)]["confidence"] >= STRONG_CONFIDENCE
        and secondary[next(p for a, p, _ in matches_b if a == index)]["confidence"] >= STRONG_CONFIDENCE
    ]
    consensus_matches = _greedy_matches(primary, secondary, CONSENSUS_IOU)
    consensus = []
    disagreement = []
    matched_primary = {a for a, _, _ in consensus_matches}
    matched_secondary = {b for _, b, _ in consensus_matches}
    for primary_index, secondary_index, overlap in consensus_matches:
        a, b = primary[primary_index], secondary[secondary_index]
        average_confidence = (a["confidence"] + b["confidence"]) / 2
        consensus.append(
            {
                "bbox": [
                    (first + second) / 2
                    for first, second in zip(a["bbox"], b["bbox"])
                ],
                "confidence": average_confidence,
                "primary_confidence": a["confidence"],
                "secondary_confidence": b["confidence"],
                "iou": overlap,
            }
        )
    disagreement.extend(
        {"model": "yolov8n", **primary[index]}
        for index in range(len(primary))
        if index not in matched_primary and primary[index]["confidence"] >= 0.30
    )
    disagreement.extend(
        {"model": "project_finetune", **secondary[index]}
        for index in range(len(secondary))
        if index not in matched_secondary and secondary[index]["confidence"] >= 0.30
    )
    missing = [
        item for item in consensus
        if item["primary_confidence"] >= STRONG_CONFIDENCE
        and item["secondary_confidence"] >= STRONG_CONFIDENCE
        and item["confidence"] >= STRONG_CONFIDENCE
        and max((box_iou(item["bbox"], box) for box in labels), default=0.0) < 0.30
    ]
    partially_overlapping_suggestions = [
        item for item in consensus
        if item["primary_confidence"] >= STRONG_CONFIDENCE
        and item["secondary_confidence"] >= STRONG_CONFIDENCE
        and item["confidence"] >= STRONG_CONFIDENCE
        and 0.30 <= max((box_iou(item["bbox"], box) for box in labels), default=0.0) < MATCH_IOU
    ]
    extra_annotations = [index for index in range(len(labels)) if index not in label_supported]
    duplicates = _duplicate_pairs(labels)
    duplicate_predictions = {
        "yolov8n": _duplicate_pairs([item["bbox"] for item in primary]),
        "project_finetune": _duplicate_pairs([item["bbox"] for item in secondary]),
    }
    empty_label_possible_people = not labels and any(
        item["confidence"] >= STRONG_CONFIDENCE for item in consensus
    )
    tv_risk = [
        index
        for index, prediction in enumerate(primary)
        if any(box_iou(prediction["bbox"], tv) >= 0.25 for tv in record.get("tv_boxes", []))
    ]

    flags = []
    if record.get("label_error"):
        flags.append("invalid_label")
    if extra_annotations:
        flags.append("possible_extra_annotations")
    if duplicates:
        flags.append("duplicate_or_overlapping_labels")
    if any(duplicate_predictions.values()):
        flags.append("duplicate_or_overlapping_predictions")
    if disagreement:
        flags.append("model_disagreement")
    if partially_overlapping_suggestions:
        flags.append("possible_mislocalized_annotations")
    if tv_risk:
        flags.append("possible_person_on_tv_or_display")
    if record.get("duplicate_of"):
        status = "REJECTED"
        flags.append("exact_duplicate")
    elif record.get("invalid_image"):
        status = "REJECTED"
    elif record.get("source_class") != "core_labeled":
        status = "REVIEW_REQUIRED"
        flags.append("not_in_core_camera_sequence_dataset")
    elif record.get("label_error"):
        status = "REVIEW_REQUIRED"
    elif not labels and not consensus:
        status = "REVIEW_REQUIRED"
        flags.append("empty_label_not_independently_verified")
    elif (
        extra_annotations
        or duplicates
        or any(duplicate_predictions.values())
        or disagreement
        or partially_overlapping_suggestions
        or tv_risk
    ):
        status = "REVIEW_REQUIRED"
    elif missing:
        status = "AUTO_CORRECTED"
    elif len(label_supported) == len(labels) and labels:
        status = "AUTO_ACCEPTED"
    else:
        status = "REVIEW_REQUIRED"
        flags.append("insufficient_independent_support")

    output_boxes = [list(box) for box in labels]
    if status == "AUTO_CORRECTED":
        output_boxes.extend(item["bbox"] for item in missing)
    generated_label = _label_as_yolo(output_boxes, width, height)
    return {
        **record,
        "status": status,
        "annotation_count": len(labels),
        "matched_count_yolov8n": len(matched_a),
        "matched_count_project_finetune": len(matched_b),
        "matched_count_both_models": len(label_supported),
        "possible_missing_boxes": missing,
        "possible_extra_annotation_indices": extra_annotations,
        "possible_mislocalized_boxes": partially_overlapping_suggestions,
        "model_disagreement": disagreement,
        "duplicate_annotation_pairs": duplicates,
        "duplicate_prediction_pairs": duplicate_predictions,
        "possible_display_box_indices": tv_risk,
        "empty_label_possible_people": empty_label_possible_people,
        "consensus_predictions": consensus,
        "flags": flags,
        "suggested_label_lines": generated_label,
    }


def _assign_splits(
    records: list[dict[str, Any]],
    seed: int,
    near_pairs: list[tuple[str, str, int]],
) -> dict[str, str]:
    import random

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    parent: dict[str, str] = {}

    def find(group: str) -> str:
        parent.setdefault(group, group)
        if parent[group] != group:
            parent[group] = find(parent[group])
        return parent[group]

    def union(first: str, second: str) -> None:
        root_a, root_b = find(first), find(second)
        if root_a != root_b:
            parent[root_b] = root_a

    for record in records:
        key = record["camera_group"]
        if key == "unknown":
            key = record["candidate_id"]
        groups[key].append(record)
        find(key)

    by_id = {record["candidate_id"]: record for record in records}
    for first, second, _ in near_pairs:
        union(by_id[first]["camera_group"], by_id[second]["camera_group"])

    merged_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, members in groups.items():
        merged_groups[find(key)].extend(members)
    groups = merged_groups

    targets = {"train": 0.70, "val": 0.15, "test": 0.15}
    total = len(records)
    counts = Counter()
    assignments: dict[str, str] = {}
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda item: -len(item[1]))
    for group, members in ordered:
        split = max(
            targets,
            key=lambda name: (targets[name] * total - counts[name], targets[name] * total),
        )
        assignments[group] = split
        counts[split] += len(members)
        for record in members:
            record["source_sequence"] = group
            record["split"] = split
    return assignments


def _find_near_duplicate_pairs(records: list[dict[str, Any]], max_distance: int = 2) -> list[tuple[str, str, int]]:
    buckets: dict[tuple[int, int], list[tuple[str, int, str]]] = defaultdict(list)
    pairs: dict[tuple[str, str], int] = {}
    for record in records:
        value = int(record["dhash"], 16)
        for band in range(4):
            signature = (band, (value >> (band * 16)) & 0xFFFF)
            for other_id, other_value, other_camera in buckets[signature]:
                if other_camera == record["camera_group"]:
                    continue
                distance = (value ^ other_value).bit_count()
                if distance <= max_distance:
                    pair = tuple(sorted((record["candidate_id"], other_id)))
                    pairs[pair] = distance
            buckets[signature].append(
                (record["candidate_id"], value, record["camera_group"])
            )
    return [(first, second, distance) for (first, second), distance in sorted(pairs.items())]


def _balance_splits(
    records: list[dict[str, Any]], seed: int
) -> list[tuple[str, str, int]]:
    near_pairs = _find_near_duplicate_pairs(records)
    _assign_splits(records, seed, near_pairs)
    for record in records:
        record["near_duplicate_pairs"] = [
            {"id": second if first == record["candidate_id"] else first, "distance": distance}
            for first, second, distance in near_pairs
            if record["candidate_id"] in (first, second)
        ]
    return near_pairs


def _write_dataset(
    records: list[dict[str, Any]], output: Path, seed: int
) -> dict[str, Any]:
    eligible = [
        record for record in records
        if record["source_class"] == "core_labeled"
        and record["status"] in {"AUTO_ACCEPTED", "AUTO_CORRECTED"}
        and record["suggested_label_lines"]
        and (record.get("label_valid", False) or record["status"] == "AUTO_CORRECTED")
        and not record.get("duplicate_of")
    ]
    if not eligible:
        return {
            "status": "not_prepared",
            "reason": "No core images passed the conservative pseudo-label acceptance rules.",
        }
    near_pairs = _balance_splits(eligible, seed)
    if {record["split"] for record in eligible} != {"train", "val", "test"}:
        return {
            "status": "not_prepared",
            "reason": "Camera-group split did not produce non-empty train, validation, and test sets.",
        }
    by_id = {record["candidate_id"]: record for record in eligible}
    if any(by_id[first]["split"] != by_id[second]["split"] for first, second, _ in near_pairs):
        raise RuntimeError("Near-duplicate leak detected across the prepared splits.")
    dataset_root = output / "experimental_dataset"
    if dataset_root.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {dataset_root}")

    split_counts = Counter()
    box_counts = Counter()
    for record in eligible:
        split = record["split"]
        split_counts[split] += 1
        box_counts[split] += len(record["suggested_label_lines"])
        image_name = f"{record['candidate_id']}{Path(record['image_path']).suffix.lower()}"
        image_target = dataset_root / "images" / split / image_name
        label_target = dataset_root / "labels" / split / f"{record['candidate_id']}.txt"
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(record["image_path"], image_target)
        label_target.write_text("\n".join(record["suggested_label_lines"]) + "\n", encoding="utf-8")

    yaml_path = dataset_root / "data.yaml"
    yaml_path.write_text(
        "path: " + dataset_root.resolve().as_posix() + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names: ['person']\n",
        encoding="utf-8",
    )
    return {
        "status": "prepared",
        "dataset_root": str(dataset_root),
        "data_yaml": str(yaml_path),
        "images": len(eligible),
        "splits": dict(split_counts),
        "boxes": dict(box_counts),
        "empty_labels_included": 0,
        "seed": seed,
        "grouping": "camera group; all frames from a camera are assigned to one split",
        "near_duplicate_pairs": len(near_pairs),
        "cross_split_near_duplicates": 0,
    }


def _write_report(
    output: Path,
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    dataset_summary: dict[str, Any] | None,
    model_info: dict[str, Any],
) -> None:
    counts = Counter(record["status"] for record in records)
    source_stats: dict[str, Counter[str]] = defaultdict(Counter)
    camera_stats: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        source_stats[record["source"]][record["status"]] += 1
        camera_stats[record["camera_group"]][record["status"]] += 1
    lines = [
        "# Full-dataset AI annotation audit",
        "",
        f"- Completed: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Unique images analysed: {summary['unique_images']}",
        f"- Candidate image files discovered: {summary['candidate_files']}",
        f"- Exact duplicates skipped: {summary['exact_duplicates']}",
        f"- Model A: `{model_info['primary']}`; model B: `{model_info['secondary']}`",
        "- Both detectors are YOLOv8-family checkpoints; the project fine-tune is not an independent architecture.",
        "- AI statuses are automated evidence, not human verification or ground truth.",
        f"- Preserved review decisions: {summary['review_decisions']['total']} "
        f"({summary['review_decisions']['by_status']}); bulk-approved but unverified: "
        f"{summary['review_decisions']['bulk_approved_unverified']}",
        f"- CUDA device: `{summary['gpu']}`; available VRAM before run: {summary['free_vram_gib']:.2f} GiB",
        "",
        "## Result counts",
        "",
        f"- AUTO_ACCEPTED: {counts['AUTO_ACCEPTED']}",
        f"- AUTO_CORRECTED: {counts['AUTO_CORRECTED']}",
        f"- REVIEW_REQUIRED: {counts['REVIEW_REQUIRED']}",
        f"- REJECTED: {counts['REJECTED']}",
        f"- Images with valid existing YOLO labels: {summary['valid_label_images']}",
        f"- Images with missing label files: {summary['missing_label_files']}",
        f"- Images with invalid labels: {summary['invalid_label_images']}",
        f"- Images with empty labels: {summary['empty_label_images']}",
        f"- Images with possible missing boxes: {summary['possible_missing_images']}",
        f"- Images with possible extra annotations: {summary['possible_extra_images']}",
        f"- Images with model disagreement: {summary['model_disagreement_images']}",
        f"- Images with possible duplicate boxes: {summary['duplicate_box_images']}",
        f"- Empty-label images with high-confidence people predicted: {summary['empty_label_possible_people']}",
        f"- Images with possible person-on-TV overlap: {summary['possible_display_images']}",
        f"- Near-duplicate image pairs across camera groups: {summary['near_duplicate_pairs']}",
        "",
        "## Source inventory and selection",
        "",
        "| Source | Audited unique images | AUTO_ACCEPTED | AUTO_CORRECTED | REVIEW_REQUIRED | REJECTED | Dataset use |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for source, stats in sorted(source_stats.items()):
        if source == "cam multi-person":
            use = "Core candidate; accepted/corrected only"
        elif source == "yolo_cam_multiperson":
            use = "Audited and deduplicated; prepared copy of the core source"
        else:
            use = "Audited; excluded from training (source/sequence provenance not safe)"
        lines.append(
            f"| {source} | {sum(stats.values())} | {stats['AUTO_ACCEPTED']} | {stats['AUTO_CORRECTED']} | "
            f"{stats['REVIEW_REQUIRED']} | {stats['REJECTED']} | {use} |"
        )
    lines.extend(["", "Excluded without person-box inference:", ""])
    lines.extend(f"- `{name}`: {reason}" for name, reason in EXCLUDED_SOURCES.items())
    lines.extend(
        [
            "",
            "## Camera-group results",
            "",
            "| Camera group | Images | AUTO_ACCEPTED | AUTO_CORRECTED | REVIEW_REQUIRED | REJECTED |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for camera, stats in sorted(camera_stats.items()):
        lines.append(
            f"| {camera} | {sum(stats.values())} | {stats['AUTO_ACCEPTED']} | {stats['AUTO_CORRECTED']} | "
            f"{stats['REVIEW_REQUIRED']} | {stats['REJECTED']} |"
        )
    lines.extend(["", "## Dataset preparation", ""])
    if dataset_summary and dataset_summary.get("status") == "prepared":
        lines.extend(
            [
                f"- Dataset: `{dataset_summary['dataset_root']}`",
                f"- data.yaml: `{dataset_summary['data_yaml']}`",
                f"- Images: {dataset_summary['images']}",
                f"- Split counts: `{dataset_summary['splits']}`",
                f"- Pseudo-label boxes per split: `{dataset_summary['boxes']}`",
                f"- Empty labels included: {dataset_summary['empty_labels_included']}",
                f"- Split grouping: {dataset_summary['grouping']}",
                f"- Seed: {dataset_summary['seed']}",
                "- Exact duplicate images were removed before inference.",
                "- Frames from the same camera/source sequence are kept in one split.",
                "- Near-duplicate screening uses a conservative difference-hash comparison across camera groups.",
            ]
        )
    else:
        reason = dataset_summary.get("reason", "No dataset was prepared.") if dataset_summary else "No dataset was prepared."
        lines.append(reason)
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- The second local checkpoint is project-fine-tuned from the same YOLOv8 family, not a fully independent model.",
            "- Both detectors can miss small/occluded people or mark people depicted on posters, TVs, and displays. TV overlap is flagged when detectable; posters and non-TV displays cannot be reliably identified by these models.",
            "- `AUTO_ACCEPTED` means both models support the existing boxes at the configured thresholds; it does not mean a person visually verified the image.",
            "- `AUTO_CORRECTED` adds only high-confidence boxes with cross-model agreement. Unmatched existing boxes are not removed automatically.",
            "- Empty-label images without positive cross-model evidence remain REVIEW_REQUIRED and are not placed in the training dataset; no negative is claimed verified by model non-detection alone.",
            "- Training and validation metrics on this dataset are pseudo-label metrics. The test split is also AI-annotated and is not an independent ground-truth test.",
            "- Videos, the 64x64 Shoplifting folder, and unlabeled sources with unknown source sequences are not silently included in training.",
            "",
        ]
    )
    (output / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_audit(
    output: Path,
    batch_size: int = 4,
    image_size: int = 640,
    device: str = "0",
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this audit requires the verified GPU.")
    gpu = torch.cuda.get_device_name(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    if free_bytes < 2 * 1024**3:
        raise RuntimeError(f"Less than 2 GiB free GPU memory is available: {free_bytes / 1024**3:.2f} GiB")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit output: {output}")
    output.mkdir(parents=True)

    review_package = ROOT / "annotation_reviews" / "cam-review-seed42"
    decisions_path = review_package / "review_decisions.json"
    decisions_bytes = decisions_path.read_bytes() if decisions_path.is_file() else b""
    if decisions_bytes:
        backup_path = output / "review_decisions_preserved.json"
        backup_path.write_bytes(decisions_bytes)
        backup_metadata = {
            "sha256": hashlib.sha256(decisions_bytes).hexdigest(),
            "bytes": len(decisions_bytes),
            "source": str(decisions_path),
        }
        (output / "review_decisions_backup_metadata.json").write_text(
            json.dumps(backup_metadata, indent=2) + "\n", encoding="utf-8"
        )
    else:
        backup_metadata = {"status": "no review_decisions.json found"}

    primary_path = ROOT / "models" / "yolov8n.pt"
    secondary_path = ROOT / "models" / "yolov8n_finetuned.pt"
    for path in (primary_path, secondary_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required local checkpoint is missing: {path}")
    primary_model = YOLO(str(primary_path))
    secondary_model = YOLO(str(secondary_path))
    if not any(str(name).lower() == "person" for name in primary_model.names.values()):
        raise ValueError("Primary checkpoint does not expose a person class.")
    if not any(str(name).lower() == "person" for name in secondary_model.names.values()):
        raise ValueError("Secondary checkpoint does not expose a person class.")

    manual_corrections: dict[str, Path] = {}
    manifest_path = review_package / "review_manifest.csv"
    if manifest_path.is_file() and decisions_path.is_file():
        decisions = json.loads(decisions_bytes.decode("utf-8"))
        with manifest_path.open(newline="", encoding="utf-8-sig") as file:
            for sample in csv.DictReader(file):
                decision = decisions.get(sample["review_id"], {})
                if (
                    decision.get("status") == "CORRECTED"
                    and decision.get("corrected") is True
                    and decision.get("label_file")
                ):
                    source_image = sample["source_image"]
                    correction = (review_package / decision["label_file"]).resolve()
                    if correction.is_file():
                        manual_corrections[source_image] = correction

    inventory = []
    exact_hashes: dict[str, int] = {}
    all_by_id: list[dict[str, Any]] = []
    exact_duplicates = 0
    invalid_images = 0
    missing_label_files = 0
    invalid_label_images = 0
    empty_label_images = 0
    valid_label_images = 0

    for source, source_root, source_class in SOURCES:
        if not source_root.is_dir():
            continue
        for image in sorted(
            (path for path in source_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda path: path.as_posix().lower(),
        ):
            candidate_id = _candidate_id(source, image, source_root)
            label_path = _label_path(image)
            correction = manual_corrections.get(image.name) if source == "cam multi-person" else None
            label_origin = "manual_review_correction" if correction else ("source" if label_path else "missing")
            label_error = None
            label_boxes: list[list[float]] = []
            if correction:
                label_path = correction
            if label_path:
                try:
                    label_boxes = validate_yolo_labels(label_path.read_text(encoding="utf-8-sig"))
                    valid_label_images += 1
                    if not label_boxes:
                        empty_label_images += 1
                except (UnicodeError, OSError, ValueError) as exc:
                    label_error = str(exc)
                    invalid_label_images += 1
            else:
                missing_label_files += 1
            label_hash = _sha256(label_path) if label_path and not label_error else None

            try:
                with Image.open(image) as opened:
                    width, height = opened.size
                    opened.verify()
                if min(width, height) < 128:
                    raise ValueError(f"image is too small ({width}x{height})")
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                width, height = 0, 0
                invalid_image = str(exc)
                invalid_images += 1
            else:
                invalid_image = None

            file_hash = _sha256(image)
            duplicate_of = exact_hashes.get(file_hash)
            if duplicate_of is None:
                exact_hashes[file_hash] = len(all_by_id)
            else:
                exact_duplicates += 1
            duplicate_label_conflict = False
            if duplicate_of is not None:
                canonical_label_hash = all_by_id[duplicate_of].get("label_sha256")
                duplicate_label_conflict = bool(
                    label_hash and canonical_label_hash and label_hash != canonical_label_hash
                )

            camera_group, timestamp = _camera_and_sequence(image.stem)
            record = {
                "candidate_id": candidate_id,
                "source": source,
                "source_class": source_class,
                "image_path": str(image.resolve()),
                "label_path": str(label_path.resolve()) if label_path else None,
                "label_origin": label_origin,
                "label_sha256": label_hash,
                "duplicate_label_conflict": duplicate_label_conflict,
                "width": width,
                "height": height,
                "camera_group": camera_group if camera_group != "unknown" else source,
                "timestamp": timestamp,
                "label_boxes": label_boxes,
                "label_valid": bool(label_path and not label_error),
                "label_error": label_error,
                "invalid_image": invalid_image,
                "duplicate_of": all_by_id[duplicate_of]["candidate_id"] if duplicate_of is not None else None,
                "file_sha256": file_hash,
                "dhash": None,
                "predictions_primary": [],
                "predictions_secondary": [],
                "tv_boxes": [],
            }
            if not invalid_image and duplicate_of is None:
                try:
                    record["dhash"] = _dhash(image)
                except (OSError, ValueError, UnidentifiedImageError) as exc:
                    record["invalid_image"] = str(exc)
                    invalid_images += 1
            all_by_id.append(record)
            inventory.append(record)

    unique_valid = [
        record for record in inventory
        if not record.get("invalid_image") and not record.get("duplicate_of")
    ]
    raw_predictions_path = output / "raw_predictions.jsonl"
    for model, model_path, key, with_tv in (
        (primary_model, primary_path, "predictions_primary", True),
        (secondary_model, secondary_path, "predictions_secondary", False),
    ):
        model_meta = {
            "weights": str(model_path),
            "sha256": _sha256(model_path),
            "names": model.names,
        }
        (output / f"{key}_model.json").write_text(
            json.dumps(model_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        with raw_predictions_path.open("a", encoding="utf-8") as file:
            for start in range(0, len(unique_valid), batch_size):
                batch = unique_valid[start : start + batch_size]
                prediction = model.predict(
                    source=[record["image_path"] for record in batch],
                    conf=CONFIDENCE_THRESHOLD,
                    iou=0.60,
                    imgsz=image_size,
                    device=device,
                    batch=batch_size,
                    max_det=300,
                    classes=[0, 62] if with_tv else [0],
                    verbose=False,
                    stream=False,
                )
                if len(prediction) != len(batch):
                    raise RuntimeError(f"{key} returned an unexpected result count for a batch.")
                for record, result in zip(batch, prediction):
                    persons, tv_boxes = _model_predictions(result, include_tv=with_tv)
                    record[key] = persons
                    if with_tv:
                        record["tv_boxes"] = tv_boxes
                if start == 0 or start + len(batch) == len(unique_valid) or (start // batch_size) % 100 == 0:
                    print(
                        f"{key}: {min(start + len(batch), len(unique_valid))}/{len(unique_valid)}",
                        flush=True,
                    )
                for record in batch:
                    file.write(
                        json.dumps(
                            {
                                "candidate_id": record["candidate_id"],
                                "model": key,
                                "predictions": record[key],
                                "tv_boxes": record["tv_boxes"] if with_tv else [],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    # Preserve the snapshot even if an external reviewer changes the live file during the audit.
    if decisions_path.is_file() and decisions_path.read_bytes() != decisions_bytes:
        raise RuntimeError("review_decisions.json changed during the audit; snapshot preserved for recovery.")

    records = [_make_record(record) for record in inventory]
    near_candidates = [
        record for record in records
        if record["source_class"] == "core_labeled" and record.get("dhash") and not record.get("duplicate_of")
    ]
    near_pairs = _find_near_duplicate_pairs(near_candidates)
    for record in records:
        if record["source_class"] == "core_labeled":
            record["near_duplicate_pairs"] = [
                {"candidate_id": second if first == record["candidate_id"] else first, "hamming": distance}
                for first, second, distance in near_pairs
                if record["candidate_id"] in (first, second)
            ]

    for record in records:
        if record["source_class"] == "core_labeled" and record["status"] in {"AUTO_ACCEPTED", "AUTO_CORRECTED"}:
            suggestion_dir = output / "suggested_labels"
            suggestion_dir.mkdir(exist_ok=True)
            (suggestion_dir / f"{record['candidate_id']}.txt").write_text(
                "\n".join(record["suggested_label_lines"]) + ("\n" if record["suggested_label_lines"] else ""),
                encoding="utf-8",
            )

    dataset_summary = _write_dataset(records, output, seed)
    summary = {
        "unique_images": len(unique_valid),
        "candidate_files": len(inventory),
        "exact_duplicates": exact_duplicates,
        "duplicate_label_conflicts": sum(bool(r.get("duplicate_label_conflict")) for r in records),
        "gpu": gpu,
        "free_vram_gib": free_bytes / 1024**3,
        "valid_label_images": valid_label_images,
        "missing_label_files": missing_label_files,
        "invalid_label_images": invalid_label_images,
        "empty_label_images": empty_label_images,
        "possible_missing_images": sum(bool(r.get("possible_missing_boxes")) for r in records),
        "possible_extra_images": sum(bool(r.get("possible_extra_annotation_indices")) for r in records),
        "model_disagreement_images": sum(bool(r.get("model_disagreement")) for r in records),
        "duplicate_box_images": sum(
            bool(r.get("duplicate_annotation_pairs"))
            or any(r.get("duplicate_prediction_pairs", {}).values())
            for r in records
        ),
        "empty_label_possible_people": sum(bool(r.get("empty_label_possible_people")) for r in records),
        "possible_display_images": sum(bool(r.get("possible_display_box_indices")) for r in records),
        "near_duplicate_pairs": len(near_pairs),
        "thresholds": {
            "prediction_confidence": CONFIDENCE_THRESHOLD,
            "strong_confidence_per_model": STRONG_CONFIDENCE,
            "annotation_iou": MATCH_IOU,
            "cross_model_iou": CONSENSUS_IOU,
            "near_duplicate_dhash_hamming": 2,
        },
        "review_decision_backup": backup_metadata,
        "review_decisions": {
            "total": len(json.loads(decisions_bytes.decode("utf-8"))) if decisions_bytes else 0,
            "by_status": dict(
                Counter(
                    item.get("status", "UNKNOWN")
                    for item in (json.loads(decisions_bytes.decode("utf-8")).values() if decisions_bytes else [])
                )
            ),
            "bulk_approved_unverified": sum(
                bool(item.get("bulk_ai_approved"))
                and not bool(item.get("individual_visual_confirmation"))
                for item in (json.loads(decisions_bytes.decode("utf-8")).values() if decisions_bytes else [])
            ),
        },
        "dataset": dataset_summary,
    }
    with (output / "full_audit_results.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    (output / "full_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_report(
        output,
        records,
        summary,
        dataset_summary,
        {"primary": primary_path.name, "secondary": secondary_path.name},
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"report={output / 'audit_report.md'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "ai_pseudo_audit_20261201",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_audit(args.output.resolve(), args.batch_size, args.imgsz, args.device, args.seed)


if __name__ == "__main__":
    main()
