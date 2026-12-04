"""Compare existing review labels against a local pretrained person detector."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

DEFAULT_PACKAGE = ROOT / "annotation_reviews" / "cam-review-seed42"
DEFAULT_WEIGHTS = ROOT / "models" / "yolov8n.pt"
IOU_THRESHOLD = 0.5
PREDICTION_CONFIDENCE = 0.1
MISSING_CONFIDENCE = 0.25
UNCERTAIN_CONFIDENCE = 0.25
DUPLICATE_IOU_THRESHOLD = 0.85
HIGH_PRIORITY = "HIGH"
MEDIUM_PRIORITY = "MEDIUM"
LOW_PRIORITY = "LOW"


def _validate_label_text(text: str, review_id: str) -> list[list[float]]:
    boxes = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        columns = line.split()
        if len(columns) != 5:
            raise ValueError(f"{review_id} label line {line_number}: expected 5 YOLO fields")
        try:
            values = [float(column) for column in columns]
        except ValueError as exc:
            raise ValueError(f"{review_id} label line {line_number}: expected numeric YOLO fields") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{review_id} label line {line_number}: values must be finite")
        class_id, x_center, y_center, width, height = values
        if class_id != 0:
            raise ValueError(f"{review_id} label line {line_number}: person class ID must be 0")
        if any(value < 0 or value > 1 for value in (x_center, y_center, width, height)):
            raise ValueError(f"{review_id} label line {line_number}: coordinates must be normalized")
        if width <= 0 or height <= 0:
            raise ValueError(f"{review_id} label line {line_number}: width and height must be positive")
        if (
            x_center - width / 2 < -1e-6
            or y_center - height / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center + height / 2 > 1 + 1e-6
        ):
            raise ValueError(f"{review_id} label line {line_number}: box extends outside image")
        boxes.append(values)
    return boxes


def _xywhn_to_xyxy(box: list[float], image_width: int, image_height: int) -> list[float]:
    _, x_center, y_center, width, height = box
    return [
        (x_center - width / 2) * image_width,
        (y_center - height / 2) * image_height,
        (x_center + width / 2) * image_width,
        (y_center + height / 2) * image_height,
    ]


def box_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _match_boxes(
    annotation_boxes: list[list[float]],
    predictions: list[dict[str, Any]],
) -> list[dict[str, float | int]]:
    candidates = []
    for annotation_index, annotation in enumerate(annotation_boxes):
        for prediction_index, prediction in enumerate(predictions):
            overlap = box_iou(annotation, prediction["bbox"])
            if overlap >= IOU_THRESHOLD:
                candidates.append((overlap, annotation_index, prediction_index))
    candidates.sort(reverse=True)
    matched_annotations: set[int] = set()
    matched_predictions: set[int] = set()
    matches = []
    for overlap, annotation_index, prediction_index in candidates:
        if annotation_index in matched_annotations or prediction_index in matched_predictions:
            continue
        matched_annotations.add(annotation_index)
        matched_predictions.add(prediction_index)
        matches.append(
            {
                "annotation_index": annotation_index,
                "prediction_index": prediction_index,
                "iou": round(overlap, 4),
                "confidence": round(float(predictions[prediction_index]["confidence"]), 4),
            }
        )
    return matches


def _duplicate_box_pairs(boxes: list[list[float]]) -> list[dict[str, float | int]]:
    duplicates = []
    for first_index, first in enumerate(boxes):
        for second_index in range(first_index + 1, len(boxes)):
            overlap = box_iou(first, boxes[second_index])
            if overlap >= DUPLICATE_IOU_THRESHOLD:
                duplicates.append(
                    {
                        "first_index": first_index,
                        "second_index": second_index,
                        "iou": round(overlap, 4),
                    }
                )
    return duplicates


def _duplicate_prediction_pairs(predictions: list[dict[str, Any]]) -> list[dict[str, float | int]]:
    return _duplicate_box_pairs([prediction["bbox"] for prediction in predictions])


def _audit_confidence(
    annotation_count: int,
    predictions: list[dict[str, Any]],
    matches: list[dict[str, Any]],
    missing: list[int],
    extras: list[int],
    uncertain: list[int],
    duplicates: list[dict[str, Any]],
) -> tuple[float, str]:
    high_conf = [float(prediction["confidence"]) for prediction in predictions if prediction["confidence"] >= 0.25]
    if not annotation_count and not high_conf:
        return 0.5, "MEDIUM"
    matched_conf = [float(match["confidence"]) for match in matches]
    agreement = len(matches) / max(annotation_count, len(high_conf), 1)
    confidence = (sum(matched_conf) / len(matched_conf)) if matched_conf else (sum(high_conf) / len(high_conf) if high_conf else 0.0)
    score = 0.6 * confidence + 0.4 * agreement
    if missing or extras or uncertain or duplicates:
        return round(score, 3), "LOW" if confidence < 0.35 else "MEDIUM"
    if score >= 0.7:
        return round(score, 3), "HIGH"
    if score >= 0.45:
        return round(score, 3), "MEDIUM"
    return round(score, 3), "LOW"


def make_audit_record(
    sample: dict[str, Any],
    annotation_text: str,
    predictions: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    manual_status: str,
) -> dict[str, Any]:
    annotation_boxes = [
        _xywhn_to_xyxy(box, image_width, image_height)
        for box in _validate_label_text(annotation_text, sample["review_id"])
    ]
    matches = _match_boxes(annotation_boxes, predictions)
    matched_annotations = {int(match["annotation_index"]) for match in matches}
    matched_predictions = {int(match["prediction_index"]) for match in matches}
    missing = [
        index
        for index, prediction in enumerate(predictions)
        if index not in matched_predictions and prediction["confidence"] >= MISSING_CONFIDENCE
    ]
    uncertain = [
        index
        for index, prediction in enumerate(predictions)
        if prediction["confidence"] < UNCERTAIN_CONFIDENCE
    ]
    extras = [index for index in range(len(annotation_boxes)) if index not in matched_annotations]
    duplicates = _duplicate_prediction_pairs(predictions)
    duplicate_annotations = _duplicate_box_pairs(annotation_boxes)
    high_confidence_predictions = [p for p in predictions if p["confidence"] >= MISSING_CONFIDENCE]
    no_labels_with_people = not annotation_boxes and bool(high_confidence_predictions)
    likely_correct = not missing and not extras and not uncertain and not duplicates and not duplicate_annotations
    score, confidence_label = _audit_confidence(
        len(annotation_boxes),
        predictions,
        matches,
        missing,
        extras,
        uncertain,
        duplicates + duplicate_annotations,
    )
    suspicious = bool(missing or extras or duplicates or duplicate_annotations)
    if suspicious:
        priority = HIGH_PRIORITY
    elif uncertain:
        priority = MEDIUM_PRIORITY
    else:
        priority = LOW_PRIORITY
    return {
        "review_id": sample["review_id"],
        "camera_group": sample["camera_group"],
        "manual_status": manual_status,
        "annotation_count": len(annotation_boxes),
        "ai_prediction_count": len(predictions),
        "matched_count": len(matches),
        "matches": matches,
        "possible_missing_indices": missing,
        "possible_extra_annotation_indices": extras,
        "uncertain_prediction_indices": uncertain,
        "duplicate_prediction_pairs": duplicates,
        "duplicate_annotation_pairs": duplicate_annotations,
        "empty_annotation_possible_people": no_labels_with_people,
        "likely_correct": likely_correct,
        "audit_confidence": {"score": score, "level": confidence_label},
        "review_priority": priority,
        "thresholds": {
            "prediction_confidence": PREDICTION_CONFIDENCE,
            "missing_confidence": MISSING_CONFIDENCE,
            "match_iou": IOU_THRESHOLD,
            "duplicate_iou": DUPLICATE_IOU_THRESHOLD,
        },
        "annotation_boxes_xyxy": [[round(float(value), 2) for value in box] for box in annotation_boxes],
        "ai_predictions": [
            {
                "bbox_xyxy": [round(float(value), 2) for value in prediction["bbox"]],
                "confidence": round(float(prediction["confidence"]), 4),
            }
            for prediction in predictions
        ],
    }


def _read_manifest(package: Path) -> list[dict[str, str]]:
    path = package / "review_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Review manifest not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def _current_decisions(package: Path) -> dict[str, dict[str, Any]]:
    path = package / "review_decisions.json"
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _annotation_path(package: Path, sample: dict[str, str], decision: dict[str, Any]) -> Path:
    label_file = decision.get("label_file") if decision.get("corrected") else sample["label_copy"]
    if not label_file:
        label_file = sample["label_copy"]
    relative = Path(str(label_file))
    if relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in {"labels", "corrections"}:
        raise ValueError(f"Invalid annotation path for {sample['review_id']}: {label_file}")
    if relative.parts[0] == "corrections" and relative.name != f"{sample['review_id']}.txt":
        raise ValueError(f"Invalid correction path for {sample['review_id']}: {label_file}")
    result = (package / relative).resolve()
    if package.resolve() not in result.parents:
        raise ValueError(f"Annotation path escapes review package: {label_file}")
    if not result.is_file():
        raise FileNotFoundError(f"Annotation file missing for {sample['review_id']}: {result}")
    return result


def _progress_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        Path(temporary).replace(path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    results = payload["results"]
    decisions = payload["manual_decisions"]
    counts = Counter(item["review_priority"] for item in results.values())
    reviewed = Counter(item.get("status", "PENDING") for item in decisions.values())
    missing = [row for row in results.values() if row["possible_missing_indices"]]
    extra = [row for row in results.values() if row["possible_extra_annotation_indices"]]
    empty_people = [row for row in results.values() if row["empty_annotation_possible_people"]]
    duplicates = [row for row in results.values() if row["duplicate_prediction_pairs"]]
    duplicate_annotations = [row for row in results.values() if row["duplicate_annotation_pairs"]]
    uncertain = [row for row in results.values() if row["uncertain_prediction_indices"]]
    likely_correct_pending = [
        row for row in results.values() if row["likely_correct"] and row["manual_status"] == "PENDING"
    ]
    group_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results.values():
        group_rows[row["camera_group"]].append(row)
    lines = [
        "# AI-assisted annotation audit report",
        "",
        f"- Model: `{payload['model']['weights']}` (class `{payload['model']['person_class_id']}` = person)",
        f"- Runtime: `{payload['model']['runtime']}`",
        f"- Completed: {payload['generated_at']}",
        f"- Images audited: {len(results)}",
        f"- Decision backup: `{payload['decision_backup']}`",
        "- AI output is a review aid only; no annotation or human decision was changed.",
        "",
        "## Existing human decisions",
        "",
        f"- Saved decisions: {sum(reviewed.values())}",
        f"- Status counts: {dict(reviewed)}",
        f"- Pending: {len(results) - sum(reviewed.values())}",
        "",
        "| Review ID | Decision | Corrected label saved | Reviewer | Updated |",
        "|---|---|:---:|---|---|",
    ]
    for review_id, decision in sorted(decisions.items()):
        lines.append(
            f"| {review_id} | {decision.get('status', 'UNKNOWN')} | "
            f"{'yes' if decision.get('corrected') else 'no'} | "
            f"{decision.get('reviewer', '') or '—'} | {decision.get('updated_at', '—')} |"
        )
    lines.extend(
        [
            "",
            "## AI audit summary",
            "",
        ]
    )
    lines.extend(
        [
            f"- HIGH priority: {counts[HIGH_PRIORITY]}",
            f"- MEDIUM priority: {counts[MEDIUM_PRIORITY]}",
            f"- LOW priority: {counts[LOW_PRIORITY]}",
            f"- Possible missing annotations: {len(missing)} samples",
            f"- Possible extra annotations: {len(extra)} samples",
            f"- Empty labels with possible people: {len(empty_people)} samples",
            f"- Possible duplicate/overlapping predictions: {len(duplicates)} samples",
            f"- Possible duplicate/overlapping annotation boxes: {len(duplicate_annotations)} samples",
            f"- Samples with uncertain detections: {len(uncertain)}",
            f"- Likely correct, still pending human confirmation: {len(likely_correct_pending)}",
            "",
            "## Samples to inspect first",
            "",
            "| Review ID | Camera | Manual status | Priority | Labels | AI boxes | Matched | Missing | Extra | Duplicate labels | Empty + people | Confidence |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|",
        ]
    )
    ranked = sorted(
        results.values(),
        key=lambda row: (
            {HIGH_PRIORITY: 0, MEDIUM_PRIORITY: 1, LOW_PRIORITY: 2}[row["review_priority"]],
            row["manual_status"] != "PENDING",
            -(
                len(row["possible_missing_indices"])
                + len(row["possible_extra_annotation_indices"])
                + len(row["uncertain_prediction_indices"])
                + len(row["duplicate_annotation_pairs"])
            ),
            row["camera_group"],
            row["review_id"],
        ),
    )
    for row in ranked:
        lines.append(
            f"| {row['review_id']} | {row['camera_group']} | {row['manual_status']} | "
            f"{row['review_priority']} | {row['annotation_count']} | {row['ai_prediction_count']} | "
            f"{row['matched_count']} | {len(row['possible_missing_indices'])} | "
            f"{len(row['possible_extra_annotation_indices'])} | "
            f"{len(row['duplicate_annotation_pairs'])} | "
            f"{'yes' if row['empty_annotation_possible_people'] else 'no'} | "
            f"{row['audit_confidence']['level']} ({row['audit_confidence']['score']:.2f}) |"
        )
    lines.extend(
        [
            "",
            "## Camera-group results",
            "",
            "| Camera group | Samples | Existing reviewed | Pending | HIGH | MEDIUM | LOW | Missing flags | Extra flags | Duplicate labels | Empty + people |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group, group_results in sorted(group_rows.items()):
        group_status = Counter(row["manual_status"] for row in group_results)
        group_priorities = Counter(row["review_priority"] for row in group_results)
        lines.append(
            f"| {group} | {len(group_results)} | {len(group_results) - group_status['PENDING']} | "
            f"{group_status['PENDING']} | {group_priorities[HIGH_PRIORITY]} | "
            f"{group_priorities[MEDIUM_PRIORITY]} | {group_priorities[LOW_PRIORITY]} | "
            f"{sum(bool(row['possible_missing_indices']) for row in group_results)} | "
            f"{sum(bool(row['possible_extra_annotation_indices']) for row in group_results)} | "
            f"{sum(bool(row['duplicate_annotation_pairs']) for row in group_results)} | "
            f"{sum(row['empty_annotation_possible_people'] for row in group_results)} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "IoU matching uses a 0.50 threshold and greedy one-to-one pairing. AI boxes use a low 0.10 inference threshold; unmatched predictions below 0.25 are uncertain. Unmatched annotations mean the model failed to find a corresponding box, not that the human label is wrong. The model may miss small/occluded people and may detect people depicted on posters or screens. Review overlays and original images before changing any decision.",
            "",
            "The 220-image sample is not a certification of the remaining 14,169 images. If many flags cluster in one camera or the human review finds false alarms/missed people, expand human audit before training. No training dataset was created.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _refresh_saved_record(record: dict[str, Any]) -> None:
    annotation_boxes = record["annotation_boxes_xyxy"]
    duplicate_annotations = _duplicate_box_pairs(annotation_boxes)
    record["duplicate_annotation_pairs"] = duplicate_annotations
    if not duplicate_annotations:
        return
    predictions = [
        {"bbox": prediction["bbox_xyxy"], "confidence": prediction["confidence"]}
        for prediction in record["ai_predictions"]
    ]
    score, confidence_label = _audit_confidence(
        record["annotation_count"],
        predictions,
        record["matches"],
        record["possible_missing_indices"],
        record["possible_extra_annotation_indices"],
        record["uncertain_prediction_indices"],
        record["duplicate_prediction_pairs"] + duplicate_annotations,
    )
    record["likely_correct"] = False
    record["review_priority"] = HIGH_PRIORITY
    record["audit_confidence"] = {"score": score, "level": confidence_label}


def run_audit(
    package: Path,
    weights: Path,
    batch_size: int = 4,
    image_size: int = 640,
    device: str = "cpu",
    resume: bool = True,
) -> dict[str, Any]:
    package = package.resolve()
    weights = weights.resolve()
    if not package.is_dir():
        raise FileNotFoundError(f"Review package not found: {package}")
    if not weights.is_file():
        raise FileNotFoundError(f"Local detector weights not found: {weights}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if device != "cpu":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; this audit must run on CPU or after verified CUDA setup")
    results_path = package / "ai_audit_results.json"
    report_path = package / "ai_audit_report.md"
    if (results_path.exists() or report_path.exists()) and not resume:
        raise FileExistsError("AI audit outputs already exist; use --resume or choose a separate package")

    samples = _read_manifest(package)
    if not samples:
        raise ValueError("Review manifest contains no samples")
    decisions_path = package / "review_decisions.json"
    decisions_before = decisions_path.read_bytes() if decisions_path.is_file() else b""
    backup_name = _verify_decision_backup(package, decisions_path, decisions_before)
    decisions = _current_decisions(package)
    valid_ids = {sample["review_id"] for sample in samples}
    unknown_decisions = set(decisions) - valid_ids
    if unknown_decisions:
        raise ValueError(f"Saved decisions refer to unknown samples: {sorted(unknown_decisions)}")
    reviewed_count = len(decisions)
    if reviewed_count != 42:
        print(f"Note: found {reviewed_count} saved decisions (expected 42); preserving them as-is.", flush=True)

    previous: dict[str, Any] = {}
    if results_path.is_file():
        if not resume:
            raise FileExistsError(f"Audit results already exist: {results_path}")
        previous = json.loads(results_path.read_text(encoding="utf-8"))
        if previous.get("model", {}).get("weights_sha256") != _sha256(weights):
            raise ValueError("Existing audit uses different weights; refusing to merge. Choose another package.")
        if previous.get("model", {}).get("iou_threshold") != IOU_THRESHOLD:
            raise ValueError("Existing audit uses different IoU threshold; refusing to merge.")
        for record in previous.get("results", {}).values():
            _refresh_saved_record(record)

    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(str(weights))
    person_class_ids = [
        int(class_id) for class_id, name in model.names.items() if str(name).strip().lower() == "person"
    ]
    if person_class_ids != [0]:
        raise ValueError(f"Expected person class ID 0 in local model, found: {person_class_ids}")
    weights_hash = _sha256(weights)
    audit_metadata = {
        "schema_version": 2,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": {
            "weights": str(weights),
            "weights_sha256": weights_hash,
            "ultralytics_version": __import__("ultralytics").__version__,
            "person_class_id": 0,
            "runtime": device,
            "image_size": image_size,
            "batch_size": batch_size,
            "prediction_confidence": PREDICTION_CONFIDENCE,
            "iou_threshold": IOU_THRESHOLD,
        },
        "decision_backup": backup_name,
        "manual_decisions": decisions,
        "results": previous.get("results", {}),
    }

    todo = [sample for sample in samples if sample["review_id"] not in audit_metadata["results"]]
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        image_paths = [package / "images" / f"{sample['review_id']}{Path(sample['source_image']).suffix.lower()}" for sample in batch]
        for path in image_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Review image not found: {path}")
        predictions_by_sample: list[list[dict[str, Any]]] = []
        prediction_results = model.predict(
            source=[str(path) for path in image_paths],
            classes=[0],
            conf=PREDICTION_CONFIDENCE,
            iou=0.6,
            imgsz=image_size,
            device=device,
            max_det=300,
            batch=batch_size,
            verbose=False,
            stream=False,
        )
        for result in prediction_results:
            predictions = []
            if result.boxes is not None:
                for box in result.boxes:
                    predictions.append(
                        {
                            "bbox": [float(value) for value in box.xyxy[0].tolist()],
                            "confidence": float(box.conf[0]),
                        }
                    )
            predictions_by_sample.append(predictions)

        for sample, image_path, result, predictions in zip(batch, image_paths, prediction_results, predictions_by_sample):
            decision = decisions.get(sample["review_id"], {})
            annotation_path = _annotation_path(package, sample, decision)
            with Image.open(image_path) as image:
                image_width, image_height = image.size
            record = make_audit_record(
                sample,
                annotation_path.read_text(encoding="utf-8-sig"),
                predictions,
                image_width,
                image_height,
                str(decision.get("status", "PENDING")),
            )
            audit_metadata["results"][sample["review_id"]] = record

        audit_metadata["manual_decisions"] = _current_decisions(package)
        decisions_after = decisions_path.read_bytes() if decisions_path.is_file() else b""
        if decisions_after != decisions_before:
            raise RuntimeError("Human review decisions changed during audit; outputs were saved for recovery")
        _progress_write(results_path, audit_metadata)
        completed = len(audit_metadata["results"])
        print(f"audited {completed}/{len(samples)} images", flush=True)

    audit_metadata["manual_decisions"] = _current_decisions(package)
    decisions_after = decisions_path.read_bytes() if decisions_path.is_file() else b""
    if decisions_after != decisions_before:
        raise RuntimeError("Human review decisions changed during audit; inspect the saved audit results")
    _progress_write(results_path, audit_metadata)
    _write_report(report_path, audit_metadata)
    print(f"wrote {results_path}")
    print(f"wrote {report_path}")
    return audit_metadata


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_decision_backup(package: Path, decisions_path: Path, decisions_before: bytes) -> str:
    if not decisions_before:
        return "not required (no saved decisions)"
    backups = sorted(package.glob("review_decisions.backup-*.json"))
    if not backups:
        raise FileNotFoundError("Saved human decisions exist but no review_decisions backup was found")
    backup = backups[-1]
    if backup.read_bytes() != decisions_before:
        raise RuntimeError(f"Latest decision backup does not match {decisions_path.name}; refusing to audit")
    return backup.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-resume", action="store_true", help="Refuse to resume an existing partial audit")
    args = parser.parse_args()
    run_audit(args.package, args.weights, args.batch_size, args.imgsz, args.device, not args.no_resume)


if __name__ == "__main__":
    main()
