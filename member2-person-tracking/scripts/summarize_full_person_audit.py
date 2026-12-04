"""Rebuild detailed audit statistics from saved, completed audit records."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def summarize(output: Path) -> dict[str, Any]:
    result_path = output / "full_audit_results.jsonl"
    raw_path = output / "raw_predictions.jsonl"
    if not result_path.is_file() or not raw_path.is_file():
        raise FileNotFoundError("Full audit result and raw prediction logs are required.")

    records = []
    with result_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{result_path}:{line_number}: invalid JSON record") from exc
    by_id = {record["candidate_id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate candidate IDs found in full audit results.")

    predictions: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    with raw_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                entry = json.loads(line)
                candidate_id = entry["candidate_id"]
                model = entry["model"]
                if candidate_id not in by_id:
                    raise ValueError(f"Unknown candidate ID {candidate_id!r}")
                if model in predictions[candidate_id]:
                    raise ValueError(f"Duplicate raw prediction for {candidate_id!r}, {model}")
                predictions[candidate_id][model] = entry["predictions"]
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"{raw_path}:{line_number}: invalid prediction record: {exc}") from exc

    model_names = sorted({model for item in predictions.values() for model in item})
    missing_models = {
        candidate_id: [model for model in model_names if model not in predictions.get(candidate_id, {})]
        for candidate_id in by_id
    }
    counts = Counter(record.get("status", "UNKNOWN") for record in records)
    camera_stats: dict[str, Counter[str]] = defaultdict(Counter)
    source_stats: dict[str, Counter[str]] = defaultdict(Counter)
    confidence = {model: Counter() for model in model_names}
    predicted_boxes = Counter()
    matched_by_model = Counter()
    existing_boxes_by_source = Counter()
    labeled_images_by_source = Counter()
    possible_missing = 0
    possible_extra = 0
    duplicate_annotations = 0
    empty_with_people = 0
    model_disagreement_images = 0
    uncertain_images = 0
    total_existing_boxes = 0
    valid_label_images = 0
    missing_label_files = 0
    invalid_label_images = 0
    empty_label_images = 0
    processed_images = 0
    duplicate_prediction_pairs = Counter()
    duplicate_prediction_images = set()
    for candidate_id, record in by_id.items():
        model_predictions = predictions.get(candidate_id, {})
        if all(model in model_predictions for model in model_names):
            processed_images += 1
        total_existing_boxes += int(record.get("annotation_count", 0))
        existing_boxes_by_source[record.get("source", "unknown")] += int(
            record.get("annotation_count", 0)
        )
        if record.get("label_path") and not record.get("label_error"):
            labeled_images_by_source[record.get("source", "unknown")] += 1
        if record.get("label_path") and not record.get("label_error"):
            valid_label_images += 1
            if not record.get("annotation_count"):
                empty_label_images += 1
        elif record.get("label_path"):
            invalid_label_images += 1
        else:
            missing_label_files += 1
        possible_missing += len(record.get("possible_missing_boxes", []))
        possible_extra += len(record.get("possible_extra_annotation_indices", []))
        duplicate_annotations += len(record.get("duplicate_annotation_pairs", []))
        empty_with_people += bool(record.get("empty_label_possible_people", False))
        model_disagreement_images += bool(record.get("model_disagreement"))
        any_uncertain = False
        for model, boxes in model_predictions.items():
            predicted_boxes[model] += len(boxes)
            for first in range(len(boxes)):
                for second in range(first + 1, len(boxes)):
                    first_box, second_box = boxes[first]["bbox"], boxes[second]["bbox"]
                    x1, y1 = max(first_box[0], second_box[0]), max(first_box[1], second_box[1])
                    x2, y2 = min(first_box[2], second_box[2]), min(first_box[3], second_box[3])
                    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    area_a = max(0.0, first_box[2] - first_box[0]) * max(0.0, first_box[3] - first_box[1])
                    area_b = max(0.0, second_box[2] - second_box[0]) * max(0.0, second_box[3] - second_box[1])
                    union = area_a + area_b - intersection
                    if union and intersection / union >= 0.85:
                        duplicate_prediction_pairs[model] += 1
                        duplicate_prediction_images.add(candidate_id)
            for prediction in boxes:
                score = float(prediction["confidence"])
                bucket = "low (<0.25)" if score < 0.25 else "medium (0.25-<0.60)" if score < 0.60 else "high (>=0.60)"
                confidence[model][bucket] += 1
                any_uncertain |= score < 0.60
        matched_by_model["yolov8n"] += int(record.get("matched_count_yolov8n", 0))
        matched_by_model["project_finetune"] += int(record.get("matched_count_project_finetune", 0))
        uncertain_images += any_uncertain
        if record.get("source") == "cam multi-person":
            camera_stats[record.get("camera_group", "unknown")][
                record.get("status", "UNKNOWN")
            ] += 1
        source_stats[record.get("source", "unknown")][record.get("status", "UNKNOWN")] += 1

    exact_duplicates = sum(bool(record.get("duplicate_of")) for record in records)
    unsuitable_small_images = sum(
        "image is too small" in str(record.get("invalid_image", ""))
        for record in records
    )
    failed_images = sum(
        bool(record.get("invalid_image"))
        and "image is too small" not in str(record.get("invalid_image", ""))
        for record in records
    )
    expected_processed = sum(
        not record.get("duplicate_of") and not record.get("invalid_image")
        for record in records
    )
    expected_ids = {
        record["candidate_id"]
        for record in records
        if not record.get("duplicate_of") and not record.get("invalid_image")
    }
    missing_results = {
        model: sum(
            candidate_id not in predictions
            or model not in predictions[candidate_id]
            for candidate_id in expected_ids
        )
        for model in model_names
    }
    summary = {
        "candidate_image_files": len(records),
        "unique_images_after_exact_deduplication": len(records) - exact_duplicates,
        "valid_unique_images_expected": expected_processed,
        "successfully_processed": processed_images,
        "failed_images": failed_images,
        "unsuitable_small_images": unsuitable_small_images,
        "skipped_exact_duplicates": exact_duplicates,
        "unprocessed_valid_images": max(0, expected_processed - processed_images),
        "raw_prediction_records": {
            model: sum(model in item for item in predictions.values())
            for model in model_names
        },
        "missing_model_results_for_eligible_images": missing_results,
        "skipped_before_inference": len(records) - expected_processed,
        "exact_duplicates_removed": exact_duplicates,
        "total_existing_person_boxes": total_existing_boxes,
        "existing_person_boxes_by_source": dict(existing_boxes_by_source),
        "valid_labeled_images_by_source": dict(labeled_images_by_source),
        "images_with_valid_existing_labels": valid_label_images,
        "images_with_missing_label_files": missing_label_files,
        "images_with_invalid_labels": invalid_label_images,
        "images_with_empty_labels": empty_label_images,
        "ai_predicted_person_boxes": dict(predicted_boxes),
        "matched_existing_boxes": dict(matched_by_model),
        "possible_missing_box_count": possible_missing,
        "images_with_possible_missing_boxes": sum(
            bool(record.get("possible_missing_boxes")) for record in records
        ),
        "possible_extra_box_count": possible_extra,
        "images_with_possible_extra_boxes": sum(
            bool(record.get("possible_extra_annotation_indices")) for record in records
        ),
        "duplicate_or_overlapping_annotation_pairs": duplicate_annotations,
        "duplicate_or_overlapping_prediction_pairs": dict(duplicate_prediction_pairs),
        "images_with_duplicate_predictions": len(duplicate_prediction_images),
        "empty_label_images_with_possible_people": empty_with_people,
        "images_with_model_disagreement": model_disagreement_images,
        "images_with_uncertain_detections": uncertain_images,
        "status_counts": dict(counts),
        "confidence_distribution_by_model": {
            model: dict(confidence[model]) for model in model_names
        },
        "camera_group_counts": {
            camera: dict(statuses) for camera, statuses in sorted(camera_stats.items())
        },
        "source_counts": {
            source: dict(statuses) for source, statuses in sorted(source_stats.items())
        },
        "model_relationship": (
            "The base and project fine-tuned detectors are both YOLOv8-family models; "
            "they are not independent architectures, and agreement does not prove correctness."
        ),
    }
    (output / "detailed_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Detailed full-dataset AI audit",
        "",
        "- AI annotations are model-supported suggestions, not human verification.",
        f"- Candidate image files: {summary['candidate_image_files']}",
        f"- Unique images after exact de-duplication: {summary['unique_images_after_exact_deduplication']}",
        f"- Valid unique images expected: {summary['valid_unique_images_expected']}",
        f"- Successfully processed by all models: {summary['successfully_processed']}",
        f"- Failed images: {failed_images}",
        f"- Unsuitable images below 128 px minimum dimension: {unsuitable_small_images}",
        f"- Exact duplicates skipped: {exact_duplicates}",
        f"- Skipped before inference (exact duplicates or unsuitable images): {len(records) - expected_processed}",
        f"- Missing results among eligible images by model: `{missing_results}`",
        f"- Exact duplicates removed from unique pass: {exact_duplicates}",
        f"- Existing person boxes: {total_existing_boxes}",
        f"- Existing person boxes by source (duplicate copies counted separately): `{dict(existing_boxes_by_source)}`",
        f"- Valid existing label files: {valid_label_images}",
        f"- Missing label files: {missing_label_files}",
        f"- Invalid label files: {invalid_label_images}",
        f"- Empty label files: {empty_label_images}",
        f"- Predicted boxes by model: `{dict(predicted_boxes)}`",
        f"- Matched existing boxes by model (IoU-gated): `{dict(matched_by_model)}`",
        f"- Possible missing boxes: {possible_missing}",
        f"- Possible extra annotations: {possible_extra}",
        f"- Duplicate/overlapping annotation pairs: {duplicate_annotations}",
        f"- Duplicate/overlapping prediction pairs by model: `{dict(duplicate_prediction_pairs)}`",
        f"- Empty-label images with possible people: {empty_with_people}",
        f"- Images with model disagreement: {model_disagreement_images}",
        f"- Images with at least one prediction below 0.60 confidence: {uncertain_images}",
        f"- Automatic status counts: `{dict(counts)}`",
        f"- Confidence distribution: `{summary['confidence_distribution_by_model']}`",
        "",
        f"> {summary['model_relationship']}",
        "",
        "## Camera groups",
        "",
        "| Camera/source group | AUTO_ACCEPTED | AUTO_CORRECTED | REVIEW_REQUIRED | REJECTED | Total |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for camera, statuses in sorted(camera_stats.items()):
        lines.append(
            f"| {camera} | {statuses['AUTO_ACCEPTED']} | {statuses['AUTO_CORRECTED']} | "
            f"{statuses['REVIEW_REQUIRED']} | {statuses['REJECTED']} | {sum(statuses.values())} |"
        )
    lines.extend(["", "## Sources", ""])
    for source, statuses in sorted(source_stats.items()):
        lines.append(f"- `{source}`: {dict(statuses)}")
    lines.extend(
        [
            "",
            "## Confidence distributions",
            "",
        ]
    )
    for model, buckets in summary["confidence_distribution_by_model"].items():
        lines.append(f"- `{model}`: {buckets}")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Model agreement is not proof of correct boxes; both detectors share the YOLOv8 family.",
            "- These detectors may miss occluded people and may detect people depicted on posters or screens.",
            "- Negative labels are not treated as verified from non-detection alone.",
            "- Camera-group table below covers the authoritative `cam multi-person` source only; prepared-copy duplicates are excluded from that breakdown.",
            "- Per-camera near-duplicate leakage is controlled by assigning each camera group to one split; near-duplicate search is used to link visually similar samples across camera groups.",
            "- Training and test metrics, if produced, are pseudo-label metrics only.",
            "",
        ]
    )
    (output / "detailed_audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    if processed_images != expected_processed:
        raise RuntimeError(
            f"Incomplete inference: {processed_images} processed; "
            f"{expected_processed} expected valid unique images."
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.output.resolve()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
