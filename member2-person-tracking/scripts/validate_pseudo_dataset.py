"""Validate a generated pseudo-label dataset and export bounding-box samples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_full_person_dataset import validate_yolo_labels


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_audit_results(path: Path) -> dict[str, dict[str, Any]]:
    records = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                records[record["candidate_id"]] = record
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid audit record") from exc
    return records


def _draw_sample(image_path: Path, label_path: Path, target: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to decode image for visualization: {image_path}")
    height, width = image.shape[:2]
    boxes = validate_yolo_labels(label_path.read_text(encoding="utf-8"))
    for _, center_x, center_y, box_width, box_height in boxes:
        x1 = round((center_x - box_width / 2) * width)
        y1 = round((center_y - box_height / 2) * height)
        x2 = round((center_x + box_width / 2) * width)
        y2 = round((center_y + box_height / 2) * height)
        cv2.rectangle(image, (x1, y1), (x2, y2), (60, 220, 60), 2)
        cv2.putText(
            image,
            "person (pseudo-label)",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (60, 220, 60),
            2,
            cv2.LINE_AA,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), image):
        raise OSError(f"Could not write visualization: {target}")


def validate_dataset(dataset_root: Path, audit_results: Path, sample_count: int = 5, seed: int = 42) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    audit = _read_audit_results(audit_results.resolve())
    counts: dict[str, Counter[str]] = {
        "images": Counter(),
        "boxes": Counter(),
        "cameras": Counter(),
    }
    errors = []
    empty_labels = []
    image_hashes: dict[str, tuple[str, str]] = {}
    exact_duplicate_count = 0
    exact_duplicate_cross_split_count = 0
    split_by_id: dict[str, str] = {}
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    manifest_rows = []
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            errors.append(f"Missing image or label directory for split {split}.")
            records_by_split[split] = []
            continue
        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        )
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {image.stem for image in images}
        label_stems = {label.stem for label in labels}
        for stem in sorted(image_stems - label_stems):
            errors.append(f"Missing label: {split}/{stem}")
        for stem in sorted(label_stems - image_stems):
            errors.append(f"Orphan label: {split}/{stem}")
        split_records = []
        for image in images:
            label = label_dir / f"{image.stem}.txt"
            record = audit.get(image.stem)
            if record is None:
                errors.append(f"No source audit record for {split}/{image.name}")
                continue
            if record.get("split") != split:
                errors.append(f"Audit split mismatch for {image.name}")
            try:
                decoded = cv2.imread(str(image))
                if decoded is None:
                    raise ValueError("OpenCV could not decode image")
                if not label.is_file():
                    continue
                boxes = validate_yolo_labels(label.read_text(encoding="utf-8"))
                if not boxes:
                    empty_labels.append(f"{split}/{label.name}")
                counts["images"][split] += 1
                counts["boxes"][split] += len(boxes)
                counts["cameras"][f"{split}:{record.get('camera_group', 'unknown')}"] += 1
                digest = _sha256(image)
                previous = image_hashes.get(digest)
                if previous is not None:
                    exact_duplicate_count += 1
                    if previous[0] != split:
                        exact_duplicate_cross_split_count += 1
                    errors.append(
                        f"Exact duplicate detected: {previous[0]} ({previous[1]}) and {split}/{image.name}"
                    )
                else:
                    image_hashes[digest] = (split, image.name)
                split_by_id[image.stem] = split
                split_records.append(
                    {
                        "image": image,
                        "label": label,
                        "record": record,
                        "box_count": len(boxes),
                    }
                )
                manifest_rows.append(
                    {
                        "candidate_id": image.stem,
                        "split": split,
                        "image_path": str(image.resolve()),
                        "label_path": str(label.resolve()),
                        "source_image": record.get("image_path", ""),
                        "source_label": record.get("label_path") or "",
                        "label_origin": record.get("label_origin", ""),
                        "audit_status": record.get("status", ""),
                        "camera_group": record.get("camera_group", "unknown"),
                        "source_sequence": record.get("source_sequence", ""),
                        "source_sha256": record.get("file_sha256", ""),
                        "box_count": len(boxes),
                        "pseudo_label": "true",
                    }
                )
            except (OSError, UnicodeError, ValueError) as exc:
                errors.append(f"{split}/{image.name}: {exc}")
        records_by_split[split] = split_records

    sequence_splits: dict[str, set[str]] = {}
    near_duplicate_pairs = set()
    for record_id, split in split_by_id.items():
        record = audit[record_id]
        sequence = record.get("source_sequence")
        if sequence:
            sequence_splits.setdefault(sequence, set()).add(split)
        for pair in record.get("near_duplicate_pairs", []):
            other_id = pair.get("id")
            if other_id:
                near_duplicate_pairs.add(tuple(sorted((record_id, other_id))))
    for sequence, splits in sequence_splits.items():
        if len(splits) > 1:
            errors.append(f"Source sequence {sequence} crosses splits: {sorted(splits)}")
    sequence_leaks = sum(len(splits) > 1 for splits in sequence_splits.values())
    near_duplicate_leaks = 0
    for first, second in near_duplicate_pairs:
        first_split, second_split = split_by_id.get(first), split_by_id.get(second)
        if first_split and second_split and first_split != second_split:
            near_duplicate_leaks += 1
            errors.append(f"Near-duplicate pair crosses splits: {first}, {second}")

    if not all(counts["images"][split] for split in ("train", "val", "test")):
        errors.append("Train, validation, and test must all contain images.")
    if empty_labels:
        errors.append("Empty-label files were found; none are included without independent negative verification.")

    visual_exports = []
    rng = random.Random(seed)
    for split, rows in records_by_split.items():
        nonempty = [row for row in rows if row["box_count"]]
        selected = rng.sample(nonempty, min(sample_count, len(nonempty)))
        for index, row in enumerate(selected, start=1):
            target = dataset_root / "quality_visual_samples" / split / f"{index:02d}_{row['image'].stem}.jpg"
            _draw_sample(row["image"], row["label"], target)
            visual_exports.append(str(target))

    total_images = sum(counts["images"].values())
    split_percentages = {
        split: round(counts["images"][split] / total_images * 100, 2) if total_images else 0
        for split in ("train", "val", "test")
    }
    quality_pass = not errors and all(counts["images"][split] for split in ("train", "val", "test"))
    manifest_path = dataset_root / "dataset_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        fields = [
            "candidate_id", "split", "image_path", "label_path", "source_image",
            "source_label", "label_origin", "audit_status", "camera_group",
            "source_sequence", "source_sha256", "box_count", "pseudo_label",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    summary = {
        "dataset_root": str(dataset_root),
        "audit_results": str(audit_results.resolve()),
        "status": "PASS" if quality_pass else "FAIL",
        "quality_pass": quality_pass,
        "images_per_split": dict(counts["images"]),
        "boxes_per_split": dict(counts["boxes"]),
        "percent_per_split": split_percentages,
        "camera_group_counts": dict(counts["cameras"]),
        "empty_labels": len(empty_labels),
        "exact_duplicate_count": exact_duplicate_count,
        "exact_duplicates_cross_split": exact_duplicate_cross_split_count,
        "near_duplicate_pairs_checked": len(near_duplicate_pairs),
        "near_duplicate_pairs_cross_split": near_duplicate_leaks,
        "source_sequences_cross_split": sequence_leaks,
        "visual_samples": visual_exports,
        "dataset_manifest": str(manifest_path),
        "errors": errors[:500],
        "error_count": len(errors),
        "seed": seed,
        "label_semantics": "AI-generated / AI-reviewed pseudo-labels; not human-verified ground truth.",
    }
    output_path = dataset_root / "quality_report.json"
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown = [
        "# Pseudo-label dataset quality report",
        "",
        f"- Status: **{summary['status']}**",
        "- Label semantics: AI-generated / AI-reviewed pseudo-label data; not human-verified ground truth.",
        f"- Total images: {total_images}",
        f"- Images per split: `{summary['images_per_split']}`",
        f"- Percent per split: `{split_percentages}`",
        f"- Boxes per split: `{summary['boxes_per_split']}`",
        f"- Empty labels: {summary['empty_labels']}",
        f"- Near-duplicate pairs checked: {summary['near_duplicate_pairs_checked']}",
        f"- Exact duplicates detected in final dataset: {exact_duplicate_count}",
        f"- Exact duplicates crossing splits: {exact_duplicate_cross_split_count}",
        f"- Near-duplicate pairs crossing splits: {near_duplicate_leaks}",
        f"- Source sequences crossing splits: {summary['source_sequences_cross_split']}",
        f"- Exact duplicates crossing splits: {summary['exact_duplicates_cross_split']}",
        f"- Visual examples: {len(visual_exports)}",
        f"- Label provenance manifest: `{manifest_path}`",
        f"- Errors: {summary['error_count']}",
        "",
        "## Camera groups",
        "",
    ]
    markdown.extend(
        f"- {key}: {value} images"
        for key, value in sorted(counts["cameras"].items())
    )
    if errors:
        markdown.extend(["", "## Issues", ""])
        markdown.extend(f"- {error}" for error in errors[:200])
    markdown.extend(["", "## Visual samples", ""])
    markdown.extend(f"- `{path}`" for path in visual_exports)
    markdown.append("")
    (dataset_root / "quality_report.md").write_text("\n".join(markdown), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit-results", type=Path, required=True)
    parser.add_argument("--samples-per-split", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = validate_dataset(args.dataset, args.audit_results, args.samples_per_split, args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if not summary["quality_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
