"""Stage 4: automated quality-control checks of ProjectTestV2 (read-only). Writes
outputs/project_test_v2/quality_report.md and quality_report.json.

Checks: missing/empty annotation files, invalid boxes, negative/out-of-frame coordinates, duplicate boxes,
conflicting class labels, invalid image references, duplicate images, near-duplicate frames (inside the
set and against the combinefinev1 project train/val images), sequence and camera-group consistency.
Labels are AI pseudo-labels; a clean report means the files are well-formed, not that they are correct.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.project_testset import (box_problems, dhash, duplicate_pairs, hamming, iou, parse_label_file, parse_name,  # noqa: E402
                                 split_sequences, to_xyxy)

DEST = Path("C:/Dataset/ProjectTestV2")
COMBINED = Path("C:/Dataset/Combined/combinefinev1")
OUT = ROOT / "outputs" / "project_test_v2"


def gray(path: Path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def run_checks(dest: Path, reference_hashes: dict[str, int], near_threshold: int = 3) -> dict:
    manifest = list(csv.DictReader((dest / "manifest.csv").open(encoding="utf-8")))
    issues: dict[str, list[str]] = defaultdict(list)
    listed = [l.strip() for l in (dest / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    for m in manifest:
        img = dest / m["image"]
        label = (dest / "labels" / "test" / Path(m["image"]).with_suffix(".txt").name)
        name = m["original_filename"]
        if not img.is_file():
            issues["invalid_image_reference"].append(f"{name}: image file missing")
            continue
        if img.as_posix() not in listed:
            issues["invalid_image_reference"].append(f"{name}: not in test.txt")
        g = gray(img)
        if g is None:
            issues["invalid_image_reference"].append(f"{name}: image cannot be decoded")
            continue
        h, w = g.shape
        if (w, h) != (int(m["width"]), int(m["height"])):
            issues["invalid_image_reference"].append(f"{name}: size {w}x{h} differs from manifest")
        rows, problems = parse_label_file(label)
        if not label.is_file():
            issues["missing_annotation_file"].append(name)
        for p in problems:
            issues["invalid_label_line"].append(f"{name}: {p}")
        if label.is_file() and not rows and not problems:
            issues["empty_annotation_file"].append(name)
        boxes = []
        for r in rows:
            for p in box_problems(r):
                key = ("negative_or_out_of_frame" if ("outside" in p or "larger" in p)
                       else "conflicting_class" if p.startswith("class") else "invalid_box")
                issues[key].append(f"{name}: {p}")
            if not box_problems(r):
                boxes.append(to_xyxy(r, w, h))
        for i, j in duplicate_pairs(boxes):
            issues["duplicate_boxes"].append(f"{name}: boxes {i} and {j} overlap (IoU>=0.85)")
        # same box carrying two different class ids
        seen = {}
        for r in rows:
            key = tuple(round(v, 4) for v in r[1:])
            if key in seen and seen[key] != r[0]:
                issues["conflicting_class"].append(f"{name}: same box has classes {seen[key]} and {r[0]}")
            seen[key] = r[0]
        parsed = parse_name(Path(name).stem)
        if parsed is None:
            issues["camera_grouping"].append(f"{name}: filename does not match CamN_timestamp")
        elif parsed[0] != m["camera_group"] or parsed[1] != int(m["timestamp"]):
            issues["camera_grouping"].append(f"{name}: manifest group/timestamp disagree with filename")
        m["_hash"] = dhash(g)
        m["_md5"] = hashlib.md5(img.read_bytes()).hexdigest()
    # duplicates
    by_md5 = defaultdict(list)
    for m in manifest:
        if "_md5" in m:
            by_md5[m["_md5"]].append(m["original_filename"])
    for files in by_md5.values():
        if len(files) > 1:
            issues["duplicate_images"].append(", ".join(files))
    hashed = [m for m in manifest if "_hash" in m]
    for i, a in enumerate(hashed):
        for b in hashed[i + 1:]:
            if hamming(a["_hash"], b["_hash"]) < near_threshold:
                issues["near_duplicate_frames"].append(f"{a['original_filename']} ~ {b['original_filename']}")
    for m in hashed:
        for ref, hv in reference_hashes.items():
            if hamming(m["_hash"], hv) < near_threshold:
                issues["near_duplicate_of_training_or_validation_image"].append(f"{m['original_filename']} ~ {ref}")
    # sequence / group consistency
    seq_groups = defaultdict(set)
    for m in manifest:
        seq_groups[m["sequence"]].add(m["camera_group"])
    for s, gs in seq_groups.items():
        if len(gs) > 1:
            issues["camera_grouping"].append(f"sequence {s} spans groups {sorted(gs)}")
    train_val_groups = set()
    with (COMBINED / "manifest_project.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] in ("train", "val"):
                train_val_groups.add(row["camera_group"])
    for g in {m["camera_group"] for m in manifest} & train_val_groups:
        issues["camera_grouping"].append(f"group {g} is also used in combinefinev1 train/val (leakage)")
    return {"images_checked": len(manifest), "issue_counts": {k: len(v) for k, v in issues.items()},
            "issues": {k: v[:200] for k, v in issues.items()}}


def main() -> None:
    reference = {}
    with (COMBINED / "manifest_project.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] in ("train", "val"):
                g = gray(COMBINED / row["image"])
                if g is not None:
                    reference[row["original"]] = dhash(g)
    result = run_checks(DEST, reference)
    result["reference_images_compared"] = len(reference)
    result["labels_are"] = "AI pseudo-labels, unverified; checks test file health only, not correctness"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "quality_report.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    lines = ["# ProjectTestV2 dataset quality report", "",
             "**Labels are AI-generated pseudo-labels and are unverified.** These checks find malformed or inconsistent "
             "files. A clean result does not mean the labels are correct.", "",
             f"Images checked: {result['images_checked']}. Reference train/val images compared for leakage: {len(reference)}.", "",
             "| Check | Issues found |", "|---|---:|"]
    checks = ["missing_annotation_file", "empty_annotation_file", "invalid_label_line", "invalid_box", "negative_or_out_of_frame",
              "duplicate_boxes", "conflicting_class", "invalid_image_reference", "duplicate_images", "near_duplicate_frames",
              "near_duplicate_of_training_or_validation_image", "camera_grouping"]
    for c in checks:
        lines.append(f"| {c.replace('_', ' ')} | {result['issue_counts'].get(c, 0)} |")
    for c in checks:
        if result["issues"].get(c):
            lines += ["", f"## {c.replace('_', ' ')} (first {min(25, len(result['issues'][c]))})"] + [f"- {x}" for x in result["issues"][c][:25]]
    (OUT / "quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result["issue_counts"], indent=1))


if __name__ == "__main__":
    main()
