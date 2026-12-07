"""Build a camera-group-isolated split of Dataset/cam multi-person without copying images.

The source folder is flat (image + sibling .txt). Ultralytics derives label paths from
image paths, so text list files pointing at the original images work without duplicating
the data. Splits are isolated by camera group (the filename prefix before the first
underscore), so no camera sequence appears in more than one split.

Labels in this folder are AI/candidate annotations, NOT human-verified ground truth.
Images with empty label files are excluded from all splits because their negative status
has not been verified (the audit flagged many of them as possibly containing people).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Dataset" / "cam multi-person"


def parse_label(path: Path) -> tuple[list[list[float]], list[str]]:
    """Return (valid rows, error messages) for a YOLO label file."""
    rows: list[list[float]] = []
    errors: list[str] = []
    if not path.is_file():
        return rows, ["missing label file"]
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            errors.append(f"line {line_no}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"line {line_no}: non-numeric value")
            continue
        if cls != 0:
            errors.append(f"line {line_no}: class id {cls} is not 0 (person)")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            errors.append(f"line {line_no}: coordinates out of range")
            continue
        rows.append([x, y, w, h])
    return rows, errors


def group_of(stem: str) -> str:
    return stem.split("_", 1)[0]


def assign_groups(group_counts: Counter, seed: int, test_frac: float, val_frac: float) -> dict[str, str]:
    """Deterministically assign whole camera groups to test, val, then train."""
    total = sum(group_counts.values())
    order = sorted(group_counts)
    random.Random(seed).shuffle(order)
    assignment: dict[str, str] = {}
    running = 0
    for g in order:
        if running >= test_frac * total:
            break
        assignment[g] = "test"
        running += group_counts[g]
    running = 0
    for g in order:
        if g in assignment:
            continue
        if running >= val_frac * total:
            break
        assignment[g] = "val"
        running += group_counts[g]
    for g in order:
        assignment.setdefault(g, "train")
    return assignment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "cam_group_experiment_20261207" / "split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--val-frac", type=float, default=0.15)
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing split directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in SOURCE.iterdir() if p.suffix.lower() == ".jpg")
    records = []
    error_count = 0
    for img in images:
        label = img.with_suffix(".txt")
        rows, errors = parse_label(label)
        error_count += len(errors)
        if errors:
            raise ValueError(f"Invalid label {label}: {errors[:3]}")
        records.append({"image": img, "label": label, "stem": img.stem, "group": group_of(img.stem), "boxes": len(rows)})

    usable = [r for r in records if r["boxes"] > 0]
    excluded_empty = len(records) - len(usable)
    group_counts = Counter(r["group"] for r in usable)
    assignment = assign_groups(group_counts, args.seed, args.test_frac, args.val_frac)

    lists: dict[str, list[str]] = defaultdict(list)
    stats: dict[str, dict] = defaultdict(lambda: {"images": 0, "boxes": 0, "groups": set()})
    manifest_rows = []
    for r in usable:
        split = assignment[r["group"]]
        lists[split].append(r["image"].as_posix())
        stats[split]["images"] += 1
        stats[split]["boxes"] += r["boxes"]
        stats[split]["groups"].add(r["group"])
        manifest_rows.append({"split": split, "camera_group": r["group"], "image": r["image"].name, "boxes": r["boxes"],
                              "label_source": "AI/candidate (unverified)"})

    # Leakage checks: camera groups must be disjoint across splits.
    group_sets = {k: set(v["groups"]) for k, v in stats.items()}
    names = sorted(group_sets)
    overlaps = {f"{a}-{b}": sorted(group_sets[a] & group_sets[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    leak = {k: v for k, v in overlaps.items() if v}
    if leak:
        raise RuntimeError(f"Camera-group leakage detected: {leak}")

    for split in ("train", "val", "test"):
        (output / f"{split}.txt").write_text("\n".join(lists[split]) + "\n", encoding="utf-8")

    data_yaml = output / "data.yaml"
    data_yaml.write_text(
        "# AI/candidate pseudo-label dataset: NOT human-verified ground truth.\n"
        f"path: {output.as_posix()}\n"
        f"train: {(output / 'train.txt').as_posix()}\n"
        f"val: {(output / 'val.txt').as_posix()}\n"
        f"test: {(output / 'test.txt').as_posix()}\n"
        "nc: 1\n"
        "names:\n  0: person\n",
        encoding="utf-8",
    )

    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": SOURCE.as_posix(),
        "label_type": "AI/candidate pseudo-labels (not human-verified)",
        "split_method": "whole camera groups (filename prefix) assigned with seed; no images copied (text lists point to source)",
        "seed": args.seed,
        "total_images": len(records),
        "excluded_empty_label_images": excluded_empty,
        "label_errors": error_count,
        "splits": {k: {"images": v["images"], "boxes": v["boxes"], "camera_groups": sorted(v["groups"])} for k, v in stats.items()},
        "split_fractions_by_images": {k: round(v["images"] / len(usable), 4) for k, v in stats.items()},
        "leakage_overlaps": leak,
        "group_assignment": dict(sorted(assignment.items())),
        "box_size_quartiles_h": None,
    }
    report_path = output / "split_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("total_images", "excluded_empty_label_images", "splits", "split_fractions_by_images")}, indent=2))
    print(f"Wrote {data_yaml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
