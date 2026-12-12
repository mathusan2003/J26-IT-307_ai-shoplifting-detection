"""Stage 1: read-only audit of the project image pool (Dataset/cam multi-person).

Writes outputs/project_test_v2/pool_audit.csv and pool_audit_summary.json. Never modifies the dataset.
All labels are AI/candidate pseudo-labels, not verified ground truth.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.project_testset import (IMAGE_SUFFIXES, box_problems, duplicate_pairs, parse_label_file, parse_name,  # noqa: E402
                                 split_sequences, to_xyxy)

POOL = ROOT / "Dataset" / "cam multi-person"
OUT = ROOT / "outputs" / "project_test_v2"
COMBINED_MANIFEST = Path("C:/Dataset/Combined/combinefinev1/manifest_project.csv")
OLD_SPLIT = ROOT / "outputs" / "cam_group_experiment_20261207" / "split" / "split_report.json"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    used = {}  # original filename -> split in combinefinev1
    group_use: dict[str, set[str]] = defaultdict(set)
    with COMBINED_MANIFEST.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            used[row["original"]] = row["split"]
            group_use[row["camera_group"]].add(row["split"])
    old = json.loads(OLD_SPLIT.read_text(encoding="utf-8"))["group_assignment"]

    rows = []
    images = sorted(p for p in POOL.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    for n, img in enumerate(images):
        parsed = parse_name(img.stem)
        label = img.with_suffix(".txt")
        boxes, problems = parse_label_file(label)
        try:
            with Image.open(img) as im:
                width, height = im.size
            image_ok = True
        except Exception:  # noqa: BLE001
            width = height = 0
            image_ok = False
        bad_boxes = 0
        for r in boxes:
            if box_problems(r):
                bad_boxes += 1
        dup = len(duplicate_pairs([to_xyxy(r, width, height) for r in boxes if not box_problems(r)])) if width else 0
        classes = sorted({r[0] for r in boxes})
        rows.append({
            "image": img.name, "group": parsed[0] if parsed else "", "ts": parsed[1] if parsed else 0,
            "width": width, "height": height, "image_readable": int(image_ok),
            "label_file": int(label.is_file()), "boxes": len(boxes), "label_problems": len(problems),
            "invalid_boxes": bad_boxes, "duplicate_box_pairs": dup,
            "non_person_class": int(any(c != 0 for c in classes)), "name_ok": int(parsed is not None),
            "combinefinev1_split": used.get(img.name, ""),
        })
        if n % 2000 == 0:
            print(n, "of", len(images), flush=True)

    # sequences per group
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    for g, items in by_group.items():
        for r, s in zip(items, split_sequences([i["ts"] for i in items])):
            r["sequence"] = f"{g}_seq{s:03d}"
    with (OUT / "pool_audit.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = {}
    for g, items in sorted(by_group.items(), key=lambda kv: int(kv[0][3:]) if kv[0][3:].isdigit() else 0):
        cs = group_use.get(g, set())
        groups[g] = {
            "images": len(items), "with_boxes": sum(1 for i in items if i["boxes"] > 0),
            "empty_label": sum(1 for i in items if i["label_file"] and i["boxes"] == 0),
            "missing_label_file": sum(1 for i in items if not i["label_file"]),
            "boxes": sum(i["boxes"] for i in items), "sequences": len({i["sequence"] for i in items}),
            "combinefinev1_use": sorted(cs) or ["unused"],
            "combinefinev1_images_used": sum(1 for i in items if i["combinefinev1_split"]),
            "old_cam_group_experiment_split": old.get(g, "unused"),
        }
    summary = {"pool": str(POOL), "images": len(rows), "groups": groups,
               "totals": {k: sum(r[k] for r in rows) for k in ("label_problems", "invalid_boxes", "duplicate_box_pairs",
                                                            "non_person_class")},
               "unreadable_images": sum(1 for r in rows if not r["image_readable"]),
               "missing_label_files": sum(1 for r in rows if not r["label_file"]),
               "bad_names": sum(1 for r in rows if not r["name_ok"]),
               "labels_are": "AI/candidate pseudo-labels, not human-verified ground truth"}
    (OUT / "pool_audit_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["totals"]), summary["images"])


if __name__ == "__main__":
    main()
