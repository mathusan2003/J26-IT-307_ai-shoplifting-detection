"""Per-split box-size and crowding statistics for the camera-group split (read-only).

Box size is measured as box height / image height (the image height is 1536 for all
cam multi-person frames). Labels are AI/candidate annotations, not human-verified.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split-dir", type=Path, default=ROOT / "outputs" / "cam_group_experiment_20261207" / "split")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out_path = args.out.resolve()
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = {}
    for split in ("train", "val", "test"):
        images = [l.strip() for l in (args.split_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        per_count: collections.Counter = collections.Counter()
        groups: collections.Counter = collections.Counter()
        small = medium = large = crowd = total = 0
        for img in images:
            label = Path(img).with_suffix(".txt")
            rows = [l.split() for l in label.read_text(encoding="utf-8").splitlines() if l.strip()]
            per_count[min(len(rows), 10)] += 1
            groups[Path(img).name.split("_")[0]] += 1
            for r in rows:
                h = float(r[4])
                total += 1
                if h < 0.10:
                    small += 1
                elif h < 0.25:
                    medium += 1
                else:
                    large += 1
            crowd += int(len(rows) >= 5)
        result[split] = {
            "images": len(images),
            "boxes": total,
            "boxes_per_image": round(total / len(images), 2),
            "box_height_lt_10pct_image": round(small / total, 3),
            "box_height_10_to_25pct_image": round(medium / total, 3),
            "box_height_ge_25pct_image": round(large / total, 3),
            "images_with_5plus_people_share": round(crowd / len(images), 3),
            "images_by_box_count": dict(sorted(per_count.items())),
            "camera_groups": dict(sorted(groups.items())),
        }
        print(split, {k: v for k, v in result[split].items() if k not in ("camera_groups", "images_by_box_count")}, flush=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
