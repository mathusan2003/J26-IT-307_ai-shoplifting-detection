"""Build a human-review package from the AI triage queue (outputs/annotation_improvement_20261208/ai_review_queue.csv).

Items are ordered by disagreement score (highest first), so review_0001 is the most uncertain image. Images and
candidate labels are COPIED; the original Dataset is never modified. Candidate labels are the existing AI
pseudo-labels, NOT ground truth: every decision must be made by a person in the review server.

    .venv\\Scripts\\python.exe scripts\\build_review_queue_package.py --output annotation_reviews\\queue-321-v1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_annotation_review import MANIFEST_FIELDS, _camera_group, _read_label, _render_overlay  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "outputs" / "annotation_improvement_20261208" / "ai_review_queue.csv"
DATASET = ROOT / "Dataset"


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True, help="new package directory; must not exist")
    args = ap.parse_args()
    out = args.output if args.output.is_absolute() else ROOT / args.output
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    rows = list(csv.DictReader(QUEUE.open(encoding="utf-8")))
    rows.sort(key=lambda r: -int(r["disagreement_score"]))
    for sub in ("images", "labels", "overlays"):
        (out / sub).mkdir(parents=True)

    provenance = []
    with (out / "review_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            src = DATASET / row["path"]
            label = src.with_suffix(".txt")
            if not src.is_file() or not label.is_file():
                raise FileNotFoundError(f"missing image or label for {row['path']}")
            review_id = f"review_{index:04d}"
            image_copy = out / "images" / f"{review_id}{src.suffix.lower()}"
            label_copy = out / "labels" / f"{review_id}.txt"
            shutil.copy2(src, image_copy)
            shutil.copy2(label, label_copy)
            label_rows = _read_label(label)
            _render_overlay(src, label_rows, out / "overlays" / f"{review_id}.jpg")
            if sha1(src) != sha1(image_copy):
                raise RuntimeError(f"copy mismatch for {row['path']}")
            writer.writerow(
                {
                    "review_id": review_id,
                    "source_image": Path(row["path"]).relative_to("cam multi-person").as_posix(),
                    "camera_group": row["camera_group"] or _camera_group(src, DATASET / "cam multi-person"),
                    "person_boxes": len(label_rows),
                    "label_copy": label_copy.relative_to(out).as_posix(),
                    "overlay": f"overlays/{review_id}.jpg",
                    "review_status": "pending",
                    "reviewer": "",
                    "notes": "",
                }
            )
            provenance.append({"review_id": review_id, "source": row["path"], "priority": row["review_priority"],
                               "score": int(row["disagreement_score"]), "human_verified": False})
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1), encoding="utf-8")
    print(f"built {len(rows)} review items in {out}")


if __name__ == "__main__":
    main()
