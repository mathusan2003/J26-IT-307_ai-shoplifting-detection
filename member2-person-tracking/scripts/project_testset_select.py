"""Stage 2: build the larger held-out project test set (ProjectTestV2) from whole camera groups.

Reads outputs/project_test_v2/pool_audit.csv (stage 1). Never modifies Dataset/. Copies the chosen
images and their label files, with their original filenames, into C:/Dataset/ProjectTestV2/ and writes
a manifest. Labels are AI/candidate pseudo-labels; they are NOT verified ground truth.

Only camera groups that were never used for training or validation of combinefinev1 are eligible.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.project_testset import dhash, hamming, select_spread  # noqa: E402

POOL = ROOT / "Dataset" / "cam multi-person"
OUT = ROOT / "outputs" / "project_test_v2"
DEST = Path("C:/Dataset/ProjectTestV2")
COMBINED = Path("C:/Dataset/Combined/combinefinev1")
PSEUDO = "AI pseudo-label (unverified); NOT ground truth"


def read_gray(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=250)
    ap.add_argument("--min-gap-s", type=int, default=10, help="minimum seconds between two chosen frames of one group")
    ap.add_argument("--min-hamming", type=int, default=3, help="minimum dHash distance between chosen frames")
    ap.add_argument("--empty-share", type=float, default=0.08, help="share of empty-label frames kept (unverified negatives)")
    args = ap.parse_args()

    audit = list(csv.DictReader((OUT / "pool_audit.csv").open(encoding="utf-8")))
    summary = json.loads((OUT / "pool_audit_summary.json").read_text(encoding="utf-8"))
    eligible = [g for g, info in summary["groups"].items()
                if not (set(info["combinefinev1_use"]) & {"train", "val"})]
    print("eligible groups:", eligible)
    if DEST.exists():
        raise SystemExit(f"{DEST} already exists; refusing to overwrite. Move it or choose another name.")

    # prior project test images (combinefinev1 test) and every image used in training/validation
    prior = {}
    used_hashes = []
    with (COMBINED / "manifest_project.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            prior[row["original"]] = row["split"]

    # back up the annotation data first (labels only; read-only source)
    backup_dir = OUT / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    zpath = backup_dir / "cam_multi_person_labels_backup.zip"
    if not zpath.exists():
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for t in POOL.glob("*.txt"):
                z.write(t, t.name)
    print("labels backed up:", zpath, zpath.stat().st_size, "bytes")

    chosen_rows = []
    excluded = Counter()
    for g in eligible:
        items = [r for r in audit if r["group"] == g and r["image_readable"] == "1" and r["label_file"] == "1"
                 and r["label_problems"] == "0" and r["invalid_boxes"] == "0" and r["non_person_class"] == "0"]
        excluded[f"{g}: unusable (unreadable/missing/invalid label)"] += sum(1 for r in audit if r["group"] == g) - len(items)
        cands = []
        for r in items:
            gray = read_gray(POOL / r["image"])
            if gray is None:
                excluded[f"{g}: undecodable image"] += 1
                continue
            cands.append({"row": r, "ts": int(r["ts"]), "hash": dhash(gray), "people": int(r["boxes"])})
        # exact duplicates inside the group
        seen = {}
        unique = []
        for c in cands:
            md5 = hashlib.md5((POOL / c["row"]["image"]).read_bytes()).hexdigest()
            if md5 in seen:
                excluded[f"{g}: exact duplicate image"] += 1
                continue
            seen[md5] = c["row"]["image"]
            c["md5"] = md5
            unique.append(c)
        with_people = [c for c in unique if c["people"] > 0]
        empty = [c for c in unique if c["people"] == 0]
        n_empty = int(round(args.per_group * args.empty_share))
        picked = select_spread(with_people, args.per_group - n_empty, args.min_gap_s, args.min_hamming)
        # empty-label frames must also keep their distance from the frames already chosen for this group
        compatible = [dict(c, people=0) for c in empty
                      if all(abs(c["ts"] - p["ts"]) >= args.min_gap_s and hamming(c["hash"], p["hash"]) >= args.min_hamming for p in picked)]
        picked_empty = select_spread(compatible, n_empty, args.min_gap_s, args.min_hamming)
        for c in picked + picked_empty:
            # also keep distinct from frames already chosen anywhere
            c["group"] = g
            chosen_rows.append(c)
        print(g, "candidates", len(unique), "with boxes", len(with_people), "chosen", len(picked), "+ empty", len(picked_empty))

    # copy
    (DEST / "images" / "test").mkdir(parents=True)
    (DEST / "labels" / "test").mkdir(parents=True)
    manifest = []
    for c in sorted(chosen_rows, key=lambda c: (c["group"], c["ts"])):
        r = c["row"]
        src_img = POOL / r["image"]
        shutil.copy2(src_img, DEST / "images" / "test" / r["image"])
        shutil.copy2(src_img.with_suffix(".txt"), DEST / "labels" / "test" / Path(r["image"]).with_suffix(".txt").name)
        manifest.append({
            "image": f"images/test/{r['image']}", "original_filename": r["image"], "source": "member2_project (Dataset/cam multi-person)",
            "camera_group": r["group"], "sequence": r["sequence"], "timestamp": r["ts"],
            "width": r["width"], "height": r["height"], "pseudo_label_boxes": r["boxes"],
            "label_status": PSEUDO, "empty_pseudo_label": int(int(r["boxes"]) == 0),
            "in_previous_46_image_test": int(prior.get(r["image"]) == "test"), "dhash": f"{c['hash']:016x}", "md5": c["md5"],
        })
    with (DEST / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    (DEST / "test.txt").write_text("\n".join((DEST / m["image"]).as_posix() for m in manifest) + "\n", encoding="utf-8")
    (DEST / "data.yaml").write_text(f"path: {DEST.as_posix()}\ntrain: test.txt\nval: test.txt\ntest: test.txt\nnames:\n  0: person\n", encoding="utf-8")
    (DEST / "README.md").write_text(
        "# ProjectTestV2: held-out project test set\n\n"
        "Labels are AI/candidate pseudo-labels from Dataset/cam multi-person. They have NOT been verified by a human. "
        "Metrics computed here measure agreement with those pseudo-labels, not accuracy. Never train on these images.\n", encoding="utf-8")

    # leakage checks against everything used by combinefinev1 training/validation
    train_val = [m for m in prior if prior[m] in ("train", "val")]
    leaks = [m["original_filename"] for m in manifest if m["original_filename"] in set(train_val)]
    by_group = Counter(m["camera_group"] for m in manifest)
    # pairwise near-duplicates inside the chosen set
    hashes = [(m["original_filename"], int(m["dhash"], 16)) for m in manifest]
    near = [(a[0], b[0]) for i, a in enumerate(hashes) for b in hashes[i + 1:] if hamming(a[1], b[1]) < args.min_hamming]
    report = {
        "eligible_groups": eligible, "images": len(manifest), "per_group": dict(by_group),
        "sequences": len({m["sequence"] for m in manifest}),
        "empty_pseudo_label_images": sum(m["empty_pseudo_label"] for m in manifest),
        "pseudo_label_boxes": sum(int(m["pseudo_label_boxes"]) for m in manifest),
        "from_previous_46_image_test": sum(m["in_previous_46_image_test"] for m in manifest),
        "leakage_with_combinefinev1_train_or_val": leaks, "near_duplicate_pairs_inside_set": near,
        "settings": vars(args), "excluded_counts": dict(excluded), "label_status": PSEUDO,
    }
    (OUT / "selection_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "excluded_counts"}, indent=1))


if __name__ == "__main__":
    main()
