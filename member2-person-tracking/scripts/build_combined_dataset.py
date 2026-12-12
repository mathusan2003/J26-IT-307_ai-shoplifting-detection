"""Build the combinefinev1 dataset: CrowdHuman (yolo640 train/val) + user-attested project images.

Project images come from annotation_reviews/queue-321-v1 (decisions by `janushan`, flagged bulk_user_attested =
true, i.e. NOT individually verified). They are a separate trust tier and every row keeps that provenance.
Splits for project images are by CAMERA GROUP, so no camera appears in more than one of train/val/test.
The CrowdHuman test split (original yolo/test) is never part of any list here.
Originals are only read. Output: C:/Dataset/Combined/combinefinev1
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
PKG = ROOT / "annotation_reviews" / "queue-321-v1"
CH640 = Path("C:/Dataset/CrowdHuman/yolo640")
CH_ORIG = Path("C:/Dataset/CrowdHuman/yolo")
OUT = Path("C:/Dataset/Combined/combinefinev1")
SEED = 20261212
PROJECT_REPEAT = 6          # oversampling of project TRAIN images inside train.txt (documented in the report)
CH_VAL_SAMPLE = 500         # CrowdHuman val images in the combined val list
LONG_EDGE = 640


def dhash_file(path: str) -> int:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return -1
    a = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = a[:, None] ^ b[None, :]
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(axis=-1, dtype=np.int32)


def label_boxes(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    rng = random.Random(SEED)

    # ---- 1. select project images ------------------------------------------------------------------
    manifest = list(csv.DictReader((PKG / "review_manifest.csv").open(encoding="utf-8")))
    decisions = json.loads((PKG / "review_decisions.json").read_text(encoding="utf-8"))
    audit = json.loads((PKG / "ai_audit_results.json").read_text(encoding="utf-8"))["results"]
    exclusions: list[dict] = []
    included = []
    for row in manifest:
        rid = row["review_id"]
        dec = decisions.get(rid, {})
        reason = None
        if dec.get("status") != "APPROVED" or dec.get("reviewer", "").strip() == "":
            reason = "no approved decision with a reviewer name"
        elif audit[rid].get("empty_annotation_possible_people"):
            reason = "empty label but AI sees likely people (would teach the detector to ignore people)"
        if reason:
            exclusions.append({"review_id": rid, "image": row["source_image"], "reason": reason})
        else:
            included.append(row)

    # ---- 2. split by camera group -------------------------------------------------------------------
    groups = defaultdict(list)
    for row in included:
        groups[row["camera_group"]].append(row)
    names = sorted(groups)
    rng.shuffle(names)
    total = len(included)
    split_of_group, counts = {}, Counter()
    for g in names:
        if counts["test"] < 0.15 * total or sum(1 for v in split_of_group.values() if v == "test") < 3:
            s = "test"
        elif counts["val"] < 0.15 * total or sum(1 for v in split_of_group.values() if v == "val") < 3:
            s = "val"
        else:
            s = "train"
        split_of_group[g] = s
        counts[s] += len(groups[g])

    # ---- 3. duplicates: project vs project (cross split) and project vs CrowdHuman -----------------
    proj_paths = {r["review_id"]: str(PKG / "images" / f"{r['review_id']}{Path(r['source_image']).suffix.lower()}") for r in included}
    ids = [r["review_id"] for r in included]
    with ProcessPoolExecutor(max_workers=3) as pool:
        proj_hash = dict(zip(ids, pool.map(dhash_file, [proj_paths[i] for i in ids], chunksize=16)))
    md5 = {i: hashlib.md5(Path(proj_paths[i]).read_bytes()).hexdigest() for i in ids}
    split_of = {r["review_id"]: split_of_group[r["camera_group"]] for r in included}
    ph = np.array([proj_hash[i] for i in ids], dtype=np.uint64)
    hm = hamming_matrix(ph, ph)
    cross_pairs = [(ids[a], ids[b], int(hm[a, b])) for a in range(len(ids)) for b in range(a + 1, len(ids))
                   if hm[a, b] <= 3 and split_of[ids[a]] != split_of[ids[b]]]
    exact_cross = [(a, b) for a, b, _ in cross_pairs if md5[a] == md5[b]]

    ch_files = []
    for split, base in (("train", CH640), ("val", CH640), ("test", CH_ORIG)):
        ch_files += [(split, p) for p in sorted((base / "images" / split).glob("*.jpg"))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        ch_hash = list(pool.map(dhash_file, [str(p) for _, p in ch_files], chunksize=64))
    chh = np.array([h for h in ch_hash if h >= 0], dtype=np.uint64)
    ch_valid = [f for f, h in zip(ch_files, ch_hash) if h >= 0]
    cross_dataset = []
    for start in range(0, len(ids), 64):
        block = hamming_matrix(ph[start:start + 64], chh)
        for r, c in zip(*np.nonzero(block <= 3)):
            cross_dataset.append((ids[start + r], ch_valid[c][0], ch_valid[c][1].name, int(block[r, c])))

    drop = set()
    for a, b, _ in cross_pairs:  # keep the test side whole; otherwise drop the later id
        drop.add(a if split_of[a] != "test" else b if split_of[b] != "test" else b)
    drop |= {pid for pid, *_ in cross_dataset}
    for rid in sorted(drop):
        exclusions.append({"review_id": rid, "image": "", "reason": "near/exact duplicate across splits or of a CrowdHuman image"})
    kept = [r for r in included if r["review_id"] not in drop]

    # ---- 4. write project split (train/val resized to 640 long edge, test at original size) --------
    prov = []
    for row in kept:
        rid, split = row["review_id"], split_of[row["review_id"]]
        src = Path(proj_paths[rid])
        dst_img = OUT / "project" / "images" / split / f"{rid}.jpg"
        dst_lab = OUT / "project" / "labels" / split / f"{rid}.txt"
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lab.parent.mkdir(parents=True, exist_ok=True)
        label_src = PKG / decisions[rid]["label_file"]
        shutil.copy2(label_src, dst_lab)
        img = cv2.imread(str(src))
        if split != "test" and max(img.shape[:2]) > LONG_EDGE:
            s = LONG_EDGE / max(img.shape[:2])
            img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        prov.append({"image": f"project/images/{split}/{rid}.jpg", "source_dataset": "member2_project", "split": split,
                     "camera_group": row["camera_group"], "boxes": label_boxes(dst_lab),
                     "provenance": "AI pseudo-label, bulk-approved at user direction (janushan); NOT individually verified",
                     "original": row["source_image"]})

    # ---- 5. lists and yamls ---------------------------------------------------------------------------
    def listed(base: Path, split: str) -> list[str]:
        return [p.as_posix() for p in sorted((base / "images" / split).glob("*.jpg"))]

    ch_train = listed(CH640, "train")
    ch_val = listed(CH640, "val")
    ch_val_sample = sorted(rng.sample(ch_val, min(CH_VAL_SAMPLE, len(ch_val))))
    p_img = lambda s: sorted((OUT / "project" / "images" / s).glob("*.jpg")) if (OUT / "project" / "images" / s).is_dir() else []
    p_train, p_val, p_test = ([p.as_posix() for p in p_img(s)] for s in ("train", "val", "test"))
    (OUT / "train.txt").write_text("\n".join(ch_train + p_train * PROJECT_REPEAT) + "\n", encoding="utf-8")
    (OUT / "val.txt").write_text("\n".join(ch_val_sample + p_val) + "\n", encoding="utf-8")
    (OUT / "project_val.txt").write_text("\n".join(p_val) + "\n", encoding="utf-8")
    (OUT / "project_test.txt").write_text("\n".join(p_test) + "\n", encoding="utf-8")
    (OUT / "crowdhuman_test.txt").write_text("\n".join(listed(CH_ORIG, "test")) + "\n", encoding="utf-8")
    for name, tr, va in (("data.yaml", "train.txt", "val.txt"), ("data_project_val.yaml", "project_val.txt", "project_val.txt"),
                         ("data_project_test.yaml", "project_test.txt", "project_test.txt"),
                         ("data_crowdhuman_test.yaml", "crowdhuman_test.txt", "crowdhuman_test.txt")):
        (OUT / name).write_text(f"path: {OUT.as_posix()}\ntrain: {tr}\nval: {va}\nnames:\n  0: person\n", encoding="utf-8")

    with (OUT / "manifest_project.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov[0].keys()))
        w.writeheader()
        w.writerows(prov)
    ch_manifest = list(csv.DictReader((CH_ORIG / "manifest.csv").open(encoding="utf-8")))
    summary = {
        "seed": SEED, "project_repeat": PROJECT_REPEAT, "ch_val_sample": len(ch_val_sample),
        "project_included_before_dedup": len(included), "project_final": len(kept),
        "camera_group_split": {g: s for g, s in sorted(split_of_group.items())},
        "project_by_split": dict(Counter(p["split"] for p in prov)),
        "project_boxes_by_split": {s: sum(p["boxes"] for p in prov if p["split"] == s) for s in ("train", "val", "test")},
        "project_empty_label_images": sum(1 for p in prov if p["boxes"] == 0),
        "exclusions": exclusions, "cross_split_near_dup_pairs": cross_pairs, "exact_cross_split_pairs": exact_cross,
        "project_vs_crowdhuman_matches": cross_dataset,
        "crowdhuman_counts": {"train": len(ch_train), "val": len(ch_val), "val_in_combined_val": len(ch_val_sample),
                              "test_untouched": len(listed(CH_ORIG, "test")), "manifest_rows": len(ch_manifest)},
        "crowdhuman_boxes": {"train": sum(label_boxes(Path(p.replace("/images/", "/labels/").replace(".jpg", ".txt"))) for p in ch_train),
                             "val_in_combined_val": sum(label_boxes(Path(p.replace("/images/", "/labels/").replace(".jpg", ".txt"))) for p in ch_val_sample),
                             "test": sum(label_boxes(Path(p.replace("/images/", "/labels/").replace(".jpg", ".txt"))) for p in listed(CH_ORIG, "test"))},
        "train_list_lines": len(ch_train) + len(p_train) * PROJECT_REPEAT,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("camera_group_split", "exclusions")}, indent=1)[:2500])
    print("groups:", summary["camera_group_split"])


if __name__ == "__main__":
    main()
