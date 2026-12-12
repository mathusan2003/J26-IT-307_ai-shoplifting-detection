"""Convert CrowdHuman (odgt + zips) into a one-class YOLO person dataset.

Source of truth: annotation_{train,val}.odgt and the CrowdHuman_*.zip archives (read-only).
Output (default C:/Dataset/CrowdHuman/yolo): images/{train,val,test}, labels/{train,val,test}, data.yaml,
manifest.csv and stats.json. Nothing outside the output folder is written, no original is modified.

Split policy (the official test set has no public labels):
  official train (15,000) -> seeded 90/10 split into train / val
  official val   (4,370)  -> held-out TEST, never used for training or model selection
Labels: tag == 'person' and extra.ignore != 1, using the FULL-body box (fbox). Head boxes, visible boxes,
'mask' regions (crowd / reflection) and ignore-flagged persons are NOT converted; each exclusion is counted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 20261211
SPLITS = ("train", "val", "test")


def read_odgt(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assign_splits(train_ids: list[str], val_ids: list[str], seed: int = SEED) -> dict[str, str]:
    ids = sorted(train_ids)
    random.Random(seed).shuffle(ids)
    n_val = round(len(ids) * 0.10)
    split = {i: "val" for i in ids[:n_val]}
    split.update({i: "train" for i in ids[n_val:]})
    split.update({i: "test" for i in val_ids})
    return split


def dhash(img: Image.Image) -> int:
    small = img.convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(small, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def convert_boxes(gtboxes: list[dict], width: int, height: int, stats: Counter) -> list[tuple[float, float, float, float]]:
    out = []
    for box in gtboxes:
        tag = box.get("tag")
        extra = box.get("extra") or {}
        if tag != "person":
            stats["excluded_mask_region"] += 1
            continue
        if extra.get("ignore", 0) == 1:
            stats["excluded_person_ignore_flag"] += 1
            continue
        x, y, w, h = (float(v) for v in box["fbox"])
        if w <= 0 or h <= 0:
            stats["invalid_nonpositive_box"] += 1
            continue
        x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h)
        if x2 <= x1 or y2 <= y1:
            stats["invalid_outside_image"] += 1
            continue
        if (x1, y1, x2, y2) != (x, y, x + w, y + h):
            stats["clipped_to_image"] += 1
        if (x2 - x1) < 2 or (y2 - y1) < 2:
            stats["invalid_under_2px"] += 1
            continue
        out.append(((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height))
        area = (x2 - x1) * (y2 - y1)
        stats["size_small" if area < 32**2 else "size_medium" if area < 96**2 else "size_large"] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="C:/Dataset/CrowdHuman/raw")
    ap.add_argument("--out", default="C:/Dataset/CrowdHuman/yolo")
    ap.add_argument("--limit", type=int, default=0, help="debug: convert only N images per official split")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)

    train_rows = read_odgt(raw / "annotation_train.odgt")
    val_rows = read_odgt(raw / "annotation_val.odgt")
    if args.limit:
        train_rows, val_rows = train_rows[: args.limit], val_rows[: args.limit]
    ann = {r["ID"]: r for r in train_rows + val_rows}
    split_of = assign_splits([r["ID"] for r in train_rows], [r["ID"] for r in val_rows])
    origin = {**{r["ID"]: "official_train" for r in train_rows}, **{r["ID"]: "official_val" for r in val_rows}}
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    zips = sorted(raw.glob("CrowdHuman_*.zip"))
    zips = [z for z in zips if "test" not in z.name.lower()]
    stats: dict[str, Counter] = {s: Counter() for s in SPLITS}
    manifest, hashes, md5s, unreadable, missing_ann = [], {}, {}, [], []
    seen: set[str] = set()
    for zpath in zips:
        with zipfile.ZipFile(zpath) as zf:
            bad = zf.testzip()
            if bad:
                raise SystemExit(f"CORRUPT member {bad} in {zpath.name}")
            for member in zf.namelist():
                if not member.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                stem = Path(member).stem
                if stem not in ann:
                    if not args.limit:
                        missing_ann.append(member)
                    continue
                split = split_of[stem]
                dest = out / "images" / split / f"{stem}.jpg"
                data = zf.read(member)
                try:
                    dest.write_bytes(data)
                    with Image.open(dest) as im:
                        width, height = im.size
                        hashes[stem] = dhash(im)
                except Exception as exc:  # noqa: BLE001
                    unreadable.append((stem, repr(exc)))
                    dest.unlink(missing_ok=True)
                    continue
                md5s[stem] = hashlib.md5(data).hexdigest()
                boxes = convert_boxes(ann[stem]["gtboxes"], width, height, stats[split])
                (out / "labels" / split / f"{stem}.txt").write_text(
                    "".join(f"0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n" for a, b, c, d in boxes), encoding="utf-8"
                )
                stats[split]["images"] += 1
                stats[split]["person_boxes"] += len(boxes)
                stats[split]["ann_person_total"] += sum(1 for g in ann[stem]["gtboxes"] if g.get("tag") == "person")
                stats[split]["ann_mask_total"] += sum(1 for g in ann[stem]["gtboxes"] if g.get("tag") == "mask")
                seen.add(stem)
                manifest.append((stem, split, origin[stem], "CrowdHuman", width, height, len(boxes)))
        print(f"done {zpath.name}: {len(seen)} images so far", flush=True)

    no_image = sorted(set(ann) - seen)

    # exact + near duplicate check across splits (dHash hamming <= 3), test side is never altered
    ids = sorted(hashes)
    arr = np.array([hashes[i] for i in ids], dtype=np.uint64)
    exact: dict[str, list[str]] = {}
    for i in ids:
        exact.setdefault(md5s[i], []).append(i)
    exact_groups = [g for g in exact.values() if len(g) > 1]
    near_pairs: list[tuple[str, str, int]] = []
    for start in range(0, len(ids), 512):
        block = arr[start : start + 512, None] ^ arr[None, :]
        # popcount via byte lookup
        counts = np.unpackbits(block.view(np.uint8).reshape(*block.shape, 8), axis=-1).sum(axis=-1, dtype=np.int32)
        rows, cols = np.nonzero(counts <= 3)
        for r, c in zip(rows, cols):
            a, b = start + r, c
            if a < b:
                near_pairs.append((ids[a], ids[b], int(counts[r, c])))
    cross = [(a, b, d) for a, b, d in near_pairs if split_of[a] != split_of[b]]
    exact_cross = [g for g in exact_groups if len({split_of[i] for i in g}) > 1]
    # leakage handling: drop the train/val-side copy so the untouched test split stays whole
    removed: list[str] = []
    for a, b, _ in cross:
        victim = a if split_of[a] != "test" else b if split_of[b] != "test" else None
        if victim and victim not in removed:
            removed.append(victim)
    for g in exact_cross:
        for i in g:
            if split_of[i] != "test" and i not in removed and any(split_of[j] == "test" for j in g):
                removed.append(i)
    for stem in removed:
        s = split_of[stem]
        (out / "images" / s / f"{stem}.jpg").unlink(missing_ok=True)
        (out / "labels" / s / f"{stem}.txt").unlink(missing_ok=True)
        stats[s]["images"] -= 1
    manifest = [m for m in manifest if m[0] not in set(removed)]

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "split", "official_origin", "provenance", "width", "height", "person_boxes"])
        w.writerows(manifest)
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n",
        encoding="utf-8",
    )
    summary = {
        "seed": SEED,
        "splits": {s: dict(stats[s]) for s in SPLITS},
        "missing_annotation_for_member": missing_ann[:50],
        "annotation_without_image": no_image[:50],
        "annotation_without_image_count": len(no_image),
        "unreadable_images": unreadable,
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_cross_split_groups": len(exact_cross),
        "near_duplicate_pairs_hamming_le_3": len(near_pairs),
        "near_duplicate_cross_split_pairs": len(cross),
        "removed_for_leakage": removed,
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if "splits" not in k and "members" not in k}, indent=2)[:1500])
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
