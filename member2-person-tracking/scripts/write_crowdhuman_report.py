"""Render outputs/yolotunev1/dataset_report.md from the converter's stats.json and a validation JSON."""
import json
import sys
from pathlib import Path

stats = json.loads(Path("C:/Dataset/CrowdHuman/yolo/stats.json").read_text(encoding="utf-8"))
val = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(__file__).resolve().parents[1] / "outputs" / "yolotunev1" / "dataset_report.md"
sp = stats["splits"]
S = ("train", "val", "test")


def row(label, key):
    vals = [sp[s].get(key, 0) for s in S]
    return f"| {label} | " + " | ".join(f"{v:,}" for v in vals) + f" | {sum(vals):,} |"


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


lines = [
    "# CrowdHuman dataset report (yolotunev1)",
    "",
    "Source: CrowdHuman (Shao et al., arXiv:1805.00123), non-commercial research use only. Downloaded from the dataset author's Hugging Face repo `sshao0516/CrowdHuman` because the official Google Drive links return 404 (checked 2026-12-11). No checksums are published, so integrity was checked structurally (zip CRC test, official image counts, annotation/image pairing, image decoding).",
    "",
    "Raw files: `C:\\Dataset\\CrowdHuman\\raw\\` (never modified). YOLO dataset: `C:\\Dataset\\CrowdHuman\\yolo\\`. Converter: `scripts/prepare_crowdhuman.py`. Seed: " + str(stats["seed"]) + ".",
    "",
    "## Split policy",
    "- The official test set (5,000 images) has no public labels and is not used.",
    "- Official train (15,000) -> seeded 90/10 split into **train / val**.",
    "- Official val (4,370, fully annotated) -> **held-out test**. It is not used for training or checkpoint selection.",
    "",
    "## Counts",
    "| | train | val | test | total |",
    "|---|---:|---:|---:|---:|",
    row("Images", "images"),
    "| **Person boxes in final label files (full-body, class 0)** | " + " | ".join(f"{val[s]['boxes']:,}" for s in S) + f" | {sum(val[s]['boxes'] for s in S):,} |",
    row("Person boxes converted, before leakage removal", "person_boxes"),
    row("Person boxes in annotations (tag=person)", "ann_person_total"),
    row("Excluded: person boxes flagged ignore=1", "excluded_person_ignore_flag"),
    row("Excluded: 'mask' regions (crowd / reflection)", "excluded_mask_region"),
    row("Boxes clipped to the image edge", "clipped_to_image"),
    "",
    "The rows from 'converted' downwards were counted before the leakage removal below; the removed images held "
    + ", ".join(f"{sp[s]['person_boxes'] - val[s]['boxes']:,} {s}" for s in S)
    + " converted boxes, which are not in the final label files.",
    "",
    "Reconciliation before leakage removal (converted + ignore-flagged = annotated persons): "
    + ", ".join(
        f"{s}: {sp[s]['person_boxes']:,} + {sp[s]['excluded_person_ignore_flag']:,} = {sp[s]['person_boxes'] + sp[s]['excluded_person_ignore_flag']:,} (annotated {sp[s]['ann_person_total']:,})"
        for s in S
    )
    + ".",
    "",
    "## Box size distribution (area in original image pixels; small < 32^2, medium < 96^2, large >= 96^2)",
    "| | train | val | test |",
    "|---|---:|---:|---:|",
]
for label, key in (("Small", "size_small"), ("Medium", "size_medium"), ("Large", "size_large")):
    cells = [f"{sp[s].get(key, 0):,} ({pct(sp[s].get(key, 0), sp[s]['person_boxes'])})" for s in S]
    lines.append(f"| {label} | " + " | ".join(cells) + " |")
lines += [
    "",
    "## Annotation handling (nothing dropped silently)",
    "- Converted: `tag == person` with `extra.ignore != 1`, using the **full-body box (`fbox`)**, clipped to the image, normalised to `0 cx cy w h`.",
    "- Not converted: head boxes (`hbox`), visible boxes (`vbox`), `tag == mask` regions (crowds, reflections) and persons flagged `ignore=1`. YOLO cannot represent ignore regions, so unlabeled crowd/mask areas may appear as false positives during validation.",
    "- `fbox` is the amodal full-body box, so occluded people have boxes extending over the occluder, and many extend past the image edge (clipped, counts above).",
    "- Invalid annotations found: " + str({k: v for s in S for k, v in sp[s].items() if k.startswith("invalid")} or "none (no non-positive, outside-image or under-2px boxes)") + ".",
    "- Images with an annotation but no image file: " + str(stats["annotation_without_image_count"]) + ". Unreadable images: " + str(len(stats["unreadable_images"])) + ".",
    "",
    "## Duplicates and leakage",
    f"- Exact duplicate groups (MD5): {stats['exact_duplicate_groups']} (cross-split: {stats['exact_duplicate_cross_split_groups']}).",
    f"- Near-duplicate pairs (64-bit dHash, Hamming <= 3): {stats['near_duplicate_pairs_hamming_le_3']}, of which {stats['near_duplicate_cross_split_pairs']} cross splits.",
    f"- Action: {len(stats['removed_for_leakage'])} train/val images were **removed** so no near-duplicate of a test image remains in train or val. The test split was left whole. The conservative hash threshold may include a few false positives; removing them only costs training images. IDs are listed in `stats.json`.",
    "- dHash only finds near-identical frames; it cannot find different photos of the same scene or event.",
    "",
    "## Validation of the written dataset",
    "| | train | val | test |",
    "|---|---:|---:|---:|",
]
for label, key in (("Image files", "images"), ("Label files", "labels"), ("Unpaired image/label", "unpaired"), ("Box rows", "boxes"), ("Invalid rows (class != 0, out of range)", "invalid_rows"), ("Empty label files", "empty_label_files"), ("Max boxes in one image", "max_boxes_per_image")):
    lines.append(f"| {label} | " + " | ".join(f"{val[s][key]:,}" for s in S) + " |")
lines += [
    "",
    f"Image-ID overlap between splits: {val['id_overlap']}.",
    "",
    "Visual check: converted boxes were drawn on a sample image and align with the people (including occluded ones).",
    "",
    "## Limits",
    "- Labels are the dataset's own annotations. They are not re-verified by a human here, and metrics from this dataset describe CrowdHuman-style scenes, not your CCTV footage.",
    "- Size buckets use original image pixels; training at imgsz 640 shrinks small people further.",
]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", out)
