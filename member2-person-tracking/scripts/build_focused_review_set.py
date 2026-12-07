"""Build a focused, camera-diverse annotation review package (train + val groups only).

- Test camera groups are never selected (kept for final evaluation).
- Predictions from pretrained YOLOv8n and the fine-tuned candidate are SUGGESTIONS only.
  They are written to ai_suggestions.json and drawn on overlays; they never become labels.
- Original labels are read, copied into the package, and never modified.
- The package uses the same layout as the existing review server (images/, labels/,
  overlays/, review_manifest.csv), so it can be opened in scripts/annotation_review_server.py.
  Its bulk-accept function must NOT be used.
- Writes LIVE_STATUS.md and prints progress with ETA while predicting.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ultralytics_settings import configure_ultralytics_settings  # noqa: E402

configure_ultralytics_settings()

SOURCE = ROOT / "Dataset" / "cam multi-person"
SPLIT_DIR = ROOT / "outputs" / "cam_group_experiment_20261207" / "split"
PRETRAINED = ROOT / "models" / "yolov8n.pt"
CANDIDATE = ROOT / "outputs" / "cam_group_experiment_20261207" / "runs" / "yolov8n_pretrained_e20_b8" / "weights" / "best.pt"
MANIFEST_FIELDS = ("review_id", "source_image", "camera_group", "person_boxes", "label_copy", "overlay",
                   "review_status", "reviewer", "notes")
PER_CATEGORY = 40
CONTROL = 40
PRED_CONF = 0.25
STRONG = 0.5
IOU_MATCH = 0.5


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def xywh_to_xyxy(x, y, w, h):
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


class Status:
    def __init__(self, path: Path, started: float):
        self.path = path
        self.started = started
        self.warnings: list[str] = []

    def write(self, phase: str, done: int, total: int, current: str, note: str = "") -> None:
        elapsed = time.time() - self.started
        pct = 100.0 * done / total if total else 0.0
        eta = (elapsed / done * (total - done)) if done else None
        lines = [
            "# LIVE STATUS: annotation improvement (Phase 2)",
            "",
            f"- Updated: {datetime.now().isoformat(timespec='seconds')}",
            f"- Current phase: {phase}",
            f"- Current item: {current}",
            f"- Completed / total: {done} / {total} ({pct:.1f}%)",
            f"- Elapsed: {elapsed / 60:.1f} min",
            f"- ETA: {eta / 60:.1f} min" if eta is not None else "- ETA: not yet calculable",
            f"- Status: {'RUNNING' if done < total else 'DONE'}",
            f"- Note: {note}" if note else "- Note: none",
            "",
            "## Warnings / errors",
            *([f"- {w}" for w in self.warnings] or ["- none"]),
        ]
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[{pct:5.1f}%] {phase}: {done}/{total} elapsed {elapsed / 60:.1f} min "
              f"ETA {('%.1f min' % (eta / 60)) if eta is not None else 'n/a'} | {current}", flush=True)


def predict_all(weights: Path, paths: list[Path], status: Status, label: str) -> dict[str, list[tuple]]:
    from ultralytics import YOLO
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback.")
    import cv2

    model = YOLO(str(weights))
    out: dict[str, list[tuple]] = {}
    total = len(paths)
    # Read each image with OpenCV and predict in small batches: Ultralytics' own loader
    # ran out of memory after ~2,000 large (2048x1536) images in this environment.
    # One image per call: Ultralytics' list/batch loaders failed with MemoryError here.
    for i, p in enumerate(paths, 1):
        frame = cv2.imread(str(p))
        if frame is None:
            raise RuntimeError(f"unreadable image: {p}")
        res = model.predict(frame, conf=PRED_CONF, classes=[0], imgsz=640, device=0, verbose=False)[0]
        h, w = frame.shape[:2]
        boxes = []
        if res.boxes is not None and len(res.boxes):
            for xyxy, c in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                x1, y1, x2, y2 = xyxy
                boxes.append(((x1 / w, y1 / h, x2 / w, y2 / h), round(c, 4)))
        out[p.name] = boxes
        if i % 100 == 0 or i == total:
            status.write(f"predicting with {label}", i, total, p.name)
    return out


def read_label(path: Path) -> list[tuple[float, float, float, float]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c, x, y, w, h = line.split()
            rows.append((float(x), float(y), float(w), float(h)))
    return rows


def categorize(label_rows, pre, cand) -> dict[str, bool]:
    lab = [xywh_to_xyxy(*r) for r in label_rows]
    pre_strong = [b for b, c in pre if c >= STRONG]
    pre_any = [b for b, c in pre]
    cand_strong = [b for b, c in cand if c >= STRONG]
    missing = [b for b in pre_strong if all(iou(b, l) < IOU_MATCH for l in lab)]
    extra = [l for l in lab if all(iou(l, b) < IOU_MATCH for b in pre_any)]
    overlaps = sum(1 for i in range(len(lab)) for j in range(i + 1, len(lab)) if iou(lab[i], lab[j]) > 0.2)
    boundary = any(b[0] < 0.01 or b[1] < 0.01 or b[2] > 0.99 or b[3] > 0.99 for b in lab)
    return {
        "small_missing": any((b[3] - b[1]) < 0.10 for b in missing),
        "missed_person": len(missing) > 0,
        "possible_extra": len(extra) > 0,
        "empty_label_with_people": (len(lab) == 0 and len(pre_strong) > 0),
        "crowded_5plus": len(pre_strong) >= 5,
        "occlusion_overlap": overlaps > 0,
        "image_boundary": boundary,
        "model_disagreement": abs(len(pre_strong) - len(cand_strong)) >= 2,
        "low_conf_only": any(STRONG > c >= PRED_CONF for _, c in pre) and not pre_strong,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="New dated output directory (must not exist)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite: {out}")
    out.mkdir(parents=True)
    status = Status(out / "LIVE_STATUS.md", time.time())

    test_groups ={Path(x).name.split("_")[0] for x in (SPLIT_DIR / "test.txt").read_text().splitlines() if x.strip()}
    all_imgs = sorted(SOURCE.glob("*.jpg"))
    pool = [img for img in all_imgs if img.name.split("_")[0] not in test_groups]
    status.write("building pool", len(pool), len(pool), f"{len(pool)} train/val-group images (test groups excluded)")

    pre = predict_all(PRETRAINED, pool, status, "pretrained yolov8n")
    cand = predict_all(CANDIDATE, pool, status, "candidate yolov8n")

    rng = random.Random(args.seed)
    cats: dict[str, list[Path]] = defaultdict(list)
    per_image: dict[str, dict] = {}
    empties = 0
    for img in pool:
        lp = img.with_suffix(".txt")
        rows = read_label(lp) if lp.exists() else []
        empties += int(not rows)
        flags = categorize(rows, pre[img.name], cand[img.name])
        per_image[img.name] = {"flags": flags, "labels": len(rows),
                               "pre_strong": sum(c >= STRONG for _, c in pre[img.name]),
                               "cand_strong": sum(c >= STRONG for _, c in cand[img.name])}
        for k, v in flags.items():
            if v:
                cats[k].append(img)

    chosen: dict[str, str] = {}
    for cat in ["small_missing", "missed_person", "possible_extra", "empty_label_with_people", "crowded_5plus",
                "occlusion_overlap", "image_boundary", "model_disagreement", "low_conf_only"]:
        bygroup = defaultdict(list)
        for img in cats[cat]:
            bygroup[img.name.split("_")[0]].append(img)
        for g in bygroup:
            rng.shuffle(bygroup[g])
        picked = 0
        groups = sorted(bygroup)
        while picked < PER_CATEGORY and any(bygroup.values()):
            for g in groups:
                if bygroup[g] and picked < PER_CATEGORY:
                    img = bygroup[g].pop()
                    if img.name not in chosen:
                        chosen[img.name] = cat
                        picked += 1
    control_pool = [img for img in pool if img.name not in chosen]
    rng.shuffle(control_pool)
    for img in control_pool[:CONTROL]:
        chosen[img.name] = "control_random"

    images_dir = out / "images"; labels_dir = out / "labels"; overlay_dir = out / "overlays"
    for d in (images_dir, labels_dir, overlay_dir):
        d.mkdir()
    from PIL import Image, ImageDraw

    rows_out = []
    suggestions = {}
    order = sorted(chosen, key=lambda n: (chosen[n], n))
    for i, name in enumerate(order, 1):
        review_id = f"review_{i:04d}"
        img = SOURCE / name
        lp = img.with_suffix(".txt")
        shutil.copy2(img, images_dir / f"{review_id}.jpg")
        shutil.copy2(lp, labels_dir / f"{review_id}.txt")
        rows = read_label(lp)
        im = Image.open(img).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        for x, y, w, h in rows:
            d.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], outline=(0, 255, 255), width=3)
        for box, c in pre[name]:
            d.rectangle([box[0] * W, box[1] * H, box[2] * W, box[3] * H], outline=(255, 140, 0), width=2)
        for box, c in cand[name]:
            d.rectangle([box[0] * W, box[1] * H, box[2] * W, box[3] * H], outline=(0, 255, 0), width=2)
        d.rectangle([0, 0, 900, 40], fill=(0, 0, 0))
        d.text((8, 12), "cyan=EXISTING label (candidate, not verified)  orange=pretrained AI  green=candidate AI", fill=(255, 255, 255))
        im.thumbnail((1280, 1280))
        im.save(overlay_dir / f"{review_id}.jpg", quality=88)
        suggestions[review_id] = {
            "source_image": name, "category": chosen[name],
            "pretrained_ai": [{"bbox_xyxy_norm": [round(v, 5) for v in b], "conf": c} for b, c in pre[name]],
            "candidate_ai": [{"bbox_xyxy_norm": [round(v, 5) for v in b], "conf": c} for b, c in cand[name]],
            "flags": per_image[name]["flags"],
        }
        rows_out.append({"review_id": review_id, "source_image": name, "camera_group": name.split("_")[0],
                         "person_boxes": len(rows), "label_copy": f"labels/{review_id}.txt",
                         "overlay": f"overlays/{review_id}.jpg", "review_status": "pending",
                         "reviewer": "", "notes": f"category={chosen[name]}"})
        if i % 50 == 0 or i == len(order):
            status.write("building review package", i, len(order), name)

    with (out / "review_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    (out / "ai_suggestions.json").write_text(json.dumps(suggestions, indent=1), encoding="utf-8")

    flag_counts = Counter(k for v in per_image.values() for k, f in v["flags"].items() if f)
    selected_counts = Counter(chosen.values())
    groups_selected = Counter(n.split("_")[0] for n in chosen)
    stats = {
        "pool_images_train_val_groups": len(pool),
        "pool_empty_label_images": empties,
        "flag_counts_over_pool": dict(flag_counts),
        "selected_by_category": dict(selected_counts),
        "selected_total": len(chosen),
        "selected_camera_groups": dict(groups_selected),
        "test_groups_excluded": sorted(test_groups),
        "label_source": "AI/candidate labels from Dataset/cam multi-person (NOT human-verified)",
        "human_verified_boxes": 0,
    }
    (out / "selection_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    status.write("done", len(order), len(order), "review package written", "awaiting human review")
    print(json.dumps({k: stats[k] for k in ("selected_total", "selected_by_category")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
