"""Stage 5: baseline evaluation of existing checkpoints on ProjectTestV2, using the AI PSEUDO-LABELS.

These numbers measure agreement with unverified AI pseudo-labels. They are NOT accuracy against genuine
ground truth. CrowdHuman results are kept in their own table (they use human annotations).

Inference only: no training, no checkpoint is written or modified.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PIN_MEMORY", "False")
os.chdir(ROOT)
from src.project_testset import iou, parse_label_file, to_xyxy  # noqa: E402

DEST = Path("C:/Dataset/ProjectTestV2")
OUT = ROOT / "outputs" / "project_test_v2"
BASE = OUT / "baseline"
# name -> (checkpoint, held-out status note)
MODELS = {
    "yolov8n_coco": ("models/yolov8n.pt", "COCO-pretrained; never saw these images"),
    "yolo26n_coco": ("models/yolo26n.pt", "COCO-pretrained; never saw these images"),
    "yolotunev1": ("outputs/yolotunev1/weights/best.pt", "CrowdHuman only; never saw these images"),
    "combinefinev1": ("outputs/combinefinev1/weights/best.pt", "CrowdHuman + other project camera groups; these groups held out"),
}
CROWDHUMAN = {  # existing human-annotated results, copied verbatim from earlier evaluations
    "yolotunev1": "outputs/yolotunev1/eval_test.json",
    "combinefinev1": "outputs/combinefinev1/eval_crowdhuman_test.json",
}


def fp_fn(model_path: str, images: list[str], cache: Path) -> dict:
    if cache.exists():
        preds = json.loads(cache.read_text())
    else:
        from ultralytics import YOLO

        model = YOLO(str(ROOT / model_path))
        preds = {}
        for s in range(0, len(images), 16):
            for r in model.predict(images[s:s + 16], imgsz=640, conf=0.25, classes=[0], device=0, verbose=False):
                preds[Path(r.path).name] = [[*map(float, b.xyxy[0].tolist()), float(b.conf[0])] for b in r.boxes]
        cache.write_text(json.dumps(preds), encoding="utf-8")
    manifest = list(csv.DictReader((DEST / "manifest.csv").open(encoding="utf-8")))
    tp = fp = fn = 0
    for m in manifest:
        name = m["original_filename"]
        rows, _ = parse_label_file(DEST / "labels" / "test" / Path(name).with_suffix(".txt").name)
        labels = [to_xyxy(r, int(m["width"]), int(m["height"])) for r in rows]
        p = sorted(preds.get(name, []), key=lambda x: -x[4])
        used = set()
        for pb in p:
            best, bi = 0.0, -1
            for i, lb in enumerate(labels):
                if i in used:
                    continue
                v = iou(pb[:4], lb)
                if v > best:
                    best, bi = v, i
            if best >= 0.5:
                used.add(bi)
                tp += 1
            else:
                fp += 1
        fn += len(labels) - len(used)
    return {"tp": tp, "fp": fp, "fn": fn, "conf": 0.25, "iou": 0.5}


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    manifest = list(csv.DictReader((DEST / "manifest.csv").open(encoding="utf-8")))
    images = [(DEST / m["image"]).as_posix() for m in manifest]
    table = []
    for name, (ckpt, note) in MODELS.items():
        out = BASE / f"eval_{name}.json"
        if not out.exists():
            print("evaluating", name, flush=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_person_model.py"), "--model", ckpt,
                            "--images", str(DEST / "test.txt"), "--split-name", "project_test_v2_pseudo_labels",
                            "--out", str(out)], check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
        ev = json.loads(out.read_text())["overall"]
        cache = OUT / f"predictions_{name}.json"
        counts = fp_fn(ckpt, images, cache)
        table.append({"model": name, "checkpoint": ckpt, "note": note, "images": ev["images"], "precision": ev["precision"],
                      "recall": ev["recall"], "mAP50": ev["mAP50"], "mAP50-95": ev["mAP50-95"], **counts})
    ch = {}
    for name, p in CROWDHUMAN.items():
        f = ROOT / p
        if f.exists():
            o = json.loads(f.read_text())["overall"]
            ch[name] = {k: o[k] for k in ("images", "precision", "recall", "mAP50", "mAP50-95")}
    result = {"labels_are": "AI pseudo-labels, unverified. Metrics measure agreement with them, NOT accuracy.",
              "project_test_v2": table, "crowdhuman_test_human_annotated_separate": ch}
    (OUT / "baseline_evaluation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    lines = ["# Baseline evaluation on ProjectTestV2 (PSEUDO-LABELS)", "",
             "> **These metrics use AI-generated, unverified pseudo-labels.** They show agreement with those labels and are not "
             "genuine ground-truth accuracy. A model can score low because the labels miss people, and high because the labels "
             "copy a similar model's mistakes.", "",
             f"Images: {table[0]['images']}. Metrics from the same Ultralytics validation as earlier splits (conf 0.001, IoU 0.7, imgsz 640). "
             "False positives/negatives: predictions at conf >= 0.25, matched to pseudo-labels at IoU >= 0.5.", "",
             "| Model | P | R | mAP50 | mAP50-95 | TP | FP | FN | Held-out status |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for t in table:
        lines.append(f"| {t['model']} | {t['precision']:.3f} | {t['recall']:.3f} | {t['mAP50']:.3f} | {t['mAP50-95']:.3f} | "
                     f"{t['tp']} | {t['fp']} | {t['fn']} | {t['note']} |")
    lines += ["", "## CrowdHuman held-out test (human-annotated, kept separate)", "",
              "| Model | Images | P | R | mAP50 | mAP50-95 |", "|---|---:|---:|---:|---:|---:|"]
    for n, o in ch.items():
        lines.append(f"| {n} | {o['images']} | {o['precision']:.3f} | {o['recall']:.3f} | {o['mAP50']:.3f} | {o['mAP50-95']:.3f} |")
    (OUT / "baseline_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
