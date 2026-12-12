"""Stage 3: automated annotation analysis of ProjectTestV2. No human review.

Runs several existing detectors (inference only, no training) on the test images, then flags where the
AI pseudo-labels and the models disagree. Every flag is an AI-generated suspicion, not a verified error:
the model may be the one that is wrong. Writes outputs/project_test_v2/annotation_analysis.{csv,json,md}
and predictions_<model>.json (reused by the baseline evaluation).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PIN_MEMORY", "False")
os.chdir(ROOT)
from ultralytics_settings import configure_ultralytics_settings  # noqa: E402

configure_ultralytics_settings()
from src.project_testset import iou, parse_label_file, to_xyxy  # noqa: E402

DEST = Path("C:/Dataset/ProjectTestV2")
OUT = ROOT / "outputs" / "project_test_v2"
# Detectors used only to FLAG suspicious annotations. None of them was trained on these camera groups
# (COCO-pretrained x2 and combinefinev1, which trained on other groups).
MODELS = {
    "yolov8n_coco": ROOT / "models" / "yolov8n.pt",
    "yolo26n_coco": ROOT / "models" / "yolo26n.pt",
    "combinefinev1": ROOT / "outputs" / "combinefinev1" / "weights" / "best.pt",
}
CONF = 0.25
STRONG = 0.5


def predict(model_path: Path, images: list[str]) -> dict[str, list[list[float]]]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    out = {}
    for start in range(0, len(images), 16):
        chunk = images[start:start + 16]
        for r in model.predict(chunk, imgsz=640, conf=CONF, classes=[0], device=0, verbose=False):
            boxes = r.boxes
            out[Path(r.path).name] = [[*map(float, b.xyxy[0].tolist()), float(b.conf[0])] for b in boxes]
    return out


def main() -> None:
    manifest = list(csv.DictReader((DEST / "manifest.csv").open(encoding="utf-8")))
    images = [(DEST / m["image"]).as_posix() for m in manifest]
    preds = {}
    for name, path in MODELS.items():
        cache = OUT / f"predictions_{name}.json"
        if cache.exists():
            preds[name] = json.loads(cache.read_text())
        else:
            print("predicting with", name, flush=True)
            preds[name] = predict(path, images)
            cache.write_text(json.dumps(preds[name]), encoding="utf-8")

    rows = []
    totals = Counter()
    for m in manifest:
        fname = m["original_filename"]
        w, h = int(m["width"]), int(m["height"])
        parsed, _ = parse_label_file(DEST / "labels" / "test" / Path(fname).with_suffix(".txt").name)
        labels = [to_xyxy(r, w, h) for r in parsed]
        per_model = {n: [p for p in preds[n].get(fname, [])] for n in MODELS}
        strong = {n: [p for p in v if p[4] >= STRONG] for n, v in per_model.items()}
        counts = {n: len(v) for n, v in strong.items()}

        # a label box is "unsupported" when no model has any box (conf>=CONF) overlapping it at IoU>=0.5
        unsupported = 0
        misplaced = 0
        for lb in labels:
            best = max((iou(lb, p[:4]) for v in per_model.values() for p in v), default=0.0)
            if best < 0.1:
                unsupported += 1
            elif best < 0.5:
                misplaced += 1
        # a model "person" is unmatched when no label overlaps it; flagged only when >=2 models agree on it
        missing_votes = []
        for n, v in strong.items():
            for p in v:
                if not any(iou(p[:4], lb) >= 0.5 for lb in labels):
                    missing_votes.append((n, p))
        missing_consensus = 0
        used = [False] * len(missing_votes)
        for i, (n1, p1) in enumerate(missing_votes):
            if used[i]:
                continue
            group = {n1}
            for j in range(i + 1, len(missing_votes)):
                if not used[j] and missing_votes[j][0] not in group and iou(p1[:4], missing_votes[j][1][:4]) >= 0.55:
                    group.add(missing_votes[j][0])
                    used[j] = True
            if len(group) >= 2:
                missing_consensus += 1
        spread = max(counts.values()) - min(counts.values())
        flags = []
        if missing_consensus:
            flags.append("possible_missing_person_box")
        if unsupported:
            flags.append("possible_extra_box")
        if misplaced:
            flags.append("possible_misplaced_box")
        if not labels and any(counts.values()):
            flags.append("empty_label_but_models_see_people")
        if not labels and not any(counts.values()):
            flags.append("empty_label_models_agree_empty")
        if spread >= 2:
            flags.append("model_disagreement")
        rows.append({"image": fname, "camera_group": m["camera_group"], "pseudo_label_boxes": len(labels),
                     **{f"{n}_people_conf50": c for n, c in counts.items()},
                     "missing_consensus_boxes": missing_consensus, "unsupported_label_boxes": unsupported,
                     "possibly_misplaced_label_boxes": misplaced, "model_count_spread": spread, "flags": ";".join(flags)})
        for f in flags:
            totals[f] += 1

    with (OUT / "annotation_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    clean = sum(1 for r in rows if not r["flags"] or r["flags"] == "empty_label_models_agree_empty")
    by_group = {}
    for g in sorted({r["camera_group"] for r in rows}):
        sub = [r for r in rows if r["camera_group"] == g]
        by_group[g] = {"images": len(sub), "flagged": sum(1 for r in sub if r["flags"] and r["flags"] != "empty_label_models_agree_empty"),
                       "pseudo_label_boxes": sum(r["pseudo_label_boxes"] for r in sub),
                       "missing_consensus_boxes": sum(r["missing_consensus_boxes"] for r in sub),
                       "unsupported_label_boxes": sum(r["unsupported_label_boxes"] for r in sub)}
    summary = {
        "labels_are": "AI pseudo-labels, unverified. Flags below are AI-generated suspicions, not confirmed errors.",
        "models_used_for_flagging": {n: p.name for n, p in MODELS.items()},
        "thresholds": {"prediction_conf": CONF, "strong_conf": STRONG, "annotation_iou": 0.5, "cross_model_iou": 0.55},
        "images": len(rows), "flag_counts": dict(totals), "images_without_suspicious_flags": clean,
        "totals": {k: sum(r[k] for r in rows) for k in ("pseudo_label_boxes", "missing_consensus_boxes",
                                                       "unsupported_label_boxes", "possibly_misplaced_label_boxes")},
        "by_group": by_group,
    }
    (OUT / "annotation_analysis.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
