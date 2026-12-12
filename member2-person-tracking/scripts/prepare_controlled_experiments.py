"""Stage 6: prepare (NOT run) the controlled fine-tuning experiments.

Writes configs/experiments/*.json, outputs/project_test_v2/experiment_plan.md and
scripts/run_controlled_experiments.py's input. Starts no training and touches no checkpoint.
It does inspect the starting checkpoint (layer table) to show what freeze=10 would freeze.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PIN_MEMORY", "False")
os.chdir(ROOT)
from ultralytics_settings import configure_ultralytics_settings  # noqa: E402

configure_ultralytics_settings()

CONFIG_DIR = ROOT / "configs" / "experiments"
OUT = ROOT / "outputs" / "project_test_v2"
START = "outputs/yolotunev1/weights/best.pt"
DATA = "C:/Dataset/Combined/combinefinev1/data.yaml"

COMMON = dict(data=DATA, start_weights=START, epochs=15, imgsz=640, batch=8, workers=2, seed=0, deterministic=True,
              optimizer="AdamW", lrf=0.1, warmup_epochs=1, patience=8, close_mosaic=3, amp=True, device=0, cache=False)
EXPERIMENTS = {
    "A_baseline": dict(COMMON, lr0=0.0005, freeze=None, reuse_existing_run="outputs/combinefinev1",
                       description="Existing combinefinev1 configuration. Already trained: reuse its weights and metrics, "
                                   "re-run only to confirm reproducibility."),
    "B_lr0.0001": dict(COMMON, lr0=0.0001, freeze=None, description="Lower learning rate, nothing frozen."),
    "C_freeze10": dict(COMMON, lr0=0.0005, freeze=10, description="First 10 layers frozen, baseline learning rate."),
    "D_freeze10_lr0.0001": dict(COMMON, lr0=0.0001, freeze=10, description="First 10 layers frozen and learning rate 0.0001."),
}


def layer_table() -> list[dict]:
    from ultralytics import YOLO

    model = YOLO(str(ROOT / START))
    rows = []
    total = sum(p.numel() for p in model.model.parameters())
    cumulative = 0
    for i, layer in enumerate(model.model.model):
        n = sum(p.numel() for p in layer.parameters())
        if i < 10:
            cumulative += n
        rows.append({"index": i, "type": type(layer).__name__, "params": n})
    return [{"total_params": total, "frozen_by_freeze10": cumulative, "frozen_share": round(cumulative / total, 3)}] + rows


def overfitting_notes() -> dict:
    out = {}
    for name in ("yolotunev1", "combinefinev1"):
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader((ROOT / "outputs" / name / "results.csv").open())]
        f = lambda r, k: float(r[k])  # noqa: E731
        last, best = rows[-1], max(rows, key=lambda r: f(r, "metrics/mAP50-95(B)"))
        first_val = f(rows[0], "val/cls_loss")
        out[name] = {
            "epochs": len(rows), "best_epoch": int(best["epoch"]), "best_val_mAP50-95": round(f(best, "metrics/mAP50-95(B)"), 4),
            "last_val_mAP50-95": round(f(last, "metrics/mAP50-95(B)"), 4),
            "train_box_loss_last": round(f(last, "train/box_loss"), 3), "val_box_loss_last": round(f(last, "val/box_loss"), 3),
            "train_cls_loss_last": round(f(last, "train/cls_loss"), 3), "val_cls_loss_last": round(f(last, "val/cls_loss"), 3),
            "val_cls_loss_first": round(first_val, 3),
            "val_cls_loss_min": round(min(f(r, "val/cls_loss") for r in rows), 3),
        }
    return out


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, cfg in EXPERIMENTS.items():
        path = CONFIG_DIR / f"{name}.json"
        if path.exists():
            raise SystemExit(f"{path} already exists; refusing to overwrite")
        path.write_text(json.dumps({"name": name, **cfg}, indent=2), encoding="utf-8")
    layers = layer_table()
    notes = overfitting_notes()
    (OUT / "experiment_inputs.json").write_text(json.dumps({"layers": layers, "overfitting": notes}, indent=1), encoding="utf-8")
    plan = [
        "# Controlled experiment plan (prepared, NOT started)", "",
        "No model has been trained in this phase. Nothing below runs until you approve it.", "",
        "## Identical conditions for every run", "",
        f"- Start from `{START}` (the CrowdHuman-only model), same as combinefinev1.",
        f"- Same data: `{DATA}` (CrowdHuman + project train/val groups). Same seed 0, deterministic, 15 epochs, batch 8, "
        "image size 640, AdamW, warmup 1, lrf 0.1, patience 8, close_mosaic 3.",
        "- Only the learning rate and `freeze` differ between runs.",
        "- Best epoch chosen by the combined validation split only. Test sets are never used for selection or tuning.",
        "- Output to `outputs/experiments_v2/<name>/`; the runner refuses to write into an existing folder, so no checkpoint is overwritten.", "",
        "| Run | lr0 | freeze | Notes |", "|---|---:|---:|---|",
    ]
    for name, cfg in EXPERIMENTS.items():
        plan.append(f"| {name} | {cfg['lr0']} | {cfg['freeze'] if cfg['freeze'] else 'none'} | {cfg['description']} |")
    plan += ["", "## What freeze=10 freezes", "",
             f"First 10 layers = {layers[0]['frozen_by_freeze10']:,} of {layers[0]['total_params']:,} parameters ({layers[0]['frozen_share']*100:.0f}%).", "",
             "| Layer | Type | Parameters |", "|---:|---|---:|"]
    for r in layers[1:14]:
        plan.append(f"| {r['index']} | {r['type']} | {r['params']:,} |")
    plan += ["", "## Overfitting pattern in existing runs (from results.csv)", ""]
    for n, v in notes.items():
        plan.append(f"- **{n}**: {v['epochs']} epochs, best epoch {v['best_epoch']} (val mAP50-95 {v['best_val_mAP50-95']}), last {v['last_val_mAP50-95']}. "
                    f"Last-epoch train vs val box loss {v['train_box_loss_last']} vs {v['val_box_loss_last']}; cls loss {v['train_cls_loss_last']} vs {v['val_cls_loss_last']} "
                    f"(val cls loss fell from {v['val_cls_loss_first']} to a minimum of {v['val_cls_loss_min']}).")
    plan += ["",
             "Reading: yolotunev1 was still improving at epoch 30 (no overfitting, probably under-trained). combinefinev1 shows a flattening of validation loss from about epoch 8 and a train/validation gap that opens after mosaic was switched off (epoch 13). Validation mAP still creeps up to the last epoch, so this is a mild warning, not clear overfitting. Its best epoch is the last one, so the run was stopped by the epoch limit, not by early stopping. The validation split is mostly CrowdHuman, so it cannot show how well project cameras are handled.", "",
             "## Evaluation of each finished run (identical for all)", "",
             "1. **CrowdHuman regression check (forgetting)**: held-out CrowdHuman test (4,370 images, human annotations). "
             "Report the change against the starting model yolotunev1 (mAP50 0.821, mAP50-95 0.502). "
             "A fall of more than 0.01 mAP50-95 is flagged as forgetting.",
             "2. **Previous 46-image project test** (user-attested pseudo-labels).",
             "3. **ProjectTestV2** (pseudo-labels, larger, camera groups held out). Also report FP and FN at conf 0.25.",
             "4. Rank runs by agreement with the pseudo-labels AND by CrowdHuman retention. A run that gains on the pseudo-labels "
             "but loses on CrowdHuman is rejected as forgetting.", "",
             "## Limits", "",
             "- Every project-camera number comes from AI pseudo-labels and can not be quoted as accuracy.",
             "- Differences below about 0.01 mAP are within run-to-run noise (single seed). Run seeds 0, 1, 2 for any finalist.",
             "- Genuine accuracy claims need human-verified boxes on a sample of ProjectTestV2. That has not been done.",
             "- Training on the pseudo-labelled project images can teach missed people as background. See the annotation analysis "
             "for how often the models disagree with those labels."]
    (OUT / "experiment_plan.md").write_text("\n".join(plan) + "\n", encoding="utf-8")
    print("\n".join(plan))


if __name__ == "__main__":
    main()
