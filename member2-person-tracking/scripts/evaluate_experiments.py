"""Evaluate finished experiment runs identically: CrowdHuman test (human labels; forgetting check),
the previous 46-image project test and ProjectTestV2 (both AI pseudo-labels, unverified).

Inference only; never modifies checkpoints. Writes outputs/experiments_v2/comparison.{json,md}.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)
from project_testset_baseline import fp_fn  # noqa: E402

EXP = ROOT / "outputs" / "experiments_v2"
V2 = Path("C:/Dataset/ProjectTestV2")
SPLITS = {
    "crowdhuman_test": "C:/Dataset/CrowdHuman/yolo/images/test",
    "project_test_46": "C:/Dataset/Combined/combinefinev1/project_test.txt",
    "project_test_v2": str(V2 / "test.txt"),
}
RUNS = {
    "start_yolotunev1": "outputs/yolotunev1/weights/best.pt",
    "A_baseline_combinefinev1": "outputs/combinefinev1/weights/best.pt",
    "B_lr0.0001": "outputs/experiments_v2/B_lr0.0001/weights/best.pt",
    "C_freeze10": "outputs/experiments_v2/C_freeze10/weights/best.pt",
    "D_freeze10_lr0.0001": "outputs/experiments_v2/D_freeze10_lr0.0001/weights/best.pt",
}
REUSE = {  # already-computed identical evaluations
    ("start_yolotunev1", "crowdhuman_test"): "outputs/yolotunev1/eval_test.json",
    ("A_baseline_combinefinev1", "crowdhuman_test"): "outputs/combinefinev1/eval_crowdhuman_test.json",
    ("A_baseline_combinefinev1", "project_test_46"): "outputs/combinefinev1/eval_project_test.json",
    ("start_yolotunev1", "project_test_46"): "outputs/yolotunev1/eval_project_test.json",
    ("start_yolotunev1", "project_test_v2"): "outputs/project_test_v2/baseline/eval_yolotunev1.json",
    ("A_baseline_combinefinev1", "project_test_v2"): "outputs/project_test_v2/baseline/eval_combinefinev1.json",
}


def main() -> None:
    (EXP / "eval").mkdir(parents=True, exist_ok=True)
    table = {}
    for run, ckpt in RUNS.items():
        if not (ROOT / ckpt).is_file():
            print("skip (no checkpoint):", run)
            continue
        table[run] = {}
        for split, images in SPLITS.items():
            out = ROOT / REUSE[(run, split)] if (run, split) in REUSE and (ROOT / REUSE[(run, split)]).is_file() else EXP / "eval" / f"{run}__{split}.json"
            if not out.is_file():
                print("evaluating", run, split, flush=True)
                subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_person_model.py"), "--model", ckpt, "--images", images,
                                "--split-name", split, "--out", str(out)], check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
            o = json.loads(out.read_text())["overall"]
            table[run][split] = {k: o[k] for k in ("images", "precision", "recall", "mAP50", "mAP50-95")}
        v2_imgs = [(V2 / l.strip()).as_posix() if not l.strip().startswith("C:") else l.strip() for l in (V2 / "test.txt").read_text().splitlines() if l.strip()]
        table[run]["project_test_v2"].update(fp_fn(ckpt, v2_imgs, EXP / "eval" / f"preds_{run}.json"))
    base = table.get("start_yolotunev1", {}).get("crowdhuman_test", {}).get("mAP50-95")
    for run, t in table.items():
        if base is not None and "crowdhuman_test" in t:
            t["crowdhuman_test"]["delta_mAP50-95_vs_start"] = round(t["crowdhuman_test"]["mAP50-95"] - base, 4)
            t["crowdhuman_test"]["forgetting_flag"] = bool(t["crowdhuman_test"]["delta_mAP50-95_vs_start"] < -0.01)
    (EXP / "comparison.json").write_text(json.dumps({"labels_note": "project splits use AI pseudo-labels, unverified; CrowdHuman uses human labels",
                                                     "results": table}, indent=1), encoding="utf-8")
    L = ["# Experiments B, C, D vs baseline", "",
         "> Project-camera columns use AI pseudo-labels (unverified): agreement with those labels, NOT accuracy. CrowdHuman uses human annotations.", "",
         "| Run | CrowdHuman mAP50-95 | Δ vs start | forgetting? | Project-46 mAP50 | Project-46 mAP50-95 | V2 mAP50 | V2 mAP50-95 | V2 P | V2 R | V2 FP | V2 FN |",
         "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run, t in table.items():
        c, p, v = t.get("crowdhuman_test", {}), t.get("project_test_46", {}), t.get("project_test_v2", {})
        L.append(f"| {run} | {c.get('mAP50-95', float('nan')):.4f} | {c.get('delta_mAP50-95_vs_start', 0):+.4f} | {'YES' if c.get('forgetting_flag') else 'no'} | "
                 f"{p.get('mAP50', float('nan')):.3f} | {p.get('mAP50-95', float('nan')):.3f} | {v.get('mAP50', float('nan')):.3f} | "
                 f"{v.get('mAP50-95', float('nan')):.3f} | {v.get('precision', float('nan')):.3f} | {v.get('recall', float('nan')):.3f} | {v.get('fp', '')} | {v.get('fn', '')} |")
    (EXP / "comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
