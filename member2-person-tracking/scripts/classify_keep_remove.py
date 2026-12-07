"""Read-only KEEP / REMOVE / ARCHIVE / REVIEW classification of every Member 2 file.

Inputs (read only): outputs/project_cleanup_20261208/all_files_classified.csv and duplicate_files.csv.
Writes only: keep_remove_archive_review.csv and classification_summary.md in --out.
Nothing is moved, renamed or deleted. The decision is a PROPOSAL until the user approves.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def decide(path: str, cat: str, is_dup_copy: bool, is_dup_keeper: bool) -> tuple[str, str]:
    p = path.lower()
    # Temporary / regenerated: remove candidates (after approval).
    if "__pycache__/" in p or p.endswith(".pyc") or ".pytest_cache/" in p or p.startswith(".ultralytics/"):
        return "REMOVE", "Regenerated cache; no research value"
    if p.endswith(".cache"):
        return "REMOVE", "Ultralytics label cache; regenerated on next run"
    # Active environment: keep.
    if p.startswith(".venv/"):
        return "KEEP", "Active Python environment (torch 2.14.1+cu132, ultralytics 8.4.177)"
    # Original data and annotations: never remove.
    if p.startswith("dataset/cam multi-person/") or p.startswith("dataset/videos/") or p.startswith("dataset/shoplifting/") or p.startswith("dataset/someone") or p.startswith("dataset/no one"):
        return "KEEP", "Original research data; never removed"
    if p.startswith("dataset/yolo/") and p.endswith((".png", ".jpg", ".txt")):
        return "REVIEW", "Pre-existing YOLO dataset; provenance partly documented; keep until verified"
    if p.startswith("dataset/yolo_cam_multiperson/"):
        if is_dup_copy:
            return "REVIEW", "Exact copy of Dataset/cam multi-person; referenced by dataset.yaml and old training args; hard-link option"
        return "KEEP", "Dataset copy in use"
    # Checkpoints.
    if p.startswith("models/backup/"):
        return "ARCHIVE", "Exact duplicate of a checkpoint in models/; keep one copy in an archive"
    if p.startswith("models/") and p.endswith(".pt"):
        return "KEEP", "Checkpoint referenced by source code or tests; needed for inference or comparison"
    if p.startswith("runs/") and p.endswith(".pt"):
        return "ARCHIVE", "Duplicate of models/yolov8n-cam-multiperson.pt (byte-identical); keep training args and results.csv"
    if p.startswith("runs/"):
        return "KEEP", "Old training run record (args, results, plots); evidence for Dataset/yolo_cam_multiperson training"
    if p.startswith("outputs/cam_group_experiment_20261207/") and p.endswith(".pt"):
        return "KEEP", "Candidate checkpoint (best/last); needed for comparison and reproducibility"
    if p.startswith("outputs/cam_group_experiment_20261207/"):
        return "KEEP", "Camera-group split, metrics and logs; required for retraining and evidence"
    if p.startswith("annotation_reviews/"):
        return "KEEP", "Annotation review decisions, corrections and backups; never remove"
    if p.startswith("outputs/annotation_improvement_20261207/"):
        return "KEEP", "Current 400-image review package and AI suggestions"
    if p.startswith("outputs/project_cleanup_20261208/"):
        return "KEEP", "This audit's reports"
    if p.startswith("training_dataset/"):
        if is_dup_copy:
            return "REVIEW", "Oct 2026 pseudo-label set behind yolov8n_finetuned.pt; contains exact copies of images"
        return "KEEP", "Training set behind yolov8n_finetuned.pt"
    if p.startswith("data/"):
        if is_dup_copy:
            return "REVIEW", "Exact copy of Dataset/videos; referenced by scripts/run_baseline.py"
        return "KEEP", "Video input"
    if p.startswith("outputs/bytetrack_candidate_20261207_smoke/videos/"):
        return "ARCHIVE", "Smoke-run MP4 byte-identical to main run; keep report and summary"
    if p.startswith("outputs/bytetrack_comparison_20261207/candidate/videos/") and is_dup_copy:
        return "ARCHIVE", "Byte-identical to main run MP4; referenced by comparison report"
    if p.startswith("outputs/bytetrack_candidate_20261207") or p.startswith("outputs/bytetrack_comparison_20261207/") or p.startswith("outputs/bytetrack_visual_evidence_20261207/") or p.startswith("outputs/bytetrack_candidate_20261207_retry"):
        if p.endswith((".mp4", ".gif")):
            return "KEEP", "ByteTrack annotated video evidence (keep one copy of each)"
        return "KEEP", "ByteTrack evidence (JSON, metadata, logs, reports)"
    if p.startswith("outputs/ai_pseudo_audit_20261201/") and p.endswith((".mp4", ".gif")):
        return "ARCHIVE", "Superseded pseudo-label video output; reports cite it"
    if p.startswith("outputs/baseline") and p.endswith((".mp4", ".gif")):
        return "ARCHIVE", "Early baseline video output; superseded by comparison runs"
    if p.startswith("outputs/") and p.endswith((".mp4", ".gif")):
        return "REVIEW", "Rendered video; purpose unclear"
    if p.startswith("outputs/") and p.endswith((".json", ".jsonl", ".csv", ".md", ".txt", ".log", ".jpg", ".png")):
        return "REVIEW", "Output report or log; purpose unclear until checked"
    if p.startswith("member2_dataset_colab.zip"):
        return "ARCHIVE", "Colab bundle; reproducible with package_dataset_for_colab.py"
    if p.startswith("dashboard/dist") or p.startswith("dashboard/ui_build"):
        return "REVIEW", "Built dashboard artifact; regenerable from dashboard/src"
    if p.startswith("dashboard/"):
        return "REVIEW", "Dashboard file; purpose not documented in Member 2 README"
    if p.startswith(("src/", "scripts/", "tests/", "configs/", "notebooks/")):
        return "KEEP", "Source, tests, configuration or notebook"
    if p.endswith((".py", ".md", ".yaml", ".yml", ".txt", ".ipynb", ".json", ".toml")) and "/" not in p:
        return "KEEP", "Root source, configuration or documentation"
    if cat == "A":
        return "KEEP", "Source or dependency"
    return "REVIEW", "Purpose not established"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = ROOT / "outputs" / "project_cleanup_20261208" / "all_files_classified.csv"
    dups = ROOT / "outputs" / "project_cleanup_20261208" / "duplicate_files.csv"
    target = out / "keep_remove_archive_review.csv"
    if target.exists():
        raise FileExistsError(target)

    dup_copy = set()
    dup_keep = set()
    with dups.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            (dup_keep if r["proposed_keep"] == "yes" else dup_copy).add(r["path"])

    counts = Counter()
    sizes = defaultdict(int)
    with src.open(encoding="utf-8") as fin, target.open("w", newline="", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["path", "bytes", "sha256", "decision", "reason"])
        for i, r in enumerate(reader, 1):
            path = r["path"]
            decision, reason = decide(path, r["category"], path in dup_copy, path in dup_keep)
            writer.writerow([path, r["bytes"], r.get("sha256", ""), decision, reason])
            counts[decision] += 1
            sizes[decision] += int(r["bytes"] or 0)
            if i % 20000 == 0:
                print(f"classified {i} files", flush=True)

    lines = ["# Classification summary (proposal; nothing moved)", "", "| Decision | Files | GiB |", "|---|---:|---:|"]
    for k in ("KEEP", "REMOVE", "ARCHIVE", "REVIEW"):
        lines.append(f"| {k} | {counts[k]:,} | {sizes[k] / 1024**3:.2f} |")
    lines.append("")
    lines.append(f"Total files: {sum(counts.values()):,}; total GiB: {sum(sizes.values()) / 1024**3:.2f}")
    (out / "classification_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
