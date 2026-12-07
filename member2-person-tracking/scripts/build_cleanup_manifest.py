"""DRY RUN cleanup manifest (read-only). Writes only the manifest CSV into --out.

Each candidate has: classification, proposed action (HOLD / QUARANTINE_CANDIDATE / KEEP),
reason, SHA-256, and a dependency check (does any text file in the project mention the path?).
Nothing is moved, renamed or deleted by this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".txt", ".ipynb", ".cfg", ".ini", ".toml", ".csv"}
SKIP_DIRS = {".venv", "__pycache__", ".git"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def referenced_by(needle: str, limit: int = 8) -> list[str]:
    hits: list[str] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith("outputs")]
        for fn in filenames:
            if Path(fn).suffix.lower() not in TEXT_SUFFIXES:
                continue
            p = Path(dirpath) / fn
            try:
                if needle in p.read_text(encoding="utf-8", errors="ignore"):
                    hits.append(p.relative_to(ROOT).as_posix())
                    if len(hits) >= limit:
                        return hits
            except OSError:
                continue
    return hits


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "cleanup_manifest.csv"
    if target.exists():
        raise FileExistsError(target)

    candidates = [
        # (relative path or folder, classification, proposed action, reason)
        ("Dataset/yolo_cam_multiperson", "E", "HOLD",
         "Exact copy of Dataset/cam multi-person (11.5 GB). Used by old training args and dataset.yaml; removal needs repointing first. Option: NTFS hard links (no path change)."),
        ("data/remaining_videos", "E", "QUARANTINE_CANDIDATE",
         "Byte-identical copies of Dataset/videos files (820 MB across data/). Check scripts/run_baseline.py dependency first."),
        ("data/representative_videos", "E", "QUARANTINE_CANDIDATE",
         "Byte-identical copies of Dataset/videos files. Check scripts/run_baseline.py dependency first."),
        ("member2_dataset_colab.zip", "E", "HOLD",
         "1.4 GB Colab bundle; reproducible with package_dataset_for_colab.py. Verify it matches current dataset before any move."),
        ("outputs/bytetrack_candidate_20261207_smoke", "E", "QUARANTINE_CANDIDATE",
         "Smoke run (3 videos) whose MP4s are byte-identical to the main 38-video run. Keep its report.md and summary."),
        ("outputs/bytetrack_comparison_20261207/candidate/videos", "E", "HOLD",
         "Byte-identical to main run MP4s; referenced by comparison_report_20261207.md. Keep unless report paths are updated."),
        ("training_dataset", "G", "HOLD",
         "Oct 2026 pseudo-label training set behind yolov8n_finetuned.pt; reproducibility evidence. Contains 324 duplicate jpgs."),
        ("outputs/baseline_pretrained_remaining", "G", "HOLD",
         "Superseded early baseline videos (about 1.6 GB). Research value must be decided before any action."),
        ("outputs/ai_pseudo_audit_20261201/bytetrack", "G", "HOLD",
         "Pseudo-label ByteTrack outputs from 2026-12-01; cited by final_experiment_report.md."),
        ("outputs/ai_pseudo_audit_20261201/experimental_dataset", "C", "KEEP",
         "Pseudo-label experimental dataset and its quality report; cited as evidence."),
        ("runs", "G", "HOLD",
         "Old Ultralytics run directory (person_bytetrack); args.yaml references Dataset/yolo_cam_multiperson."),
        ("models/yolov8n-cam-multiperson.pt", "C", "KEEP",
         "Checkpoint referenced by src/detector.py and tests; metadata conflict documented in README; do not move."),
        ("models/backup", "C", "KEEP", "Backup of checkpoints; keep."),
        (".venv", "A", "KEEP", "Active environment; rebuildable but in use."),
        ("__pycache__", "F", "QUARANTINE_CANDIDATE", "Bytecode cache; regenerated automatically."),
        (".pytest_cache", "F", "QUARANTINE_CANDIDATE", "Pytest cache; regenerated automatically."),
        ("Dataset/yolo/labels.cache", "F", "QUARANTINE_CANDIDATE", "Ultralytics label cache; regenerated."),
        ("Dataset/yolo_cam_multiperson/labels/train.cache", "F", "QUARANTINE_CANDIDATE", "Ultralytics label cache; regenerated."),
        ("Dataset/yolo_cam_multiperson/labels/val.cache", "F", "QUARANTINE_CANDIDATE", "Ultralytics label cache; regenerated."),
        ("annotation_reviews/cam-review-seed42/review_data.backup-20261201-174400", "C", "KEEP", "Review backup; never remove."),
        ("annotation_reviews/cam-review-seed42/review_decisions.json", "C", "KEEP", "Human review decisions; never remove."),
        ("outputs/annotation_improvement_20261207", "C", "KEEP", "Current review package; keep."),
        ("outputs/cam_group_experiment_20261207", "C", "KEEP", "Candidate training evidence and checkpoints; keep."),
    ]

    rows = []
    for rel, cls, action, reason in candidates:
        path = ROOT / rel
        if not path.exists():
            rows.append([rel, "", "", cls, reason, action, "path missing", "", "NOT FOUND"])
            continue
        if path.is_dir():
            files = [f for f in path.rglob("*") if f.is_file()]
            size = sum(f.stat().st_size for f in files)
            digest = f"dir:{len(files)} files"
        else:
            size = path.stat().st_size
            digest = sha256(path)
        dep = referenced_by(rel.split("/")[-1] if path.is_file() else rel) if action != "KEEP" else []
        dep_text = "; ".join(dep) if dep else "no text reference found (outside outputs/)"
        rows.append([rel, size, digest, cls, reason, action, dep_text, "", "dry run: not moved"])
        print(f"{action:22s} {size/1024**2:10.1f} MiB  {rel}", flush=True)

    with target.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["original_path", "bytes", "sha256_or_dir_summary", "classification", "reason",
                    "proposed_action", "dependency_check", "destination", "verification_status"])
        w.writerows(rows)
    print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
