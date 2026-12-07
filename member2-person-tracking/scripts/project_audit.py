"""Read-only project audit: inventory, sizes, largest files, exact duplicates (SHA-256), and a
proposed classification. Writes ONLY into the new --out directory. Never moves or deletes.

Hashing is restricted to files whose size matches another file (a file with a unique size
cannot be a byte-identical duplicate), which keeps disk reads manageable.
Progress and warnings are printed AND written to --log.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        elapsed = time.time() - self.t0
        line = f"[{datetime.now():%H:%M:%S}] [{elapsed/60:6.2f} min] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def classify(rel: str) -> tuple[str, str]:
    """Return (category, reason). Categories follow the A-H scheme in the audit request."""
    p = rel.replace("\\", "/")
    low = p.lower()
    if p.startswith(".venv/"):
        return "A", "Virtual environment; rebuildable from requirements, keep while in use"
    if "__pycache__/" in low or low.endswith(".pyc") or ".pytest_cache/" in low:
        return "F", "Python bytecode or pytest cache; regenerated automatically"
    if p.startswith(".ultralytics/"):
        return "F", "Ultralytics settings/cache (regenerated)"
    if re.search(r"\.(cache)$", low) or "labels.cache" in low or "train.cache" in low or "val.cache" in low:
        return "F", "Dataset label cache; regenerated on next Ultralytics run"
    if low.startswith("dataset/") and low.endswith((".png", ".jpg", ".jpeg")):
        return "B", "Original image dataset; keep"
    if low.startswith("dataset/") and low.endswith(".txt"):
        return "B", "Original YOLO label; keep"
    if low.startswith("dataset/videos/") and low.endswith(".mp4"):
        return "B", "Original project video; keep (tracking input)"
    if low.startswith("dataset/yolo_cam_multiperson/"):
        return "E", "Copy of Dataset/cam multi-person (same images and labels); check hashes"
    if low.startswith("dataset/yolo/") or low.startswith("dataset/yolo_cam"):
        return "H", "Pre-existing YOLO-format dataset; purpose partly documented; keep until verified"
    if low.startswith("dataset/shoplifting/"):
        return "B", "Original 64x64 images (excluded from person training, kept as source)"
    if low.startswith("data/"):
        return "B", "Raw/representative video copies under data/; keep until duplicates confirmed"
    if low.startswith("models/") and low.endswith(".pt"):
        return "C", "Model checkpoint referenced by scripts/tests; keep"
    if "/backup" in low or "backup" in low.split("/")[0] or low.startswith("models/backup"):
        return "C", "Backup of a checkpoint or review decisions; keep"
    if "review_decisions" in low or "annotation_reviews/" in low:
        return "C", "Annotation review decisions and packages; keep (do not alter)"
    if low.startswith("outputs/cam_group_experiment_20261207/") and low.endswith(".pt"):
        return "C", "Candidate checkpoint (best/last); keep"
    if low.startswith("outputs/cam_group_experiment_20261207/runs/") and low.endswith(".pt"):
        return "C", "Candidate checkpoint; keep"
    if low.startswith("outputs/cam_group_experiment_20261207/"):
        return "C", "Candidate training evidence (split, metrics, logs); keep"
    if low.startswith("outputs/bytetrack_comparison_20261207/") or low.startswith("outputs/bytetrack_candidate_20261207"):
        return "C", "ByteTrack evidence; keep (candidate tracking outputs)"
    if low.startswith("outputs/bytetrack_visual_evidence_20261207/") or low.startswith("outputs/comparison_report"):
        return "C", "Visual/report evidence; keep"
    if low.startswith("outputs/annotation_improvement_20261207/"):
        return "C", "Current 400-image review package; keep"
    if low.startswith("outputs/") and low.endswith((".mp4", ".gif")):
        return "G", "Rendered demo/experiment video; check if a newer copy exists"
    if low.startswith("outputs/") and low.endswith((".log", ".txt")):
        return "F", "Old console log; reproducible from source; keep until report consolidated"
    if low.startswith("outputs/") and low.endswith((".json", ".csv", ".md")):
        return "H", "Output report/JSON; purpose unknown until checked"
    if low.startswith("outputs/") and low.endswith(".jpg"):
        return "H", "Image output; purpose unknown until checked"
    if low.startswith("runs/"):
        return "G", "Old Ultralytics run directory; verify whether referenced by reports"
    if low.endswith(".zip"):
        return "E", "Archive; may duplicate a folder; check contents before any action"
    if low.endswith((".py", ".md", ".yaml", ".yml", ".json", ".txt", ".ipynb", ".toml", ".ini", ".cfg")) and not low.startswith("outputs/"):
        return "A", "Source, configuration or documentation; keep"
    return "H", "Unclassified; keep until purpose established"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {out}")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "logs" / "project_scanning.log")

    log("PHASE 1 - scanning project tree (read-only)")
    files = []
    errors = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        for fn in filenames:
            full = Path(dirpath) / fn
            try:
                st = full.stat()
            except OSError as exc:
                errors.append((str(full), str(exc)))
                continue
            rel = full.relative_to(ROOT).as_posix()
            files.append({"rel": rel, "size": st.st_size, "mtime": st.st_mtime})
        if len(files) % 5000 < 50 or not dirnames:
            log(f"scanned {len(files)} files; current dir: {Path(dirpath).relative_to(ROOT).as_posix() or '.'}")
    total_bytes = sum(f["size"] for f in files)
    log(f"scan complete: {len(files)} files, {total_bytes/1024**3:.2f} GiB, {len(errors)} stat errors")
    for path, err in errors[:20]:
        log(f"WARNING stat failed: {path}: {err}")

    log("PHASE 2 - classifying files and computing directory sizes")
    by_size = defaultdict(list)
    for f in files:
        cat, reason = classify(f["rel"])
        f["category"], f["reason"] = cat, reason
        by_size[f["size"]].append(f)
    dirs: dict[str, dict] = defaultdict(lambda: {"files": 0, "bytes": 0, "types": Counter()})
    for f in files:
        top = f["rel"].split("/")[0] if "/" in f["rel"] else "(root)"
        d = dirs[top]
        d["files"] += 1
        d["bytes"] += f["size"]
        d["types"][Path(f["rel"]).suffix.lower() or "(none)"] += f["size"]
    with (out / "directory_sizes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["top_directory", "files", "bytes", "MiB", "top_types_by_bytes"])
        for name, d in sorted(dirs.items(), key=lambda kv: -kv[1]["bytes"]):
            types = ", ".join(f"{t}:{b/1024**2:.0f}MiB" for t, b in d["types"].most_common(4))
            w.writerow([name, d["files"], d["bytes"], round(d["bytes"] / 1024**2, 1), types])
    log(f"top-level directories written: {len(dirs)}")

    log("PHASE 3 - largest 50 files")
    largest = sorted(files, key=lambda f: -f["size"])[:50]
    with (out / "largest_files.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "path", "bytes", "MiB", "category", "reason"])
        for i, f in enumerate(largest, 1):
            w.writerow([i, f["rel"], f["size"], round(f["size"] / 1024**2, 2), f["category"], f["reason"]])

    log("PHASE 4 - SHA-256 for files whose size matches another file (exact duplicates)")
    candidates = [f for group in by_size.values() if len(group) > 1 for f in group]
    log(f"files needing hashing: {len(candidates)} (of {len(files)})")
    t0 = time.time()
    for i, f in enumerate(candidates, 1):
        h = hashlib.sha256()
        try:
            with (ROOT / f["rel"]).open("rb") as fh:
                for chunk in iter(lambda: fh.read(4 << 20), b""):
                    h.update(chunk)
            f["sha256"] = h.hexdigest()
        except OSError as exc:
            f["sha256"] = ""
            log(f"WARNING hash failed: {f['rel']}: {exc}")
        if i % 100 == 0 or i == len(candidates):
            elapsed = time.time() - t0
            eta = elapsed / i * (len(candidates) - i)
            log(f"hashed {i}/{len(candidates)} ({100*i/len(candidates):.1f}%); current {f['rel'][:90]}; "
                f"elapsed {elapsed/60:.1f} min; ETA {eta/60:.1f} min")

    by_hash = defaultdict(list)
    for f in candidates:
        if f.get("sha256"):
            by_hash[f["sha256"]].append(f)
    dup_groups = [g for g in by_hash.values() if len(g) > 1]
    log(f"exact duplicate groups: {len(dup_groups)}")

    with (out / "duplicate_files.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group_id", "sha256", "path", "bytes", "category", "referenced_in_scripts_or_configs",
                    "proposed_keep", "recoverable_bytes_if_removed"])
        for gi, g in enumerate(sorted(dup_groups, key=lambda g: -g[0]["size"] * len(g)), 1):
            g_sorted = sorted(g, key=lambda f: (f["category"] != "B", len(f["rel"]), f["rel"]))
            keep = g_sorted[0]["rel"]
            for f in g_sorted:
                w.writerow([gi, f["sha256"], f["rel"], f["size"], f["category"], "not checked by this script",
                            "yes" if f["rel"] == keep else "no",
                            0 if f["rel"] == keep else f["size"]])

    cats = Counter()
    bytes_cat = Counter()
    for f in files:
        cats[f["category"]] += 1
        bytes_cat[f["category"]] += f["size"]
    summary = {
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "files": len(files),
        "total_bytes": total_bytes,
        "by_category_files": dict(cats),
        "by_category_bytes": dict(bytes_cat),
        "duplicate_groups": len(dup_groups),
        "duplicate_recoverable_bytes": sum(sum(f["size"] for f in g) - g[0]["size"] for g in dup_groups),
        "stat_errors": len(errors),
    }
    import json
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "all_files_classified.csv").write_text("", encoding="utf-8")
    with (out / "all_files_classified.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "bytes", "category", "reason", "sha256"])
        for f in sorted(files, key=lambda f: f["rel"]):
            w.writerow([f["rel"], f["size"], f["category"], f["reason"], f.get("sha256", "")])
    log(f"PHASE 5 - outputs written to {out}")
    log(f"summary: {json.dumps(summary, indent=1)[:600]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
