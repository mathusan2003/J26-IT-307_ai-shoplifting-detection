"""Move the user-approved REMOVE and ARCHIVE items into a quarantine folder.

Nothing is deleted. For every file:
  1. SHA-256 is computed before the move (and compared with the classification CSV if it has one).
  2. The file is moved with os.replace to outputs/project_cleanup_20261208/quarantine/<original relative path>.
  3. SHA-256 is computed again at the quarantine location and must match.
  4. A row is appended to restoration_manifest.csv (flushed immediately, so an interrupted run stays restorable).

--resume continues an interrupted run: files already recorded with verified=yes are skipped.
Windows long paths are addressed with the \\?\\ prefix (the quarantine tree is deeper than MAX_PATH).
Protected prefixes (original data, annotation reviews, checkpoints in models/, the training split) are refused.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLS = ROOT / "outputs" / "project_cleanup_20261208" / "classification_20261208" / "keep_remove_archive_review.csv"
CLEANUP = ROOT / "outputs" / "project_cleanup_20261208"
QDIR = CLEANUP / "quarantine"
MANIFEST = QDIR / "restoration_manifest.csv"
LOG = CLEANUP / "logs" / "quarantine_move.log"
ACTIONS = {"REMOVE", "ARCHIVE"}
PROTECTED = (
    "dataset/cam multi-person/",
    "dataset/videos/",
    "dataset/shoplifting/",
    "dataset/someone",
    "dataset/no one",
    "annotation_reviews/",
    "outputs/annotation_improvement_20261207/",
    "outputs/cam_group_experiment_20261207/",
    "models/yolov8n.pt",
    "models/yolov8n-cam-multiperson.pt",
    "models/yolov8n_finetuned.pt",
    "models/yolov8n-person-track.pt",
)
MANIFEST_FIELDS = [
    "original_path", "quarantine_path", "decision", "reason", "bytes",
    "sha256_before", "sha256_after", "verified", "moved_at",
]


def lp(p: Path) -> str:
    """Long-path-safe string for Windows file operations."""
    s = str(p.absolute())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(lp(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def fmt_bytes(n: float) -> str:
    return f"{n / 1024**3:.2f} GiB" if n >= 1024**3 else f"{n / 1024**2:.1f} MiB"


def load_done() -> set[str]:
    if not MANIFEST.exists():
        return set()
    with MANIFEST.open(encoding="utf-8") as fh:
        return {r["original_path"] for r in csv.DictReader(fh) if r["verified"] == "yes"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="check every item, move nothing")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run")
    args = ap.parse_args()

    if MANIFEST.exists() and not (args.dry_run or args.resume):
        raise FileExistsError(f"{MANIFEST} exists; use --resume to continue an earlier run")

    done = load_done() if args.resume else set()

    with CLS.open(encoding="utf-8") as fh:
        all_rows = [r for r in csv.DictReader(fh) if r["decision"] in ACTIONS]
    rows = [r for r in all_rows if r["path"] not in done]
    total = len(rows)
    total_bytes = sum(int(r["bytes"] or 0) for r in rows)
    log(f"Selected {len(all_rows)} items (REMOVE+ARCHIVE); already verified {len(done)}; "
        f"to process {total}, {fmt_bytes(total_bytes)}. dry_run={args.dry_run} resume={args.resume}")

    # Pre-flight: every source must exist, be unprotected, and have no destination clash.
    problems = []
    for r in rows:
        rel = r["path"]
        if rel.lower().startswith(tuple(p.lower() for p in PROTECTED)):
            problems.append(f"PROTECTED path selected: {rel}")
            continue
        if not (ROOT / rel).is_file():
            problems.append(f"missing source: {rel}")
        if os.path.exists(lp(QDIR / rel)):
            problems.append(f"destination exists: {rel}")
    if problems:
        for p in problems[:50]:
            log("PRE-FLIGHT FAIL: " + p)
        log(f"Pre-flight failed with {len(problems)} problem(s). Nothing moved.")
        return 1
    log("Pre-flight passed: all sources present, none protected, no destination clashes.")
    if args.dry_run:
        log("Dry run complete. Nothing moved.")
        return 0

    QDIR.mkdir(parents=True, exist_ok=True)
    write_header = not (args.resume and MANIFEST.exists())
    failures = []
    done_bytes = 0
    started = time.time()
    with MANIFEST.open("a" if args.resume else "w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()
        mf.flush()
        for i, r in enumerate(rows, 1):
            rel = r["path"]
            src = ROOT / rel
            dst = QDIR / rel
            size = int(r["bytes"] or 0)
            given = (r.get("sha256") or "").strip()
            pre = sha256(src)
            if given and given != pre:
                failures.append(rel)
                log(f"HASH MISMATCH vs CSV, not moved: {rel}")
                continue
            os.makedirs(lp(dst.parent), exist_ok=True)
            os.replace(lp(src), lp(dst))
            post = sha256(dst)
            verified = (post == pre) and not os.path.exists(lp(src))
            if not verified:
                failures.append(rel)
                log(f"VERIFY FAILED after move: {rel}")
            writer.writerow({
                "original_path": rel,
                "quarantine_path": f"outputs/project_cleanup_20261208/quarantine/{rel}",
                "decision": r["decision"],
                "reason": r["reason"],
                "bytes": size,
                "sha256_before": pre,
                "sha256_after": post,
                "verified": "yes" if verified else "no",
                "moved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            mf.flush()
            done_bytes += size
            if i % 250 == 0 or i == total:
                elapsed = time.time() - started
                frac = done_bytes / total_bytes if total_bytes else 1
                eta = elapsed / frac - elapsed if frac > 0 else 0
                log(f"{i}/{total} files ({100 * i / total:.1f}%), "
                    f"{fmt_bytes(done_bytes)}/{fmt_bytes(total_bytes)} ({100 * frac:.1f}%), "
                    f"elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min")

    log(f"Done. this run: moved={total - len(failures)} failed={len(failures)} "
        f"moved_bytes={fmt_bytes(done_bytes)}")
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
