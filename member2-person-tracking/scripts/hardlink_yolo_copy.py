"""Replace the duplicate images/labels in Dataset/yolo_cam_multiperson with NTFS hard links.

Per file (images and labels, matched by file name to Dataset/cam multi-person):
  1. Both files must exist, have the same size, the same SHA-256, and be on the same volume.
     Otherwise the file is left unchanged and reported.
  2. A hard link is created at a temporary name next to the copy and checked with os.path.samefile.
  3. The old copy is MOVED (not deleted) to outputs/project_cleanup_20261208/quarantine/Dataset/yolo_cam_multiperson/...
  4. The hard link is renamed to the original name in the yolo folder.
  5. A row is written to quarantine/yolo_hardlink_restoration_manifest.csv (flushed per file).

Nothing in Dataset/cam multi-person is modified. dataset.yaml is not touched.
No space is freed by this script: the moved copies remain in quarantine until the user approves removing them.

Usage:
  python scripts/hardlink_yolo_copy.py --dry-run   (verify only, changes nothing)
  python scripts/hardlink_yolo_copy.py --apply     (create links and move old copies)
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
SRC = ROOT / "Dataset" / "cam multi-person"
DST = ROOT / "Dataset" / "yolo_cam_multiperson"
CLEANUP = ROOT / "outputs" / "project_cleanup_20261208"
QROOT = CLEANUP / "quarantine" / "Dataset" / "yolo_cam_multiperson"
MANIFEST = CLEANUP / "quarantine" / "yolo_hardlink_restoration_manifest.csv"
LOG = CLEANUP / "logs" / "yolo_hardlink.log"
EXTS = {".jpg", ".txt"}
FIELDS = ["relative_path", "source_path", "bytes", "sha256", "status", "quarantine_path", "moved_at"]


def lp(p: Path) -> str:
    s = str(p.absolute())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(lp(p), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    if args.apply and MANIFEST.exists():
        raise FileExistsError(f"{MANIFEST} exists; refusing to re-run --apply")

    pairs = sorted(p for p in DST.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    log(f"Mode={'apply' if args.apply else 'dry-run'}. yolo copy files to check: {len(pairs)}")
    if not pairs:
        return 1

    # Stage 1: verify every pair (no changes).
    plan = []
    counts = {"LINK": 0, "ALREADY_LINKED": 0, "MISSING_SOURCE": 0, "SIZE_DIFF": 0, "HASH_DIFF": 0, "VOLUME_DIFF": 0}
    total_bytes = 0
    started = time.time()
    for i, dst in enumerate(pairs, 1):
        rel = dst.relative_to(DST)
        src = SRC / dst.name
        status = "LINK"
        if not src.is_file():
            status = "MISSING_SOURCE"
        elif os.path.samefile(lp(src), lp(dst)):
            status = "ALREADY_LINKED"
        elif os.stat(lp(src)).st_dev != os.stat(lp(dst)).st_dev:
            status = "VOLUME_DIFF"
        elif os.path.getsize(lp(src)) != os.path.getsize(lp(dst)):
            status = "SIZE_DIFF"
        else:
            digest = sha256(src)
            if digest != sha256(dst):
                status = "HASH_DIFF"
            else:
                total_bytes += os.path.getsize(lp(dst))
        counts[status] = counts.get(status, 0) + 1
        plan.append((dst, rel, src, status))
        if i % 2000 == 0 or i == len(pairs):
            el = time.time() - started
            log(f"verify {i}/{len(pairs)} ({100 * i / len(pairs):.1f}%) elapsed {el / 60:.1f} min "
                f"ETA {(el / i) * (len(pairs) - i) / 60:.1f} min; counts so far {dict(counts)}")

    log(f"Verification complete: {dict(counts)}; bytes eligible for hard linking: {total_bytes / 1024**3:.2f} GiB")
    for dst, rel, src, status in plan:
        if status not in {"LINK", "ALREADY_LINKED"}:
            log(f"LEFT UNCHANGED ({status}): {rel}")

    if args.dry_run:
        log("Dry run complete. Nothing changed.")
        return 0

    # Stage 2: apply.
    QROOT.mkdir(parents=True, exist_ok=True)
    linked = 0
    failed = []
    started = time.time()
    with MANIFEST.open("w", newline="", encoding="utf-8") as mf:
        w = csv.DictWriter(mf, fieldnames=FIELDS)
        w.writeheader()
        mf.flush()
        todo = [x for x in plan if x[3] == "LINK"]
        for i, (dst, rel, src, status) in enumerate(todo, 1):
            tmp = dst.with_name(dst.name + ".hltmp")
            try:
                if os.path.exists(lp(tmp)):
                    raise FileExistsError(str(tmp))
                os.link(lp(src), lp(tmp))
                if not os.path.samefile(lp(tmp), lp(src)):
                    raise RuntimeError("link does not share the source file")
                qdst = QROOT / rel
                os.makedirs(lp(qdst.parent), exist_ok=True)
                if os.path.exists(lp(qdst)):
                    raise FileExistsError(str(qdst))
                pre_size = os.path.getsize(lp(dst))
                os.replace(lp(dst), lp(qdst))
                os.replace(lp(tmp), lp(dst))
                ok = os.path.samefile(lp(dst), lp(src)) and os.path.getsize(lp(qdst)) == pre_size
                if not ok:
                    raise RuntimeError("post-check failed")
                w.writerow({
                    "relative_path": str(rel).replace("\\", "/"),
                    "source_path": f"Dataset/cam multi-person/{src.name}",
                    "bytes": pre_size,
                    "sha256": sha256(src),
                    "status": "LINKED",
                    "quarantine_path": str(qdst.relative_to(ROOT)).replace("\\", "/"),
                    "moved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                linked += 1
            except Exception as exc:  # noqa: BLE001 - report and continue; never delete
                failed.append(str(rel))
                log(f"FAILED {rel}: {exc}")
                if os.path.exists(lp(tmp)) and not os.path.exists(lp(dst)):
                    os.replace(lp(tmp), lp(dst))
                w.writerow({"relative_path": str(rel).replace("\\", "/"), "source_path": src.name,
                            "bytes": "", "sha256": "", "status": f"FAILED: {exc}",
                            "quarantine_path": "", "moved_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            mf.flush()
            if i % 1000 == 0 or i == len(todo):
                el = time.time() - started
                log(f"link {i}/{len(todo)} ({100 * i / len(todo):.1f}%) elapsed {el / 60:.1f} min "
                    f"ETA {(el / i) * (len(todo) - i) / 60:.1f} min; failed {len(failed)}")
    log(f"Apply done: linked={linked} failed={len(failed)}; left unchanged={len(plan) - len(todo)}")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
