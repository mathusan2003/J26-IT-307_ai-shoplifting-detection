"""Create a speed-optimised copy of the CrowdHuman train/val splits with the long image edge capped at 640 px.

Why: Ultralytics trains at imgsz=640 and decodes four full-size JPEGs per mosaic sample; with only 2 dataloader
workers (Windows commit-memory limit) decoding is the bottleneck. YOLO labels are normalised, so the label files
are copied unchanged. The test split is NOT copied (it is only ever read from the original dataset).
Originals are never modified.
"""
from __future__ import annotations

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

SRC = Path("C:/Dataset/CrowdHuman/yolo")
DST = Path("C:/Dataset/CrowdHuman/yolo640")
LONG_EDGE = 640


def work(args: tuple[str, str]) -> tuple[int, int]:
    src, dst = args
    img = cv2.imread(src)
    if img is None:
        return (0, 1)
    h, w = img.shape[:2]
    scale = LONG_EDGE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return (1, 0)


def main() -> None:
    jobs = []
    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        for label in (SRC / "labels" / split).glob("*.txt"):
            shutil.copy2(label, DST / "labels" / split / label.name)
        for img in (SRC / "images" / split).glob("*.jpg"):
            jobs.append((str(img), str(DST / "images" / split / img.name)))
    ok = bad = 0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, (a, b) in enumerate(pool.map(work, jobs, chunksize=64), 1):
            ok += a
            bad += b
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)} done", flush=True)
    (DST / "data.yaml").write_text(
        f"path: {DST.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n", encoding="utf-8"
    )
    print(f"finished: ok={ok} failed={bad} -> {DST}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
