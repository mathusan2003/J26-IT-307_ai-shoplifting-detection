"""Build a person-only YOLO dataset for the ByteTrack detector.

The local Dataset folder has images and videos but no bounding boxes.
This script uses a pretrained YOLOv8 person detector as a teacher, writes
YOLO labels, and splits train/val so the student can be fine-tuned on the
same crowded overhead and clip domain the tracker will run on.
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Dataset"
DEFAULT_WEIGHTS = ROOT / "models" / "yolov8n.pt"
# Image-only custom set (skip videos and already-built YOLO splits).
IMAGE_ONLY_DIRS = (
    DATASET / "images",
    DATASET / "someone in camera",
    DATASET / "no one in camera",
)
SKIP_DIR_NAMES = {"yolo", "yolo_cam_multiperson", "videos", "_video_frames", "_all"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def _xyxy_to_yolo(xyxy: list[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = xyxy
    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def _write_pair(image: Path, lines: list[str], destination: Path, stem: str) -> None:
    image_path = destination / "images" / f"{stem}{image.suffix.lower()}"
    label_path = destination / "labels" / f"{stem}.txt"
    shutil.copy2(image, image_path)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _label_image(model, image: Path, confidence: float) -> tuple[list[str], int]:
    result = model(str(image), classes=[0], conf=confidence, verbose=False)[0]
    height, width = result.orig_shape
    lines = [_xyxy_to_yolo([float(v) for v in box.xyxy[0].tolist()], width, height) for box in result.boxes]
    return lines, len(lines)


def _extract_video_frames(video: Path, output_dir: Path, every: int, limit: int) -> list[Path]:
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        return []
    written: list[Path] = []
    index = 0
    kept = 0
    try:
        while kept < limit:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                path = output_dir / f"{video.stem}_f{index:06d}.png"
                cv2.imwrite(str(path), frame)
                written.append(path)
                kept += 1
            index += 1
    finally:
        capture.release()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Pseudo-label Dataset images/videos for YOLOv8 person training.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--confidence", type=float, default=0.25, help="Teacher threshold; ByteTrack later keeps 0.10+")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-every", type=int, default=20)
    parser.add_argument("--video-limit", type=int, default=40)
    parser.add_argument("--videos", action="store_true", help="Also sample frames from Dataset/videos (off by default)")
    parser.add_argument("--include-large", action="store_true", help="Also use cam multi-person and Shoplifting images")
    parser.add_argument("--output", type=Path, default=DATASET / "yolo")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    args = parser.parse_args()

    output = args.output.resolve()
    config = args.config.resolve()
    source_dirs = [DATASET / "images", DATASET / "someone in camera", DATASET / "no one in camera"]
    if args.include_large:
        source_dirs.extend([DATASET / "cam multi-person", DATASET / "Shoplifting"])
    if any(output == folder.resolve() or folder.resolve() in output.parents for folder in source_dirs):
        raise ValueError(f"Output directory must not be inside an input image folder: {output}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset directory: {output}")
    if config.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset config: {config}")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    staging = output / "_all"
    (staging / "images").mkdir(parents=True)
    (staging / "labels").mkdir(parents=True)

    folders = list(IMAGE_ONLY_DIRS)
    if args.include_large:
        folders.extend([DATASET / "cam multi-person", DATASET / "Shoplifting"])
    sources: list[Path] = []
    seen: set[str] = set()
    for folder in folders:
        for image in _list_images(folder):
            if any(part.lower() in SKIP_DIR_NAMES for part in image.parts):
                continue
            key = str(image.resolve())
            if key in seen:
                continue
            seen.add(key)
            sources.append(image)
    if args.videos:
        frame_dir = output / "_video_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for folder in (DATASET / "videos", DATASET / "Shoplifting"):
            if not folder.is_dir():
                continue
            for video in sorted(folder.rglob("*")):
                if video.is_file() and video.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
                    sources.extend(_extract_video_frames(video, frame_dir, args.video_every, args.video_limit))
    if not sources:
        raise FileNotFoundError(f"No images found under {', '.join(str(path) for path in folders)}")

    labelled = 0
    boxes = 0
    empty = 0
    for index, image in enumerate(sources):
        lines, count = _label_image(model, image, args.confidence)
        _write_pair(image, lines, staging, f"sample_{index:06d}")
        labelled += 1
        boxes += count
        empty += int(count == 0)
        if (index + 1) % 50 == 0:
            print(f"labelled {index + 1}/{len(sources)} images, {boxes} person boxes")

    names = [path.name for path in (staging / "images").iterdir()]
    random.Random(args.seed).shuffle(names)
    n_test = max(1, int(len(names) * args.test_ratio)) if len(names) >= 10 else 0
    n_val = max(1, int(len(names) * args.val_ratio)) if len(names) >= 5 else max(1, len(names) // 5)
    n_train = max(1, len(names) - n_val - n_test)
    splits = {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val] or names[-1:],
        "test": names[n_train + n_val:] if n_test else [],
    }

    for split, files in splits.items():
        if not files:
            continue
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        for name in files:
            stem = Path(name).stem
            shutil.copy2(staging / "images" / name, output / "images" / split / name)
            shutil.copy2(staging / "labels" / f"{stem}.txt", output / "labels" / split / f"{stem}.txt")

    config.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {output.as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if splits["test"]:
        lines.append("test: images/test")
    lines.extend(["nc: 1", "names:", "  0: person", ""])
    config.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"images={labelled} boxes={boxes} empty={empty} "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}"
    )
    print(f"wrote {config}")


if __name__ == "__main__":
    main()
