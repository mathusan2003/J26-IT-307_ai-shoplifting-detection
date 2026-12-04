"""Export a deterministic, camera-stratified YOLO annotation review sample."""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "Dataset" / "cam multi-person"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CAMERA_PATTERN = re.compile(r"^(Cam\d+)_", re.IGNORECASE)
MANIFEST_FIELDS = (
    "review_id",
    "source_image",
    "camera_group",
    "person_boxes",
    "label_copy",
    "overlay",
    "review_status",
    "reviewer",
    "notes",
)


def _camera_group(image: Path, source: Path) -> str:
    match = CAMERA_PATTERN.match(image.stem)
    if match:
        return match.group(1)
    return image.parent.relative_to(source).as_posix() or source.name


def _read_label(label: Path) -> list[tuple[float, float, float, float, float]]:
    rows = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label}:{line_number}: expected 5 YOLO fields")
        try:
            class_id = float(fields[0])
            x_center, y_center, width, height = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(f"{label}:{line_number}: fields must be numeric") from exc
        values = (class_id, x_center, y_center, width, height)
        if not all(value == value and abs(value) != float("inf") for value in values):
            raise ValueError(f"{label}:{line_number}: values must be finite")
        if class_id != 0:
            raise ValueError(f"{label}:{line_number}: expected person class ID 0")
        if any(value < 0 or value > 1 for value in values[1:]):
            raise ValueError(f"{label}:{line_number}: coordinates must be normalized to [0, 1]")
        if width <= 0 or height <= 0:
            raise ValueError(f"{label}:{line_number}: box width and height must be positive")
        if (
            x_center - width / 2 < -1e-6
            or y_center - height / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center + height / 2 > 1 + 1e-6
        ):
            raise ValueError(f"{label}:{line_number}: box extends outside the image")
        rows.append((class_id, x_center, y_center, width, height))
    return rows


def _sample_images(images: list[Path], source: Path, sample_size: int, seed: int) -> list[Path]:
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    buckets: dict[tuple[str, bool], list[Path]] = defaultdict(list)
    for image in images:
        label = image.with_suffix(".txt")
        if not label.is_file():
            raise FileNotFoundError(f"Missing annotation for {image}")
        boxes = _read_label(label)
        buckets[(_camera_group(image, source), not boxes)].append(image)

    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    while buckets and len(selected) < sample_size:
        for key in sorted(buckets):
            bucket = buckets[key]
            if bucket and len(selected) < sample_size:
                selected.append(bucket.pop())
        buckets = {key: bucket for key, bucket in buckets.items() if bucket}
    return selected


def _render_overlay(image_path: Path, label_rows: list[tuple[float, float, float, float, float]], output: Path) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for index, (_, x_center, y_center, box_width, box_height) in enumerate(label_rows, start=1):
        x1 = (x_center - box_width / 2) * width
        y1 = (y_center - box_height / 2) * height
        x2 = (x_center + box_width / 2) * width
        y2 = (y_center + box_height / 2) * height
        draw.rectangle((x1, y1, x2, y2), outline="red", width=max(2, width // 500))
        draw.text((x1, y1), str(index), fill="yellow", stroke_width=1, stroke_fill="black")
    image.thumbnail((1600, 1200))
    image.save(output, quality=90)


def export_review_sample(source: Path, output: Path, sample_size: int = 220, seed: int = 42) -> dict[str, int]:
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source image directory not found: {source}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite review output: {output}")
    if output == source or source in output.parents:
        raise ValueError("Review output must not be created inside the source image directory")

    images = sorted(
        (path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.as_posix().lower(),
    )
    if not images:
        raise FileNotFoundError(f"No supported images found under {source}")
    selected = _sample_images(images, source, sample_size, seed)

    image_dir = output / "images"
    label_dir = output / "labels"
    overlay_dir = output / "overlays"
    for directory in (image_dir, label_dir, overlay_dir):
        directory.mkdir(parents=True)

    manifest_path = output / "review_manifest.csv"
    empty_count = 0
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for index, image in enumerate(selected, start=1):
            review_id = f"review_{index:04d}"
            label = image.with_suffix(".txt")
            rows = _read_label(label)
            image_copy = image_dir / f"{review_id}{image.suffix.lower()}"
            label_copy = label_dir / f"{review_id}.txt"
            overlay = overlay_dir / f"{review_id}.jpg"
            shutil.copy2(image, image_copy)
            shutil.copy2(label, label_copy)
            _render_overlay(image, rows, overlay)
            empty_count += int(not rows)
            writer.writerow(
                {
                    "review_id": review_id,
                    "source_image": image.relative_to(source).as_posix(),
                    "camera_group": _camera_group(image, source),
                    "person_boxes": len(rows),
                    "label_copy": label_copy.relative_to(output).as_posix(),
                    "overlay": overlay.relative_to(output).as_posix(),
                    "review_status": "pending",
                    "reviewer": "",
                    "notes": "",
                }
            )
    return {
        "source_images": len(images),
        "review_images": len(selected),
        "positive_samples": len(selected) - empty_count,
        "empty_samples": empty_count,
        "camera_groups": len({_camera_group(image, source) for image in selected}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True, help="New review-package directory; must not exist")
    parser.add_argument("--sample-size", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = export_review_sample(args.source, args.output, args.sample_size, args.seed)
    print(
        f"source_images={summary['source_images']} review_images={summary['review_images']} "
        f"positive={summary['positive_samples']} empty={summary['empty_samples']} "
        f"camera_groups={summary['camera_groups']}"
    )
    print(f"review manifest: {(args.output.resolve() / 'review_manifest.csv')}")
    print("This sample is for review workflow setup only; it does not certify unreviewed labels.")


if __name__ == "__main__":
    main()
