
from pathlib import Path
import csv
import shutil

# Project root: AI_Shoplifting_Research
ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "data" / "SKU110K_fixed"
OUTPUT = ROOT / "data" / "SKU110K_yolo"

SPLITS = {
    "train": "annotations_train.csv",
    "val": "annotations_val.csv",
    "test": "annotations_test.csv",
}


def convert_split(split, csv_name):
    csv_path = SOURCE / "annotations" / csv_name
    image_dir = SOURCE / "images"

    out_images = OUTPUT / "images" / split
    out_labels = OUTPUT / "labels" / split

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing {split}...")

    # Group bounding boxes by image
    grouped = {}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(
            file,
            fieldnames=[
                "image_name",
                "x1",
                "y1",
                "x2",
                "y2",
                "class",
                "image_width",
                "image_height",
            ],
        )

        for row in reader:
            name = row["image_name"].strip()
            grouped.setdefault(name, []).append(row)

    image_count = 0
    box_count = 0
    clipped_count = 0
    skipped_count = 0

    for name, rows in grouped.items():
        image_path = image_dir / name

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        label_lines = []

        for row in rows:
            iw = float(row["image_width"])
            ih = float(row["image_height"])

            x1 = float(row["x1"])
            y1 = float(row["y1"])
            x2 = float(row["x2"])
            y2 = float(row["y2"])

            if iw <= 0 or ih <= 0:
                raise ValueError(f"Invalid image dimensions: {name}")

            # Clip boxes to image boundaries
            old_box = (x1, y1, x2, y2)

            x1 = max(0.0, min(x1, iw))
            y1 = max(0.0, min(y1, ih))
            x2 = max(0.0, min(x2, iw))
            y2 = max(0.0, min(y2, ih))

            if old_box != (x1, y1, x2, y2):
                clipped_count += 1

            # Skip boxes that are invalid after clipping
            if x1 >= x2 or y1 >= y2:
                skipped_count += 1
                continue

            # YOLO format: class x_center y_center width height
            x_center = ((x1 + x2) / 2.0) / iw
            y_center = ((y1 + y2) / 2.0) / ih
            width = (x2 - x1) / iw
            height = (y2 - y1) / ih

            label_lines.append(
                f"0 {x_center:.6f} {y_center:.6f} "
                f"{width:.6f} {height:.6f}"
            )

        # Copy original image without modifying it
        destination_image = out_images / name

        if not destination_image.exists():
            shutil.copy2(image_path, destination_image)

        # Write YOLO label file
        label_path = out_labels / f"{Path(name).stem}.txt"
        label_path.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )

        image_count += 1
        box_count += len(label_lines)

        if image_count % 500 == 0:
            print(f"  Processed {image_count} images...")

    print(f"{split}: {image_count} images")
    print(f"{split}: {box_count} bounding boxes")
    print(f"Clipped boxes: {clipped_count}")
    print(f"Skipped invalid boxes: {skipped_count}")


def main():
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {SOURCE}")

    if not (SOURCE / "annotations").is_dir():
        raise FileNotFoundError("Annotations folder is missing.")

    if not (SOURCE / "images").is_dir():
        raise FileNotFoundError("Images folder is missing.")

    # Avoid mixing with an earlier partial conversion
    if OUTPUT.exists():
        raise FileExistsError(
            f"\nOutput folder already exists:\n{OUTPUT}\n"
            "Rename or delete that generated output folder before "
            "running the conversion again. Original SKU-110K files "
            "will not be deleted."
        )

    for split, csv_name in SPLITS.items():
        if not (SOURCE / "annotations" / csv_name).is_file():
            raise FileNotFoundError(f"Missing annotation CSV: {csv_name}")

    for split, csv_name in SPLITS.items():
        convert_split(split, csv_name)

    # Create YOLO dataset configuration
    yaml_text = (
        f"path: '{OUTPUT.as_posix()}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: object\n"
    )

    (OUTPUT / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("\nConversion completed successfully!")
    print(f"Dataset YAML: {OUTPUT / 'data.yaml'}")
    print("Original SKU-110K dataset was left unchanged.")


if __name__ == "__main__":
    main()
