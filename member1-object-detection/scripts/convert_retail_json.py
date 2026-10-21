import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = PROJECT_ROOT / "data" / "retail_shelves" / "images"
ANNOTATION_DIR = PROJECT_ROOT / "data" / "retail_shelves" / "annotations"
LABEL_DIR = PROJECT_ROOT / "data" / "retail_shelves" / "labels"

# This dataset has one class: Product
CLASS_ID = 0

LABEL_DIR.mkdir(parents=True, exist_ok=True)

converted = 0
skipped = []

for image_path in sorted(IMAGE_DIR.glob("*.jpg")):
    annotation_path = ANNOTATION_DIR / f"{image_path.name}.json"

    if not annotation_path.exists():
        skipped.append(f"Missing annotation: {image_path.name}")
        continue

    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_width = data["size"]["width"]
    image_height = data["size"]["height"]

    yolo_lines = []

    for obj in data.get("objects", []):
        if obj.get("geometryType") != "rectangle":
            continue

        if obj.get("classTitle") != "Product":
            continue

        corners = obj["points"]["exterior"]
        (x1, y1), (x2, y2) = corners

        # Convert to normalized YOLO center-x, center-y, width, height
        x_center = ((x1 + x2) / 2) / image_width
        y_center = ((y1 + y2) / 2) / image_height
        box_width = abs(x2 - x1) / image_width
        box_height = abs(y2 - y1) / image_height

        # Ignore invalid/out-of-image boxes
        if not (
            0 <= x_center <= 1
            and 0 <= y_center <= 1
            and 0 < box_width <= 1
            and 0 < box_height <= 1
        ):
            continue

        yolo_lines.append(
            f"{CLASS_ID} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    label_path = LABEL_DIR / f"{image_path.stem}.txt"
    label_path.write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
        encoding="utf-8",
    )
    converted += 1

print(f"Images converted: {converted}")
print(f"Missing annotations: {len(skipped)}")
for item in skipped:
    print(item)
print(f"YOLO labels saved in: {LABEL_DIR}")