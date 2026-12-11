import cv2
from pathlib import Path
import math

source = Path("data/handheld_product_frames")
output = Path("evidence/handheld_frame_review")
output.mkdir(parents=True, exist_ok=True)

files = sorted(source.glob("*.jpg"))[::2]

cols, rows = 4, 8
thumb_w, thumb_h = 240, 180
per_sheet = cols * rows

for page in range(math.ceil(len(files) / per_sheet)):
    batch = files[page * per_sheet:(page + 1) * per_sheet]
    sheet = 255 * __import__("numpy").ones(
        (rows * (thumb_h + 25), cols * thumb_w, 3), dtype="uint8"
    )

    for i, path in enumerate(batch):
        img = cv2.imread(str(path))
        img = cv2.resize(img, (thumb_w, thumb_h))
        x = (i % cols) * thumb_w
        y = (i // cols) * (thumb_h + 25)
        sheet[y:y + thumb_h, x:x + thumb_w] = img
        cv2.putText(sheet, path.stem, (x + 5, y + thumb_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    out = output / f"review_{page + 1}.jpg"
    cv2.imwrite(str(out), sheet)
    print(out)

print("Total preview frames:", len(files))
