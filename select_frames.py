from pathlib import Path
import shutil

source = Path("data/handheld_product_frames")
target = Path("data/handheld_selected_frames")
target.mkdir(parents=True, exist_ok=True)

selected = [
    20, 28, 38, 46, 50, 60, 72,
    92, 96, 104, 110, 116, 124,
    144, 154, 164, 182, 192, 196
]

for number in selected:
    src = source / f"frame_{number:04d}.jpg"
    if src.exists():
        shutil.copy2(src, target / src.name)
        print("Selected:", src.name)
    else:
        print("Missing:", src.name)

print("Total selected:", len(list(target.glob("*.jpg"))))
