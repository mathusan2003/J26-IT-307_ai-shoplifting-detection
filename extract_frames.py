import cv2
from pathlib import Path

video_path = Path("10_1_crop.mp4")
output_dir = Path("data/handheld_product_frames")
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open video: " + str(video_path))

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps

interval = 0.5
saved = 0
second = 0.0

while second < duration:
    cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
    success, frame = cap.read()

    if success:
        filename = output_dir / f"frame_{saved:04d}.jpg"
        cv2.imwrite(str(filename), frame)
        saved += 1

    second += interval

cap.release()

print(f"Video duration: {duration:.2f} seconds")
print(f"Frames extracted: {saved}")
print(f"Saved in: {output_dir}")
