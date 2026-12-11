
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parents[2] / "yolov8n.pt"
NON_MERCHANDISE_CLASSES = {
    "person", "table", "tables", "dining table", "chair", "chairs",
    "shelf", "shelves",
}


class ObjectDetector:
    """Detect objects and produce the team's agreed JSON structure."""

    def __init__(self, model_path=MODEL_PATH, confidence=0.25):
        self.model = YOLO(str(model_path))
        self.confidence = confidence

    def detect_frame(self, frame, frame_id):
        if frame is None:
            raise ValueError("Input frame cannot be empty.")

        if not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError("frame_id must be a non-negative integer.")

        result = self.model.predict(
            source=frame,
            conf=self.confidence,
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_name = self.model.names[class_id]
            if str(class_name).strip().casefold() in NON_MERCHANDISE_CLASSES:
                continue
            detections.append({
                "class": class_name,
                "confidence": round(float(box.conf[0].item()), 4),
                "bbox": [
                    int(value)
                    for value in box.xyxy[0].tolist()
                ]
            })

        return {
            "frame_id": frame_id,
            "detections": detections
        }

    def detect_image(self, image_path, frame_id=0):
        frame = cv2.imread(str(image_path))

        if frame is None:
            raise FileNotFoundError(
                f"Could not read image: {image_path}"
            )

        return self.detect_frame(frame, frame_id)

    
    def detect_video(self, video_path, output_path, frame_step=1):
        video_path = Path(video_path)

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        if frame_step < 1:
            raise ValueError("frame_step must be at least 1.")

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        results = []

        try:
            frame_id = 0

            while True:
                success, frame = capture.read()

                if not success:
                    break

                if frame_id % frame_step == 0:
                    results.append(
                        self.detect_frame(frame, frame_id)
                    )

                frame_id += 1
        finally:
            capture.release()

        save_json(results, output_path)

        print(f"Frames processed: {len(results)}")
        print(f"JSON saved to: {output_path}")

        return results

def save_json(result, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
