
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
module_root = project_root / "member1-object-detection"
sys.path.insert(0, str(module_root))

from src.detector import ObjectDetector, save_json


def test_detection_json_contract():
    video_path = project_root / "10_1_crop.mp4"
    output_path = project_root / "runs" / "retail" / "contract_test.json"

    assert video_path.is_file(), f"Video not found: {video_path}"

    detector = ObjectDetector(
        model_path=project_root / "runs" / "detect" / "runs" / "retail" / "baseline_clean" / "weights" / "best.pt",
        confidence=0.50,
    )

    results = detector.detect_video(
        video_path,
        output_path,
        frame_step=30,
    )

    assert results, "No frames were processed"

    saved_results = json.loads(output_path.read_text(encoding="utf-8"))
    assert isinstance(saved_results, list)

    for frame in saved_results:
        assert isinstance(frame["frame_id"], int)
        assert isinstance(frame["detections"], list)

        for detection in frame["detections"]:
            assert isinstance(detection["class"], str)
            assert isinstance(detection["confidence"], (int, float))
            assert 0 <= detection["confidence"] <= 1
            assert len(detection["bbox"]) == 4
            assert all(isinstance(value, int) for value in detection["bbox"])

    print("PASS: API contract structure is valid")
    print("Frames checked:", len(saved_results))
    print(
        "Detections checked:",
        sum(len(frame["detections"]) for frame in saved_results),
    )


if __name__ == "__main__":
    test_detection_json_contract()
