"""Fast unit tests for the standalone detector adapter; no model is loaded."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))
from src.detector import ObjectDetector, save_json  # noqa: E402


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Row:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeBox:
    cls = [Scalar(0)]
    conf = [Scalar(0.93)]
    xyxy = [Row([1.4, 2.2, 30.8, 40.1])]


class LabeledFakeBox:
    def __init__(self, class_id):
        self.cls = [Scalar(class_id)]
        self.conf = [Scalar(0.9)]
        self.xyxy = [Row([1, 2, 30, 40])]


class DetectorTests(unittest.TestCase):
    def test_detect_frame_serializes_expected_schema(self):
        detector = ObjectDetector.__new__(ObjectDetector)
        detector.confidence = 0.25
        detector.model = SimpleNamespace(
            names={0: "object"},
            predict=lambda **kwargs: [SimpleNamespace(boxes=[FakeBox()])],
        )

        result = detector.detect_frame(object(), frame_id=3)
        self.assertEqual(result, {
            "frame_id": 3,
            "detections": [{
                "class": "object",
                "confidence": 0.93,
                "bbox": [1, 2, 30, 40],
            }],
        })

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "detections.json"
            save_json(result, output)
            self.assertTrue(output.is_file())

    def test_standalone_adapter_excludes_people_and_fixtures(self):
        names = {
            0: "bottle", 1: "person", 2: "table", 3: "chair", 4: "shelf"
        }
        detector = ObjectDetector.__new__(ObjectDetector)
        detector.confidence = 0.25
        detector.model = SimpleNamespace(
            names=names,
            predict=lambda **kwargs: [SimpleNamespace(boxes=[
                LabeledFakeBox(class_id) for class_id in names
            ])],
        )

        result = detector.detect_frame(object(), frame_id=0)
        self.assertEqual([item["class"] for item in result["detections"]], ["bottle"])
