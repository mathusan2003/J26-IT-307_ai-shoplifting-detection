"""Isolated API serialization tests; no model weights or videos are loaded."""
import asyncio
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from starlette.datastructures import UploadFile

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))
from backend import main as api  # noqa: E402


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


class Vector:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return Scalar(self.values[index])


class FakeBoxes:
    def __init__(self, boxes, scores, classes=None, ids=None):
        self.xyxy = [Row(box) for box in boxes]
        self.conf = Vector(scores)
        self.cls = Vector(classes or [0] * len(boxes))
        self.id = Vector(ids) if ids is not None else None

    def __len__(self):
        return len(self.xyxy)


class FakePrediction:
    names = {0: "object"}

    def __init__(self, boxes):
        self.boxes = boxes

    def plot(self):
        return object()


class ApiTests(unittest.TestCase):
    def test_bbox_validation_clips_and_rejects_invalid_boxes(self):
        cases = [
            ([-2.2, 4.1, 100.1, 80], [0, 4, 100, 80]),
            ([10, 10, 10, 20], None),
            ([float("nan"), 0, 1, 1], None),
            ([0, 0, 1], None),
        ]
        for box, expected in cases:
            with self.subTest(box=box):
                self.assertEqual(api.validate_bbox(box, 100, 80), expected)

    def test_image_api_preserves_fields_and_returns_box_details(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(api, "OUTPUT_DIR", Path(temp_dir)):
            class Image:
                shape = (80, 100, 3)

                def copy(self):
                    return self

            image = Image()
            prediction = FakePrediction(FakeBoxes(
                [[-2.2, 4.1, 100.1, 80], [10, 10, 10, 20]], [0.8754, 0.7]
            ))

            class Model:
                def predict(self, **kwargs):
                    self_confidence = kwargs["conf"]
                    if self_confidence != 0.4:
                        raise AssertionError("selected confidence was not passed")
                    return [prediction]

            with patch.object(api.cv2, "imread", return_value=image), \
                    patch.object(api.cv2, "imwrite", return_value=True), \
                    patch.object(api, "draw_detections", return_value=image), \
                    patch.object(api, "get_model", return_value=Model()):
                upload = UploadFile(filename="shelf.jpg", file=io.BytesIO(b"image"))
                result = asyncio.run(api.detect_image(upload, "sku110k", 0.4))

        self.assertEqual(result["total_detections"], 1)
        self.assertEqual((result["width"], result["height"]), (100, 80))
        self.assertAlmostEqual(result["average_confidence"], 0.8754)
        self.assertEqual(result["detections"], [{
            "class_id": 0, "class": "object", "confidence": 0.8754,
            "bbox": [0, 4, 100, 80],
        }])
        self.assertTrue(result["image_url"].startswith("/api/images/"))

    def test_video_reports_frame_and_unique_counts_and_missing_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir, \
                patch.object(api, "OUTPUT_DIR", Path(temp_dir)):
            predictions = [
                FakePrediction(FakeBoxes([[1, 2, 20, 30]], [0.8], ids=[7])),
                FakePrediction(FakeBoxes(
                    [[2, 2, 21, 30], [30, 2, 45, 30]],
                    [0.9, 0.6], ids=[7, None],
                )),
            ]

            class Model:
                def __init__(self):
                    self.calls = 0

                def track(self, **kwargs):
                    if kwargs["conf"] != 0.65:
                        raise AssertionError("selected confidence was not passed")
                    if kwargs["tracker"] != str(api.TRACKER_CONFIG):
                        raise AssertionError("configured ByteTrack file was not passed")
                    prediction = predictions[self.calls]
                    self.calls += 1
                    return [prediction]

            class Capture:
                def __init__(self, _path):
                    self.frames = [object(), object()]

                def isOpened(self):
                    return True

                def get(self, prop):
                    return {
                        api.cv2.CAP_PROP_FPS: 10,
                        api.cv2.CAP_PROP_FRAME_WIDTH: 100,
                        api.cv2.CAP_PROP_FRAME_HEIGHT: 80,
                    }[prop]

                def read(self):
                    return (True, self.frames.pop(0)) if self.frames else (False, None)

                def release(self):
                    pass

            class Writer:
                def __init__(self, path, *_args):
                    Path(path).write_bytes(b"video")

                def isOpened(self):
                    return True

                def write(self, _frame):
                    pass

                def release(self):
                    pass

            mocks = [
                patch.object(api, "get_model", return_value=Model()),
                patch.object(api.cv2, "VideoCapture", Capture),
                patch.object(api.cv2, "VideoWriter", Writer),
                patch.object(api.cv2, "VideoWriter_fourcc", return_value=0),
                patch.object(api, "draw_detections", side_effect=lambda frame, *_args, **_kwargs: frame),
                patch.object(api.subprocess, "run", return_value=SimpleNamespace(returncode=1)),
                patch.dict(sys.modules, {"imageio_ffmpeg": types.SimpleNamespace(
                    get_ffmpeg_exe=lambda: "ffmpeg"
                )}),
            ]
            for mock in mocks:
                mock.start()
                self.addCleanup(mock.stop)

            upload = UploadFile(filename="clip.mp4", file=io.BytesIO(b"video"))
            result = asyncio.run(api.detect_video(upload, "sku110k", 0.65))

        self.assertEqual(result["frames_processed"], 2)
        self.assertEqual(result["frame_detections_total"], 3)
        self.assertEqual(result["unique_tracked_objects"], 1)
        self.assertEqual(result["total_detections"], 1)
        self.assertEqual([event["detections"] for event in result["events"]], [1, 2])
        self.assertIsNone(result["events"][1]["tracked_objects"][1]["object_id"])
        self.assertIsNone(result["events"][1]["tracked_objects"][1]["track_id"])

    def test_webcam_tracks_sequential_frames_in_session(self):
        predictions = [
            FakePrediction(FakeBoxes([[1, 2, 20, 30]], [0.8], ids=[4])),
            FakePrediction(FakeBoxes([[2, 2, 21, 30]], [0.9], ids=[4])),
        ]

        class Model:
            def __init__(self):
                self.calls = 0

            def track(self, **kwargs):
                self.assertions(kwargs)
                prediction = predictions[self.calls]
                self.calls += 1
                return [prediction]

            @staticmethod
            def assertions(kwargs):
                if kwargs["persist"] is not True:
                    raise AssertionError("tracking persistence was not enabled")
                if kwargs["tracker"] != str(api.TRACKER_CONFIG):
                    raise AssertionError("configured ByteTrack file was not passed")
                if kwargs["conf"] != 0.55:
                    raise AssertionError("selected confidence was not passed")

        model = Model()
        image = SimpleNamespace(shape=(80, 100, 3))
        with patch.object(api.cv2, "imdecode", return_value=image), \
                patch.object(api, "get_webcam_model", return_value=model):
            first = asyncio.run(api.detect_webcam(
                UploadFile(filename="frame.jpg", file=io.BytesIO(b"jpeg")),
                "sku110k", 0.55, "test-session",
            ))
            second = asyncio.run(api.detect_webcam(
                UploadFile(filename="frame.jpg", file=io.BytesIO(b"jpeg")),
                "sku110k", 0.55, "test-session",
            ))

        self.assertEqual(first["detections"][0]["track_id"], 4)
        self.assertEqual(second["detections"][0]["track_id"], 4)
        self.assertEqual(first["unique_tracked_objects"], 1)

    def test_webcam_rejects_undecodable_frame(self):
        with patch.object(api.cv2, "imdecode", return_value=None):
            with self.assertRaises(api.HTTPException) as raised:
                asyncio.run(api.detect_webcam(
                    UploadFile(filename="frame.jpg", file=io.BytesIO(b"bad")),
                    "sku110k", 0.4, "test-session",
                ))
        self.assertEqual(raised.exception.status_code, 400)

    def test_webcam_model_is_cached_per_session_and_uses_configured_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            weights = Path(temp_dir) / "webcam-model.pt"
            weights.write_bytes(b"weights")
            created = []

            def make_model(path):
                model = SimpleNamespace(path=path)
                created.append(model)
                return model

            with patch.object(api, "MODEL_CONFIG", {
                "sku110k": {"path": weights},
            }), patch.object(api, "YOLO", side_effect=make_model):
                api._webcam_sessions.clear()
                first = api.get_webcam_model("sku110k", "session-a")
                same = api.get_webcam_model("sku110k", "session-a")
                other = api.get_webcam_model("sku110k", "session-b")
                api._webcam_sessions.clear()

            self.assertIs(first, same)
            self.assertIsNot(first, other)
            self.assertEqual(len(created), 2)
            self.assertTrue(all(model.path == str(weights) for model in created))

    def test_id_only_overlay_never_draws_confidence_or_class_text(self):
        import numpy as np

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = [
            {"bbox": [1, 2, 80, 60], "class": "object", "confidence": 0.91,
             "track_id": 5},
            {"bbox": [40, 2, 70, 40], "class": "bottle", "confidence": 0.8,
             "track_id": None},
        ]
        with patch.object(api.cv2, "putText") as put_text:
            api.draw_detections(image, detections, show_track_ids=True)
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertEqual(labels, ["ID 5"])


if __name__ == "__main__":
    unittest.main()
