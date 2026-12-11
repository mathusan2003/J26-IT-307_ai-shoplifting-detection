"""Frame sampling test using a fake capture and an injected detector."""
import sys
import unittest
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))
from src.detector import ObjectDetector  # noqa: E402


class VideoDetectorTests(unittest.TestCase):
    def test_detect_video_samples_frames_and_releases_capture(self):
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "input.mp4"
            video.write_bytes(b"fake video")
            output = root / "out.json"

            class Capture:
                def __init__(self, _path):
                    self.index = 0
                    self.released = False

                def isOpened(self):
                    return True

                def read(self):
                    if self.index == 5:
                        return False, None
                    frame = self.index
                    self.index += 1
                    return True, frame

                def release(self):
                    self.released = True

            capture = Capture(video)
            with patch("src.detector.cv2.VideoCapture", lambda _path: capture):
                detector = ObjectDetector.__new__(ObjectDetector)
                detector.detect_frame = lambda frame, frame_id: {
                    "frame_id": frame_id, "detections": [{"class": "object"}]
                }
                results = detector.detect_video(video, output, frame_step=2)

            self.assertEqual([item["frame_id"] for item in results], [0, 2, 4])
            self.assertTrue(output.is_file())
            self.assertTrue(capture.released)

    def test_detect_video_rejects_zero_frame_step(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video = root / "input.mp4"
            video.write_bytes(b"placeholder")
            detector = ObjectDetector.__new__(ObjectDetector)
            with self.assertRaisesRegex(ValueError, "frame_step"):
                detector.detect_video(video, root / "out.json", 0)
