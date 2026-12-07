"""Regression tests for the person-tracking root cause (see outputs/dashboard_phase6/tracking_root_cause_report.md)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detector import ACTIVE_WEIGHTS, PersonDetector  # noqa: E402


class DefaultDetectorTests(unittest.TestCase):
    def test_default_weights_are_a_compatible_person_checkpoint(self):
        self.assertEqual(ACTIVE_WEIGHTS, "models/yolov8n.pt")
        detector = PersonDetector()
        self.assertEqual(detector.weights.name, "yolov8n.pt")
        self.assertEqual(detector.person_class_id, 0)

    def test_item_named_checkpoint_is_refused_with_reason(self):
        # Fail closed: the checkpoint's only class is 'item', so it must not be used for people.
        with self.assertRaises(ValueError) as ctx:
            PersonDetector(ROOT / "models" / "yolov8n-person-track.pt")
        self.assertIn("'item'", str(ctx.exception))


class LiveStatusTests(unittest.TestCase):
    def _session(self):
        from src.live_session import LiveSession

        return LiveSession()

    def test_detector_failure_is_reported_as_failed_not_loading(self):
        session = self._session()
        session.source = ROOT / "outputs" / "sample_input.mp4"
        session.detector = None
        session.paused = False
        session.source_error = "Live pipeline error: refused"
        self.assertEqual(session.snapshot()["status"], "failed")

    def test_slow_first_load_without_error_is_still_loading(self):
        session = self._session()
        session.source = ROOT / "outputs" / "sample_input.mp4"
        session.detector = None
        session.paused = False
        session.source_error = None
        self.assertEqual(session.snapshot()["status"], "loading")

    def test_detector_without_a_processed_frame_is_warming_up_not_playing(self):
        session = self._session()
        session.source = ROOT / "outputs" / "sample_input.mp4"
        session.detector = object()  # stand-in: detector object exists, no frame processed yet
        session.paused = False
        session.source_error = None
        session._warmed = False
        self.assertEqual(session.snapshot()["status"], "warming_up")
        session._warmed = True
        self.assertEqual(session.snapshot()["status"], "playing")

    def test_paused_without_error_is_paused(self):
        session = self._session()
        session.source = ROOT / "outputs" / "sample_input.mp4"
        session.detector = None
        session.paused = True
        session.source_error = None
        self.assertEqual(session.snapshot()["status"], "paused")


if __name__ == "__main__":
    unittest.main()
