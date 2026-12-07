import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_detector_bytetrack_eval import analyse, box_iou  # noqa: E402


def _frame(index, tracks):
    return {"frame_index": index, "timestamp_s": index / 30.0, "tracks": tracks}


def _track(pid, box, conf=0.5):
    return {"person_id": pid, "bbox": box, "confidence": conf}


class BoxIouTests(unittest.TestCase):
    def test_identical_boxes_have_iou_one(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_disjoint_boxes_have_iou_zero(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)


class AnalyseTests(unittest.TestCase):
    def test_counts_ids_detections_and_interruptions(self):
        frames = [
            _frame(0, [_track(1, [0, 0, 10, 10], 0.8)]),
            _frame(1, []),
            _frame(2, [_track(1, [0, 0, 10, 10], 0.6), _track(2, [50, 50, 60, 60], 0.4)]),
            _frame(3, [_track(2, [50, 50, 60, 60], 0.4)]),
        ]
        stats = analyse(frames, fps=30.0)
        self.assertEqual(stats["frames_processed"], 4)
        self.assertEqual(stats["unique_track_ids"], 2)
        self.assertEqual(stats["frames_no_detections"], 1)
        self.assertEqual(stats["max_simultaneous_persons"], 2)
        # ID 1 is seen at frames 0 and 2 -> one gap of 2 frames.
        self.assertEqual(stats["track_interruptions"], 1)
        self.assertEqual(stats["ids_with_interruptions"], 1)
        self.assertAlmostEqual(stats["mean_detection_confidence"], round((0.8 + 0.6 + 0.4 + 0.4) / 4, 4))

    def test_flags_near_duplicate_boxes_without_claiming_id_switches(self):
        frames = [_frame(0, [_track(1, [0, 0, 10, 10]), _track(2, [0, 0, 10, 10])])]
        stats = analyse(frames, fps=30.0)
        self.assertEqual(stats["frames_with_duplicate_boxes_iou_ge_0.7"], 1)
        self.assertIn("unavailable", stats["id_switch_count"])


if __name__ == "__main__":
    unittest.main()
