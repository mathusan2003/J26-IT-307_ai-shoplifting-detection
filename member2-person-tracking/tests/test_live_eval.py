import unittest

from src.live_eval import GROUND_TRUTH_UNAVAILABLE_MESSAGE, LiveTrackingDiagnostics


class LiveTrackingDiagnosticsTests(unittest.TestCase):
    def test_snapshot_contains_only_monitoring_counters_not_mot_scores(self):
        diagnostics = LiveTrackingDiagnostics()
        diagnostics.observe(
            detections=3,
            matched=2,
            lost=1,
            new_ids=1,
            restores=1,
            handovers=0,
            mean_association_ciou=0.75,
        )
        snapshot = diagnostics.snapshot()
        self.assertFalse(snapshot["ground_truth_available"])
        self.assertEqual(snapshot["ground_truth_message"], GROUND_TRUTH_UNAVAILABLE_MESSAGE)
        self.assertEqual(snapshot["detections"], 3)
        self.assertEqual(snapshot["active_track_frames"], 2)
        self.assertEqual(snapshot["lost_track_frames"], 1)
        self.assertEqual(snapshot["new_track_ids"], 1)
        self.assertEqual(snapshot["mean_association_ciou"], 0.75)
        self.assertNotIn("mota", snapshot)
        self.assertNotIn("motp", snapshot)
        self.assertNotIn("idf1", snapshot)
        self.assertNotIn("idsw", snapshot)


if __name__ == "__main__":
    unittest.main()
