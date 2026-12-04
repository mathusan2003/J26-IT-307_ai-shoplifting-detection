import unittest
from pathlib import Path


class DashboardMetricLabelTests(unittest.TestCase):
    def test_live_panel_uses_diagnostic_labels_and_ground_truth_notice(self):
        app = Path(__file__).parents[1] / "dashboard" / "src" / "App.jsx"
        source = app.read_text(encoding="utf-8")
        self.assertIn("LIVE TRACKING DIAGNOSTICS", source)
        self.assertIn(
            "Ground-truth evaluation unavailable – labelled tracking data required.",
            source,
        )
        for label in ("<small>MOTA</small>", "<small>MOTP</small>", "<small>IDF1</small>", "<small>IDSW</small>"):
            self.assertNotIn(label, source)
        self.assertIn("Association CIoU · diagnostic", source)


if __name__ == "__main__":
    unittest.main()
