import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analytics_history import (  # noqa: E402
    BIN_COUNT,
    MAX_TRACKS,
    AnalyticsHistory,
    analytics_pdf,
    confidence_csv,
    events_csv,
    tracks_csv,
    validate_threshold,
)
from src.system_monitor import system_stats  # noqa: E402


def det(conf):
    return {"confidence": conf, "bbox": [0, 0, 10, 10]}


def rec(pid, status="active", zone=None):
    return {"person_id": pid, "status": status, "zone": zone}


class HistoryTests(unittest.TestCase):
    def test_first_last_duration_and_frames_seen(self):
        h = AnalyticsHistory()
        h.observe(0, 0.0, [det(0.9)], [rec(1)])
        h.observe(1, 0.5, [det(0.8)], [rec(1, zone="aisle")])
        h.observe(2, 1.0, [], [rec(1, status="temporarily_lost")])
        h.observe(3, 1.5, [det(0.7)], [rec(2, status="terminated")])  # terminated is not a visible track
        rows = {r["person_id"]: r for r in h.track_rows()}
        self.assertEqual(set(rows), {1})
        self.assertEqual(rows[1]["first_seen_s"], 0.0)
        self.assertEqual(rows[1]["last_seen_s"], 1.0)
        self.assertEqual(rows[1]["duration_s"], 1.0)
        self.assertEqual(rows[1]["frames_seen"], 3)
        self.assertEqual(rows[1]["zones"], "aisle")

    def test_zone_comes_from_person_rows_when_tracker_record_has_none(self):
        h = AnalyticsHistory()
        h.observe(0, 0.0, [], [rec(7, zone=None)], None, {7: "Shelf B"})
        h.observe(1, 0.1, [], [rec(7, zone=None)], None, {7: "Checkout"})
        self.assertEqual(h.track_rows()[0]["zones"], "Shelf B, Checkout")

    def test_confidence_series_and_distribution(self):
        h = AnalyticsHistory()
        h.observe(0, 0.0, [det(0.25), det(0.75)], [])
        h.observe(1, 0.1, [], [])
        s = h.series
        self.assertEqual(s[0]["detections"], 2)
        self.assertEqual(s[0]["mean_confidence"], 0.5)
        self.assertEqual(s[0]["min_confidence"], 0.25)
        self.assertEqual(s[0]["max_confidence"], 0.75)
        self.assertIsNone(s[1]["mean_confidence"])
        dist = h.confidence_distribution()
        self.assertEqual(len(dist), BIN_COUNT)
        self.assertEqual(sum(d["count"] for d in dist), 2)
        self.assertEqual(dist[2]["count"], 1)  # 0.25 falls in [0.2, 0.3)
        self.assertEqual(dist[7]["count"], 1)  # 0.75 falls in [0.7, 0.8)

    def test_zone_current_and_peak(self):
        h = AnalyticsHistory()
        h.observe(0, 0.0, [], [], {"aisle": 3})
        h.observe(1, 0.1, [], [], {"aisle": 1, "exit": 2})
        zones = {z["zone"]: z for z in h.zone_rows()}
        self.assertEqual(zones["aisle"], {"zone": "aisle", "current": 1, "peak": 3})
        self.assertEqual(zones["exit"], {"zone": "exit", "current": 2, "peak": 2})

    def test_track_count_is_bounded(self):
        h = AnalyticsHistory()
        h.observe(0, 0.0, [], [rec(i) for i in range(MAX_TRACKS + 5)])
        self.assertEqual(len(h.tracks), MAX_TRACKS)
        self.assertEqual(h.tracks_not_recorded, 5)

    def test_summary_reports_threshold_and_span(self):
        h = AnalyticsHistory()
        h.observe(0, 1.0, [], [])
        h.observe(5, 3.0, [], [])
        summary = h.summary(0.35)
        self.assertEqual(summary["threshold"], 0.35)
        self.assertEqual(summary["video_span_s"], 2.0)
        self.assertEqual(summary["frames_observed"], 2)


class ThresholdValidationTests(unittest.TestCase):
    def test_accepts_numbers_in_range(self):
        self.assertEqual(validate_threshold(0.3), 0.3)
        self.assertEqual(validate_threshold(0.05), 0.05)
        self.assertEqual(validate_threshold(0.9), 0.9)

    def test_rejects_out_of_range_bool_and_text(self):
        for bad in (0.01, 0.95, True, "0.3", None):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                validate_threshold(bad)


class ExportTests(unittest.TestCase):
    def test_csv_headers_and_rows(self):
        rows = [{"person_id": 4, "first_seen_s": 0.0, "last_seen_s": 2.0, "duration_s": 2.0, "frames_seen": 3, "zones": "aisle"}]
        text = tracks_csv(rows).splitlines()
        self.assertEqual(text[0], "person_id,first_seen_s,last_seen_s,duration_s,frames_seen,zones")
        self.assertEqual(text[1], "4,0.0,2.0,2.0,3,aisle")
        self.assertTrue(confidence_csv([]).startswith("frame_index,time_s,"))
        self.assertEqual(events_csv([{"time": "00:00:01", "text": "ID 2 entered store"}]).splitlines()[0], "time,text")

    def test_pdf_is_a_pdf_built_from_given_data(self):
        h = AnalyticsHistory()
        h.observe(0, 0.0, [det(0.6)], [rec(1, zone="aisle")], {"aisle": 1})
        report = h.summary(None)
        report.update({"generated_at": "2026-12-08 10:00:00", "source": "clip.mp4", "model": "models/yolov8n.pt",
                       "events": [{"time": "00:00:00", "text": "ID 1 entered store"}]})
        data = analytics_pdf(report)
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertGreater(len(data), 1000)


class SystemStatsTests(unittest.TestCase):
    def test_reports_cpu_ram_and_marks_unavailable_values_with_notes(self):
        stats = system_stats()
        self.assertIn("notes", stats)
        self.assertIn("ram_total_mib", stats)
        if stats["gpu_process"] is None:
            self.assertTrue(any("GPU" in note or "CUDA" in note for note in stats["notes"]))


if __name__ == "__main__":
    unittest.main()
