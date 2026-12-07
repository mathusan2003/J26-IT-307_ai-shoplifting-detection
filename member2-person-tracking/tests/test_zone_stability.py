"""Zone flicker tests: debounced zone membership (see src/zone_stability.py).

The boundary is the real Entrance / Aisle 1 edge at x = 220 in the 1280x720 reference layout.
A bounding box whose bottom-centre sits at x < 220 is Entrance; x in (220, 640) is Aisle 1.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.zone_analytics import ZoneAnalytics  # noqa: E402
from src.zone_stability import LIVE_DEBOUNCE_FRAMES, ZoneDebouncer, stabilised_sequences  # noqa: E402

ZONES = ROOT / "configs" / "zones.json"


def bbox_at(cx: float) -> list[float]:
    return [cx - 10, 500.0, cx + 10, 700.0]  # bottom centre = (cx, 700)


def analytics(debounce: int) -> ZoneAnalytics:
    zones = ZoneAnalytics(ZONES, debounce_frames=debounce)
    zones.configure_frame_size(1280, 720)  # reference size: no scaling
    return zones


class DebouncerTests(unittest.TestCase):
    def test_first_observation_is_accepted_immediately(self):
        d = ZoneDebouncer(5)
        self.assertEqual(d.update("Entrance", 0.0), "Entrance")
        self.assertTrue(d.changed)

    def test_single_flicker_is_ignored(self):
        d = ZoneDebouncer(5)
        d.update("Entrance", 0.0)
        self.assertEqual(d.update("Aisle 1", 0.04), "Entrance")
        self.assertFalse(d.changed)
        self.assertEqual(d.update("Entrance", 0.08), "Entrance")  # back: candidate cleared

    def test_sustained_change_is_accepted_after_n_frames(self):
        d = ZoneDebouncer(3)
        d.update("Entrance", 0.0)
        for i, t in enumerate([0.04, 0.08, 0.12]):
            zone = d.update("Aisle 1", t)
            self.assertEqual(zone, "Entrance" if i < 2 else "Aisle 1")
        self.assertTrue(d.changed)
        self.assertEqual(d.candidate_started, 0.04)  # first time the new zone was seen

    def test_invalid_min_frames_is_rejected(self):
        with self.assertRaises(ValueError):
            ZoneDebouncer(0)


class AnalyticsFlickerTests(unittest.TestCase):
    def test_default_behaviour_is_unchanged_one_frame_flicker_creates_visits(self):
        zones = analytics(debounce=1)
        zones.update(1, bbox_at(100), 0.0)   # Entrance
        zones.update(1, bbox_at(300), 0.04)  # Aisle 1 for one frame
        zones.update(1, bbox_at(100), 0.08)  # Entrance again
        self.assertEqual(len(zones.people[1].transitions), 2)

    def test_live_debounce_ignores_one_frame_flicker(self):
        zones = analytics(debounce=LIVE_DEBOUNCE_FRAMES)
        zones.update(1, bbox_at(100), 0.0)
        zones.update(1, bbox_at(300), 0.04)
        zones.update(1, bbox_at(100), 0.08)
        self.assertEqual(zones.people[1].transitions, [])
        self.assertEqual(zones.people[1].current_zone, "Entrance")

    def test_sustained_move_is_one_transition_stamped_at_first_sighting(self):
        zones = analytics(debounce=3)
        zones.update(1, bbox_at(100), 0.0)
        for t in (0.04, 0.08, 0.12, 0.16):
            zones.update(1, bbox_at(300), t)
        state = zones.people[1]
        self.assertEqual(state.current_zone, "Aisle 1")
        self.assertEqual(len(state.transitions), 1)
        self.assertEqual(state.transitions[0]["exited_at"], 0.04)
        self.assertEqual(state.entered_at, 0.04)

    def test_zone_definitions_are_not_changed(self):
        before = ZoneAnalytics(ZONES).zones
        analytics(debounce=LIVE_DEBOUNCE_FRAMES)
        self.assertEqual(ZoneAnalytics(ZONES).zones, before)


class OfflineReplayTests(unittest.TestCase):
    def test_replay_removes_ping_pong_on_a_flickering_track(self):
        zones = analytics(debounce=1)
        frames = []
        for i in range(40):
            cx = 300 if i % 2 else 100  # alternates across the boundary every frame
            frames.append({"frame_id": i, "tracks": [{"person_id": 7, "bbox": bbox_at(cx)}]})
        raw = stabilised_sequences(frames, zones, min_frames=1)[7]
        debounced = stabilised_sequences(frames, zones, min_frames=LIVE_DEBOUNCE_FRAMES)[7]
        self.assertGreater(sum(1 for a, b in zip(raw, raw[1:]) if a != b), 30)
        self.assertEqual(sum(1 for a, b in zip(debounced, debounced[1:]) if a != b), 0)


if __name__ == "__main__":
    unittest.main()
