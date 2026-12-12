import unittest

from src.occupancy import OccupancyConfig, OccupancyCounter

W, H, DT = 1000, 600, 0.1


def rec(pid, x, y=250, w=60, h=140, status="active"):
    return {"person_id": pid, "bbox": [x, y, x + w, y + h], "status": status}


class Feed:
    """Drives a counter with a frame clock; helper methods describe scenarios."""

    def __init__(self, **cfg):
        self.c = OccupancyCounter(OccupancyConfig(**cfg))
        self.c.set_frame_size(W, H)
        self.t = 0.0

    def step(self, *records, handover=()):
        self.t += DT
        return self.c.update(self.t, list(records), handover_ids=handover)

    def run(self, frames, *records_fn, handover=()):
        for i in range(frames):
            self.step(*[fn(i) if callable(fn) else fn for fn in records_fn], handover=handover)

    def idle(self, seconds):
        for _ in range(int(round(seconds / DT))):
            self.step()

    @property
    def s(self):
        return self.c.snapshot()


class OccupancyTests(unittest.TestCase):
    def assertInvariant(self, feed):
        s = feed.s
        self.assertEqual(s["inside_now"], s["entered"] - s["left"])
        self.assertGreaterEqual(s["inside_now"], 0)

    def test_01_one_person_enters(self):
        f = Feed()
        f.run(10, rec(1, 400))
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"]), (1, 1, 0))
        self.assertEqual(f.s["active_ids"], [1])

    def test_02_multiple_people_enter(self):
        f = Feed()
        f.run(5, rec(1, 100))
        f.run(5, rec(1, 100), rec(2, 400))
        f.run(5, rec(1, 100), rec(2, 400), rec(3, 700))
        self.assertEqual((f.s["inside_now"], f.s["entered"]), (3, 3))

    def test_03_one_person_leaves_through_edge(self):
        f = Feed()
        f.run(10, rec(1, 400))
        for i in range(10):          # walks off the right edge
            f.step(rec(1, 400 + 50 * i))
        f.run(5, rec(1, 940))        # at the edge
        f.idle(0.6)
        self.assertEqual(f.s["inside_now"], 1)   # not yet confirmed
        f.idle(1.5)
        self.assertEqual((f.s["inside_now"], f.s["left"]), (0, 1))
        self.assertInvariant(f)

    def test_04_multiple_people_leave(self):
        f = Feed()
        f.run(6, rec(1, 5), rec(2, 935))   # standing at opposite edges
        f.idle(2.0)
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"]), (0, 2, 2))

    def test_05_person_remains_inside(self):
        f = Feed()
        f.run(50, rec(1, 400))
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"]), (1, 1, 0))
        self.assertEqual(f.s["events"][0]["type"], "enter")
        self.assertEqual(len([e for e in f.s["events"] if e["type"] == "enter"]), 1)

    def test_06_temporary_occlusion_does_not_decrease(self):
        f = Feed()
        f.run(10, rec(1, 400), rec(2, 600))
        f.run(40, rec(2, 600), rec(1, 400, status="temporarily_lost"))   # 4 s hidden mid-frame
        self.assertEqual(f.s["inside_now"], 2)
        self.assertEqual(f.s["lost_tracks"], 1)
        f.run(5, rec(1, 405), rec(2, 600))
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"], f.s["lost_tracks"]), (2, 2, 0, 0))

    def test_07_detector_failure_for_a_few_frames(self):
        f = Feed()
        f.run(10, rec(1, 400))
        f.idle(0.5)                   # no records at all for 5 frames
        self.assertEqual(f.s["inside_now"], 1)
        f.run(5, rec(1, 402))
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"]), (1, 1, 0))

    def test_08_id_switch_is_not_a_new_person(self):
        f = Feed()
        f.run(10, rec(1, 400))
        f.idle(0.4)                                   # ByteTrack loses ID 1
        f.run(10, rec(7, 410))                        # same place, new ID 7
        s = f.s
        self.assertEqual((s["inside_now"], s["entered"], s["left"]), (1, 1, 0))
        self.assertEqual(s["id_switch_merges"], 1)
        self.assertEqual(s["active_ids"], [7])
        f.run(10, rec(7, 420))
        self.assertEqual(f.s["entered"], 1)

    def test_09_two_people_enter_simultaneously(self):
        f = Feed()
        f.run(5, rec(1, 100), rec(2, 700))
        self.assertEqual((f.s["inside_now"], f.s["entered"]), (2, 2))

    def test_10_one_enters_while_another_leaves(self):
        f = Feed()
        f.run(8, rec(1, 5), rec(2, 450))              # 1 stands at the left edge
        f.run(20, rec(2, 450), rec(3, 900))           # 1 vanishes (confirmed gone after 1.5 s), 3 enters
        s = f.s
        self.assertEqual((s["entered"], s["left"], s["inside_now"]), (3, 1, 2))
        self.assertEqual(s["active_ids"], [2, 3])

    def test_11_switching_source_resets_counts(self):
        f = Feed()
        f.run(10, rec(1, 400), rec(2, 600))
        f.c.reset(camera_id=2)
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"]), (0, 0, 0))
        self.assertEqual(f.s["camera_id"], 2)
        f.run(5, rec(1, 400))      # IDs may repeat on the new source: counted fresh
        self.assertEqual((f.s["inside_now"], f.s["entered"]), (1, 1))

    def test_12_session_restart(self):
        f = Feed()
        f.run(10, rec(1, 400))
        f.c.reset()
        f.t = 0.0
        self.assertEqual(f.s["inside_now"], 0)
        f.run(10, rec(1, 400))
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"]), (1, 1, 0))

    def test_13_never_negative(self):
        f = Feed()
        for _ in range(30):
            f.step()
        self.assertEqual((f.s["inside_now"], f.s["left"]), (0, 0))
        f.run(5, rec(1, 5))
        f.idle(10)
        f.idle(10)
        self.assertEqual((f.s["inside_now"], f.s["entered"], f.s["left"]), (0, 1, 1))
        self.assertInvariant(f)

    def test_14_no_duplicate_entry_counting(self):
        f = Feed()
        for i in range(60):                 # one ID, flickering visible/lost, mid-frame
            f.step(rec(1, 400, status="active" if i % 3 else "temporarily_lost"))
        self.assertEqual((f.s["entered"], f.s["inside_now"]), (1, 1))

    def test_15_one_frame_flicker_id_never_counts(self):
        f = Feed()
        f.run(10, rec(1, 400))
        f.step(rec(1, 400), rec(99, 200))   # one-frame false ID
        f.run(10, rec(1, 400))
        f.idle(1.5)
        self.assertEqual((f.s["entered"], f.s["inside_now"]), (1, 1))

    def test_16_occluded_mid_frame_released_only_after_timeout(self):
        f = Feed(occlusion_timeout_s=5.0)
        f.run(10, rec(1, 400))
        f.idle(4.0)
        self.assertEqual(f.s["inside_now"], 1)
        f.idle(1.5)
        self.assertEqual((f.s["inside_now"], f.s["left"]), (0, 1))
        self.assertEqual([e for e in f.s["events"] if e["type"] == "exit"][0]["note"], "occlusion_timeout")

    def test_17_returning_after_leaving_is_a_reentry(self):
        f = Feed()
        f.run(6, rec(1, 5))
        f.idle(2.0)
        f.run(6, rec(1, 5))
        s = f.s
        self.assertEqual((s["entered"], s["left"], s["inside_now"], s["reentries"]), (2, 1, 1, 1))
        self.assertEqual(s["unique_people_estimate"], 1)

    def test_18_handover_entry_is_not_a_new_unique_person(self):
        f = Feed()
        f.run(6, rec(4, 300), handover=[4])
        s = f.s
        self.assertEqual((s["entered"], s["handover_entries"], s["unique_people_estimate"]), (1, 1, 0))

    def test_19_tiny_specks_are_ignored(self):
        f = Feed()
        f.run(10, rec(1, 400, w=3, h=4))
        self.assertEqual(f.s["entered"], 0)


if __name__ == "__main__":
    unittest.main()
