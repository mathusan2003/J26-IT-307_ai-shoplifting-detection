import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.camera_health import (
    CONNECTION_LOST, CONNECTION_UNSTABLE, IMAGE_BLURRED, LENS_COVERED, LOW_VISIBILITY, VIDEO_FROZEN,
    VIEW_BLOCKED, VIEW_CHANGED, CameraHealthMonitor, HealthConfig, HealthEventStore,
)


def scene(seed=3, w=640, h=360):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 120, np.uint8)
    for _ in range(140):  # shelves / products: plenty of edges everywhere
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        cw, ch = int(rng.integers(12, 40)), int(rng.integers(12, 40))
        cv2.rectangle(img, (x, y), (x + cw, y + ch), tuple(int(v) for v in rng.integers(20, 235, 3)), -1)
    return img


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Rig:
    def __init__(self, store=None, **cfg):
        self.clock = Clock()
        self.base = scene()
        self.mon = CameraHealthMonitor("cam1", "Camera 01", HealthConfig(**cfg), store=store, clock=self.clock)
        self.rng = np.random.default_rng(9)
        self.events = []

    def frame(self, img=None, fps=25.0):
        self.clock.t += 1.0 / fps
        img = self.base if img is None else img
        noisy = np.clip(img.astype(np.int16) + self.rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
        # a "person" walking in front of the camera: small moving block
        x = int((self.clock.t * 40) % 500)
        cv2.rectangle(noisy, (x, 150), (x + 30, 260), (60, 60, 200), -1)
        out = self.mon.observe_frame(noisy)
        self.events += out
        return out

    def run(self, n, img=None):
        for _ in range(n):
            self.frame(img)

    def opened(self, kind):
        return [e for e in self.events if e["type"] == kind and e["status"] == "active"]

    def closed(self, kind):
        return [e for e in self.events if e["type"] == kind and e["status"] == "resolved"]


class CameraHealthTests(unittest.TestCase):
    def test_healthy_camera_with_moving_person_raises_nothing(self):
        r = Rig()
        r.run(200)
        self.assertEqual(r.events, [])
        self.assertEqual(r.mon.status()["status"], "online")
        self.assertEqual(r.mon.status()["message"], "Camera is working normally")

    def test_lens_covered_opens_after_consecutive_frames_and_clears(self):
        r = Rig()
        r.run(40)
        flat = np.full_like(r.base, 90)
        r.run(5, flat)
        self.assertEqual(r.opened(LENS_COVERED), [], "needs several consecutive frames")
        r.run(10, flat)
        ev = r.opened(LENS_COVERED)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["severity"], "critical")
        self.assertIn("may be blocked", ev[0]["message"])
        self.assertEqual(r.mon.status()["status"], "warning")
        r.run(20)
        self.assertEqual(len(r.closed(LENS_COVERED)), 1)
        self.assertEqual(r.mon.status()["status"], "online")

    def test_partly_blocked_view(self):
        r = Rig()
        r.run(40)
        part = r.base.copy()
        part[:, : int(part.shape[1] * 0.6)] = 100
        r.run(20, part)
        self.assertTrue(r.opened(VIEW_BLOCKED) or r.opened(LENS_COVERED))
        self.assertTrue(r.opened(VIEW_BLOCKED))

    def test_blurred_image(self):
        r = Rig()
        r.run(40)
        r.run(20, cv2.GaussianBlur(r.base, (0, 0), 6))
        self.assertTrue(r.opened(IMAGE_BLURRED))

    def test_sudden_darkness(self):
        r = Rig()
        r.run(40)
        r.run(20, (r.base * 0.06).astype(np.uint8))
        self.assertTrue(r.opened(LOW_VISIBILITY))

    def test_view_changed_when_camera_moves(self):
        r = Rig()
        r.run(40)
        moved = np.roll(r.base, 120, axis=1)
        r.run(30, moved)
        self.assertTrue(r.opened(VIEW_CHANGED))

    def test_frozen_feed_needs_the_configured_duration(self):
        r = Rig(frozen_seconds=2.0)
        r.run(30)
        same = np.clip(r.base, 0, 255)
        for _ in range(30):                     # exactly identical frames, 1.2 s
            r.clock.t += 0.04
            r.events += r.mon.observe_frame(same)
        self.assertEqual(r.opened(VIDEO_FROZEN), [])
        for _ in range(40):                     # now > 2 s
            r.clock.t += 0.04
            r.events += r.mon.observe_frame(same)
        self.assertEqual(len(r.opened(VIDEO_FROZEN)), 1)
        r.run(10)                               # live frames again
        self.assertEqual(len(r.closed(VIDEO_FROZEN)), 1)

    def test_connection_lost_and_recovered(self):
        r = Rig(disconnect_seconds=5.0, instability_failures=50)
        r.run(40)
        for _ in range(3):
            r.clock.t += 1.0
            r.events += r.mon.observe_read_failure()
        self.assertEqual(r.opened(CONNECTION_LOST), [])
        for _ in range(4):
            r.clock.t += 1.0
            r.events += r.mon.observe_read_failure()
        ev = r.opened(CONNECTION_LOST)
        self.assertEqual(len(ev), 1)
        self.assertEqual(r.mon.status()["status"], "offline")
        self.assertEqual(r.mon.status()["message"], "Camera connection lost")
        r.run(3)
        self.assertEqual(len(r.closed(CONNECTION_LOST)), 1)
        self.assertEqual(r.mon.status()["status"], "online")

    def test_connection_instability(self):
        r = Rig(disconnect_seconds=30.0, instability_failures=3)
        r.run(40)
        for _ in range(3):
            r.events += r.mon.observe_read_failure()
            r.clock.t += 2.0
            r.run(2)
        self.assertTrue(r.opened(CONNECTION_UNSTABLE))

    def test_store_persists_events_and_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = HealthEventStore(tmp)
            r = Rig(store=store)
            r.run(40)
            r.run(15, np.full_like(r.base, 90))
            event = store.query()[0]
            self.assertEqual(event["type"], LENS_COVERED)
            self.assertTrue(event["snapshot"])
            self.assertTrue((Path(tmp) / "snapshots" / event["snapshot"]).is_file())
            reloaded = HealthEventStore(tmp)
            self.assertEqual(len(reloaded.query()), 1)
            self.assertEqual(reloaded.query()[0]["status"], "resolved")  # restart closes open events
            self.assertEqual(len(reloaded.query(obstruction_only=True)), 1)

    def test_disabled_monitor_is_silent(self):
        r = Rig(enabled=False)
        r.run(40)
        r.run(30, np.full_like(r.base, 90))
        self.assertEqual(r.events, [])


if __name__ == "__main__":
    unittest.main()
