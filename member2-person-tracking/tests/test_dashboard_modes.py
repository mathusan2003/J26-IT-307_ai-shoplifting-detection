import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from serve_dashboard import create_app
from src.camera_health import CameraHealthMonitor, HealthConfig, HealthEventStore
from src.dashboard_auth import AuthStore
from src.occupancy import OccupancyCounter
from src.visitor_history import VisitorHistory

ROOT = Path(__file__).resolve().parents[1]


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakeLive:
    """The parts of LiveSession the mode API uses, with the real occupancy/health/visitor classes."""

    weights = "models/yolov8n.pt"

    def __init__(self, tmp: Path):
        self.occupancy = OccupancyCounter()
        self.visitors = VisitorHistory(tmp / "visitors.json")
        self.health_store = HealthEventStore(tmp / "camera_health")
        self.clock = FakeClock()
        self.monitor = CameraHealthMonitor("clip_a.mp4", "Camera 01", HealthConfig(disconnect_seconds=3.0), store=self.health_store,
                                           clock=self.clock)
        self.source = "clip_a.mp4"
        self.paused = False
        self.control_calls = []

    def _source_name(self):
        return self.source

    def list_sources(self):
        return [{"id": "clip_a.mp4", "file": "clip_a.mp4", "label": "Camera 01 | clip_a.mp4", "camera": "Camera 01"},
                {"id": "clip_b.mp4", "file": "clip_b.mp4", "label": "Camera 02 | clip_b.mp4", "camera": "Camera 02"}]

    def camera_health_status(self):
        return dict(self.monitor.status(), monitoring=not self.paused)

    def apply_health_settings(self):
        pass

    def snapshot(self):
        return {"camera": "Camera 01", "source": self.source, "status": "playing", "paused": self.paused,
                "weights": "models/yolov8n.pt", "model": {"path": "models/yolov8n.pt"}, "tracks": [{"id": 7}],
                "timestamp": "00:00:01.000", "source_error": None, "fps": 20.0, "latency_ms": 40.0,
                "tracking_diagnostics": {"ground_truth_available": False}, "pipeline": {}, "playback": {}}

    def control(self, action, source=None, person_id=None, quality=None):
        self.control_calls.append(action)
        return self.snapshot()

    def mjpeg_bytes(self):
        return b""

    mjpeg_behaviour_bytes = mjpeg_objects_bytes = mjpeg_bytes


class ModeApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.live = FakeLive(self.tmp)
        self.client = TestClient(create_app(self.live, data_dir=self.tmp))

    def tearDown(self):
        self._tmp.cleanup()

    def login(self, role, password="correct-horse-1"):
        self.assertEqual(self.client.post("/api/auth/setup", json={"role": role, "password": password}).status_code, 200)
        self.client.cookies.clear()
        r = self.client.post("/api/auth/login", json={"role": role, "password": password})
        self.assertEqual(r.status_code, 200, r.text)
        return r

    # ---- 1/5: basic works without login, protected things do not
    def test_basic_user_gets_shop_data_but_not_technical_data(self):
        self.assertEqual(self.client.get("/api/shop/summary").status_code, 200)
        self.assertEqual(self.client.get("/api/cameras").status_code, 200)
        sources = self.client.get("/api/sources").json()
        self.assertNotIn("weights", sources)
        for path in ("/api/state", "/api/behaviour", "/api/objects", "/api/models", "/api/architectures", "/api/system",
                     "/api/analytics", "/api/comparisons", "/api/cameras/health/settings", "/api/system-info/model",
                     "/stream_behaviour.mjpg", "/api/analytics/export.csv"):
            self.assertEqual(self.client.get(path).status_code, 401, path)
        self.assertEqual(self.client.post("/api/threshold", json={"value": 0.3}).status_code, 401)
        self.assertEqual(self.client.post("/api/model", json={"weights": "models/yolov8n.pt"}).status_code, 401)

    def test_basic_can_switch_cameras_but_not_reset_and_gets_redacted_state(self):
        r = self.client.post("/api/control", json={"action": "open", "source": "clip_b.mp4"})
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("weights", r.json())
        self.assertNotIn("model", r.json())
        self.assertNotIn("tracks", r.json())
        self.assertEqual(self.client.post("/api/control", json={"action": "reset"}).status_code, 401)
        self.assertEqual(self.live.control_calls, ["open"])

    # ---- 5: permissions
    def test_admin_and_developer_levels(self):
        self.login("admin")
        self.assertEqual(self.client.get("/api/state").status_code, 200)
        self.assertEqual(self.client.get("/api/sources").json()["weights"], "models/yolov8n.pt")
        self.assertEqual(self.client.get("/api/system-info/model").status_code, 403)
        self.assertEqual(self.client.post("/api/system-info/project", json={"values": {"developer_name": "x"}}).status_code, 403)
        self.login("developer")
        self.assertEqual(self.client.get("/api/state").status_code, 200)
        self.assertEqual(self.client.get("/api/system-info/overview").status_code, 200)
        self.assertEqual(self.client.get("/api/system-info/pipeline").status_code, 200)

    def test_logout_returns_to_basic(self):
        self.login("admin")
        self.assertEqual(self.client.get("/api/state").status_code, 200)
        self.client.post("/api/auth/logout")
        self.assertEqual(self.client.get("/api/state").status_code, 401)
        self.assertEqual(self.client.get("/api/auth/status").json()["role"], "basic")

    def test_wrong_password_unconfigured_role_and_lockout(self):
        self.assertEqual(self.client.post("/api/auth/login", json={"role": "admin", "password": "whatever1"}).status_code, 401)
        self.client.post("/api/auth/setup", json={"role": "admin", "password": "correct-horse-1"})
        self.client.cookies.clear()
        for _ in range(5):
            self.assertEqual(self.client.post("/api/auth/login", json={"role": "admin", "password": "nope-nope"}).status_code, 401)
        locked = self.client.post("/api/auth/login", json={"role": "admin", "password": "correct-horse-1"})
        self.assertEqual(locked.status_code, 401)
        self.assertIn("Too many", locked.json()["error"])

    def test_short_password_refused_and_password_change_needs_login(self):
        self.assertEqual(self.client.post("/api/auth/setup", json={"role": "admin", "password": "short"}).status_code, 400)
        self.client.post("/api/auth/setup", json={"role": "admin", "password": "correct-horse-1"})
        self.client.cookies.clear()
        r = self.client.post("/api/auth/setup", json={"role": "admin", "password": "another-pass-2"})
        self.assertEqual(r.status_code, 403)

    def test_passwords_are_stored_hashed_and_tokens_cannot_be_forged(self):
        self.client.post("/api/auth/setup", json={"role": "admin", "password": "correct-horse-1"})
        text = (self.tmp / "auth.json").read_text()
        self.assertNotIn("correct-horse-1", text)
        store = AuthStore(self.tmp / "auth.json")
        token = store.login("admin", "correct-horse-1")
        self.assertEqual(store.role_for(token), "admin")
        self.assertEqual(store.role_for(token[:-3] + "AAA"), "basic")
        self.assertEqual(store.role_for("garbage"), "basic")
        self.assertEqual(store.role_for(None), "basic")
        later = AuthStore(self.tmp / "auth.json", clock=lambda: 10 ** 10)
        self.assertEqual(later.role_for(token), "basic")  # expired

    # ---- 7: occupancy consistency + 8/9: obstruction and offline alerts in the shop summary
    def test_summary_shows_real_occupancy_and_visitor_totals(self):
        self.live.visitors.record_enter(); self.live.visitors.record_enter(); self.live.visitors.record_exit()
        self.live.occupancy.set_frame_size(1000, 600)
        for i in range(6):
            self.live.occupancy.update(i * 0.1, [{"person_id": 1, "bbox": [400, 200, 460, 340], "status": "active"}])
        s = self.client.get("/api/shop/summary").json()
        self.assertEqual(s["people_inside_now"], 1)
        self.assertEqual((s["entered_today"], s["left_today"]), (2, 1))
        self.assertEqual(s["camera"]["status"], "online")
        self.assertEqual(s["camera_overall"], "ALL WATCHED CAMERAS ONLINE")
        self.assertNotIn("weights", json.dumps(s))

    def test_camera_offline_alert_reaches_the_shop_summary(self):
        import numpy as np

        for _ in range(35):
            self.live.clock.t += 0.04
            self.live.monitor.observe_frame(np.random.default_rng(1).integers(0, 255, (90, 160, 3), dtype=np.uint8))
        for _ in range(5):
            self.live.clock.t += 1.0
            self.live.monitor.observe_read_failure()
        s = self.client.get("/api/shop/summary").json()
        self.assertEqual(s["camera"]["status"], "offline")
        self.assertEqual(s["camera_overall"], "CAMERA NEEDS ATTENTION")
        self.assertEqual(s["obstruction_alerts"][0]["message"], "Camera connection lost")
        self.assertEqual(s["recent_events"][0]["message"], "Camera connection lost")
        self.assertNotIn("snapshot", s["recent_events"][0])
        cams = self.client.get("/api/cameras").json()["cameras"]
        self.assertEqual([c["status"] for c in cams], ["offline", "standby"])

    def test_obstruction_event_in_history_and_reports(self):
        import numpy as np

        textured = np.random.default_rng(2).integers(0, 255, (90, 160, 3), dtype=np.uint8)
        for _ in range(40):
            self.live.clock.t += 0.04
            self.live.monitor.observe_frame(np.clip(textured.astype(int) + np.random.default_rng(3).integers(-3, 4, textured.shape), 0, 255).astype(np.uint8))
        flat = np.full((90, 160, 3), 80, np.uint8)
        for _ in range(12):
            self.live.clock.t += 0.04
            self.live.monitor.observe_frame(flat)
        s = self.client.get("/api/shop/summary").json()
        self.assertEqual(s["obstruction_alerts"][0]["kind"], "obstruction")
        self.assertEqual(s["obstruction_alerts"][0]["message"], "Camera view may be blocked")
        rep = self.client.get("/api/shop/reports?period=week").json()
        self.assertEqual(rep["obstruction_history"][0]["message"], "Camera view may be blocked")
        self.assertEqual(len(rep["visitors"]["rows"]), 7)
        self.assertEqual(self.client.get("/api/shop/reports?period=year").status_code, 400)

    def test_report_exports(self):
        csv = self.client.get("/api/shop/reports/export.csv?period=month")
        self.assertEqual(csv.status_code, 200)
        self.assertIn("Visitors (entered)", csv.text)
        self.assertEqual(self.client.get("/api/shop/reports/export.csv?table=bogus").status_code, 400)
        pdf = self.client.get("/api/shop/reports/export.pdf?period=week")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF"))

    # ---- admin camera settings + evidence snapshots
    def test_camera_settings_validation_and_snapshot_safety(self):
        self.login("admin")
        got = self.client.get("/api/cameras/health/settings").json()
        self.assertIn("confirm_frames", got["settings"])
        ok = self.client.post("/api/cameras/health/settings", json={"values": {"frozen_seconds": 6, "enabled": True}})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["settings"]["frozen_seconds"], 6.0)
        for bad in ({"frozen_seconds": 0.1}, {"nope": 1}, {"confirm_frames": "x"}, {"enabled": "yes"}):
            self.assertEqual(self.client.post("/api/cameras/health/settings", json={"values": bad}).status_code, 400, bad)
        leaked = self.client.get("/api/cameras/health/snapshot/..%2Fauth.json")  # must never return the auth file
        self.assertNotIn("secret", leaked.text)
        self.assertEqual(self.client.get("/api/cameras/health/snapshot/bad%20name.jpg").status_code, 400)
        self.assertEqual(self.client.get("/api/cameras/health/snapshot/missing.jpg").status_code, 404)

    # ---- developer information
    def test_developer_settings_are_editable_and_validated(self):
        self.login("developer")
        r = self.client.post("/api/system-info/project", json={"values": {"developer_name": "A. Developer", "software_version": "0.9"}})
        self.assertEqual(r.status_code, 200)
        info = self.client.get("/api/system-info/overview").json()
        self.assertEqual(info["settings"]["developer_name"], "A. Developer")
        self.assertEqual(info["display"]["development_date"], "Not set")
        self.assertIn("Ultralytics (YOLO)", info["technologies"])
        self.assertEqual(self.client.post("/api/system-info/project", json={"values": {"admin_password": "x"}}).status_code, 400)
        self.assertEqual(self.client.post("/api/system-info/project", json={"values": {"developer_name": "x" * 700}}).status_code, 400)

    def test_model_information_comes_from_real_metadata(self):
        self.login("developer")
        info = self.client.get("/api/system-info/model").json()
        rows = {m["checkpoint_path"]: m for m in info["models"]}
        self.assertIn("models/yolov8n.pt", rows)
        yolov8 = rows["models/yolov8n.pt"]
        self.assertTrue(yolov8["is_active"])
        self.assertEqual(yolov8["class_count"], 80)
        self.assertTrue(yolov8["compatible"])
        self.assertIn(yolov8["source_type"], ("pretrained", "unknown"))
        if yolov8["source_type"] == "unknown":
            self.assertIn("does not record", yolov8["source_note"])
        for row in info["models"]:  # nothing invented: unknown fields say so
            self.assertIn("training_dataset", row)
            if row["source_type"] == "unknown":
                self.assertEqual(row["training_dataset"], "Not recorded")
        tuned = rows.get("outputs/yolotunev1/weights/best.pt")
        if tuned:
            self.assertEqual(tuned["source_type"], "project-trained")
            self.assertEqual(tuned["display_name"], "YOLO26n — yolotunev1")

    def test_evaluation_labels_unverified_results(self):
        self.login("developer")
        ev = self.client.get("/api/system-info/evaluation").json()
        project_rows = [r for r in ev["detection_results"] if r["split"].startswith("Project test")]
        self.assertTrue(project_rows)
        for r in project_rows:
            self.assertIn("not human-verified", r["trust"])
        self.assertFalse(ev["tracking_ground_truth"]["available"])
        self.assertIn("not computed from AI pseudo-labels", ev["tracking_ground_truth"]["note"])
        pipe = self.client.get("/api/system-info/pipeline").json()
        status = {s["stage"]: s["status"] for s in pipe["stages"]}
        self.assertEqual(status["Learned ReID model"], "not implemented")
        self.assertEqual(status["Live IP/RTSP cameras"], "planned")
        self.assertEqual(status["ByteTrack"], "implemented")


class VisitorHistoryTests(unittest.TestCase):
    def test_totals_week_rows_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = [datetime(2026, 12, 12, 10, 5)]
            h = VisitorHistory(Path(tmp) / "v.json", now=lambda: now[0])
            for _ in range(3):
                h.record_enter()
            h.record_exit()
            h.observe_inside(2)
            now[0] = datetime(2026, 12, 13, 11, 0)
            h.record_enter(); h.observe_inside(1)
            today = h.today()
            self.assertEqual((today["entered"], today["left"], today["hourly_entered"][11]), (1, 0, 1))
            week = h.summary("week")
            self.assertEqual(week["visitors"], 4)
            self.assertEqual(len(week["rows"]), 7)
            self.assertEqual(week["rows"][-1]["date"], "2026-12-13")
            self.assertEqual(week["busiest_day"], "2026-12-12")
            h.flush()
            again = VisitorHistory(Path(tmp) / "v.json", now=lambda: now[0])
            self.assertEqual(again.summary("month")["visitors"], 4)
            with self.assertRaises(ValueError):
                h.summary("year")


if __name__ == "__main__":
    unittest.main()
