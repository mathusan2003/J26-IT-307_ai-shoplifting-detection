"""Live tracking session for the Component 2 React dashboard."""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from .appearance import crop_histogram
from .behaviour_bridge import (
    DashboardBehaviour,
    SHOPLIFTING_ALERT_TYPES,
    build_pipeline_status,
    detect_webcam_people,
    empty_behaviour_state,
    format_member3_overlay_lines,
    webcam_person_detector_kwargs,
)
from .object_bridge import DashboardObjects, empty_object_state, log_m3_objects, member3_object_rows
from .detector import PersonDetector, resolve_weights
from .analytics_history import AnalyticsHistory, validate_threshold
from .model_registry import describe_checkpoint, validate_selection
from .live_eval import LiveTrackingDiagnostics
from .pipeline import DEFAULT_CONFIG, load_tracker_settings, make_tracker
from .scenario_catalog import SKIP_TOKENS, catalogue_videos, classify_video
from .tracking_outcomes import TrackingOutcomes, format_timestamp, is_shelf_zone
from .occupancy import OccupancyCounter
from .camera_health import CameraHealthMonitor, HealthEventStore, load_config as load_health_config
from .visitor_history import VisitorHistory
from .visualize import colour_for_id, draw_alerts, draw_occupancy_hud, draw_tracks, require_opencv
from .zone_analytics import ZoneAnalytics
from .zone_stability import LIVE_DEBOUNCE_FRAMES
from .video_previews import QUALITY_LABELS, VIEWING_NOTE, source_options, summary_for_listing

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZONES = ROOT / "configs" / "zones.json"
DATA_DIR = Path(os.environ.get("SHOP_DATA_DIR") or ROOT / "outputs" / "dashboard_data")  # runtime data: visitor totals, camera health
DEFAULT_MODEL = "models/yolov8n.pt"  # dashboard default (approved by the user, 2026-12-08)
DEFAULT_WEIGHTS = ROOT / DEFAULT_MODEL
WEBCAM_SOURCE_ID = "webcam"
WEBCAM_INDEX = 0


def discover_videos(root: Path = ROOT) -> list[Path]:
    folders = [root / "outputs", root / "data"]
    skip = SKIP_TOKENS
    found: list[Path] = []
    for folder in folders:
        if not folder.exists():
            continue
        found.extend(path for path in sorted(folder.glob("*.mp4")) if path.is_file())
        if folder.name == "data":
            found.extend(path for path in sorted(folder.rglob("*.mp4")) if path.is_file())
    unique: list[Path] = []
    seen: set[str] = set()
    for path in found:
        key = str(path.resolve())
        if key in seen or any(token in path.name.lower() for token in skip):
            continue
        seen.add(key)
        unique.append(path)
    preferred = [path for path in unique if "input" in path.name.lower()]
    rest = [path for path in unique if path not in preferred]
    return preferred + rest


def is_webcam_source(path: Path | str | None) -> bool:
    if path is None:
        return False
    name = str(path).replace("\\", "/").rstrip("/").split("/")[-1].strip().lower()
    return name in {WEBCAM_SOURCE_ID, "camera", "live", "live webcam"}


def preserve_track_ids(previous: Path | str | None, current: Path | str | None) -> bool:
    """Keep parked IDs across CCTV clips only — never mix a file with the laptop camera."""
    if previous is None or current is None or previous == current:
        return False
    if is_webcam_source(previous) or is_webcam_source(current):
        return False
    return True


def webcam_catalogue_row() -> dict[str, str]:
    return {
        "id": WEBCAM_SOURCE_ID,
        "file": WEBCAM_SOURCE_ID,
        "label": "Live webcam",
        "group": "live",
        "group_label": "Live camera",
        "description": "Laptop camera through the shared Member 2 live session",
        "camera": "Live webcam",
    }


def dashboard_sources(videos: list[Path] | None = None) -> list[dict[str, str]]:
    """Always offer the webcam, then any discovered MP4 clips."""
    return [webcam_catalogue_row(), *catalogue_videos(videos or [])]


def source_label(source: Path | str | None) -> str | None:
    if source is None:
        return None
    if is_webcam_source(source):
        return WEBCAM_SOURCE_ID
    if isinstance(source, Path):
        return source.name
    return str(source)


def _release_gpu_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - releasing memory is best effort
        pass


class LiveSession:
    def __init__(self) -> None:
        require_opencv()
        import cv2

        self.cv2 = cv2
        self._lock = threading.Lock()
        self.paused = True
        self.running = False
        self.source: Path | str | None = None
        self.source_error: str | None = None
        self.playback: dict[str, Any] = self._empty_playback()  # which file is decoded: original or preview
        self._clock_origin = time.perf_counter()
        self.weights = resolve_weights(DEFAULT_WEIGHTS)
        settings = load_tracker_settings(DEFAULT_CONFIG)
        self.fps_hint = float(settings.get("fps", 25))
        self._imgsz = 1080
        self.detector: PersonDetector | None = None
        self._warmed = False  # False until the first frame of a newly built detector has been processed
        self._detector_live_mode: bool | None = None
        self._detector_weights = self.weights
        self._detect_lock = threading.Lock()
        self.model_rel = DEFAULT_MODEL
        self.model_info = self._safe_model_info(DEFAULT_MODEL)
        self.model_status = "pending"
        self.model_error: str | None = None
        self.tracker = make_tracker(settings)
        self.analytics = ZoneAnalytics(DEFAULT_ZONES, debounce_frames=LIVE_DEBOUNCE_FRAMES)
        self.outcomes: TrackingOutcomes | None = None
        self.occupancy = OccupancyCounter()  # automatic camera-view occupancy (no entry/exit zones)
        self.visitors = VisitorHistory(DATA_DIR / "visitors.json")  # per-day totals for the shop-owner reports
        self.health_store = HealthEventStore(DATA_DIR / "camera_health")
        self.health_monitors: dict[str, CameraHealthMonitor] = {}
        self.jpeg: bytes = b""
        self.behaviour_jpeg: bytes = b""
        self.objects_jpeg: bytes = b""
        self._last_frame = None
        self.latency_ms = 0.0
        self.fps = 0.0
        self.detect_fps: float | None = None
        self.frame_index = 0
        self.selected_id: int | None = None
        self.events: deque[dict[str, Any]] = deque(maxlen=40)
        self.history = AnalyticsHistory()  # Phase 5: per-run analytics, cleared by _reset_runtime
        self.conf_threshold: float | None = None  # None = keep the detector's mode default
        self.history_error: str | None = None
        self.history_frame_offset = 0
        self.history_time_offset = 0.0
        self._thread: threading.Thread | None = None
        self._run_id = 0
        self.camera_id = 1
        self.diagnostics = LiveTrackingDiagnostics()
        self.alerts: list[str] = []
        self.switch_frames = 0
        self.behaviour = DashboardBehaviour()
        self.objects = DashboardObjects()
        self._last_objects: dict[str, Any] = empty_object_state()
        self._last_state: dict[str, Any] = self._empty_state()
        videos = discover_videos()
        if videos:
            self.open_source(videos[0])
            self.paused = True
        else:
            self.open_source(WEBCAM_SOURCE_ID)
            self.paused = False

    def _empty_state(self) -> dict[str, Any]:
        return {
            "camera": "Camera 01 - Aisle 3",
            "source": None,
            "source_error": None,
            "weights": str(self.weights),
            "paused": True,
            "algorithm": "BYTETRACK_ACTIVE",
            "fps": 0.0,
            "latency_ms": 0.0,
            "frame_id": 0,
            "timestamp": "00:00:00.000",
            "summary": {
                "people_now": 0,
                "total_tracked": 0,
                "active": 0,
                "completed": 0,
                "lost": 0,
            },
            "occupancy": OccupancyCounter(camera_id=self.camera_id).snapshot(),
            "occupancy_by_zone": {},
            "tracks": [],
            "events": [],
            "selected": None,
            "status": "paused",
            "alerts": [],
            "scenario": None,
            "tracking_diagnostics": self.diagnostics.snapshot(),
            "value": {
                "people_now": 0,
                "persistent_ids": [],
                "trajectory_points": 0,
                "occlusion_held": 0,
                "zone_crossings_now": 0,
                "shelf_visits_now": 0,
                "entries_now": 0,
                "exits_now": 0,
                "fps": 0.0,
            },
            "behaviour": empty_behaviour_state(),
            "objects": empty_object_state(),
            "pipeline": self._pipeline_status(0, empty_behaviour_state()),
        }

    def list_sources(self) -> list[dict[str, str]]:
        videos = discover_videos()
        by_name = {path.name: path for path in videos}
        rows = dashboard_sources(videos)
        for row in rows:
            path = by_name.get(row.get("file", ""))
            if path is not None:
                row["quality_options"] = summary_for_listing(path)
        return rows

    @staticmethod
    def _empty_playback() -> dict[str, Any]:
        return {
            "quality": None, "label": None, "file": None, "resolution": "", "size_bytes": None,
            "fps": None, "authoritative": True, "note": "", "path": None,
        }

    def _resolve_playback(self, source: Path | str, quality: str | None) -> dict[str, Any]:
        """Choose the decoded file. Default is 480p when a valid preview exists, else the original.

        Raises ValueError when a preview is requested but no valid preview exists, so the viewer
        sees the reason instead of a silent fallback.
        """
        if is_webcam_source(source):
            return {**self._empty_playback(), "quality": "live", "label": "Live webcam", "authoritative": True}
        path = Path(source)
        wanted = (quality or "").strip().lower() or None
        options = source_options(path)
        if wanted is None:
            wanted = "480p" if "480p" in options else "original"
        if wanted not in options:
            raise ValueError(
                f"No {QUALITY_LABELS.get(wanted, wanted)} preview exists for {path.name}. Choose Original quality."
            )
        info = options[wanted]
        return {
            "quality": wanted,
            "label": QUALITY_LABELS[wanted],
            "file": path.name if wanted == "original" else Path(info["path"]).name,
            "resolution": info.get("resolution") or "",
            "size_bytes": info.get("size_bytes"),
            "fps": info.get("fps"),
            # Only the original is authoritative for model evaluation. Previews are for viewing.
            "authoritative": wanted == "original",
            "note": "" if wanted == "original" else VIEWING_NOTE,
            "path": str(info["path"]),
        }

    def _playback_path(self) -> Path | str | None:
        if self._is_webcam():
            return None
        return self.playback.get("path") or self.source

    def resolve_video(self, path: Path | str) -> Path:
        raw = Path(path)
        if raw.is_file():
            return raw
        for candidate in discover_videos():
            if candidate.name == str(path) or str(candidate) == str(path):
                return candidate
        raise FileNotFoundError(f"Video not found: {path}")

    def resolve_source(self, path: Path | str) -> Path | str:
        if is_webcam_source(path):
            return WEBCAM_SOURCE_ID
        return self.resolve_video(path)

    def _is_webcam(self) -> bool:
        return is_webcam_source(self.source)

    def _source_name(self) -> str | None:
        return source_label(self.source)

    def _camera_label(self) -> str:
        if self._is_webcam():
            return "Live webcam"
        if isinstance(self.source, Path):
            return classify_video(self.source)[1]
        return "Camera"

    def health_monitor(self) -> CameraHealthMonitor | None:
        """Camera-health monitor for the camera currently being processed (None when no source)."""
        name = self._source_name()
        if not name:
            return None
        monitor = self.health_monitors.get(name)
        if monitor is None:
            monitor = CameraHealthMonitor(name, self._camera_label(), load_health_config(DATA_DIR / "camera_health_settings.json"),
                                          store=self.health_store)
            self.health_monitors[name] = monitor
        return monitor

    def camera_health_status(self) -> dict[str, Any]:
        monitor = self.health_monitor()
        if monitor is None:
            return {"camera_id": None, "status": "idle", "message": "No camera selected", "active_events": []}
        status = monitor.status()
        if self.paused or self.source is None:
            status = dict(status, monitoring=False)
        else:
            status = dict(status, monitoring=True)
        return status

    def apply_health_settings(self) -> None:
        """Reload saved thresholds into the running monitors (after an admin changed them)."""
        cfg = load_health_config(DATA_DIR / "camera_health_settings.json")
        for monitor in self.health_monitors.values():
            monitor.config = cfg

    def _observe_health(self, frame: Any) -> None:
        try:  # camera health must never stop tracking
            monitor = self.health_monitor()
            if monitor is not None:
                monitor.observe_frame(frame)
        except Exception as exc:  # noqa: BLE001
            self.history_error = self.history_error or f"camera health: {type(exc).__name__}: {exc}"

    def _open_capture(self):
        if self._is_webcam():
            return self._open_webcam()
        return self.cv2.VideoCapture(str(self._playback_path()))

    def _open_webcam(self):
        """Open the first camera that actually returns a frame. Do not force 1280x720."""
        attempts: list[tuple[int, int | None]] = []
        if hasattr(self.cv2, "CAP_DSHOW"):
            attempts.extend(((0, self.cv2.CAP_DSHOW), (1, self.cv2.CAP_DSHOW)))
        attempts.extend(((0, None), (1, None)))
        for index, backend in attempts:
            capture = self.cv2.VideoCapture(index) if backend is None else self.cv2.VideoCapture(index, backend)
            if not capture.isOpened():
                capture.release()
                continue
            capture.set(self.cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = False, None
            for _ in range(8):
                ok, frame = capture.read()
                if ok and frame is not None and getattr(frame, "size", 0) > 0:
                    return capture
                time.sleep(0.04)
            capture.release()
            time.sleep(0.15)
        return self.cv2.VideoCapture()

    def open_source(self, path: Path | str, quality: str | None = None) -> None:
        source = self.resolve_source(path)
        playback = self._resolve_playback(source, quality)  # raises ValueError before any state changes
        with self._lock:
            keep_ids = preserve_track_ids(self.source, source)
            parked, next_id = [], 1
            if keep_ids:
                parked = list(self.tracker._parked)
                next_id = self.tracker._next_id
                self.camera_id += 1
            self.source = source
            self.playback = playback
            self.source_error = None
            if self._detector_live_mode is not None and self._detector_live_mode != self._is_webcam():
                self.detector = None
            self._reset_runtime()
            if keep_ids:
                self.tracker._parked = parked
                self.tracker._next_id = next_id
                self.tracker.camera_id = self.camera_id
                self.switch_frames = 40
                self.alerts = ["[Camera Switch]"]
            else:
                self.alerts = []
                self.switch_frames = 0
            self._grab_preview()
        self._ensure_thread()

    def _paint_status_frame(self, message: str) -> None:
        import numpy as np

        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        canvas[:] = (24, 22, 18)
        lines = [message[i:i + 52] for i in range(0, len(message), 52)] or [message]
        y = 340
        for line in lines[:6]:
            self.cv2.putText(canvas, line, (48, y), self.cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)
            y += 36
        ok_jpg, encoded = self.cv2.imencode(".jpg", canvas, [int(self.cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok_jpg:
            jpeg = encoded.tobytes()
            self.jpeg = jpeg
            self.behaviour_jpeg = jpeg
            self.objects_jpeg = jpeg
            self._last_frame = canvas

    def _webcam_fallback_clip(self) -> Path | None:
        videos = discover_videos()
        return videos[0] if videos else None

    def _note_webcam_unavailable(self) -> None:
        self.source_error = (
            "No laptop camera is available. Turn the camera on in Windows Settings "
            "(Privacy > Camera > desktop apps) or pick a video clip from the list."
        )
        self._paint_status_frame(self.source_error)
        empty = self._empty_state()
        empty["source"] = WEBCAM_SOURCE_ID
        empty["source_error"] = self.source_error
        empty["camera"] = "Live webcam"
        empty["status"] = "paused"
        empty["scenario"] = {
            "group": "live",
            "description": "Laptop camera through the shared Member 2 live session",
        }
        self._last_state = empty
        self.paused = True

    def _grab_preview(self) -> None:
        if self.source is None:
            return
        if self._is_webcam():
            # Do not open-then-release the device here: Windows DirectShow keeps an exclusive lock
            # and the live loop would then fail. The loop thread owns the camera.
            self._paint_status_frame("Opening laptop camera…")
            return
        capture = self._open_capture()
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            return
        self.source_error = None
        self._last_frame = frame
        height, width = frame.shape[:2]
        self.tracker.set_frame_size(width, height)
        self.occupancy.set_frame_size(width, height)
        self.analytics.configure_frame_size(width, height)
        self.behaviour.set_zones(self.analytics.zones)
        canvas = frame
        prompt = "Live webcam — press Resume Tracking" if self._is_webcam() else "Press Resume Tracking"
        self.cv2.putText(canvas, prompt, (16, 70), self.cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 180, 255), 2)
        ok_jpg, encoded = self.cv2.imencode(".jpg", canvas, [int(self.cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok_jpg:
            jpeg = encoded.tobytes()
            self.jpeg = jpeg
            self.behaviour_jpeg = jpeg
            self.objects_jpeg = jpeg

    def _reset_runtime(self) -> None:
        settings = load_tracker_settings(DEFAULT_CONFIG)
        self.tracker = make_tracker(settings)
        self.analytics = ZoneAnalytics(DEFAULT_ZONES, debounce_frames=LIVE_DEBOUNCE_FRAMES)
        self.outcomes = TrackingOutcomes(fps=self.fps_hint, max_missed_frames=self.tracker.max_missed_frames,
                                         analytics=self.analytics)
        self.occupancy.reset(camera_id=self.camera_id)
        self.health_monitors.clear()  # a new source/session learns its own normal view
        self.frame_index = 0
        self.events.clear()
        self.history = AnalyticsHistory()
        self.history_error = None
        self.history_frame_offset = 0
        self.history_time_offset = 0.0
        self.selected_id = None
        self._run_id += 1
        self.detect_fps = None
        self._clock_origin = time.perf_counter()
        self.behaviour.reset()
        self.diagnostics = LiveTrackingDiagnostics()
        self._last_state = self._empty_state()
        self._last_state["source"] = self._source_name()
        self._last_state["source_error"] = self.source_error
        self._last_state["weights"] = str(self.weights)
        self.tracker.camera_id = self.camera_id

    def _ensure_detector(self) -> PersonDetector:
        live_mode = self._is_webcam()
        if self.detector is not None and self._detector_live_mode == live_mode:
            return self.detector
        if live_mode:
            coco = ROOT / "models" / "yolov8n.pt"
            weights = coco if coco.is_file() else self.weights
            self.detector = PersonDetector(weights, **webcam_person_detector_kwargs())
            self._detector_weights = weights
        else:
            self.detector = PersonDetector(
                self.weights, confidence=0.20, imgsz=self._imgsz, max_det=300, nms_iou=0.60,
            )
            self._detector_weights = self.weights
        self._detector_live_mode = live_mode
        self._warmed = False  # a new detector needs its first frame (CUDA/model warm-up) before 'playing'
        self.model_status = "ready"
        return self.detector

    def _detect_people(self, frame: Any) -> list[dict[str, Any]]:
        detector = self._ensure_detector()
        if self.conf_threshold is not None:
            detector.confidence = self.conf_threshold  # read by the detector on each call; no reload
        if self._is_webcam():
            return detect_webcam_people(detector, frame)
        return list(detector.detect(frame) or [])

    def _ensure_thread(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def control(
        self,
        action: str,
        source: str | None = None,
        person_id: int | None = None,
        quality: str | None = None,
    ) -> dict[str, Any]:
        if action == "quality":
            # Re-open the current clip at another quality. Track IDs restart (same source), so the
            # run's analytics are reset by _reset_runtime, as they are for any reopen.
            if self.source is None:
                raise ValueError("No video is open to change quality for.")
            was_paused = self.paused
            self.open_source(self.source, quality)
            self.paused = was_paused
        elif action == "pause":
            self.paused = True
        elif action == "resume":
            self.paused = False
            self._stamp_jpeg("Loading person detector… first start can take a minute on CPU")
            self._ensure_thread()
        elif action == "reset":
            with self._lock:
                self._reset_runtime()
            self.paused = False
            self._ensure_thread()
        elif action == "open" and source:
            self.open_source(source, quality)
            self.paused = False
        elif action == "select":
            self.selected_id = person_id
        return self.snapshot()

    def _safe_model_info(self, rel_path: str) -> dict[str, Any]:
        try:
            return describe_checkpoint(rel_path, ROOT)
        except Exception:  # noqa: BLE001 - shown to the viewer as unavailable
            return {}

    def _model_payload(self) -> dict[str, Any]:
        info = self.model_info or {}
        return {
            "path": self.model_rel,
            "file": info.get("file") or Path(self.model_rel).name,
            "size_mb": info.get("size_mb"),
            "architecture": info.get("architecture"),
            "task": info.get("task"),
            "class_count": info.get("class_count"),
            "class_names": info.get("class_names") or {},
            "person_class_id": info.get("person_class_id"),
            "compatible": bool(info.get("compatible")),
            "reason": info.get("reason") or "",
            "status": self.model_status,
            "error": self.model_error,
            "webcam_note": "Live webcam always uses models/yolov8n.pt (fixed COCO detector).",
        }

    def set_model(self, rel_path: str, architecture: str | None = None) -> dict[str, Any]:
        """Switch the CCTV person detector. Incompatible checkpoints, and checkpoints whose identified
        architecture contradicts the selected architecture, are rejected before any state changes."""
        info = validate_selection(rel_path, ROOT, architecture)  # raises ModelRejected
        with self._lock:
            was_running = (not self.paused) and self.source is not None
            self.paused = True
            self.model_status = "loading"
            self.model_error = None
        with self._detect_lock:  # waits for any in-flight inference
            with self._lock:
                self.detector = None
                self._detector_live_mode = None
                self.weights = Path(info["abs_path"])
                self._detector_weights = self.weights
                self.model_rel = info["path"]
                self.model_info = info
                self._reset_runtime()  # new tracker; clears tracks, detections, events, diagnostics
            _release_gpu_memory()
        with self._lock:
            self.paused = not was_running
            self.model_status = "loading" if was_running else "pending"
        if was_running:
            self._ensure_thread()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            payload = dict(self._last_state)
            payload["paused"] = self.paused
            payload["events"] = list(self.events)
            payload["source"] = self._source_name()
            payload["source_error"] = self.source_error
            payload["playback"] = dict(self.playback)
            payload["tracking_diagnostics"] = self.diagnostics.snapshot()
            payload["alerts"] = list(self.alerts)
            if self._is_webcam():
                payload["camera"] = "Live webcam"
                payload["scenario"] = {
                    "group": "live",
                    "description": "Laptop camera through the shared Member 2 live session",
                }
            if self.source is None:
                payload["status"] = "idle"
            elif self.detector is None and self.source_error:
                # The detector could not start (for example a refused checkpoint). This is a
                # failure, not a slow load, so the UI must show the error instead of 'loading'.
                payload["status"] = "failed"
            elif self.paused:
                payload["status"] = "paused"
            elif self.detector is None:
                payload["status"] = "loading"
            elif not self._warmed:
                # Detector exists but no frame has been processed yet: first CUDA/model warm-up.
                payload["status"] = "warming_up"
            else:
                payload["status"] = "playing"
            payload["objects"] = dict(self._last_objects)
            payload["camera_health"] = self.camera_health_status()
            payload["model"] = self._model_payload()
            payload["pipeline"] = self._pipeline_status(
                int((payload.get("summary") or {}).get("active") or 0),
                payload.get("behaviour") or empty_behaviour_state(),
            )
            return payload

    def analytics_snapshot(self) -> dict[str, Any]:
        """Backend-recorded analytics for this run. Read-only copy."""
        with self._lock:
            data = self.history.summary(self.conf_threshold)
            data["events"] = list(self.events)
            data["source"] = self._source_name()
            data["model"] = self.model_rel
            data["model_status"] = self.model_status
            if self.source is None:
                data["status"] = "idle"
            elif self.paused:
                data["status"] = "paused"
            elif self.detector is None:
                data["status"] = "loading"
            else:
                data["status"] = "playing"
            data["frame_index"] = self.frame_index
            data["history_error"] = self.history_error
        data["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return data

    def set_confidence_threshold(self, value: Any) -> dict[str, Any]:
        """Set the detector confidence threshold. Raises ValueError for out-of-range input."""
        number = validate_threshold(value)
        with self._lock:
            self.conf_threshold = number
            stamp = format_timestamp(self.frame_index / max(self.fps_hint, 1e-6))
            self.events.appendleft({"time": stamp, "text": f"Detector threshold set to {number:.2f}"})
        return {"threshold": number}

    def mjpeg_bytes(self) -> bytes:
        with self._lock:
            return self.jpeg

    def mjpeg_behaviour_bytes(self) -> bytes:
        with self._lock:
            return self.behaviour_jpeg or self.jpeg

    def mjpeg_objects_bytes(self) -> bytes:
        with self._lock:
            return self.objects_jpeg or self.jpeg

    def _stamp_jpeg(self, text: str) -> None:
        frame = self._last_frame
        if frame is None:
            return
        canvas = frame.copy()
        self.cv2.putText(canvas, text[:64], (16, 70), self.cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 180, 255), 2)
        ok_jpg, encoded = self.cv2.imencode(".jpg", canvas, [int(self.cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok_jpg:
            jpeg = encoded.tobytes()
            with self._lock:
                self.jpeg = jpeg
                self.behaviour_jpeg = jpeg
                self.objects_jpeg = jpeg

    def _loop(self) -> None:
        capture = None
        trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=48))
        opened_for = -1
        while self.running:
            if self.source is None:
                time.sleep(0.05)
                continue
            if capture is None or opened_for != self._run_id:
                if capture is not None:
                    capture.release()
                loop_run = self._run_id
                capture = self._open_capture()
                opened_for = loop_run
                trails = defaultdict(lambda: deque(maxlen=48))
                if not capture.isOpened():
                    fallback = None
                    if self._is_webcam():
                        with self._lock:
                            if loop_run == self._run_id:
                                fallback = self._webcam_fallback_clip()
                                if fallback is None:
                                    self._note_webcam_unavailable()
                    else:
                        time.sleep(0.5)
                    capture = None
                    if fallback is not None:
                        self.open_source(fallback)
                        self.paused = False
                    continue
                self.source_error = None
                native_fps = capture.get(self.cv2.CAP_PROP_FPS) or 0.0
                if native_fps < 1 or (self._is_webcam() and native_fps > 60):
                    native_fps = self.fps_hint
                self.fps_hint = max(8.0, float(native_fps))
                width = int(capture.get(self.cv2.CAP_PROP_FRAME_WIDTH) or 1280)
                height = int(capture.get(self.cv2.CAP_PROP_FRAME_HEIGHT) or 720)
                self.tracker.set_frame_size(width, height)
                self.occupancy.set_frame_size(width, height)
                self.analytics.configure_frame_size(width, height)
                self.behaviour.set_zones(self.analytics.zones)
                if self.outcomes is None:
                    self.outcomes = TrackingOutcomes(
                        fps=self.fps_hint,
                        max_missed_frames=self.tracker.max_missed_frames,
                        analytics=self.analytics,
                    )
            if self.paused:
                if self._is_webcam() and capture is not None and capture.isOpened():
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        self._last_frame = frame
                        canvas = frame
                        self.cv2.putText(
                            canvas,
                            "Live webcam — press Resume Tracking",
                            (16, 70),
                            self.cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (40, 180, 255),
                            2,
                        )
                        ok_jpg, encoded = self.cv2.imencode(".jpg", canvas, [int(self.cv2.IMWRITE_JPEG_QUALITY), 70])
                        if ok_jpg:
                            jpeg = encoded.tobytes()
                            with self._lock:
                                self.jpeg = jpeg
                                self.behaviour_jpeg = jpeg
                                self.objects_jpeg = jpeg
                                self.source_error = None
                time.sleep(0.04)
                continue
            loop_run = self._run_id
            try:
                if self.detector is None:
                    self._stamp_jpeg("Loading person detector… first start can take a minute on CPU")
                started = time.perf_counter()
                ok, frame = capture.read()
                if not ok:
                    if self._is_webcam():
                        monitor = self.health_monitor()
                        if monitor is not None:
                            monitor.observe_read_failure()
                        time.sleep(0.05)
                        continue
                    capture.release()
                    capture = self._open_capture()
                    # Keep analytics time running across a clip loop (frame_index restarts at 0).
                    self.history_frame_offset += self.frame_index
                    self.history_time_offset += self.frame_index / max(self.fps_hint, 1e-6)
                    self.frame_index = 0
                    self._clock_origin = time.perf_counter()
                    self.behaviour.reset(self.analytics.zones)
                    self.occupancy.reset()  # the clip restarts, so people are counted afresh
                    monitor = self.health_monitor()
                    if monitor is not None:
                        monitor.reset_baseline()  # a looped clip jumps back to its first frame
                    continue
                self._last_frame = frame
                self._observe_health(frame)
                raw = frame.copy()
                detect_started = time.perf_counter()
                with self._detect_lock:  # a model switch waits here, so two detectors never run together
                    detections = self._detect_people(frame)
                detect_ms = (time.perf_counter() - detect_started) * 1000
                instant_detect_fps = 1000.0 / max(detect_ms, 1.0)
                for det in detections:
                    det["appearance"] = crop_histogram(frame, det["bbox"])
                self.tracker.update(detections)
                records = self.tracker.status_records()
                frame_record = self.outcomes.observe(self.frame_index, records) if self.outcomes else None
                occupancy_time = (
                    time.perf_counter() - self._clock_origin
                    if self._is_webcam()
                    else self.frame_index / max(self.fps_hint, 1e-6)
                )
                occupancy_events = self.occupancy.update(occupancy_time, records, self.tracker.handover_ids)
                self._push_occupancy_events(occupancy_events, frame_record, occupancy_time)
                occupancy = self.occupancy.snapshot()
                canvas = draw_tracks(frame, records, trails, 48, {})
                canvas = self._draw_untracked_detections(canvas, detections, records)
                timestamp = frame_record["timestamp"] if frame_record else format_timestamp(self.frame_index / self.fps_hint)
                canvas = draw_occupancy_hud(canvas, occupancy, timestamp)
                alerts = []
                if self.tracker.restored_ids:
                    alerts.append("[Re-ID Restored]")
                if self.tracker.handover_ids:
                    alerts.append("[Cross-Cam ID Preserved]")
                elif self.switch_frames > 0:
                    alerts.append("[Camera Switch]")
                    self.switch_frames -= 1
                self.alerts = alerts
                canvas = draw_alerts(canvas, alerts)
                self.cv2.putText(canvas, "BYTETRACK_ACTIVE", (16, 70), self.cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 180, 255), 2)
                fps_text = f"FPS: {self.fps:.1f}"
                self.cv2.putText(canvas, fps_text, (16, 100), self.cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 180, 255), 2)
                matched = sum(1 for track in records if track["status"] == "active")
                lost_n = sum(1 for track in records if track["status"] == "temporarily_lost")
                mean_association_ciou = (
                    sum(self.tracker.match_ious) / len(self.tracker.match_ious)
                    if self.tracker.match_ious
                    else 0.0
                )
                self.diagnostics.observe(
                    detections=len(detections),
                    matched=matched,
                    lost=lost_n,
                    new_ids=len(self.tracker.new_ids),
                    restores=len(self.tracker.restored_ids),
                    handovers=len(self.tracker.handover_ids),
                    mean_association_ciou=mean_association_ciou,
                )
                elapsed_s = (
                    time.perf_counter() - self._clock_origin
                    if self._is_webcam()
                    else self.frame_index / max(self.fps_hint, 1e-6)
                )
                object_state, object_canvas = self.objects.update(
                    raw, self.frame_index, elapsed_s, self._source_name()
                )
                ok_jpg, encoded = self.cv2.imencode(".jpg", canvas, [int(self.cv2.IMWRITE_JPEG_QUALITY), 62])
                elapsed_ms = (time.perf_counter() - started) * 1000
                instant_fps = 1000.0 / max(elapsed_ms, 1.0)
                with self._lock:
                    if loop_run != self._run_id:
                        continue
                    if ok_jpg:
                        self.jpeg = encoded.tobytes()
                    self.latency_ms = elapsed_ms
                    self.fps = (0.85 * self.fps + 0.15 * instant_fps) if self.fps else instant_fps
                    self.detect_fps = (
                        (0.85 * self.detect_fps + 0.15 * instant_detect_fps)
                        if self.detect_fps
                        else instant_detect_fps
                    )
                    people_rows = frame_record["people"] if frame_record else []
                    try:  # analytics must never stop tracking; a fault is reported instead
                        self.history.observe(
                            self.history_frame_offset + self.frame_index,
                            self.history_time_offset + elapsed_s,
                            detections,
                            records,
                            frame_record["occupancy"]["by_zone"] if frame_record else None,
                            {int(row["person_id"]): row.get("zone") for row in frame_record["people"]}
                            if frame_record else None,
                            occupancy_counts=occupancy,
                        )
                    except Exception as exc:
                        self.history_error = f"{type(exc).__name__}: {exc}"
                    height, width = raw.shape[:2]
                    object_rows = member3_object_rows(object_state)
                    behaviour_state = self.behaviour.update(
                        self.frame_index,
                        records,
                        people_rows,
                        elapsed_s,
                        detections=object_rows,
                        frame_size=(width, height),
                    )
                    self._stamp_alert_crops(raw, records, behaviour_state)
                    if self.frame_index % 15 == 0:
                        raw_dets = object_state.get("detections") or []
                        sample = raw_dets[0] if raw_dets else {}
                        log_m3_objects(
                            "live_session",
                            frame=self.frame_index,
                            detector_ok=not object_state.get("error"),
                            raw=len(raw_dets),
                            passed="None" if object_rows is None else len(object_rows),
                            sample_keys=sorted(sample.keys()) if isinstance(sample, dict) else type(sample).__name__,
                            sample_classes=[
                                item.get("class_name") or item.get("class")
                                for item in raw_dets[:8]
                                if isinstance(item, dict)
                            ],
                            error=object_state.get("error"),
                        )
                        debug = behaviour_state.get("object_debug") or {}
                        log_m3_objects(
                            "member3_adapter",
                            input=behaviour_state.get("object_input"),
                            raw=debug.get("raw"),
                            non_person=debug.get("non_person"),
                            dropped_person=debug.get("dropped_person"),
                            dropped_invalid=debug.get("dropped_invalid"),
                            classes=debug.get("classes"),
                            sample=debug.get("sample"),
                        )
                        log_m3_objects(
                            "behaviour_api",
                            object_evidence=behaviour_state.get("object_evidence"),
                            object_detections=len(behaviour_state.get("object_detections") or []),
                            people=len(behaviour_state.get("people") or []),
                            item_alerts=len(behaviour_state.get("item_alerts") or []),
                        )
                    overlay = self._draw_member3_live_overlay(
                        raw,
                        records,
                        trails,
                        behaviour_state,
                        len(detections),
                        instant_detect_fps,
                        instant_fps,
                    )
                    ok_overlay, overlay_encoded = self.cv2.imencode(
                        ".jpg", overlay, [int(self.cv2.IMWRITE_JPEG_QUALITY), 62]
                    )
                    if ok_overlay:
                        self.behaviour_jpeg = overlay_encoded.tobytes()
                    elif ok_jpg:
                        self.behaviour_jpeg = encoded.tobytes()
                    if object_canvas is not None:
                        ok_obj, obj_encoded = self.cv2.imencode(
                            ".jpg", object_canvas, [int(self.cv2.IMWRITE_JPEG_QUALITY), 62]
                        )
                        if ok_obj:
                            self.objects_jpeg = obj_encoded.tobytes()
                    elif ok_jpg:
                        self.objects_jpeg = encoded.tobytes()
                    self._last_objects = object_state
                    self.frame_index += 1
                    self._warmed = True
                    self._push_events(frame_record)
                    self._last_state = self._build_state(
                        frame_record, records, canvas, trails, len(detections), behaviour_state,
                    )
                    self.source_error = None
            except Exception as exc:  # noqa: BLE001 - keep the MJPEG loop alive
                self.source_error = f"Live pipeline error: {exc}"
                if self.detector is None:
                    # The detector cannot start. Pause instead of re-reading the checkpoint every
                    # 0.5 s; pressing Resume retries after the cause is fixed.
                    self.paused = True
                time.sleep(0.5)
                continue
            # Yield a little so the UI stays responsive on CPU.
            time.sleep(0.001)

    def _push_events(self, frame_record: dict[str, Any] | None) -> None:
        if not frame_record or not self.outcomes:
            return
        stamp = frame_record["timestamp"]
        for person in frame_record["people"]:
            if person["status"] != "active":
                continue
            pid = person["person_id"]
            history = self.outcomes.people.get(pid, {})
            transitions = history.get("zone_transitions") or []
            if transitions and transitions[-1]["frame_id"] == frame_record["frame_id"]:
                last = transitions[-1]
                if is_shelf_zone(last.get("to")):
                    self.events.appendleft({"time": stamp, "text": f"ID {pid} shelf visit"})
                else:
                    origin = "shelf area" if is_shelf_zone(last.get("from")) else (last.get("from") or "aisle")
                    dest = last.get("to") or "aisle"
                    self.events.appendleft({
                        "time": stamp,
                        "text": f"ID {pid} moved {origin} → {dest}",
                    })

    def _push_occupancy_events(self, occupancy_events: list[dict[str, Any]], frame_record: dict[str, Any] | None,
                               time_s: float) -> None:
        """Camera-view entries and exits from the occupancy counter (the old zone events are gone)."""
        stamp = frame_record["timestamp"] if frame_record else format_timestamp(self.frame_index / self.fps_hint)
        for event in occupancy_events:
            pid = event["track_id"]
            if event["type"] == "enter":
                self.events.appendleft({"time": stamp, "text": f"ID {pid} entered camera view"})
                self.visitors.record_enter()
            elif event["type"] == "exit":
                self.events.appendleft({"time": stamp, "text": f"ID {pid} left camera view"})
                self.visitors.record_exit()
        self.visitors.observe_inside(self.occupancy.entered - self.occupancy.left)

    def _draw_untracked_detections(self, frame: Any, detections: list[dict[str, Any]], records: list[dict[str, Any]]) -> Any:
        from .utils import iou as box_iou

        tracked = [row for row in records if row.get("status") == "active"]
        for det in detections:
            bbox = det["bbox"]
            if any(box_iou(tuple(bbox), tuple(row["bbox"])) >= 0.3 for row in tracked):
                continue
            x1, y1, x2, y2 = [int(value) for value in bbox]
            self.cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 2)
            self.cv2.putText(frame, "person", (x1, max(18, y1 - 6)), self.cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 2)
        return frame

    def _draw_member3_live_overlay(
        self,
        frame: Any,
        records: list[dict[str, Any]],
        trails: dict[int, deque[tuple[int, int]]],
        behaviour_state: dict[str, Any],
        kept_count: int,
        detect_fps: float,
        pipeline_fps: float,
    ) -> Any:
        """Same live view as member3_live_demo.py, on the shared session frame."""
        shown = frame.copy()
        labels: dict[int, str] = {}
        active = [row for row in records if row.get("status") == "active"]
        for track in active:
            zone = track.get("zone")
            if zone:
                labels[int(track["person_id"])] = str(zone)
        overlay_trails = {pid: deque(points, maxlen=48) for pid, points in trails.items()}
        object_rows = [
            item for item in (behaviour_state.get("object_detections") or []) if isinstance(item, dict)
        ]
        for item in object_rows:
            box = item.get("bbox") or []
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            x1, y1, x2, y2 = [int(value) for value in box]
            self.cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 165, 255), 2)
            label = str(item.get("class") or "object")
            self.cv2.putText(
                shown,
                label,
                (x1, max(18, y1 - 6)),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
                self.cv2.LINE_AA,
            )
        draw_tracks(shown, records, overlay_trails, 48, labels)
        people = {
            int(row["person_id"]): row
            for row in (behaviour_state.get("people") or [])
            if isinstance(row, dict) and "person_id" in row
        }
        for track in active:
            person_id = int(track["person_id"])
            x1, y1, x2, y2 = [int(value) for value in track["bbox"]]
            person = people.get(person_id, {})
            y = min(shown.shape[0] - 8, y2 + 18)
            for line in format_member3_overlay_lines(person, zone=track.get("zone") or person.get("zone")):
                self.cv2.putText(shown, line, (x1, y), self.cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, self.cv2.LINE_AA)
                self.cv2.putText(shown, line, (x1, y), self.cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, self.cv2.LINE_AA)
                y += 18
        self.cv2.putText(
            shown,
            (
                f"f={self.frame_index} keep={kept_count} tracks={len(active)} "
                f"obj={len(object_rows)} {behaviour_state.get('object_input') or 'empty'} "
                f"det={detect_fps:.1f} pipe={pipeline_fps:.1f}"
            ),
            (10, 28),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            self.cv2.LINE_AA,
        )
        self.cv2.putText(
            shown,
            "Member 3 history scores, not shoplifting proof",
            (10, 52),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2,
            self.cv2.LINE_AA,
        )
        return shown

    def _build_state(
        self,
        frame_record: dict[str, Any] | None,
        records: list[dict[str, Any]],
        canvas: Any,
        trails: dict[int, deque[tuple[int, int]]],
        detections_now: int = 0,
        behaviour_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        people = [row for row in (frame_record["people"] if frame_record else []) if row["status"] != "terminated"]
        active = [row for row in people if row["status"] == "active"]
        lost = [row for row in people if row["status"] == "temporarily_lost"]
        stamp = frame_record["timestamp"] if frame_record else format_timestamp(self.frame_index / self.fps_hint)
        moment_events = [event for event in self.events if event.get("time") == stamp]
        occupancy = self.occupancy.snapshot()
        by_zone = frame_record["occupancy"]["by_zone"] if frame_record else {}
        tracks = []
        for row in people:
            pid = int(row["person_id"])
            stored = self.outcomes.people.get(pid, {}) if self.outcomes else {}
            colour = colour_for_id(pid)
            tracks.append({
                "id": pid,
                "status": row["status"],
                "zone": row.get("zone") or "Inside Store",
                "confidence": next((track["confidence"] for track in records if track["person_id"] == pid), 0.0),
                "bbox": row["bbox"],
                "center": row["center"],
                "time_in_store": stored.get("duration_seconds", 0.0),
                "first_seen": stored.get("first_timestamp"),
                "last_seen": stored.get("last_timestamp"),
                "trail": list(trails.get(pid, [])),
                "color": f"rgb({colour[2]}, {colour[1]}, {colour[0]})",
                "shelf_visit": is_shelf_zone(row.get("zone")),
                "persistent_id": pid,
            })
        selected = None
        target = self.selected_id or (active[0]["person_id"] if active else None)
        if target is not None:
            selected = next((track for track in tracks if track["id"] == target), None)
            if selected is not None:
                crop = self._crop(canvas, selected["bbox"])
                selected = dict(selected)
                selected["crop_jpeg"] = crop
        if self._is_webcam():
            group, camera, description = (
                "live",
                "Live webcam",
                "Laptop camera through the shared Member 2 live session",
            )
        else:
            group, camera, description = classify_video(self.source) if isinstance(self.source, Path) else ("other", "Camera", "")
        return {
            "camera": camera,
            "scenario": {"group": group, "description": description},
            "alerts": list(self.alerts),
            "tracking_diagnostics": self.diagnostics.snapshot(),
            "source": self._source_name(),
            "source_error": self.source_error,
            "weights": str(self._detector_weights or self.weights),
            "paused": self.paused,
            "algorithm": "BYTETRACK_ACTIVE",
            "fps": round(self.fps, 1),
            "latency_ms": round(self.latency_ms, 1),
            "frame_id": self.frame_index,
            "timestamp": stamp,
            "summary": {
                "people_now": occupancy["inside_now"],   # unique tracked people inside the camera view
                "detections_now": detections_now,
                "active": len(active),
                "lost": len(lost),
            },
            "occupancy": occupancy,
            "occupancy_by_zone": by_zone,
            "tracks": tracks,
            "events": moment_events,
            "selected": selected,
            "value": {
                "people_now": occupancy["inside_now"],
                "persistent_ids": [int(row["person_id"]) for row in active],
                "trajectory_points": sum(len(trails.get(int(row["person_id"]), [])) for row in active),
                "occlusion_held": len(lost),
                "zone_crossings_now": sum(1 for event in moment_events if "moved" in event.get("text", "")),
                "shelf_visits_now": sum(1 for row in active if is_shelf_zone(row.get("zone"))),
                "entries_now": sum(1 for event in moment_events if "entered camera view" in event.get("text", "")),
                "exits_now": sum(1 for event in moment_events if "left camera view" in event.get("text", "")),
                "fps": round(self.fps, 1),
            },
            "behaviour": behaviour_state if behaviour_state is not None else empty_behaviour_state(),
            "objects": dict(self._last_objects) if getattr(self, "_last_objects", None) else empty_object_state(),
        }

    def _pipeline_status(self, active_tracks: int, behaviour_state: dict[str, Any]) -> dict[str, Any]:
        shown_weights = self._detector_weights or self.weights
        weights_path = Path(shown_weights) if shown_weights else None
        runtime = self.behaviour.runtime_status() if getattr(self, "behaviour", None) else {
            "loaded": False, "available": False, "error": None, "people_scored": 0,
        }
        playing = (not self.paused) and self.source is not None and self.detector is not None
        detect_fps = None if self.detect_fps is None else round(float(self.detect_fps), 1)
        pipeline_fps = round(float(self.fps), 1) if self.fps else None
        return build_pipeline_status(
            weights=str(shown_weights) if shown_weights else None,
            weights_exist=bool(weights_path and weights_path.is_file()),
            detector_loaded=self.detector is not None,
            paused=self.paused,
            has_source=self.source is not None,
            playing=playing,
            algorithm="BYTETRACK_ACTIVE",
            active_tracks=active_tracks,
            frame_id=self.frame_index,
            timestamp=(getattr(self, "_last_state", None) or {}).get("timestamp") or "00:00:00.000",
            pipeline_fps=pipeline_fps,
            detect_fps=detect_fps,
            behaviour_available=bool(runtime.get("available")),
            behaviour_loaded=bool(runtime.get("loaded")),
            behaviour_error=runtime.get("error") or behaviour_state.get("error"),
            behaviour_people=int(
                runtime.get("people_scored")
                or len(behaviour_state.get("people") or [])
            ),
            source=self._source_name(),
        )

    def _stamp_alert_crops(
        self,
        frame: Any,
        records: list[dict[str, Any]],
        behaviour_state: dict[str, Any],
    ) -> None:
        """Snap only pickup/concealment suspects. Other Member 3 events stay off the Alerts page."""
        boxes: dict[int, Any] = {}
        for row in records or []:
            if not isinstance(row, dict) or row.get("bbox") is None:
                continue
            try:
                boxes[int(row["person_id"])] = row["bbox"]
            except (KeyError, TypeError, ValueError):
                continue
        stamped = []
        for event in list(behaviour_state.get("suspected_alerts") or []) + list(behaviour_state.get("events") or []):
            if not isinstance(event, dict) or event.get("person_id") is None:
                continue
            if event.get("type") not in SHOPLIFTING_ALERT_TYPES:
                continue
            if not event.get("crop_jpeg"):
                try:
                    bbox = boxes.get(int(event["person_id"]))
                except (TypeError, ValueError):
                    bbox = None
                if bbox is not None:
                    event["crop_jpeg"] = self._crop(frame, bbox)
            if event not in stamped:
                stamped.append(event)
        behaviour_state["suspected_alerts"] = stamped

    def _crop(self, frame: Any, bbox: list[int]) -> str | None:
        import base64

        x1, y1, x2, y2 = [max(0, int(value)) for value in bbox]
        h, w = frame.shape[:2]
        x1, x2 = min(x1, w - 1), min(x2, w)
        y1, y2 = min(y1, h - 1), min(y2, h)
        if x2 <= x1 or y2 <= y1:
            return None
        patch = frame[y1:y2, x1:x2]
        ok, encoded = self.cv2.imencode(".jpg", patch, [int(self.cv2.IMWRITE_JPEG_QUALITY), 55])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


SESSION: LiveSession | None = None


def get_session() -> LiveSession:
    global SESSION
    if SESSION is None:
        SESSION = LiveSession()
    return SESSION
