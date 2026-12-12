"""CCTV camera health monitoring: detects an unusable or obstructed camera view.

It looks only at the pixels and timing of the frames the live loop already reads (a 160-px wide grey
copy, about 1 ms per frame). It does not use the person detector, tracker, Member 1 or Member 3 code.

Detected conditions (each needs several consecutive frames, or a duration, before an event opens,
and several clear frames before it closes, to avoid false alarms):
  LENS_COVERED       uniform, texture-free image where the view used to have detail
  VIEW_BLOCKED       a large share of the cells that used to have detail are now flat
  IMAGE_BLURRED      sharpness fell far below this camera's own baseline
  VIEW_CHANGED       the whole picture shifted compared with the baseline (camera moved or turned)
  VIDEO_FROZEN       consecutive frames are identical for longer than ``frozen_seconds``
  LOW_VISIBILITY     sudden darkness or very low brightness (not a uniform covered lens)
  CONNECTION_LOST    no frame for ``disconnect_seconds``
  CONNECTION_UNSTABLE repeated read failures inside ``instability_window_s``

The wording is deliberately cautious ("view may be blocked"): pixels cannot prove that somebody
covered a camera on purpose, only that the view is no longer usable.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

try:  # the live dashboard always has OpenCV; tests without it are skipped
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = None
    np = None

LENS_COVERED = "LENS_COVERED"
VIEW_BLOCKED = "VIEW_BLOCKED"
IMAGE_BLURRED = "IMAGE_BLURRED"
VIEW_CHANGED = "VIEW_CHANGED"
VIDEO_FROZEN = "VIDEO_FROZEN"
LOW_VISIBILITY = "LOW_VISIBILITY"
CONNECTION_LOST = "CONNECTION_LOST"
CONNECTION_UNSTABLE = "CONNECTION_UNSTABLE"

EVENT_TYPES = {
    LENS_COVERED: {"title": "VIEW OBSTRUCTED", "message": "Camera view may be blocked", "severity": "critical", "snapshot": True},
    VIEW_BLOCKED: {"title": "VIEW PARTLY OBSTRUCTED", "message": "Camera view may be partly blocked", "severity": "warning", "snapshot": True},
    IMAGE_BLURRED: {"title": "IMAGE QUALITY LOW", "message": "Camera image is unclear", "severity": "warning", "snapshot": True},
    VIEW_CHANGED: {"title": "VIEW CHANGED", "message": "Unusual camera activity detected (the view changed)", "severity": "warning", "snapshot": True},
    VIDEO_FROZEN: {"title": "VIDEO FEED FROZEN", "message": "Camera video appears frozen", "severity": "critical", "snapshot": True},
    LOW_VISIBILITY: {"title": "POOR VISIBILITY", "message": "Camera image is too dark", "severity": "warning", "snapshot": True},
    CONNECTION_LOST: {"title": "CONNECTION LOST", "message": "Camera connection lost", "severity": "critical", "snapshot": False},
    CONNECTION_UNSTABLE: {"title": "CONNECTION UNSTABLE", "message": "Camera connection is unstable", "severity": "warning", "snapshot": False},
}
OBSTRUCTION_TYPES = {LENS_COVERED, VIEW_BLOCKED, LOW_VISIBILITY}


@dataclass
class HealthConfig:
    enabled: bool = True
    confirm_frames: int = 8          # consecutive bad frames before an image-based event opens
    clear_frames: int = 15           # consecutive good frames before it closes
    baseline_frames: int = 30        # frames used to learn what "normal" looks like
    frozen_seconds: float = 4.0      # identical frames for this long = frozen
    disconnect_seconds: float = 5.0  # no frame for this long = connection lost
    instability_failures: int = 3    # read failures ...
    instability_window_s: float = 60.0  # ... within this window = unstable
    dark_mean: float = 25.0          # mean brightness (0-255) below this = low visibility
    covered_std: float = 10.0        # luminance spread below this ...
    covered_edge_fraction: float = 0.004  # ... and edge share below this = uniform / covered
    blocked_flat_fraction: float = 0.45   # share of normally detailed cells that are now flat
    blur_ratio: float = 0.30         # sharpness below this share of baseline = blurred
    view_shift_fraction: float = 0.08  # picture shifted by more than this share of its width
    max_events: int = 2000


def _iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time()).isoformat(timespec="seconds")


class HealthEventStore:
    """Thread-safe event history persisted as one JSON file (atomic writes)."""

    def __init__(self, directory: str | Path | None, max_events: int = 2000) -> None:
        self.directory = Path(directory) if directory else None
        self.max_events = max_events
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / "snapshots").mkdir(exist_ok=True)
            path = self.directory / "events.json"
            if path.is_file():
                try:
                    self.events = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self.events = []
                for event in self.events:  # a restart cannot know the outage is still going on
                    if event.get("status") == "active":
                        event["status"] = "resolved"
                        event["ended_at"] = event.get("ended_at") or event.get("started_at")
                        event["note"] = "closed at restart"

    def _save(self) -> None:
        if not self.directory:
            return
        tmp = self.directory / "events.json.tmp"
        tmp.write_text(json.dumps(self.events[-self.max_events:], indent=1), encoding="utf-8")
        os.replace(tmp, self.directory / "events.json")

    def add(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(event)
            if len(self.events) > self.max_events:
                self.events = self.events[-self.max_events:]
            self._save()

    def update(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._save()

    def query(self, camera_id: str | None = None, limit: int = 100, since_iso: str | None = None,
              obstruction_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(self.events)
        if camera_id:
            rows = [r for r in rows if r["camera_id"] == camera_id]
        if since_iso:
            rows = [r for r in rows if r["started_at"] >= since_iso]
        if obstruction_only:
            rows = [r for r in rows if r["type"] in OBSTRUCTION_TYPES]
        rows.sort(key=lambda r: r["started_at"], reverse=True)
        return [with_duration(r) for r in rows[:limit]]


def with_duration(event: dict[str, Any]) -> dict[str, Any]:
    row = dict(event)
    try:
        start = datetime.fromisoformat(row["started_at"])
        end = datetime.fromisoformat(row["ended_at"]) if row.get("ended_at") else datetime.now()
        row["duration_s"] = round(max(0.0, (end - start).total_seconds()), 1)
    except (KeyError, ValueError):
        row["duration_s"] = row.get("duration_s", 0.0)
    return row


class CameraHealthMonitor:
    GRID = 4

    def __init__(
        self,
        camera_id: str,
        camera_label: str | None = None,
        config: HealthConfig | None = None,
        store: HealthEventStore | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.camera_id = str(camera_id)
        self.camera_label = camera_label or self.camera_id
        self.config = config or HealthConfig()
        self.store = store
        self._clock = clock
        self._wall = wall_clock
        self.reset_baseline()
        self.last_metrics: dict[str, Any] = {}

    # ------------------------------------------------------------------ state
    def reset_baseline(self) -> None:
        """Forget what "normal" looks like (new camera/session, or after the view legitimately changed)."""
        self._n = 0
        self._base_mean = 0.0
        self._base_lap = 0.0
        self._base_edge = 0.0
        self._ref: Any = None
        self._cell_edges: Any = None
        self._prev: Any = None
        self._bad: dict[str, int] = {}
        self._good: dict[str, int] = {}
        self._active: dict[str, dict[str, Any]] = {}
        self._frozen_since: float | None = None
        self._last_frame_at: float | None = None
        self._failures: list[float] = []
        self._consecutive_failures = 0
        self._first_failure_at: float | None = None

    @property
    def active_events(self) -> list[dict[str, Any]]:
        return [with_duration(e) for e in self._active.values()]

    def status(self) -> dict[str, Any]:
        active = self.active_events
        critical = [e for e in active if e["severity"] == "critical"]
        offline = any(e["type"] == CONNECTION_LOST for e in active)
        if offline:
            status, message = "offline", EVENT_TYPES[CONNECTION_LOST]["message"]
        elif critical or active:
            top = (critical or active)[0]
            status, message = "warning", top["message"]
        else:
            status, message = "online", "Camera is working normally"
        return {"camera_id": self.camera_id, "camera_label": self.camera_label, "status": status,
                "message": message, "active_events": active, "metrics": self.last_metrics}

    # ------------------------------------------------------------------ events
    def _open(self, kind: str, frame: Any, detail: str, out: list) -> None:
        if kind in self._active:
            return
        meta = EVENT_TYPES[kind]
        now = self._wall()
        event = {
            "id": f"{self.camera_id}-{int(now * 1000)}-{kind}",
            "camera_id": self.camera_id, "camera_label": self.camera_label,
            "type": kind, "title": f"{self.camera_label.upper()} - {meta['title']}",
            "message": meta["message"], "severity": meta["severity"], "status": "active",
            "started_at": _iso(now), "ended_at": None, "duration_s": 0.0,
            "snapshot": None, "detail": detail,
        }
        if meta["snapshot"] and frame is not None and self.store and self.store.directory and cv2 is not None:
            name = f"{self.camera_id}_{int(now)}_{kind}.jpg".replace(" ", "_").replace("/", "_")
            try:
                height, width = frame.shape[:2]
                scale = 640 / width if width > 640 else 1.0
                small = cv2.resize(frame, (int(width * scale), int(height * scale))) if scale != 1.0 else frame
                if cv2.imwrite(str(self.store.directory / "snapshots" / name), small, [int(cv2.IMWRITE_JPEG_QUALITY), 70]):
                    event["snapshot"] = name
            except Exception:  # noqa: BLE001 - evidence is optional
                pass
        self._active[kind] = event
        if self.store:
            self.store.add(event)
        out.append(dict(event))

    def _close(self, kind: str, out: list) -> None:
        event = self._active.pop(kind, None)
        if event is None:
            return
        event["status"] = "resolved"
        event["ended_at"] = _iso(self._wall())
        event["duration_s"] = with_duration(event)["duration_s"]
        if self.store:
            self.store.update(event)
        out.append(dict(event))

    def _track(self, kind: str, bad: bool, need_bad: int, need_good: int, frame: Any, detail: str, out: list) -> None:
        if bad:
            self._bad[kind] = self._bad.get(kind, 0) + 1
            self._good[kind] = 0
            if self._bad[kind] >= need_bad:
                self._open(kind, frame, detail, out)
        else:
            self._good[kind] = self._good.get(kind, 0) + 1
            self._bad[kind] = 0
            if kind in self._active and self._good[kind] >= need_good:
                self._close(kind, out)

    # ------------------------------------------------------------------ connection
    def observe_read_failure(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.config.enabled:
            return out
        now = self._clock()
        if self._last_frame_at is None:
            self._last_frame_at = now      # start the "no frame" clock at the first failure
        self._consecutive_failures += 1
        self._failures = [t for t in self._failures if now - t <= self.config.instability_window_s] + [now]
        if now - self._last_frame_at >= self.config.disconnect_seconds:
            self._open(CONNECTION_LOST, None, f"no frame for {now - self._last_frame_at:.1f} s", out)
        return out

    # ------------------------------------------------------------------ frames
    def observe_frame(self, frame: Any) -> list[dict[str, Any]]:
        """Analyse one BGR frame. Returns events opened or closed by this frame."""
        out: list[dict[str, Any]] = []
        cfg = self.config
        if not cfg.enabled or cv2 is None or frame is None:
            return out
        now = self._clock()
        reconnecting = self._consecutive_failures > 0
        if reconnecting:
            if self._consecutive_failures >= 1 and len(self._failures) >= cfg.instability_failures:
                self._open(CONNECTION_UNSTABLE, None, f"{len(self._failures)} read failures in {cfg.instability_window_s:.0f} s", out)
            self._close(CONNECTION_LOST, out)
            self._consecutive_failures = 0
        self._failures = [t for t in self._failures if now - t <= cfg.instability_window_s]
        if len(self._failures) < cfg.instability_failures:
            self._close(CONNECTION_UNSTABLE, out)
        self._last_frame_at = now

        gray = self._small_gray(frame)
        mean, std = float(gray.mean()), float(gray.std())
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        edge_mask = self._edge_mask(gray)
        edge_fraction = float(edge_mask.mean())
        cells = self._cell_edge_density(edge_mask)
        metrics = {"mean_brightness": round(mean, 1), "contrast": round(std, 1), "sharpness": round(lap, 1),
                   "edge_fraction": round(edge_fraction, 4)}

        # frozen picture: identical to the previous frame, for a long time
        diff = float(np.abs(gray.astype(np.float32) - self._prev).mean()) if self._prev is not None else 1.0
        self._prev = gray.astype(np.float32)
        if diff < 0.02:
            self._frozen_since = self._frozen_since if self._frozen_since is not None else now
            frozen = (now - self._frozen_since) >= cfg.frozen_seconds
        else:
            self._frozen_since, frozen = None, False
        self._track(VIDEO_FROZEN, frozen, 1, 3, frame, f"identical frames for {cfg.frozen_seconds:.0f} s", out)

        learning = self._n < cfg.baseline_frames
        problem_now = any(k in self._active for k in (LENS_COVERED, VIEW_BLOCKED, IMAGE_BLURRED, VIEW_CHANGED, LOW_VISIBILITY))
        covered = blocked = blurred = dark = changed = False
        shift = 0.0
        if not learning:
            textured = self._base_edge > 0.01
            covered = textured and std < cfg.covered_std and edge_fraction < cfg.covered_edge_fraction
            dark = (not covered) and (mean < cfg.dark_mean or (self._base_mean > 60 and mean < 0.4 * self._base_mean))
            if not covered and self._cell_edges is not None:
                detailed = self._cell_edges >= 0.02
                if int(detailed.sum()) >= 3:
                    flat_now = cells < 0.004
                    blocked = float((detailed & flat_now).sum() / detailed.sum()) >= cfg.blocked_flat_fraction
            blurred = (not covered and not dark and not blocked and self._base_lap > 50
                       and lap < cfg.blur_ratio * self._base_lap)
            if self._ref is not None and not covered and not dark:
                (dx, dy), response = cv2.phaseCorrelate(self._ref, gray.astype(np.float32))
                shift = float(np.hypot(dx, dy)) / gray.shape[1]
                changed = shift > cfg.view_shift_fraction and response > 0.05
            metrics["view_shift"] = round(shift, 3)
        self._track(LENS_COVERED, covered, cfg.confirm_frames, cfg.clear_frames, frame, f"contrast {std:.1f}, edges {edge_fraction:.4f}", out)
        self._track(VIEW_BLOCKED, blocked, cfg.confirm_frames, cfg.clear_frames, frame, "large part of the usual detail is gone", out)
        self._track(IMAGE_BLURRED, blurred, cfg.confirm_frames, cfg.clear_frames, frame, f"sharpness {lap:.0f} vs normal {self._base_lap:.0f}", out)
        self._track(LOW_VISIBILITY, dark, cfg.confirm_frames, cfg.clear_frames, frame, f"brightness {mean:.0f}", out)
        self._track(VIEW_CHANGED, changed, cfg.confirm_frames * 2, cfg.clear_frames, frame, f"picture shifted {shift:.0%} of its width", out)

        healthy = not (covered or blocked or blurred or dark or changed or frozen or problem_now)
        if learning or healthy:
            self._learn(gray, mean, lap, edge_fraction, cells)
        self._n += 1
        self.last_metrics = metrics
        return out

    # ------------------------------------------------------------------ helpers
    def _small_gray(self, frame: Any) -> Any:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        height, width = gray.shape[:2]
        target = 160
        return cv2.resize(gray, (target, max(1, int(height * target / width))), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _edge_mask(gray: Any) -> Any:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return (np.abs(gx) + np.abs(gy)) > 60.0

    def _cell_edge_density(self, mask: Any) -> Any:
        h, w = mask.shape
        g = self.GRID
        out = np.zeros(g * g, dtype=np.float32)
        for r in range(g):
            for c in range(g):
                out[r * g + c] = mask[r * h // g:(r + 1) * h // g, c * w // g:(c + 1) * w // g].mean()
        return out

    def _learn(self, gray: Any, mean: float, lap: float, edge: float, cells: Any) -> None:
        a = 1.0 / (self._n + 1) if self._n < self.config.baseline_frames else 0.02
        self._base_mean += a * (mean - self._base_mean)
        self._base_lap += a * (lap - self._base_lap)
        self._base_edge += a * (edge - self._base_edge)
        grayf = gray.astype(np.float32)
        self._ref = grayf.copy() if self._ref is None else (1 - a) * self._ref + a * grayf
        self._cell_edges = cells.copy() if self._cell_edges is None else (1 - a) * self._cell_edges + a * cells


# ---------------------------------------------------------------------------- settings
_LIMITS = {  # name -> (min, max); anything outside is refused so a typo cannot disable detection silently
    "confirm_frames": (2, 120), "clear_frames": (2, 300), "baseline_frames": (10, 600),
    "frozen_seconds": (1.0, 120.0), "disconnect_seconds": (1.0, 300.0), "instability_failures": (2, 50),
    "instability_window_s": (10.0, 3600.0), "dark_mean": (1.0, 120.0), "covered_std": (1.0, 40.0),
    "covered_edge_fraction": (0.0005, 0.05), "blocked_flat_fraction": (0.1, 0.95), "blur_ratio": (0.05, 0.9),
    "view_shift_fraction": (0.02, 0.5),
}


def load_config(path: str | Path) -> HealthConfig:
    cfg = HealthConfig()
    try:
        stored = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    for key, value in stored.items():
        if hasattr(cfg, key) and isinstance(value, (int, float, bool)):
            setattr(cfg, key, type(getattr(cfg, key))(value))
    return cfg


def save_config(path: str | Path, update: dict[str, Any]) -> HealthConfig:
    """Validate and store changed thresholds. Returns the resulting config."""
    cfg = load_config(path)
    for key, value in update.items():
        if key == "enabled":
            if not isinstance(value, bool):
                raise ValueError("enabled must be true or false")
            cfg.enabled = value
            continue
        if key not in _LIMITS:
            raise ValueError(f"unknown setting: {key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        low, high = _LIMITS[key]
        if not (low <= value <= high):
            raise ValueError(f"{key} must be between {low} and {high}")
        setattr(cfg, key, type(getattr(cfg, key))(value))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(cfg), indent=1), encoding="utf-8")
    os.replace(tmp, target)
    return cfg
