"""Analytics history for the live dashboard (Phase 5).

Records only what the live loop already produces: detection confidences, tracker records, zone
occupancy from TrackingOutcomes, and dashboard events. Nothing here runs a model or invents values.
Limits keep memory bounded on long clips.

Calculations
- Track first/last seen: video time (frame_index / fps) of the first and last frame in which the
  tracker reported the ID as active or temporarily lost.
- Duration: last seen − first seen. Frames seen: frames in which the ID was reported.
- Confidence history: per frame, the count and the mean/min/max of detection confidences that the
  detector returned for that frame (after the detector threshold was applied).
- Confidence distribution: all confidences seen, counted into 10 bins over [0, 1].
- Zone occupancy: current count per zone from the latest frame, and the peak count seen (per-zone dwell
  data only; it is not used for people counting).
- Camera-view occupancy: people inside now / peak / entered / left, from the tracking-based occupancy counter.
"""
from __future__ import annotations

import csv
import io
from collections import deque
from typing import Any, Iterable, Mapping

MAX_TRACKS = 500
MAX_FRAME_SERIES = 5000
BIN_COUNT = 10
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.90
TRACK_STATUSES = ("active", "temporarily_lost")


def validate_threshold(value: Any) -> float:
    """Return the threshold as a float, or raise ValueError. Booleans and strings are refused."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("threshold must be a number")
    number = float(value)
    if not (THRESHOLD_MIN <= number <= THRESHOLD_MAX):
        raise ValueError(f"threshold must be between {THRESHOLD_MIN:.2f} and {THRESHOLD_MAX:.2f}")
    return round(number, 3)


class AnalyticsHistory:
    def __init__(self) -> None:
        self.frames = 0
        self.first_time_s: float | None = None
        self.last_time_s: float | None = None
        self.tracks: dict[int, dict[str, Any]] = {}
        self.tracks_not_recorded = 0
        self.series: deque[dict[str, Any]] = deque(maxlen=MAX_FRAME_SERIES)
        self.bins = [0] * BIN_COUNT
        self.confidence_total = 0
        self.zones_current: dict[str, int] = {}
        self.zones_peak: dict[str, int] = {}
        self.occ_current = {"inside_now": 0, "entered": 0, "left": 0}
        self.occ_peak = 0
        self.occ_series: deque[dict[str, Any]] = deque(maxlen=MAX_FRAME_SERIES)

    def observe(
        self,
        frame_index: int,
        time_s: float,
        detections: Iterable[Mapping[str, Any]],
        records: Iterable[Mapping[str, Any]],
        occupancy: Mapping[str, int] | None = None,
        zone_by_id: Mapping[int, str | None] | None = None,
        occupancy_counts: Mapping[str, Any] | None = None,
    ) -> None:
        self.frames += 1
        if self.first_time_s is None:
            self.first_time_s = time_s
        self.last_time_s = time_s

        confs = [float(d.get("confidence", 0.0)) for d in detections]
        for value in confs:
            index = min(BIN_COUNT - 1, max(0, int(value * BIN_COUNT)))
            self.bins[index] += 1
        self.confidence_total += len(confs)
        self.series.append({
            "frame_index": frame_index,
            "time_s": round(time_s, 3),
            "detections": len(confs),
            "mean_confidence": round(sum(confs) / len(confs), 4) if confs else None,
            "min_confidence": round(min(confs), 4) if confs else None,
            "max_confidence": round(max(confs), 4) if confs else None,
        })

        for record in records:
            if record.get("status") not in TRACK_STATUSES:
                continue
            person_id = int(record["person_id"])
            track = self.tracks.get(person_id)
            if track is None:
                if len(self.tracks) >= MAX_TRACKS:
                    self.tracks_not_recorded += 1
                    continue
                track = {"person_id": person_id, "first_frame": frame_index, "first_s": time_s,
                         "last_frame": frame_index, "last_s": time_s, "frames_seen": 0, "zones": []}
                self.tracks[person_id] = track
            track["last_frame"] = frame_index
            track["last_s"] = time_s
            track["frames_seen"] += 1
            zone = (zone_by_id or {}).get(person_id) or record.get("zone")
            if zone and zone not in track["zones"]:
                track["zones"].append(zone)

        if occupancy_counts is not None:
            inside = int(occupancy_counts.get("inside_now", 0))
            self.occ_current = {"inside_now": inside, "entered": int(occupancy_counts.get("entered", 0)),
                                "left": int(occupancy_counts.get("left", 0))}
            self.occ_peak = max(self.occ_peak, inside)
            self.occ_series.append({"time_s": round(time_s, 3), **self.occ_current})
        occ = dict(occupancy or {})
        self.zones_current = occ
        for zone, count in occ.items():
            self.zones_peak[zone] = max(self.zones_peak.get(zone, 0), int(count))

    def track_rows(self) -> list[dict[str, Any]]:
        rows = []
        for track in sorted(self.tracks.values(), key=lambda t: t["person_id"]):
            duration = track["last_s"] - track["first_s"]
            rows.append({
                "person_id": track["person_id"],
                "first_seen_s": round(track["first_s"], 3),
                "last_seen_s": round(track["last_s"], 3),
                "duration_s": round(duration, 3),
                "frames_seen": track["frames_seen"],
                "zones": ", ".join(track["zones"]),
            })
        return rows

    def confidence_distribution(self) -> list[dict[str, Any]]:
        width = 1.0 / BIN_COUNT
        return [{"low": round(i * width, 2), "high": round((i + 1) * width, 2), "count": count}
                for i, count in enumerate(self.bins)]

    def zone_rows(self) -> list[dict[str, Any]]:
        names = sorted(set(self.zones_current) | set(self.zones_peak))
        return [{"zone": name, "current": int(self.zones_current.get(name, 0)),
                 "peak": int(self.zones_peak.get(name, 0))} for name in names]

    def summary(self, threshold: float | None) -> dict[str, Any]:
        return {
            "frames_observed": self.frames,
            "video_span_s": (round(self.last_time_s - self.first_time_s, 3)
                             if self.first_time_s is not None and self.last_time_s is not None else None),
            "threshold": threshold,
            "tracks": self.track_rows(),
            "tracks_not_recorded": self.tracks_not_recorded,
            "confidence_series": list(self.series),
            "confidence_distribution": self.confidence_distribution(),
            "confidence_total": self.confidence_total,
            "zones": self.zone_rows(),
            "occupancy": {**self.occ_current, "peak_inside": self.occ_peak, "series": list(self.occ_series)},
        }


def tracks_csv(rows: list[dict[str, Any]]) -> str:
    return _to_csv(rows, ["person_id", "first_seen_s", "last_seen_s", "duration_s", "frames_seen", "zones"])


def confidence_csv(series: list[dict[str, Any]]) -> str:
    return _to_csv(series, ["frame_index", "time_s", "detections", "mean_confidence", "min_confidence", "max_confidence"])


def events_csv(events: list[dict[str, Any]]) -> str:
    return _to_csv(events, ["time", "text"])


def _to_csv(rows: list[dict[str, Any]], fields: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


def analytics_pdf(report: Mapping[str, Any]) -> bytes:
    """Build a PDF from backend data only. Uses matplotlib (already installed); no new library."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        # Page 1: summary and person ID timeline
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "Live tracking analytics", fontsize=18, weight="bold")
        lines = [
            f"Generated: {report.get('generated_at')}",
            f"Source: {report.get('source') or 'none'}",
            f"Model: {report.get('model') or 'none'}",
            f"Detector threshold: {report.get('threshold') if report.get('threshold') is not None else 'mode default'}",
            f"Frames observed: {report.get('frames_observed')}   Video span: {report.get('video_span_s')} s",
            f"Tracks recorded: {len(report.get('tracks') or [])}   Detections counted: {report.get('confidence_total')}",
            "Basis: live tracking diagnostics from this session. Not ground-truth accuracy.",
        ]
        for i, line in enumerate(lines):
            fig.text(0.07, 0.90 - i * 0.027, line, fontsize=10)
        ax = fig.add_axes([0.2, 0.32, 0.72, 0.36])
        tracks = report.get("tracks") or []
        for row_index, track in enumerate(tracks):
            ax.barh(row_index, track["duration_s"], left=track["first_seen_s"], height=0.6, color="#2563eb")
        ax.set_yticks(range(len(tracks)))
        ax.set_yticklabels([f"ID {t['person_id']}" for t in tracks], fontsize=7)
        ax.set_xlabel("Video time (s)")
        ax.set_title("Person ID timeline (first to last seen)", fontsize=11)
        ax.invert_yaxis()
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: track table and camera-view occupancy
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "Tracks and camera-view occupancy", fontsize=14, weight="bold")
        table_rows = [[t["person_id"], t["first_seen_s"], t["last_seen_s"], t["duration_s"], t["frames_seen"], t["zones"] or "—"]
                      for t in tracks[:45]] or [["—", "—", "—", "—", "—", "No tracks recorded"]]
        table = fig.add_axes([0.05, 0.45, 0.9, 0.45])
        table.axis("off")
        grid = table.table(cellText=table_rows,
                           colLabels=["ID", "First seen (s)", "Last seen (s)", "Duration (s)", "Frames", "Zones"],
                           loc="upper center")
        grid.auto_set_font_size(False)
        grid.set_fontsize(7)
        occ = report.get("occupancy") or {}
        occ_rows = [[occ.get("inside_now", 0), occ.get("peak_inside", 0), occ.get("entered", 0), occ.get("left", 0)]]
        zone_table = fig.add_axes([0.05, 0.12, 0.9, 0.25])
        zone_table.axis("off")
        zgrid = zone_table.table(cellText=occ_rows, colLabels=["People inside now", "Peak inside", "Entered", "Left"], loc="upper center")
        zgrid.auto_set_font_size(False)
        zgrid.set_fontsize(8)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: confidence history, distribution and events
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "Confidence history and events", fontsize=14, weight="bold")
        series = report.get("confidence_series") or []
        ax1 = fig.add_axes([0.1, 0.62, 0.84, 0.25])
        xs = [s["time_s"] for s in series if s["mean_confidence"] is not None]
        ys = [s["mean_confidence"] for s in series if s["mean_confidence"] is not None]
        if xs:
            ax1.plot(xs, ys, color="#0f766e", linewidth=1)
        ax1.set_ylim(0, 1)
        ax1.set_xlabel("Video time (s)")
        ax1.set_ylabel("Mean confidence")
        ax1.set_title("Mean detection confidence per frame", fontsize=10)
        ax2 = fig.add_axes([0.1, 0.30, 0.84, 0.2])
        dist = report.get("confidence_distribution") or []
        ax2.bar([d["low"] for d in dist], [d["count"] for d in dist], width=0.09, align="edge", color="#64748b")
        ax2.set_xlabel("Confidence bin start")
        ax2.set_ylabel("Detections")
        ax2.set_title("Confidence distribution (all detections)", fontsize=10)
        events = report.get("events") or []
        event_lines = [f"{e.get('time', '')}  {e.get('text', '')}" for e in events[:25]] or ["No events recorded."]
        fig.text(0.07, 0.24, "Event history (latest first)", fontsize=10, weight="bold")
        for i, line in enumerate(event_lines):
            fig.text(0.07, 0.21 - i * 0.0075, line[:110], fontsize=6.5)
        pdf.savefig(fig)
        plt.close(fig)
    return buffer.getvalue()
