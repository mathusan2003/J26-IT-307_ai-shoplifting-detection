"""Debounced zone membership: a person's zone changes only after the new zone is seen N times in a row.

This does not change zone polygons, tracking IDs or the raw per-frame zone. It only decides when the
*recorded* zone (occupancy, transitions, visits, events) switches, so a bounding-box centre that
flickers across a polygon edge no longer creates a new visit on every frame.
"""
from __future__ import annotations

from typing import Any

# Chosen from the recorded-clip replay in outputs/zone_investigation_20261208/zone_flicker_metrics.json:
# 10 observations (about 0.4 s at 24 FPS) removes every A->B->A switch whose middle visit lasts up to
# 15 observations, and cuts zone transitions on longer_store_input.mp4 from 73 to 10.
# A 5-frame window left 6 such switches, and the live run showed them (ID 3, about every 0.5 s).
LIVE_DEBOUNCE_FRAMES = 10


class ZoneDebouncer:
    """Per-person debounce. The first observed zone is accepted immediately."""

    def __init__(self, min_frames: int) -> None:
        if min_frames < 1:
            raise ValueError("min_frames must be at least 1")
        self.min_frames = min_frames
        self.stable: str | None = None
        self.changed = False           # True only on the update that switched the stable zone
        self.candidate_started: Any = None  # time the pending zone was first seen
        self._started = False
        self._candidate: str | None = None
        self._count = 0

    def update(self, raw_zone: str | None, timestamp: Any = None) -> str | None:
        self.changed = False
        if not self._started:
            self._started = True
            self.stable = raw_zone
            self.candidate_started = timestamp
            self.changed = True
            return self.stable
        if raw_zone == self.stable:
            self._candidate, self._count, self.candidate_started = None, 0, None
            return self.stable
        if raw_zone == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count, self.candidate_started = raw_zone, 1, timestamp
        if self._count >= self.min_frames:
            self.stable = raw_zone
            self.changed = True
            self._candidate, self._count = None, 0
        return self.stable


def stabilised_sequences(frames: list[dict[str, Any]], analytics, min_frames: int) -> dict[int, list[str | None]]:
    """Replay saved tracks: person_id -> debounced zone per observation (same shape as the raw rule)."""
    debouncers: dict[int, ZoneDebouncer] = {}
    sequences: dict[int, list[str | None]] = {}
    for frame in frames:
        for track in frame["tracks"]:
            pid = track["person_id"]
            raw = analytics.zone_for_bbox(track["bbox"])
            debouncer = debouncers.setdefault(pid, ZoneDebouncer(min_frames))
            sequences.setdefault(pid, []).append(debouncer.update(raw))
    return sequences
