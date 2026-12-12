"""Automatic camera-view occupancy counting from ByteTrack identities (no entry/exit zones).

The counter is fed once per frame with the tracker's status records. It decides, per person, when
they entered the camera view and when they genuinely left it, and keeps ``inside_now`` equal to
``entered - left`` at all times (so it can never go negative).

Rules (all thresholds are in ``OccupancyConfig``):
- ENTERING: a new ID is seen but not yet confirmed (needs ``confirm_frames`` visible frames).
  A confirmed ID counts as entered exactly once.
- INSIDE: the person is visible, or temporarily not visible (occluded / missed by the detector).
- EXITING: the person is visible near a frame edge and moving outward, or was last seen at a frame
  edge and has just disappeared.
- LEFT: confirmed gone. A person last seen at a frame edge is confirmed after ``edge_exit_s``.
  A person who vanished in the middle of the frame is treated as occluded and kept inside for up to
  ``occlusion_timeout_s`` before being released.
- ID switch protection: a new ID that appears close to where an unseen person was last seen, within
  ``merge_window_s``, takes over that person instead of counting as a new entry.

It uses only track history, last-seen times and box positions. It does not use a ReID model and
does not change tracker thresholds.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

ENTERING, INSIDE, EXITING, LEFT = "ENTERING", "INSIDE", "EXITING", "LEFT"


@dataclass
class OccupancyConfig:
    confirm_frames: int = 3             # visible frames before a new ID is counted as entered
    pending_drop_s: float = 1.0         # an unconfirmed ID unseen this long is discarded (never counted)
    edge_margin_frac: float = 0.04      # "at the frame edge" = box within this fraction of width/height
    edge_margin_px: float = 12.0        # ...or within this many pixels, whichever is larger
    edge_exit_s: float = 1.5            # unseen this long after last being at an edge -> LEFT
    occlusion_timeout_s: float = 8.0    # unseen this long after vanishing mid-frame -> LEFT (released)
    merge_window_s: float = 6.0         # a new ID may take over an unseen person this recently seen
    merge_radius_boxes: float = 1.2     # merge distance, in box sizes of the unseen person (grows with time)
    min_box_area_frac: float = 0.0002   # ignore specks smaller than this fraction of the frame
    max_events: int = 60


@dataclass
class _Person:
    uid: int
    track_id: int
    first_time: float
    last_time: float
    bbox: tuple[float, float, float, float]
    first_bbox: tuple[float, float, float, float]
    state: str = ENTERING
    visible: bool = True
    visible_frames: int = 1
    counted: bool = False
    reentry: bool = False
    handover: bool = False
    last_edge: str | None = None       # edge the person was at when last seen (None = mid-frame)
    centres: deque = field(default_factory=lambda: deque(maxlen=6))
    left_reason: str | None = None
    left_time: float | None = None
    aliases: list[int] = field(default_factory=list)


def _centre(b: tuple[float, float, float, float]) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


class OccupancyCounter:
    def __init__(self, config: OccupancyConfig | None = None, camera_id: int | str = 0) -> None:
        self.config = config or OccupancyConfig()
        self.camera_id = camera_id
        self.frame_size: tuple[int, int] | None = None
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, camera_id: int | str | None = None) -> None:
        """Forget everything: new source, restarted session or looped clip."""
        if camera_id is not None:
            self.camera_id = camera_id
        self.people: dict[int, _Person] = {}        # uid -> person
        self._by_track: dict[int, int] = {}         # tracker ID -> uid of its current (not yet released) person
        self._next_uid = 1
        self.entered = 0
        self.left = 0
        self.reentries = 0
        self.id_switch_merges = 0
        self.handover_entries = 0
        self.events: deque[dict[str, Any]] = deque(maxlen=self.config.max_events)
        self.last_time: float | None = None
        self.frames = 0

    def set_frame_size(self, width: int, height: int) -> None:
        self.frame_size = (int(width), int(height))

    # ------------------------------------------------------------------ geometry
    def _edge_of(self, bbox: tuple[float, float, float, float]) -> str | None:
        if not self.frame_size:
            return None
        w, h = self.frame_size
        mx = max(self.config.edge_margin_px, self.config.edge_margin_frac * w)
        my = max(self.config.edge_margin_px, self.config.edge_margin_frac * h)
        x1, y1, x2, y2 = bbox
        gaps = {"left": x1, "right": w - x2, "top": y1, "bottom": h - y2}
        limits = {"left": mx, "right": mx, "top": my, "bottom": my}
        hits = [(gaps[name], name) for name in gaps if gaps[name] <= limits[name]]
        return min(hits)[1] if hits else None

    def _moving_outward(self, person: _Person) -> bool:
        if person.last_edge is None or len(person.centres) < 3:
            return False
        (x0, y0), (x1, y1) = person.centres[0], person.centres[-1]
        dx, dy = x1 - x0, y1 - y0
        return {"left": dx < -1.0, "right": dx > 1.0, "top": dy < -1.0, "bottom": dy > 1.0}[person.last_edge]

    def _valid_box(self, bbox: tuple[float, float, float, float]) -> bool:
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return False
        if self.frame_size:
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < self.config.min_box_area_frac * self.frame_size[0] * self.frame_size[1]:
                return False
        return True

    # ------------------------------------------------------------------ main step
    def update(
        self,
        time_s: float,
        records: Iterable[Mapping[str, Any]],
        handover_ids: Iterable[int] = (),
    ) -> list[dict[str, Any]]:
        """Process one frame. Returns the enter/exit/merge events produced by this frame."""
        cfg = self.config
        new_events: list[dict[str, Any]] = []
        handover = {int(i) for i in handover_ids}
        visible_uids: set[int] = set()
        self.frames += 1
        self.last_time = float(time_s)

        for record in records:
            if record.get("status") != "active":
                continue
            try:
                track_id = int(record["person_id"])
                bbox = tuple(float(v) for v in record["bbox"])  # type: ignore[assignment]
            except (KeyError, TypeError, ValueError):
                continue
            if len(bbox) != 4 or not self._valid_box(bbox):  # type: ignore[arg-type]
                continue
            uid = self._by_track.get(track_id)
            person = self.people.get(uid) if uid is not None else None
            if person is None or person.state == LEFT:
                person = self._new_person(track_id, float(time_s), bbox, track_id in handover)  # type: ignore[arg-type]
            else:
                person.visible_frames += 1
            person.visible = True
            person.last_time = float(time_s)
            person.bbox = bbox  # type: ignore[assignment]
            person.last_edge = self._edge_of(bbox)  # type: ignore[arg-type]
            person.centres.append(_centre(bbox))  # type: ignore[arg-type]
            visible_uids.add(person.uid)
            if not person.counted and person.visible_frames >= cfg.confirm_frames:
                person = self._confirm(person, float(time_s), new_events)
                visible_uids.add(person.uid)
            if person.counted and person.state != LEFT:
                person.state = EXITING if (person.last_edge and self._moving_outward(person)) else INSIDE

        for person in list(self.people.values()):
            if person.uid in visible_uids or person.state == LEFT:
                continue
            person.visible = False
            unseen = float(time_s) - person.last_time
            if not person.counted:
                if unseen > cfg.pending_drop_s:
                    self._drop(person)
                continue
            if person.last_edge is not None:
                person.state = EXITING
                if unseen >= cfg.edge_exit_s:
                    self._release(person, float(time_s), "edge_exit", new_events)
            else:
                person.state = INSIDE   # vanished mid-frame: occluded, still inside
                if unseen >= cfg.occlusion_timeout_s:
                    self._release(person, float(time_s), "occlusion_timeout", new_events)

        self._prune()
        return new_events

    # ------------------------------------------------------------------ internals
    def _new_person(self, track_id: int, time_s: float, bbox: tuple, is_handover: bool) -> _Person:
        old = self.people.get(self._by_track.get(track_id, -1))
        person = _Person(uid=self._next_uid, track_id=track_id, first_time=time_s, last_time=time_s,
                         bbox=bbox, first_bbox=bbox, handover=is_handover,
                         reentry=bool(old is not None and old.state == LEFT))
        self._next_uid += 1
        self.people[person.uid] = person
        self._by_track[track_id] = person.uid
        return person

    def _confirm(self, person: _Person, time_s: float, out: list[dict[str, Any]]) -> _Person:
        """A new ID has been visible long enough: either it is an ID switch of an unseen person, or an entry."""
        target = self._merge_target(person, time_s)
        if target is not None:
            self._by_track.pop(target.track_id, None)
            target.aliases.append(target.track_id)
            target.track_id = person.track_id
            target.visible = True
            target.last_time = person.last_time
            target.bbox = person.bbox
            target.last_edge = person.last_edge
            target.centres.extend(person.centres)
            target.state = INSIDE
            self._by_track[person.track_id] = target.uid
            self.people.pop(person.uid, None)
            self.id_switch_merges += 1
            self._event(out, "merge", target, time_s, f"id switch, now ID {person.track_id}")
            return target
        person.counted = True
        person.state = INSIDE
        self.entered += 1
        if person.reentry:
            self.reentries += 1
        if person.handover:
            self.handover_entries += 1
        self._event(out, "enter", person, time_s, "re-entry" if person.reentry else ("handover" if person.handover else "entered view"))
        return person

    def _merge_target(self, person: _Person, time_s: float) -> _Person | None:
        cfg = self.config
        best, best_d = None, math.inf
        cx, cy = _centre(person.first_bbox)
        for other in self.people.values():
            if other is person or not other.counted or other.visible or other.state == LEFT:
                continue
            dt = time_s - other.last_time
            if dt < 0 or dt > cfg.merge_window_s:
                continue
            ox, oy = _centre(other.bbox)
            size = max(other.bbox[2] - other.bbox[0], other.bbox[3] - other.bbox[1], 1.0)
            reach = size * cfg.merge_radius_boxes * (1.0 + 0.5 * min(dt, 4.0))
            if self.frame_size:
                reach = min(reach, 0.35 * math.hypot(*self.frame_size))
            d = math.hypot(cx - ox, cy - oy)
            if d <= reach and d < best_d:
                best, best_d = other, d
        return best

    def _release(self, person: _Person, time_s: float, reason: str, out: list[dict[str, Any]]) -> None:
        person.state = LEFT
        person.visible = False
        person.left_reason = reason
        person.left_time = time_s
        self.left += 1
        self._event(out, "exit", person, time_s, reason)

    def _drop(self, person: _Person) -> None:
        self.people.pop(person.uid, None)
        if self._by_track.get(person.track_id) == person.uid:
            self._by_track.pop(person.track_id, None)

    def _prune(self) -> None:
        """Keep memory bounded: forget LEFT people after a while (their IDs stay mapped for re-entry)."""
        left = [p for p in self.people.values() if p.state == LEFT]
        if len(left) > 300:
            for person in sorted(left, key=lambda p: p.left_time or 0.0)[: len(left) - 300]:
                self.people.pop(person.uid, None)

    def _event(self, out: list[dict[str, Any]], kind: str, person: _Person, time_s: float, note: str) -> None:
        event = {"type": kind, "track_id": person.track_id, "time_s": round(time_s, 3), "note": note}
        out.append(event)
        self.events.appendleft(event)

    # ------------------------------------------------------------------ output
    def snapshot(self) -> dict[str, Any]:
        confirmed = [p for p in self.people.values() if p.counted and p.state != LEFT]
        visible = [p for p in confirmed if p.visible]
        lost = [p for p in confirmed if not p.visible]
        pending = [p for p in self.people.values() if not p.counted]
        inside = self.entered - self.left
        return {
            "method": "tracking_based_camera_view_occupancy",
            "camera_id": self.camera_id,
            "inside_now": inside,
            "entered": self.entered,
            "left": self.left,
            "active_tracks": len(visible),
            "lost_tracks": len(lost),
            "exiting_now": sum(1 for p in confirmed if p.state == EXITING),
            "pending_tracks": len(pending),
            "active_ids": sorted(p.track_id for p in visible),
            "lost_ids": sorted(p.track_id for p in lost),
            "reentries": self.reentries,
            "id_switch_merges": self.id_switch_merges,
            "handover_entries": self.handover_entries,
            "unique_people_estimate": self.entered - self.reentries - self.handover_entries,
            "people": [
                {"id": p.track_id, "state": p.state, "visible": p.visible,
                 "unseen_s": 0.0 if p.visible or self.last_time is None else round(self.last_time - p.last_time, 2)}
                for p in sorted(confirmed + pending, key=lambda q: q.track_id)
            ],
            "events": list(self.events)[:20],
            "config": asdict(self.config),
        }
