"""Diagnostic counters for live tracking sessions without ground truth."""
from __future__ import annotations

GROUND_TRUTH_UNAVAILABLE_MESSAGE = (
    "Ground-truth evaluation unavailable – labelled tracking data required."
)


class LiveTrackingDiagnostics:
    def __init__(self) -> None:
        self.detections = 0
        self.active_track_frames = 0
        self.lost_track_frames = 0
        self.new_track_ids = 0
        self.restored_tracks = 0
        self.cross_camera_handovers = 0
        self.association_ciou_sum = 0.0
        self.association_ciou_count = 0
        self.frames = 0

    def observe(
        self,
        detections: int,
        matched: int,
        lost: int,
        new_ids: int,
        restores: int,
        handovers: int,
        mean_association_ciou: float,
    ) -> None:
        self.frames += 1
        self.detections += max(0, detections)
        self.active_track_frames += max(0, matched)
        self.lost_track_frames += max(0, lost)
        self.new_track_ids += max(0, new_ids)
        self.restored_tracks += max(0, restores)
        self.cross_camera_handovers += max(0, handovers)
        if mean_association_ciou > 0:
            self.association_ciou_sum += mean_association_ciou
            self.association_ciou_count += 1

    def snapshot(self) -> dict[str, str | int | float | bool | None]:
        mean_association_ciou = (
            round(self.association_ciou_sum / self.association_ciou_count, 3)
            if self.association_ciou_count
            else None
        )
        return {
            "ground_truth_available": False,
            "ground_truth_message": GROUND_TRUTH_UNAVAILABLE_MESSAGE,
            "detections": int(self.detections),
            "active_track_frames": int(self.active_track_frames),
            "lost_track_frames": int(self.lost_track_frames),
            "new_track_ids": int(self.new_track_ids),
            "restored_tracks": int(self.restored_tracks),
            "cross_camera_handovers": int(self.cross_camera_handovers),
            "mean_association_ciou": mean_association_ciou,
            "frames": int(self.frames),
        }
