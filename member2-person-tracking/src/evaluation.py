"""MOT evaluation utilities for Component 2 research experiments.

Both arguments to :func:`evaluate_tracking` are sequences of the tracking
objects described in ``docs/api-contract.md``. Ground-truth tracks use the
same shape as predictions: ``person_id``, ``bbox``, and ``center``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from time import perf_counter
from typing import Callable, Iterable, Sequence

from .utils import as_bbox, iou


@dataclass
class TrackingMetrics:
    ground_truth_detections: int
    true_positives: int
    false_positives: int
    false_negatives: int
    id_switches: int
    idf1: float | None
    mota: float | None
    occlusion_events: int
    recovered_occlusions: int
    occlusion_recovery_rate: float
    motp: float | None = None
    id_precision: float | None = None
    id_recall: float | None = None
    hota: float | None = None
    ground_truth_available: bool = True

    def to_dict(self) -> dict[str, int | float | bool | None]:
        return asdict(self)


def _tracks_by_frame(sequence: Sequence[dict[str, object]]) -> dict[int, list[dict[str, object]]]:
    frames: dict[int, list[dict[str, object]]] = {}
    for frame_index, frame in enumerate(sequence):
        if not isinstance(frame, dict):
            raise ValueError(f"frame {frame_index} must be an object")
        frame_id = frame.get("frame_id")
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError(f"frame {frame_index} has an invalid frame_id")
        if frame_id in frames:
            raise ValueError(f"Duplicate frame_id: {frame_id}")
        tracks = frame.get("tracks", [])
        if not isinstance(tracks, list):
            raise ValueError(f"frame {frame_id} tracks must be a list")
        seen_ids: set[int] = set()
        seen_boxes: set[tuple[float, float, float, float]] = set()
        for track_index, track in enumerate(tracks):
            if not isinstance(track, dict):
                raise ValueError(f"frame {frame_id} track {track_index} must be an object")
            person_id = track.get("person_id")
            if isinstance(person_id, bool) or not isinstance(person_id, int) or person_id < 1:
                raise ValueError(f"frame {frame_id} track {track_index} has an invalid person_id")
            if person_id in seen_ids:
                raise ValueError(f"frame {frame_id} has duplicate person_id {person_id}")
            seen_ids.add(person_id)
            raw_bbox = track.get("bbox")
            if (
                not isinstance(raw_bbox, (list, tuple))
                or len(raw_bbox) != 4
                or any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    for value in raw_bbox
                )
            ):
                raise ValueError(f"frame {frame_id} track {track_index} has an invalid bbox")
            try:
                bbox = tuple(float(value) for value in as_bbox(raw_bbox))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"frame {frame_id} track {track_index} has an invalid bbox") from exc
            if not all(math.isfinite(value) for value in bbox):
                raise ValueError(f"frame {frame_id} track {track_index} bbox must be finite")
            if bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise ValueError(f"frame {frame_id} track {track_index} bbox must have positive area")
            if bbox in seen_boxes:
                raise ValueError(f"frame {frame_id} contains duplicate bounding boxes")
            seen_boxes.add(bbox)
        frames[frame_id] = tracks
    return frames


def _maximum_weight_assignment(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Return a maximum-weight one-to-one assignment for a rectangular matrix."""
    row_count = len(weights)
    column_count = max((len(row) for row in weights), default=0)
    if not row_count or not column_count:
        return []
    if any(len(row) != column_count for row in weights):
        raise ValueError("assignment weight matrix must be rectangular")
    size = max(row_count, column_count)
    maximum = max((value for row in weights for value in row), default=0.0)
    cost = [
        [
            maximum - weights[row][column]
            if row < row_count and column < column_count
            else maximum
            for column in range(size)
        ]
        for row in range(size)
    ]
    u, v, matched_column, way = [0.0] * (size + 1), [0.0] * (size + 1), [0] * (size + 1), [0] * (size + 1)
    for row in range(1, size + 1):
        matched_column[0], column0 = row, 0
        min_value, used = [float("inf")] * (size + 1), [False] * (size + 1)
        while True:
            used[column0] = True
            row0, delta, next_column = matched_column[column0], float("inf"), 0
            for column in range(1, size + 1):
                if not used[column]:
                    current = cost[row0 - 1][column - 1] - u[row0] - v[column]
                    if current < min_value[column]:
                        min_value[column], way[column] = current, column0
                    if min_value[column] < delta:
                        delta, next_column = min_value[column], column
            for column in range(size + 1):
                if used[column]:
                    u[matched_column[column]] += delta
                    v[column] -= delta
                else:
                    min_value[column] -= delta
            column0 = next_column
            if matched_column[column0] == 0:
                break
        while True:
            previous_column = way[column0]
            matched_column[column0] = matched_column[previous_column]
            column0 = previous_column
            if column0 == 0:
                break
    return [
        (row - 1, column - 1)
        for column, row in enumerate(matched_column[1:], start=1)
        if row <= row_count and column <= column_count
    ]


def _match_frame(
    ground_truth: Sequence[dict[str, object]], predicted: Sequence[dict[str, object]], threshold: float
) -> tuple[list[tuple[dict[str, object], dict[str, object], float]], int, int]:
    """Match boxes by maximum total IoU above threshold; each box is used once."""
    overlaps = [
        [iou(as_bbox(gt["bbox"]), as_bbox(pred["bbox"])) for pred in predicted]
        for gt in ground_truth
    ]
    eligible = [
        [overlap if overlap >= threshold else 0.0 for overlap in row]
        for row in overlaps
    ]
    matches = [
        (ground_truth[gt_index], predicted[pred_index], overlaps[gt_index][pred_index])
        for gt_index, pred_index in _maximum_weight_assignment(eligible)
        if eligible[gt_index][pred_index] > 0
    ]
    return matches, len(predicted) - len(matches), len(ground_truth) - len(matches)


def _identity_true_positives(counts: dict[tuple[int, int], int]) -> int:
    """Find the one-to-one GT/predicted identity assignment with most matches."""
    ground_truth_ids = sorted({pair[0] for pair in counts})
    prediction_ids = sorted({pair[1] for pair in counts})
    weights = [
        [counts.get((gt_id, prediction_id), 0) for prediction_id in prediction_ids]
        for gt_id in ground_truth_ids
    ]
    return sum(weights[row][column] for row, column in _maximum_weight_assignment(weights))


def evaluate_tracking(
    predictions: Sequence[dict[str, object]],
    ground_truth: Sequence[dict[str, object]],
    iou_threshold: float = 0.5,
    occlusion_min_frames: int = 15,
) -> TrackingMetrics:
    """Calculate clear, report-ready MOT metrics for one ordered sequence.

    IDF1 here uses detection-level identity matches (IDTP) over all frames;
    predictions must use the persistent IDs produced by this component.
    Occlusion recovery measures GT identities that are unmatched for at least
    ``occlusion_min_frames`` then matched again with their pre-gap tracker ID.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    if occlusion_min_frames < 1:
        raise ValueError("occlusion_min_frames must be at least 1")
    if not ground_truth:
        raise ValueError("ground truth must contain at least one frame")
    predicted_by_frame = _tracks_by_frame(predictions)
    truth_by_frame = _tracks_by_frame(ground_truth)
    true_positives = false_positives = false_negatives = id_switches = 0
    matched_iou_sum = 0.0
    previous_prediction_id: dict[int, int] = {}
    identity_matches: defaultdict[tuple[int, int], int] = defaultdict(int)
    missing_streak: defaultdict[int, int] = defaultdict(int)
    pre_occlusion_id: dict[int, int] = {}
    occlusion_events = recovered = 0

    for frame_id in sorted(set(predicted_by_frame) | set(truth_by_frame)):
        truth = truth_by_frame.get(frame_id, [])
        predicted = predicted_by_frame.get(frame_id, [])
        matches, fp, fn = _match_frame(truth, predicted, iou_threshold)
        true_positives += len(matches)
        false_positives += fp
        false_negatives += fn
        matched_truth_ids = {int(gt["person_id"]) for gt, _, _ in matches}
        for gt in truth:
            identity = int(gt["person_id"])
            if identity not in matched_truth_ids:
                missing_streak[identity] += 1
                if missing_streak[identity] == occlusion_min_frames and identity in previous_prediction_id:
                    pre_occlusion_id[identity] = previous_prediction_id[identity]
                    occlusion_events += 1
        matched_iou_sum += sum(overlap for _, _, overlap in matches)
        for gt, prediction, _ in matches:
            identity, predicted_id = int(gt["person_id"]), int(prediction["person_id"])
            identity_matches[(identity, predicted_id)] += 1
            if identity in pre_occlusion_id:
                recovered += int(pre_occlusion_id.pop(identity) == predicted_id)
            elif identity in previous_prediction_id and previous_prediction_id[identity] != predicted_id:
                id_switches += 1
            previous_prediction_id[identity] = predicted_id
            missing_streak[identity] = 0

    identity_tp = _identity_true_positives(identity_matches)
    predicted_detections = true_positives + false_positives
    total_truth = true_positives + false_negatives
    identity_fp, identity_fn = predicted_detections - identity_tp, total_truth - identity_tp
    idf1_denominator = 2 * identity_tp + identity_fp + identity_fn
    idf1 = 2 * identity_tp / idf1_denominator if idf1_denominator else None
    id_precision_denominator = identity_tp + identity_fp
    id_recall_denominator = identity_tp + identity_fn
    id_precision = identity_tp / id_precision_denominator if id_precision_denominator else None
    id_recall = identity_tp / id_recall_denominator if id_recall_denominator else None
    mota = (
        1 - (false_positives + false_negatives + id_switches) / total_truth
        if total_truth
        else None
    )
    motp = matched_iou_sum / true_positives if true_positives else None
    return TrackingMetrics(total_truth, true_positives, false_positives, false_negatives, id_switches,
                           idf1, mota, occlusion_events, recovered,
                           recovered / occlusion_events if occlusion_events else 0.0,
                           motp=motp, id_precision=id_precision, id_recall=id_recall, hota=None)


def measure_fps(process_frame: Callable[[object], object], frames: Iterable[object], warmup_frames: int = 10) -> float:
    """Measure processing FPS after optional warm-up frames."""
    iterator = iter(frames)
    for _ in range(warmup_frames):
        try:
            process_frame(next(iterator))
        except StopIteration:
            return 0.0
    count = 0
    start = perf_counter()
    for frame in iterator:
        process_frame(frame)
        count += 1
    elapsed = perf_counter() - start
    return count / elapsed if elapsed and count else 0.0
