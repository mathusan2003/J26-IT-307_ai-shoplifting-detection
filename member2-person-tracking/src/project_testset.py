"""Helpers for building and checking the larger project test set.

Everything here is about PSEUDO-LABELS. The annotation files in Dataset/cam multi-person were produced
by AI tools (and some were bulk-approved without individual checking). Nothing in this module treats
them as verified ground truth, and nothing here edits a source dataset.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

NAME_RE = re.compile(r"^(?P<group>Cam\d+)_(?P<ts>\d+)$")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------- labels
def parse_label_file(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    """Return (rows, problems). A row is (class, cx, cy, w, h) in normalised YOLO units.
    Rows with an invalid value are reported in `problems` and still returned when they parse, so the
    quality checks can count them; callers that need clean rows should use `clean_rows`."""
    problems: list[str] = []
    rows: list[tuple[int, float, float, float, float]] = []
    if not path.is_file():
        return rows, ["missing label file"]
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return rows, [f"unreadable label file: {exc}"]
    for number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            problems.append(f"line {number}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            problems.append(f"line {number}: non-numeric value")
            continue
        if not all(np.isfinite([cx, cy, w, h])):
            problems.append(f"line {number}: NaN/inf coordinate")
            continue
        rows.append((cls, cx, cy, w, h))
    return rows, problems


def box_problems(row: tuple[int, float, float, float, float]) -> list[str]:
    cls, cx, cy, w, h = row
    out = []
    if cls != 0:
        out.append(f"class {cls} is not 0 (person)")
    if w <= 0 or h <= 0:
        out.append("zero or negative width/height")
    if min(cx, cy) < 0 or max(cx, cy) > 1:
        out.append("centre outside image")
    elif cx - w / 2 < -1e-6 or cx + w / 2 > 1 + 1e-6 or cy - h / 2 < -1e-6 or cy + h / 2 > 1 + 1e-6:
        out.append("box extends outside image")
    if w > 1 or h > 1:
        out.append("box larger than image")
    if 0 < w * h < 1e-5:
        out.append("tiny box (< 0.001% of image)")
    return out


def to_xyxy(row, width: int, height: int) -> tuple[float, float, float, float]:
    _, cx, cy, w, h = row
    return ((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height)


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def duplicate_pairs(boxes: list[tuple[float, float, float, float]], threshold: float = 0.85) -> list[tuple[int, int]]:
    return [(i, j) for i in range(len(boxes)) for j in range(i + 1, len(boxes)) if iou(boxes[i], boxes[j]) >= threshold]


# --------------------------------------------------------------------------- names and sequences
def parse_name(stem: str) -> tuple[str, int] | None:
    m = NAME_RE.match(stem)
    return (m.group("group"), int(m.group("ts"))) if m else None


def split_sequences(timestamps: list[int], max_gap: int = 30) -> list[int]:
    """Sequence index for each timestamp (input need not be sorted). A gap of more than `max_gap`
    seconds starts a new sequence."""
    order = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
    ids = [0] * len(timestamps)
    seq, previous = 0, None
    for i in order:
        if previous is not None and timestamps[i] - previous > max_gap:
            seq += 1
        ids[i] = seq
        previous = timestamps[i]
    return ids


# --------------------------------------------------------------------------- near duplicates
def dhash(gray: np.ndarray, size: int = 8) -> int:
    """Difference hash of a 2-D grey image (any size)."""
    import cv2

    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def select_spread(candidates: list[dict], per_group: int, min_gap_s: int, min_hamming: int) -> list[dict]:
    """Choose up to `per_group` frames from one camera group. Each candidate needs `ts`, `hash`, `people`
    (an AI-predicted count, used only to spread the choice over quiet and busy scenes).
    Frames closer than `min_gap_s` seconds, or visually near-identical (hash distance < `min_hamming`),
    are never both chosen, so the test set contains no adjacent-frame duplicates."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c["ts"])
    # bucket by people count so busy and quiet scenes are both represented, then round-robin
    buckets: dict[int, list[dict]] = defaultdict(list)
    for c in ordered:
        buckets[min(c["people"], 6)].append(c)
    chosen: list[dict] = []
    cursors = {k: 0 for k in buckets}
    # interleave evenly through time inside each bucket
    for k in buckets:
        items = buckets[k]
        step = max(1, len(items) // max(1, per_group))
        buckets[k] = items[::step] + [x for x in items if x not in items[::step]]
    keys = sorted(buckets)
    while len(chosen) < per_group and any(cursors[k] < len(buckets[k]) for k in keys):
        for k in keys:
            while cursors[k] < len(buckets[k]):
                cand = buckets[k][cursors[k]]
                cursors[k] += 1
                if all(abs(cand["ts"] - c["ts"]) >= min_gap_s and hamming(cand["hash"], c["hash"]) >= min_hamming for c in chosen):
                    chosen.append(cand)
                    break
            if len(chosen) >= per_group:
                break
    return sorted(chosen, key=lambda c: c["ts"])


# --------------------------------------------------------------------------- annotation vs AI prediction
def compare_to_predictions(label_boxes: list, pred_boxes: list[tuple[float, float, float, float, float]],
                           match_iou: float = 0.5, strong_conf: float = 0.5) -> dict:
    """Flag where an annotation and ONE model's predictions disagree. `pred_boxes` are (x1,y1,x2,y2,conf).
    Output is a suspicion flag, not a verdict: either side may be the wrong one."""
    pairs = []
    for i, lb in enumerate(label_boxes):
        for j, pb in enumerate(pred_boxes):
            v = iou(lb, pb[:4])
            if v >= match_iou:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_l, used_p = set(), set()
    for v, i, j in pairs:
        if i not in used_l and j not in used_p:
            used_l.add(i)
            used_p.add(j)
    unmatched_pred = [pred_boxes[j] for j in range(len(pred_boxes)) if j not in used_p]
    return {
        "matched": len(used_l),
        "annotation_boxes": len(label_boxes),
        "possible_missing": [p for p in unmatched_pred if p[4] >= strong_conf],  # model sees a person, label has none
        "possible_extra": [label_boxes[i] for i in range(len(label_boxes)) if i not in used_l],  # label has a box, model sees none
    }
