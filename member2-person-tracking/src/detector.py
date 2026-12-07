"""Optional YOLOv8 person detector adapter."""
from __future__ import annotations

import sys
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()

PERSON_CLASS_ID = 0
# Default must be a checkpoint whose class 0 is named 'person'. models/yolov8n-person-track.pt and
# models/yolov8n-cam-multiperson.pt name their only class 'item', so PersonDetector refuses them
# (see outputs/dashboard_phase6/tracking_root_cause_report.md). Only compatible checkpoints belong here.
ACTIVE_WEIGHTS = "models/yolov8n.pt"
MODEL_PRIORITY = [
    ACTIVE_WEIGHTS,
    "models/yolov8n_finetuned.pt",
]


def resolve_weights(weights: str | Path | None = None, roots: Sequence[Path] | None = None) -> Path:
    """Pick the first weight file that exists, preferring an explicit path.

    Missing files fall through ``MODEL_PRIORITY``. Search roots default to the
    working directory and this component folder.
    """
    requested = Path(MODEL_PRIORITY[0] if weights is None else weights)
    search_roots = [Path.cwd(), MODULE_ROOT] if roots is None else list(roots)
    candidates: list[Path] = [requested] if requested.is_absolute() else [root / requested for root in search_roots]
    for relative in MODEL_PRIORITY:
        candidates.extend(root / relative for root in search_roots)
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate
    return requested


def is_person_box(bbox: Sequence[float], frame_width: int, frame_height: int) -> bool:
    """Keep standing, seated, and short pedestrians; drop banners, produce piles, and specks.

    Aspect ratio is width/height. Seated shoppers are often near-square (~0.7–1.4).
    Produce shelves and hanging signs are much wider than they are tall.
    """
    x1, y1, x2, y2 = (float(value) for value in bbox)
    width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
    min_height = max(18.0, 0.02 * frame_height)
    if height < min_height or width < 10:
        return False
    ratio = width / height
    if ratio < 0.14 or ratio > 1.55:
        return False
    if width * height > 0.45 * frame_width * frame_height:
        return False
    return True


def resolve_person_class_id(names: Any) -> int:
    """Return the unique class ID named ``person`` or fail closed."""
    if isinstance(names, Mapping):
        entries = list(names.items())
    elif isinstance(names, (list, tuple)):
        entries = list(enumerate(names))
    else:
        raise ValueError("checkpoint is missing usable class-name metadata")

    person_ids: list[int] = []
    seen_ids: set[int] = set()
    for raw_class_id, name in entries:
        if isinstance(raw_class_id, bool):
            raise ValueError("checkpoint class IDs must be integers")
        try:
            class_id = int(raw_class_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid checkpoint class ID: {raw_class_id!r}") from exc
        if class_id < 0 or class_id in seen_ids:
            raise ValueError(f"invalid or duplicate checkpoint class ID: {raw_class_id!r}")
        seen_ids.add(class_id)
        if isinstance(name, str) and name.strip().casefold() == "person":
            person_ids.append(class_id)

    if len(person_ids) != 1:
        classes = ", ".join(f"{key}: {value!r}" for key, value in entries)
        raise ValueError(
            "expected exactly one class named 'person'; "
            f"checkpoint metadata contains [{classes}]"
        )
    return person_ids[0]


class PersonDetector:
    """Filter YOLO predictions using the checkpoint's validated person class."""

    def __init__(
        self,
        weights: str | Path = ACTIVE_WEIGHTS,
        confidence: float = 0.20,
        imgsz: int = 1080,
        max_det: int = 300,
        nms_iou: float = 0.60,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install ultralytics to run direct YOLO detection") from exc
        path = resolve_weights(weights)
        requested = Path(weights)
        if not requested.is_file() and path != requested:
            print(f"weights not found: {weights}; using {path}")
        self.weights = path
        self.model = YOLO(str(path))
        try:
            self.person_class_id = resolve_person_class_id(getattr(self.model, "names", None))
        except ValueError as exc:
            message = f"Refusing checkpoint {path}: {exc}"
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            raise ValueError(message) from exc
        self.confidence = confidence
        self.imgsz = imgsz
        self.max_det = max_det
        self.nms_iou = nms_iou

    def detect(self, frame: Any) -> list[dict[str, object]]:
        result = self.model(
            frame,
            classes=[self.person_class_id],
            conf=self.confidence,
            iou=self.nms_iou,
            imgsz=self.imgsz,
            max_det=self.max_det,
            verbose=False,
        )[0]
        frame_h, frame_w = (frame.shape[0], frame.shape[1]) if hasattr(frame, "shape") else (1080, 1920)
        people = []
        for box in result.boxes:
            bbox = [float(value) for value in box.xyxy[0].tolist()]
            if not is_person_box(bbox, frame_w, frame_h):
                continue
            people.append({"class": "person", "confidence": float(box.conf[0]), "bbox": bbox})
        return people
