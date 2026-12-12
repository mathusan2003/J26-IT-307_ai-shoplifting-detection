"""Discover and validate YOLO checkpoints for the dashboard model selector.

Read-only: checkpoints are opened on the CPU to read their metadata. Nothing is
written, copied or moved, and no model is placed on the GPU here.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .detector import resolve_person_class_id

ROOT = Path(__file__).resolve().parents[1]

# Approved checkpoint locations (relative to the component folder). Only these
# patterns are scanned, and a selection must match one of the discovered entries.
APPROVED_PATTERNS = (
    "models/*.pt",
    "outputs/cam_group_experiment_20261207/runs/*/weights/*.pt",
    "outputs/ai_pseudo_audit_20261201/training/*/weights/*.pt",
    "outputs/yolotunev1/weights/best.pt",
    "outputs/combinefinev1/weights/best.pt",
)
# Friendly names for checkpoints whose file name (best.pt) is not self-describing.
DISPLAY_NAMES = {
    "outputs/yolotunev1/weights/best.pt": "YOLO26n \u2014 yolotunev1",
    "outputs/combinefinev1/weights/best.pt": "YOLO26n \u2014 combinefinev1",
}
EXCLUDED_DIR_NAMES = {"backup", "quarantine", ".venv"}

_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()


class ModelRejected(ValueError):
    """Raised when a checkpoint is not an approved or compatible person detector."""


def discover_checkpoints(root: Path = ROOT) -> list[str]:
    """Return approved checkpoint paths, relative to ``root``, using forward slashes."""
    found: set[str] = set()
    for pattern in APPROVED_PATTERNS:
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part.lower() in EXCLUDED_DIR_NAMES for part in rel.parts):
                continue
            found.add(rel.as_posix())
    return sorted(found)


def _class_names_as_dict(names: Any) -> dict[str, str]:
    if isinstance(names, dict):
        return {str(key): str(value) for key, value in names.items()}
    if isinstance(names, (list, tuple)):
        return {str(index): str(value) for index, value in enumerate(names)}
    return {}


def describe_checkpoint(rel_path: str, root: Path = ROOT) -> dict[str, Any]:
    """Read one checkpoint's metadata (cached by path, size and modification time)."""
    path = (root / rel_path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        return dict(cached)

    info: dict[str, Any] = {
        "id": rel_path,
        "file": path.name,
        "display_name": DISPLAY_NAMES.get(rel_path, path.name),
        "path": rel_path,
        "size_bytes": stat.st_size,
        "size_mb": round(stat.st_size / 1024**2, 2),
        "architecture": None,
        "task": None,
        "class_count": 0,
        "class_names": {},
        "person_class_id": None,
        "compatible": False,
        "reason": "",
        "architecture_family": None,
        "architecture_scale": None,
    }
    try:
        from ultralytics import YOLO

        from .architecture_catalog import identify_architecture

        model = YOLO(str(path))  # CPU load: metadata only
        info["task"] = getattr(model, "task", None)
        info["architecture"] = type(getattr(model, "model", None)).__name__ or None
        info["architecture_family"], info["architecture_scale"] = identify_architecture(getattr(model, "model", None))
        names = _class_names_as_dict(getattr(model, "names", None))
        info["class_names"] = names
        info["class_count"] = len(names)
        del model
    except Exception as exc:  # noqa: BLE001 - reported to the viewer, not raised
        info["reason"] = f"Could not read checkpoint: {type(exc).__name__}: {exc}"
        return _store(key, info)

    try:
        raw = {int(k): v for k, v in info["class_names"].items()}
        info["person_class_id"] = resolve_person_class_id(raw)
        info["compatible"] = True
        info["reason"] = f"Compatible: one class named 'person' at index {info['person_class_id']}"
    except ValueError as exc:
        names_text = ", ".join(f"{k}: '{v}'" for k, v in info["class_names"].items()) or "none"
        info["reason"] = f"Incompatible: {exc}. Classes found: [{names_text}]"
    return _store(key, info)


def _store(key: tuple[str, int, int], info: dict[str, Any]) -> dict[str, Any]:
    with _CACHE_LOCK:
        _CACHE[key] = dict(info)
    return info


def list_models(root: Path = ROOT) -> list[dict[str, Any]]:
    return [describe_checkpoint(rel, root) for rel in discover_checkpoints(root)]


def validate_selection(rel_path: str, root: Path = ROOT, architecture: str | None = None) -> dict[str, Any]:
    """Return the metadata for an approved, compatible checkpoint or raise ModelRejected.

    If ``architecture`` (for example 'YOLOv8n') is given, the checkpoint's identified architecture
    must match it. A contradictory selection is rejected, never loaded.
    """
    from .architecture_catalog import parse_choice

    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ModelRejected("No model selected.")
    normalised = rel_path.replace("\\", "/").strip()
    if normalised not in discover_checkpoints(root):
        raise ModelRejected(f"'{normalised}' is not an approved checkpoint location.")
    info = describe_checkpoint(normalised, root)
    if not info["compatible"]:
        raise ModelRejected(info["reason"])
    try:
        expected = parse_choice(architecture)
    except ValueError as exc:
        raise ModelRejected(str(exc)) from exc
    if expected is not None:
        actual = (info.get("architecture_family"), info.get("architecture_scale"))
        if actual[0] is None or actual[1] is None:
            raise ModelRejected(
                f"Architecture not identified for '{normalised}'; cannot load it as {expected[0]}{expected[1]}."
            )
        if actual != expected:
            raise ModelRejected(
                f"Architecture mismatch: '{normalised}' is {actual[0]}{actual[1]} but "
                f"{expected[0]}{expected[1]} was selected. Choose a matching checkpoint or change the architecture."
            )
    info["abs_path"] = str((root / normalised).resolve())
    return info
