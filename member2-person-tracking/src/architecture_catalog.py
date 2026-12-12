"""YOLO architecture / version choices and checkpoint architecture identification.

Identification reads the architecture that is recorded inside a loaded checkpoint (depth and width
multiples plus the block types in the network). It never trusts the filename. Nothing here downloads
weights, trains a model or changes a checkpoint.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

# Ultralytics scale multiples (depth, width) per family. Source: Ultralytics model YAML definitions.
SCALE_MULTIPLES = {
    "YOLOv8": {"n": (0.33, 0.25), "s": (0.33, 0.50), "m": (0.67, 0.75), "l": (1.00, 1.00), "x": (1.00, 1.25)},
    "YOLO11": {"n": (0.50, 0.25), "s": (0.50, 0.50), "m": (0.50, 1.00), "l": (1.00, 1.00), "x": (1.00, 1.50)},
    # YOLO26 checkpoints record a 'scale' letter and an end-to-end (NMS-free) head instead of depth/width
    # multiples, so they are identified separately below. Only the nano size is catalogued (the one verified).
    "YOLO26": {"n": (0.50, 0.25)},
}
# Approximate published checkpoint sizes in MB (for display only; the local file size is always shown).
APPROX_SIZE_MB = {
    ("YOLOv8", "n"): 6.2, ("YOLOv8", "s"): 21.5, ("YOLOv8", "m"): 49.7, ("YOLOv8", "l"): 83.7, ("YOLOv8", "x"): 130.5,
    ("YOLO26", "n"): 5.3, ("YOLO11", "n"): 5.4, ("YOLO11", "s"): 18.4, ("YOLO11", "m"): 38.8, ("YOLO11", "l"): 49.0, ("YOLO11", "x"): 109.3,
}
FAMILY_BLOCK = {"YOLOv8": "C2f", "YOLO11": "C3k2"}  # YOLO26 also uses C3k2; it is told apart by its end-to-end head
TOLERANCE = 0.005


def identify_architecture(network: Any) -> tuple[str | None, str | None]:
    """Return (family, scale) from a loaded Ultralytics network, or (None, None) if not recognised."""
    yaml_cfg = getattr(network, "yaml", None) or {}
    scale = yaml_cfg.get("scale")
    if yaml_cfg.get("end2end") is True and scale in SCALE_MULTIPLES["YOLO26"]:
        return "YOLO26", scale
    depth = yaml_cfg.get("depth_multiple")
    width = yaml_cfg.get("width_multiple")
    if depth is None or width is None:
        return None, None
    block_names = {type(module).__name__ for module in network.modules()}
    family = next((name for name, block in FAMILY_BLOCK.items() if block in block_names), None)
    if family is None:
        return None, None
    for scale, (d, w) in SCALE_MULTIPLES[family].items():
        if abs(float(depth) - d) < TOLERANCE and abs(float(width) - w) < TOLERANCE:
            return family, scale
    return family, None


CHOICES: tuple[dict[str, Any], ...] = tuple(
    {
        "id": f"{family}{scale}",
        "family": family,
        "scale": scale,
        "label": f"{family}{scale}",
        "approx_size_mb": APPROX_SIZE_MB[(family, scale)],
        "weights_rel": f"models/{family.lower()}{scale}.pt",
        "gpu_note": "CPU possible but slow; RTX 3050 6 GB is sufficient for one model at a time.",
        "status_note": "Optional future extension; not verified with the installed Ultralytics." if family == "YOLO11" else "",
    }
    for family in SCALE_MULTIPLES
    for scale in SCALE_MULTIPLES[family]
)


def choice_status(choice: dict[str, Any], root: Path) -> dict[str, Any]:
    """Local availability only. Never downloads."""
    path = root / choice["weights_rel"]
    local = path.is_file()
    return {
        **choice,
        "local_weights": choice["weights_rel"] if local else None,
        "local_size_mb": round(path.stat().st_size / 1024**2, 2) if local else None,
        "availability": "Available locally" if local else "Download required",
        "download_approval": "Not started. Needs your approval before any download." if not local else "",
    }


def architecture_payload(root: Path) -> list[dict[str, Any]]:
    return [choice_status(choice, root) for choice in CHOICES]


def parse_choice(text: str | None) -> tuple[str, str] | None:
    """'YOLOv8n' -> ('YOLOv8', 'n'). None or blank means no architecture constraint."""
    if not text or not text.strip():
        return None
    for family in SCALE_MULTIPLES:
        if text.strip().upper().startswith(family.upper()):
            scale = text.strip()[len(family):].lower()
            if scale in SCALE_MULTIPLES[family]:
                return family, scale
    raise ValueError(f"Unknown architecture '{text}'. Choose one of: " + ", ".join(c["label"] for c in CHOICES))
