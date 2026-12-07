"""Preview lookup for the dashboard's video quality selector.

Previews are created by ``scripts/build_video_previews.py`` and listed in
``outputs/dashboard_video_previews/video_manifest.csv``. This module only reads them. A preview
is offered only when its manifest row says it converted or passed validation AND its file exists.
Originals are never modified here.
"""
from __future__ import annotations

import csv
import functools
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PREVIEW_ROOT = ROOT / "outputs" / "dashboard_video_previews"
MANIFEST = PREVIEW_ROOT / "video_manifest.csv"
QUALITIES = ("720p", "480p")
QUALITY_LABELS = {"original": "Original quality", "720p": "720p HD", "480p": "480p Low"}
VALID_STATUSES = {"converted", "skipped_valid_existing"}
VIEWING_NOTE = (
    "Lower-resolution previews are for viewing and demonstration. Final model evaluation "
    "always uses the original video."
)


def _manifest_rows(manifest: Path = MANIFEST) -> list[dict[str, str]]:
    if not manifest.is_file():
        return []
    with manifest.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def preview_for(source_name: str, quality: str, manifest: Path = MANIFEST, root: Path = ROOT) -> dict[str, Any] | None:
    """Return the usable preview for a source and quality, or None."""
    if quality not in QUALITIES:
        return None
    for row in _manifest_rows(manifest):
        if row.get("source_name") != source_name or row.get("quality") != quality:
            continue
        if row.get("status") not in VALID_STATUSES or not row.get("preview_path"):
            return None
        path = root / row["preview_path"]
        if not path.is_file():
            return None
        return {
            "quality": quality,
            "path": path,
            "resolution": row.get("preview_resolution") or "",
            "fps": row.get("preview_fps") or "",
            "frames": row.get("preview_frames") or "",
            "duration_s": row.get("preview_duration_s") or "",
            "size_bytes": path.stat().st_size,
        }
    return None


@functools.lru_cache(maxsize=256)
def _probe_original(path_str: str, mtime: float, size: int) -> dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        cap.release()
        return {"resolution": "", "fps": "", "frames": "", "duration_s": ""}
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return {"resolution": f"{w}x{h}", "fps": round(fps, 3), "frames": frames,
            "duration_s": round(frames / fps, 3) if fps else ""}


def original_info(path: Path) -> dict[str, Any]:
    stat = path.stat()
    info = _probe_original(str(path), stat.st_mtime, stat.st_size)
    return {"quality": "original", "path": path, "size_bytes": stat.st_size, **info}


def source_options(path: Path, manifest: Path = MANIFEST, root: Path = ROOT) -> dict[str, Any]:
    """Qualities available for one original video (the original is always available)."""
    options: dict[str, Any] = {"original": original_info(path)}
    for quality in QUALITIES:
        found = preview_for(path.name, quality, manifest, root)
        if found:
            options[quality] = found
    return options


def summary_for_listing(path: Path) -> dict[str, Any]:
    """Compact form for /api/sources: which qualities exist and their sizes."""
    options = source_options(path)
    out: dict[str, Any] = {}
    for key, info in options.items():
        out[key] = {"label": QUALITY_LABELS[key], "resolution": info.get("resolution", ""),
                    "size_bytes": info.get("size_bytes"), "fps": info.get("fps"),
                    "duration_s": info.get("duration_s")}
    out["default"] = "480p" if "480p" in options else "original"
    return out
