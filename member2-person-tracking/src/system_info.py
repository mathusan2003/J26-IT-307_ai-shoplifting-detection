"""Developer-mode system information. Everything here is read from real files and live state.

Nothing is invented: a value that a checkpoint or report does not record is reported as
"not recorded". Pseudo-label and user-attested results are labelled as such and are never presented as
verified accuracy.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "dashboard_data"
SETTINGS_PATH = DATA_DIR / "settings.json"
NOT_RECORDED = "Not recorded"

DEFAULT_SETTINGS = {
    "developer_name": "",
    "project_title": "AI Shoplifting Detection System",
    "project_description": "CCTV person detection, tracking and occupancy counting for retail shops.",
    "component": "Member 2 - Person Detection and Tracking",
    "development_status": "In development",
    "software_version": "",
    "development_date": "",
    "credits": "",
}
EDITABLE_FIELDS = tuple(DEFAULT_SETTINGS)
MAX_FIELD_LENGTH = 600
_settings_lock = threading.Lock()


# ---------------------------------------------------------------------------- settings
def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    data = dict(DEFAULT_SETTINGS)
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        data.update({k: v for k, v in stored.items() if k in DEFAULT_SETTINGS and isinstance(v, str)})
    except (OSError, ValueError):
        pass
    return data


def save_settings(update: dict[str, Any], path: Path = SETTINGS_PATH) -> dict[str, Any]:
    """Validate and store editable developer/project fields. Unknown keys are refused."""
    unknown = set(update) - set(EDITABLE_FIELDS)
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    clean = {}
    for key, value in update.items():
        if not isinstance(value, str):
            raise ValueError(f"{key} must be text")
        if len(value) > MAX_FIELD_LENGTH:
            raise ValueError(f"{key} is longer than {MAX_FIELD_LENGTH} characters")
        clean[key] = value.strip()
    with _settings_lock:
        data = load_settings(path)
        data.update(clean)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    return data


def _package_versions() -> dict[str, str]:
    from importlib import metadata

    out = {"Python": sys.version.split()[0]}
    for label, name in (("Ultralytics (YOLO)", "ultralytics"), ("PyTorch", "torch"), ("OpenCV", "opencv-python-headless"),
                        ("FastAPI", "fastapi"), ("NumPy", "numpy")):
        try:
            out[label] = metadata.version(name)
        except metadata.PackageNotFoundError:
            if name == "opencv-python-headless":
                try:
                    out[label] = metadata.version("opencv-python")
                except metadata.PackageNotFoundError:
                    out[label] = "not installed"
            else:
                out[label] = "not installed"
    try:
        package = json.loads((ROOT / "dashboard" / "package.json").read_text(encoding="utf-8"))
        deps = {**package.get("dependencies", {}), **package.get("devDependencies", {})}
        out["React"] = deps.get("react", NOT_RECORDED)
        out["Vite"] = deps.get("vite", NOT_RECORDED)
    except (OSError, ValueError):
        pass
    return out


def developer_info(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    settings = load_settings(path)
    return {
        "settings": settings,
        "display": {k: (v or "Not set") for k, v in settings.items()},
        "technologies": _package_versions(),
        "editable_fields": list(EDITABLE_FIELDS),
    }


# ---------------------------------------------------------------------------- model
_ckpt_cache: dict[tuple[str, float], dict[str, Any]] = {}


def _read_checkpoint(path: Path) -> dict[str, Any]:
    key = (str(path), path.stat().st_mtime)
    if key in _ckpt_cache:
        return _ckpt_cache[key]
    import torch

    # Only checkpoints that the model registry approved are ever passed here.
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    train_args = ckpt.get("train_args") if isinstance(ckpt, dict) else None
    info = {
        "train_args": dict(train_args) if isinstance(train_args, dict) else None,
        "date": ckpt.get("date") if isinstance(ckpt, dict) else None,
        "version": ckpt.get("version") if isinstance(ckpt, dict) else None,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "model_args": dict(getattr(ckpt.get("model"), "args", None) or {}) if isinstance(ckpt, dict) else {},
    }
    _ckpt_cache[key] = info
    return info


def classify_source(rel_path: str, train_args: dict | None) -> tuple[str, str]:
    """('pretrained' | 'project-trained' | 'unknown', explanation) from what the checkpoint really records."""
    data = str((train_args or {}).get("data") or "")
    if not train_args:
        return "unknown", "The checkpoint does not record how it was trained."
    if "coco" in data.lower():
        return "pretrained", f"Trained by the model vendor on {Path(data).name} (COCO, 80 classes). Not trained on this project's data."
    return "project-trained", f"Trained with dataset config {Path(data).name or NOT_RECORDED}."


def model_info(live_state: dict[str, Any] | None = None) -> dict[str, Any]:
    from .architecture_catalog import identify_architecture  # noqa: F401  (kept for parity with registry)
    from .model_registry import DISPLAY_NAMES, describe_checkpoint, list_models

    live_model = (live_state or {}).get("model") or {}
    active_rel = live_model.get("path")
    registry = {m["path"]: m for m in list_models()}
    rows = []
    for rel, meta in registry.items():
        row = _model_row(rel, meta, DISPLAY_NAMES, is_active=(rel == active_rel))
        rows.append(row)
    active = next((r for r in rows if r["is_active"]), None)
    return {"active": active, "models": rows,
            "note": "Read from the model registry and the checkpoint files. Fields a checkpoint does not record are shown as 'Not recorded'."}


def _model_row(rel: str, meta: dict[str, Any], display_names: dict[str, str], is_active: bool) -> dict[str, Any]:
    path = ROOT / rel
    ckpt: dict[str, Any] = {}
    error = None
    try:
        ckpt = _read_checkpoint(path)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    args = ckpt.get("train_args") or {}
    kind, kind_note = classify_source(rel, ckpt.get("train_args"))
    family, scale = meta.get("architecture_family"), meta.get("architecture_scale")
    return {
        "is_active": is_active,
        "display_name": display_names.get(rel, path.name),
        "checkpoint_file": path.name,
        "checkpoint_path": rel,
        "size_mb": meta.get("size_mb"),
        "architecture": f"{family}{scale}" if family and scale else (meta.get("architecture") or NOT_RECORDED),
        "ultralytics_version_that_saved_it": ckpt.get("version") or NOT_RECORDED,
        "class_count": meta.get("class_count"),
        "class_names": meta.get("class_names"),
        "person_class_id": meta.get("person_class_id"),
        "input_image_size": args.get("imgsz") or (ckpt.get("model_args") or {}).get("imgsz") or NOT_RECORDED,
        "compatible": bool(meta.get("compatible")),
        "compatibility_reason": meta.get("reason"),
        "source_type": kind,
        "source_note": kind_note,
        "training_dataset": args.get("data") or NOT_RECORDED,
        "training_date": ckpt.get("date") or NOT_RECORDED,
        "training_configuration": {k: args.get(k) for k in ("epochs", "batch", "imgsz", "optimizer", "lr0", "seed", "model")
                                    if args.get(k) is not None} or NOT_RECORDED,
        "metadata_error": error,
    }


# ---------------------------------------------------------------------------- pipeline / tracking
def pipeline_stages() -> list[dict[str, Any]]:
    """Honest status per pipeline stage. 'implemented' only for things that run in the live loop."""
    return [
        {"stage": "CCTV Input", "status": "implemented", "detail": "Video files and the laptop webcam. IP/RTSP camera inputs are not implemented."},
        {"stage": "Frame Preprocessing", "status": "implemented", "detail": "Resize/letterbox to the detector input size inside Ultralytics; optional lower-resolution preview playback."},
        {"stage": "YOLO Person Detection", "status": "implemented", "detail": "Ultralytics YOLO restricted to the person class, confidence threshold and NMS IoU 0.60 (end-to-end models skip NMS)."},
        {"stage": "Bounding Box Filtering", "status": "implemented", "detail": "Person-class filter, confidence threshold, implausible-box rejection."},
        {"stage": "ByteTrack", "status": "implemented", "detail": "Project ByteTrack-style tracker (src/tracker.py): high/low confidence association with CIoU cost."},
        {"stage": "Kalman Filter", "status": "implemented", "detail": "Constant-velocity Kalman prediction per track, so a track survives missed detections."},
        {"stage": "Person Identity Tracking", "status": "implemented", "detail": "Persistent track IDs, lost/terminated states, short re-entry reuse."},
        {"stage": "Automatic Occupancy Counting", "status": "implemented", "detail": "Camera-view entry/exit counting from track history (src/occupancy.py); no entry/exit zones."},
        {"stage": "Camera Health Monitoring", "status": "implemented", "detail": "Covered, blocked, blurred, moved, frozen, dark and disconnected camera detection (src/camera_health.py)."},
        {"stage": "Analytics and Dashboard", "status": "implemented", "detail": "Live analytics, CSV/PDF export, three viewing modes."},
        {"stage": "Learned ReID model", "status": "not implemented", "detail": "No ReID network is used."},
        {"stage": "Reliable cross-camera identity", "status": "experimental", "detail": "Track IDs can be carried across consecutive clips with a colour-histogram match. Not validated."},
        {"stage": "Live IP/RTSP cameras", "status": "planned", "detail": "Not available yet."},
    ]


def tracking_info() -> dict[str, Any]:
    config: dict[str, Any] = {}
    path = ROOT / "configs" / "tracker_config.yaml"
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                key, value = line.split(":", 1)
                config[key.strip()] = value.strip()
    except OSError:
        pass
    return {
        "algorithm": "ByteTrack-style (project implementation, src/tracker.py)",
        "configuration_file": "configs/tracker_config.yaml",
        "configuration": config or NOT_RECORDED,
        "association_method": "CIoU cost between Kalman-predicted and detected boxes, high- then low-confidence passes, plus a motion fallback.",
        "kalman_filter": "Per-track constant-velocity filter on box centre/size (src/kalman_filter.py, src/tracker.py).",
        "track_persistence": {"max_missed_frames": config.get("max_missed_frames", NOT_RECORDED),
                              "reentry_frames": config.get("reentry_frames", NOT_RECORDED)},
        "occlusion_recovery": "Kalman hold while a track is temporarily lost, then short re-entry reuse of the same ID. Occupancy counting keeps occluded people counted until they are confirmed to have left.",
        "reid_status": "Not implemented as a model. A lightweight colour-histogram appearance check supports re-entry (experimental).",
        "cross_camera_handover": "Experimental: IDs can be preserved across consecutive clips; counts are still per camera.",
    }


# ---------------------------------------------------------------------------- evaluation
EVAL_FILES = [
    # (model, split, relative path, trust label)
    ("yolotunev1", "CrowdHuman held-out test", "outputs/yolotunev1/eval_test.json", "Human-annotated public dataset (CrowdHuman). Not this project's cameras."),
    ("yolotunev1", "CrowdHuman validation", "outputs/yolotunev1/eval_val.json", "Human-annotated; also used to choose the best epoch."),
    ("combinefinev1", "CrowdHuman held-out test", "outputs/combinefinev1/eval_crowdhuman_test.json", "Human-annotated public dataset (CrowdHuman). Not this project's cameras."),
    ("yolotunev1", "Project test (46 images)", "outputs/yolotunev1/eval_project_test.json", "USER-ATTESTED AI pseudo-labels, not human-verified. Not accuracy."),
    ("combinefinev1", "Project test (46 images)", "outputs/combinefinev1/eval_project_test.json", "USER-ATTESTED AI pseudo-labels, not human-verified. Not accuracy."),
]
REPORT_FILES = [
    ("yolotunev1 final report", "outputs/yolotunev1/FINAL_REPORT.md"),
    ("yolotunev1 dataset report", "outputs/yolotunev1/dataset_report.md"),
    ("Model comparison report", "outputs/yolotunev1_and_combinefinev1/FINAL_COMPARISON_REPORT.md"),
    ("combinefinev1 dataset report", "outputs/combinefinev1/combined_dataset_report.md"),
    ("Human verification audit", "outputs/combinefinev1/human_verification_audit.md"),
    ("Occupancy counting report", "outputs/occupancy_counting_report.md"),
]


def evaluation_info(live_state: dict[str, Any] | None = None) -> dict[str, Any]:
    from .model_comparison import load_comparisons

    results = []
    for model, split, rel, trust in EVAL_FILES:
        path = ROOT / rel
        row = {"model": model, "split": split, "file": rel, "trust": trust, "available": path.is_file()}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                overall = data.get("overall", {})
                row.update({"images": overall.get("images"), "ground_truth_boxes": data.get("total_gt_boxes"),
                            **{k: round(float(overall[k]), 4) for k in ("precision", "recall", "mAP50", "mAP50-95") if k in overall}})
            except (OSError, ValueError, TypeError) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)
    diagnostics = (live_state or {}).get("tracking_diagnostics") or {}
    return {
        "detection_results": results,
        "reports": [{"name": name, "file": rel, "available": (ROOT / rel).is_file()} for name, rel in REPORT_FILES],
        "tracking_ground_truth": {
            "available": bool(diagnostics.get("ground_truth_available")),
            "message": diagnostics.get("ground_truth_message") or "Ground-truth tracking evaluation is unavailable: no verified tracking labels exist.",
            "note": "MOTA, MOTP, IDF1 and HOTA are shown only when valid verified ground truth exists. They are not computed from AI pseudo-labels.",
        },
        "comparisons": load_comparisons(),
    }


# ---------------------------------------------------------------------------- performance
def performance_info(live_state: dict[str, Any] | None, system: dict[str, Any]) -> dict[str, Any]:
    state = live_state or {}
    pipeline = state.get("pipeline") or {}
    playback = state.get("playback") or {}
    cuda: dict[str, Any] = {"available": None, "device": None}
    try:
        import torch

        cuda["available"] = bool(torch.cuda.is_available())
        cuda["device"] = torch.cuda.get_device_name(0) if cuda["available"] else None
        cuda["torch_version"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    return {
        "fps": state.get("fps"), "latency_ms": state.get("latency_ms"),
        "detect_fps": pipeline.get("detect_fps"),
        "model_inference_ms": round(1000.0 / pipeline["detect_fps"], 1) if pipeline.get("detect_fps") else None,
        "video_resolution": playback.get("resolution"), "camera": state.get("camera"), "source": state.get("source"),
        "system": system, "cuda": cuda,
        "sampled_at": datetime.now().isoformat(timespec="seconds"),
    }
