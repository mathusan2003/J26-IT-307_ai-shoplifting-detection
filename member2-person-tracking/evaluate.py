"""Evaluate one tracking sequence against human-reviewed test annotations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.evaluation import evaluate_tracking
from src.ground_truth import get_split_assignment, sequence_to_evaluation_frames


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_prediction_document(path: Path) -> tuple[list[dict[str, object]], str | None, str | None]:
    value = _read_json(path)
    if isinstance(value, list):
        return value, None, None
    if not isinstance(value, dict) or not isinstance(value.get("frames"), list):
        raise ValueError(f"{path} must contain a frame list or a sequence object with frames")
    camera_id, sequence_id = value.get("camera_id"), value.get("sequence_id")
    if not isinstance(camera_id, str) or not camera_id.strip():
        raise ValueError(f"{path} sequence object requires camera_id")
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ValueError(f"{path} sequence object requires sequence_id")
    return value["frames"], camera_id, sequence_id


def _verified_ground_truth(
    path: Path,
    split_manifest_path: Path | None,
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    document = _read_json(path)
    if not isinstance(document, dict):
        raise ValueError("ground truth must use the reviewed sequence-object format")
    camera_id, sequence_id = document.get("camera_id"), document.get("sequence_id")
    if not isinstance(camera_id, str) or not isinstance(sequence_id, str):
        raise ValueError("ground truth requires camera_id and sequence_id")
    if split_manifest_path:
        split_manifest = _read_json(split_manifest_path)
        assigned_split = get_split_assignment(split_manifest, camera_id, sequence_id)
        if document.get("split") not in (None, assigned_split):
            raise ValueError("ground-truth split conflicts with the split manifest")
    else:
        assigned_split = document.get("split")
    if assigned_split != "test":
        raise ValueError("ground-truth sequence must be assigned to the test split")
    frames = sequence_to_evaluation_frames(document)
    return document, frames


def evaluate_files(
    predictions_path: Path,
    ground_truth_path: Path,
    *,
    iou_threshold: float = 0.5,
    occlusion_min_frames: int = 15,
    camera_id: str | None = None,
    sequence_id: str | None = None,
    split_manifest_path: Path | None = None,
) -> dict[str, Any]:
    predictions, prediction_camera, prediction_sequence = _load_prediction_document(predictions_path)
    if prediction_camera is None:
        prediction_camera, prediction_sequence = camera_id, sequence_id
    elif (camera_id and camera_id != prediction_camera) or (
        sequence_id and sequence_id != prediction_sequence
    ):
        raise ValueError("prediction metadata conflicts with the supplied camera/sequence IDs")
    if not prediction_camera or not prediction_sequence:
        return {
            "status": "unavailable",
            "ground_truth_available": False,
            "camera_id": None,
            "sequence_id": None,
            "metrics": None,
            "reason": "prediction data must identify exactly one camera and sequence",
        }

    try:
        ground_truth_document, ground_truth = _verified_ground_truth(
            ground_truth_path, split_manifest_path
        )
        if (
            ground_truth_document["camera_id"] != prediction_camera
            or ground_truth_document["sequence_id"] != prediction_sequence
        ):
            raise ValueError("prediction and ground-truth camera/sequence do not match")
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "unavailable",
            "ground_truth_available": False,
            "camera_id": prediction_camera,
            "sequence_id": prediction_sequence,
            "metrics": None,
            "reason": str(exc),
        }

    metrics = evaluate_tracking(
        predictions,
        ground_truth,
        iou_threshold=iou_threshold,
        occlusion_min_frames=occlusion_min_frames,
    )
    return {
        "status": "available",
        "ground_truth_available": True,
        "camera_id": prediction_camera,
        "sequence_id": prediction_sequence,
        "ground_truth_split": "test",
        "metrics": metrics.to_dict(),
        "unavailable_metrics": {
            "hota": "not implemented by this evaluator",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="one tracking sequence JSON file")
    parser.add_argument("ground_truth", type=Path, help="one human-reviewed sequence JSON file")
    parser.add_argument("--camera-id", help="required when predictions are a frame list without metadata")
    parser.add_argument("--sequence-id", help="required when predictions are a frame list without metadata")
    parser.add_argument("--split-manifest", type=Path, help="sequence-level train/val/test assignment JSON")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU match threshold (default: 0.5)")
    parser.add_argument("--occlusion-frames", type=int, default=15, help="minimum missed frames for recovery metric")
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation_metrics.json"))
    args = parser.parse_args(argv)
    report = evaluate_files(
        args.predictions,
        args.ground_truth,
        iou_threshold=args.iou,
        occlusion_min_frames=args.occlusion_frames,
        camera_id=args.camera_id,
        sequence_id=args.sequence_id,
        split_manifest_path=args.split_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "available" else 2


if __name__ == "__main__":
    raise SystemExit(main())
