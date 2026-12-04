"""Combine audit, dataset, training, and tracking reports for one experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required report data is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def build_report(experiment_root: Path) -> Path:
    experiment_root = experiment_root.resolve()
    audit = _read_json(experiment_root / "detailed_audit_summary.json")
    quality = _read_json(
        experiment_root / "experimental_dataset" / "quality_report.json"
    )
    training = _read_json(
        experiment_root
        / "training"
        / "yolov8n_pseudo_20261201"
        / "training_summary.json"
    )
    training_csv = experiment_root / "training" / "yolov8n_pseudo_20261201" / "results.csv"
    with training_csv.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Training metrics are empty: {training_csv}")
    best_row = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    best_validation_metrics = {
        "epoch": int(float(best_row["epoch"])),
        "precision": float(best_row["metrics/precision(B)"]),
        "recall": float(best_row["metrics/recall(B)"]),
        "mAP50": float(best_row["metrics/mAP50(B)"]),
        "mAP50_95": float(best_row["metrics/mAP50-95(B)"]),
    }
    tracking_path = experiment_root / "bytetrack" / "tracking_summary.json"
    tracking = json.loads(tracking_path.read_text(encoding="utf-8")) if tracking_path.is_file() else []
    verification_candidates = sorted(
        (experiment_root / "bytetrack").glob("tracking_verification*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    tracking_verification_path = verification_candidates[0] if verification_candidates else None
    tracking_verification = (
        _read_json(tracking_verification_path) if tracking_verification_path else None
    )
    train_report = experiment_root / "training" / "yolov8n_pseudo_20261201" / "training_report.md"
    quality_report = experiment_root / "experimental_dataset" / "quality_report.md"
    audit_report = experiment_root / "detailed_audit_report.md"

    lines = [
        "# Member 2 full-dataset AI audit and pseudo-label experiment",
        "",
        "> This is an experimental workflow using AI-generated/AI-reviewed pseudo labels. "
        "None of the reported detection metrics are ground-truth accuracy.",
        "",
        "## Audit",
        "",
        f"- Candidate image files inventoried: {audit['candidate_image_files']}",
        f"- Unique images after exact de-duplication: {audit['unique_images_after_exact_deduplication']}",
        f"- Eligible images processed by both models: {audit['successfully_processed']}",
        f"- Failed image reads: {audit['failed_images']}",
        f"- Unsuitable images below minimum dimensions: {audit['unsuitable_small_images']}",
        f"- Exact duplicate files skipped: {audit['skipped_exact_duplicates']}",
        f"- Existing person boxes across inspected labeled files: {audit['total_existing_person_boxes']}",
        f"- Predicted boxes: `{audit['ai_predicted_person_boxes']}`",
        f"- Matched existing boxes (IoU 0.50): `{audit['matched_existing_boxes']}`",
        f"- Possible missing boxes: {audit['possible_missing_box_count']} across "
        f"{audit['images_with_possible_missing_boxes']} images",
        f"- Possible extra annotations: {audit['possible_extra_box_count']} across "
        f"{audit['images_with_possible_extra_boxes']} images",
        f"- Empty-label images with possible people: {audit['empty_label_images_with_possible_people']}",
        f"- Images with model disagreement: {audit['images_with_model_disagreement']}",
        f"- Statuses: `{audit['status_counts']}`",
        f"- Models: {audit['model_relationship']}",
        f"- Detailed report: `{audit_report}`",
        "",
        "## Sources and exclusions",
        "",
        "- Used as the eligible person-camera source: `Dataset/cam multi-person/`.",
        "- `Dataset/yolo_cam_multiperson/` was treated as a prepared copy and exact duplicates were skipped.",
        "- `Dataset/yolo/`, `Dataset/images/`, `Dataset/someone in camera/`, and "
        "`Dataset/no one in camera/` were audited but not used for training because "
        "their sequence/provenance was unsuitable or their labels were unsupported.",
        "- `Dataset/Shoplifting/`: 7,623 images at 64x64, excluded from person-box training.",
        "- `Dataset/videos/`: used only by the tracking workflow, never added to training.",
        "",
        "## Pseudo-label dataset and quality gate",
        "",
        f"- Quality gate: **{quality['status']}** ({quality['error_count']} errors)",
        f"- Images per split: `{quality['images_per_split']}`",
        f"- Percentages: `{quality['percent_per_split']}`",
        f"- Boxes per split: `{quality['boxes_per_split']}`",
        f"- Empty labels: {quality['empty_labels']}",
        f"- Source-sequence leakage: {quality['source_sequences_cross_split']}",
        f"- Exact duplicates detected: {quality['exact_duplicate_count']}",
        f"- Near-duplicate pairs across camera groups: {quality['near_duplicate_pairs_checked']}",
        f"- Quality report and visual samples: `{quality_report}`",
        f"- Label provenance: `{quality['dataset_manifest']}`",
        "- Camera-group integrity was prioritized over exact 70/15/15 proportions; only seven camera groups had accepted/corrected candidates.",
        "",
        "## Training and pseudo-test evaluation",
        "",
        f"- Model: YOLOv8n pretrained from `{training['weights']}`",
        f"- Configuration: `{training['configuration']}`",
        f"- Stopped at epoch {training['last_epoch_training_metrics']['epoch']} due to early stopping; "
        "best validation checkpoint was reported by Ultralytics at epoch 24.",
        f"- Training duration: {training['training_time_seconds']:.2f} seconds",
        f"- GPU: {training['gpu']} ({training['vram_total_gib']:.2f} GiB)",
        f"- Peak allocated VRAM: {training['vram_peak_allocated_gib']:.2f} GiB",
        f"- Best validation checkpoint epoch metrics (from `results.csv` selection): "
        f"`{best_validation_metrics}`",
        f"- Held-out pseudo-test metrics: `{training['pseudo_test_metrics']}`",
        f"- Pseudo-test throughput: {training.get('pseudo_test_inference_fps')} FPS",
        f"- Best weights: `{training['best_checkpoint']}`",
        f"- Last weights: `{training['last_checkpoint']}`",
        f"- Confusion-matrix outputs: `{training['confusion_matrix_artifacts']}`",
        f"- Limitation: {training['test_metric_warning']}",
        f"- Training artifacts: `{train_report}`",
        "",
        "## ByteTrack",
        "",
    ]
    if tracking:
        completed = [item for item in tracking if item["status"] == "completed"]
        failed = [item for item in tracking if item["status"] != "completed"]
        total_frames = sum(int(item["frames"]) for item in completed)
        total_tracks = sum(int(item["track_observations"]) for item in completed)
        total_elapsed = sum(float(item["elapsed_seconds"]) for item in completed)
        lines.extend(
            [
                f"- Videos: {len(tracking)} total; {len(completed)} completed; {len(failed)} failed.",
                f"- Frames processed: {total_frames}",
                f"- Track observations: {total_tracks}",
                f"- Aggregate processing rate: {total_frames / total_elapsed:.3f} FPS across completed videos."
                if total_elapsed else "- Aggregate processing rate is unavailable.",
                f"- Tracking output verification: `bytetrack/{tracking_verification_path.name}`"
                if tracking_verification_path else "- Tracking output verification has not been generated.",
                "- Per-video throughput, track counts, output paths, and statuses are listed below.",
                "- The verification checks input/output presence, JSON validity and sampled video decoding "
                "(first/middle/last frames); sampled decoding is not a full frame-by-frame codec check.",
                "- Short tracklets and frame gaps are review heuristics, not confirmed false detections, "
                "fragmentation, or lost identities.",
                "- ID switches, IDF1, HOTA, and MOTA are not reported because tracking ground truth is unavailable.",
                "- Videos were used only for tracking, not training.",
                "- Tracking report: `bytetrack/tracking_report.md`",
                "",
                "| Video | Run status | Frames | Track observations | Per-video IDs | Seconds | FPS | Output sample decodes | JSON valid | Issues |",
                "|---|---|---:|---:|---:|---:|---:|---|---|---|",
            ]
        )
        verification_rows = (
            tracking_verification.get("per_video", []) if tracking_verification else []
        )
        verified_by_video = {item["video"]: item for item in verification_rows}
        for item in tracking:
            verified = verified_by_video.get(item["video"], {})
            issues = "; ".join(verified.get("issues", [])) or "None reported"
            lines.append(
                f"| {item['video']} | {item['status']} | {item['frames']} | "
                f"{item['track_observations']} | {item['unique_track_ids']} | "
                f"{item['elapsed_seconds']} | {item['processing_fps']} | "
                f"{verified.get('output_sample_decode_ok', 'not checked')} | "
                f"{verified.get('tracking_json_valid', 'not checked')} | {issues} |"
            )
        if tracking_verification:
            lines.extend(
                [
                    "",
                    f"- Output videos passing sampled decode: "
                    f"{tracking_verification['outputs_sample_decode_ok']}/"
                    f"{tracking_verification['input_video_count']}.",
                    f"- Valid tracking JSON files: {tracking_verification['valid_tracking_json_count']}/"
                    f"{tracking_verification['input_video_count']}.",
                    f"- Videos where processed frame count differs from input container metadata: "
                    f"{tracking_verification['input_frame_mismatch_count']}/"
                    f"{tracking_verification['input_video_count']}; estimated unprocessed frames "
                    f"from metadata: {tracking_verification['possible_unprocessed_frames_vs_metadata']}.",
                    f"- Duplicate-ID frames found: {tracking_verification['duplicate_id_frames']}.",
                    f"- Short tracklets (at most two observations): "
                    f"{tracking_verification['short_track_ids_le_2_observations']}.",
                    f"- Observation gaps longer than one frame: "
                    f"{tracking_verification['track_gap_events_gt_1_frame']}.",
                    f"- Contact sheet: `bytetrack/visualizations/{Path(tracking_verification['contact_sheet']).name}` "
                    "(representative tracked frames; labels identify selection heuristics, not ground-truth scene classes).",
                ]
            )
    else:
        lines.append("- ByteTrack is still running or has not produced its summary yet.")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- The two person detectors are both YOLOv8-family checkpoints; the fine-tuned detector is related to the base model.",
            "- Agreement between the models does not prove correctness. Poster/screen depictions and difficult crowded scenes remain a concern.",
            "- The resulting dataset has only 106 images and 195 boxes, with a 12-image pseudo-test split. Its camera coverage is narrow.",
            "- The split proportions are 66.04/22.64/11.32 due to camera-group isolation.",
            "- Tracking identity quality cannot be quantified from model outputs alone; manual review and ground-truth tracks are required to measure identity switches, fragmentation, IDF1, HOTA, or MOTA.",
            "- Do not use the reported metrics as independent ground-truth performance.",
            "",
        ]
    )
    destination = experiment_root / "final_experiment_report.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args()
    print(build_report(args.experiment_root))


if __name__ == "__main__":
    main()
