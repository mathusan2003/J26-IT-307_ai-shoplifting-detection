"""Train YOLOv8n on an AI-reviewed pseudo-label dataset without overwriting runs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics_settings import configure_ultralytics_settings

configure_ultralytics_settings()


def select_verified_device(cuda_available: bool, free_vram_bytes: int) -> int:
    if not cuda_available:
        raise RuntimeError("CUDA is unavailable; refusing to train on an unverified CPU fallback.")
    if free_vram_bytes < 3 * 1024**3:
        raise RuntimeError(
            f"Less than 3 GiB VRAM is free ({free_vram_bytes / 1024**3:.2f} GiB); "
            "free GPU memory or lower the batch size before training."
        )
    return 0


def _read_last_epoch(run_dir: Path) -> dict[str, str]:
    path = run_dir / "results.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return {key.strip(): value.strip() for key, value in rows[-1].items()} if rows else {}


def _metric_values(result: Any) -> dict[str, float | None]:
    box = getattr(result, "box", None)
    if box is None:
        return {}
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
    }


def run_training(
    data: Path,
    weights: Path,
    project: Path,
    name: str,
    epochs: int = 100,
    batch: int = 4,
    image_size: int = 640,
    patience: int = 20,
    workers: int = 0,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    data, weights, project = data.resolve(), weights.resolve(), project.resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")
    if not weights.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {weights}")
    if epochs < 1 or batch < 1 or image_size < 1 or patience < 0:
        raise ValueError("epochs, batch, image size, and patience must be valid positive values.")
    run_dir = project / name
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing training run: {run_dir}")
    quality_report_path = data.parent / "quality_report.json"
    if not quality_report_path.is_file():
        raise FileNotFoundError(
            f"Dataset quality report is required before training: {quality_report_path}"
        )
    quality_report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    if quality_report.get("quality_pass") is not True:
        raise RuntimeError(
            f"Dataset quality checks did not pass; refusing training: {quality_report_path}"
        )
    free_bytes, total_bytes = torch.cuda.mem_get_info(0) if torch.cuda.is_available() else (0, 0)
    device = select_verified_device(torch.cuda.is_available(), free_bytes)
    gpu_name = torch.cuda.get_device_name(device)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    model = YOLO(str(weights))
    result = model.train(
        data=str(data),
        epochs=epochs,
        batch=batch,
        imgsz=image_size,
        device=device,
        project=str(project),
        name=name,
        exist_ok=False,
        patience=patience,
        workers=workers,
        seed=42,
        deterministic=True,
        amp=True,
        cache=False,
        plots=True,
    )
    elapsed_seconds = time.perf_counter() - start
    actual_run_dir = Path(result.save_dir).resolve()
    best = actual_run_dir / "weights" / "best.pt"
    last = actual_run_dir / "weights" / "last.pt"
    if not best.is_file() or not last.is_file():
        raise FileNotFoundError(f"Expected best/last checkpoints are missing in {actual_run_dir / 'weights'}")

    training_metrics = _read_last_epoch(actual_run_dir)
    best_model = YOLO(str(best))
    test_metrics = best_model.val(
        data=str(data),
        split="test",
        imgsz=image_size,
        batch=batch,
        device=device,
        workers=workers,
        project=str(actual_run_dir),
        name="pseudo_test_evaluation",
        exist_ok=False,
        plots=True,
        verbose=False,
    )
    inference_ms = getattr(test_metrics, "speed", {}).get("inference")
    summary = {
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_yaml": str(data),
        "dataset_type": "AI-generated / AI-reviewed pseudo-label data",
        "weights": str(weights),
        "device": device,
        "gpu": gpu_name,
        "vram_total_gib": round(total_bytes / 1024**3, 2),
        "vram_free_before_training_gib": round(free_bytes / 1024**3, 2),
        "vram_peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 1024**3, 2),
        "vram_peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 2),
        "configuration": {
            "epochs_requested": epochs,
            "batch": batch,
            "image_size": image_size,
            "patience": patience,
            "workers": workers,
            "seed": 42,
            "amp": True,
            "deterministic": True,
        },
        "training_time_seconds": round(elapsed_seconds, 2),
        "run_directory": str(actual_run_dir),
        "best_checkpoint": str(best),
        "last_checkpoint": str(last),
        "last_epoch_training_metrics": training_metrics,
        "pseudo_test_metrics": _metric_values(test_metrics),
        "pseudo_test_inference_ms_per_image": float(inference_ms) if inference_ms is not None else None,
        "pseudo_test_inference_fps": (
            1000.0 / float(inference_ms) if inference_ms is not None and float(inference_ms) > 0 else None
        ),
        "confusion_matrix_artifacts": [
            str(path) for path in actual_run_dir.rglob("confusion_matrix*.png")
        ],
        "test_metric_warning": (
            "Test labels are AI-generated pseudo labels and were not independently human-verified; "
            "these metrics are not ground-truth accuracy or independent test performance."
        ),
    }
    (actual_run_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# AI pseudo-label training report",
        "",
        "- Dataset labels are AI-generated / AI-reviewed pseudo labels, not ground truth.",
        f"- Completed: {summary['completed_at']}",
        f"- GPU: {gpu_name}",
        f"- Training time: {elapsed_seconds / 60:.1f} minutes",
        f"- Configuration: {summary['configuration']}",
        f"- Last-epoch metrics from `results.csv`: `{training_metrics}`",
        f"- Pseudo-test metrics: `{summary['pseudo_test_metrics']}`",
        f"- Warning: {summary['test_metric_warning']}",
        f"- Best checkpoint: `{best}`",
        f"- Last checkpoint: `{last}`",
        "",
    ]
    (actual_run_dir / "training_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Pseudo dataset data.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "yolov8n.pt")
    parser.add_argument(
        "--project",
        type=Path,
        default=ROOT / "outputs" / "ai_pseudo_audit_20261201" / "training",
    )
    parser.add_argument("--name", default="yolov8n_pseudo_20261201")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    run_training(
        args.data,
        args.weights,
        args.project,
        args.name,
        args.epochs,
        args.batch,
        args.imgsz,
        args.patience,
        args.workers,
    )


if __name__ == "__main__":
    main()
