"""Read-only loader for offline model comparison results (Phase 4).

Results are written by ``scripts/run_model_comparison.py``, one model per run, into
``outputs/model_comparison_20261208/<model>/comparison_entry.json``. This module only reads
those files. It never runs a model and never writes anything.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_REL = "outputs/model_comparison_20261208"
DEFAULT_ROOT = ROOT / RESULTS_REL

OFFLINE_LABEL_BASIS = (
    "Pseudo-label test split (12 images). Labels are AI-generated and were not independently "
    "human-verified, so these are not ground-truth accuracy figures."
)
TRACKING_LABEL_BASIS = (
    "Live tracking on one recorded clip. Label-free proxies only. IDF1, HOTA, MOTA and true "
    "ID switches need tracking ground truth and are not computed."
)
RUN_COMMAND = (
    r".venv\Scripts\python.exe scripts/run_model_comparison.py --model models/yolov8n.pt"
)


def load_comparisons(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Return every saved comparison entry. Unreadable entries are reported, not hidden."""
    entries: list[dict[str, Any]] = []
    if root.is_dir():
        for path in sorted(root.glob("*/comparison_entry.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("entry is not a JSON object")
            except (OSError, ValueError) as exc:
                entries.append({"folder": path.parent.name, "status": "unreadable", "error": str(exc)})
                continue
            data["folder"] = path.parent.name
            entries.append(data)
    return {
        "results_path": RESULTS_REL,
        "run_command": RUN_COMMAND,
        "offline_label_basis": OFFLINE_LABEL_BASIS,
        "tracking_label_basis": TRACKING_LABEL_BASIS,
        "entries": entries,
    }
