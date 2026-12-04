"""Configure project-local Ultralytics settings before importing the package."""
from __future__ import annotations

import os
from pathlib import Path

SETTINGS_DIR = Path(__file__).resolve().parent / ".ultralytics"


def configure_ultralytics_settings() -> Path:
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(SETTINGS_DIR)
    return SETTINGS_DIR
