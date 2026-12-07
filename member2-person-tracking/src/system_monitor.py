"""CPU, RAM and GPU readings for the dashboard (Phase 5). Read-only; never changes settings.

- CPU and RAM: psutil (whole machine).
- GPU memory allocated/reserved: torch, for THIS process only (what the dashboard's detector uses).
- GPU memory used/total and GPU utilisation: nvidia-smi, for the whole GPU. Shown as null with a
  note if nvidia-smi is not available. Nothing is estimated.
"""
from __future__ import annotations

import shutil
import subprocess
from typing import Any

MIB = 1024 ** 2
_PRIMED = False


def _prime_cpu() -> None:
    global _PRIMED
    if _PRIMED:
        return
    try:
        import psutil

        psutil.cpu_percent(interval=None)  # first call returns 0.0; prime it
    except Exception:
        pass
    _PRIMED = True


def _cpu_ram(notes: list[str]) -> dict[str, Any]:
    _prime_cpu()
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {
            "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
            "ram_used_mib": round(vm.used / MIB, 1),
            "ram_total_mib": round(vm.total / MIB, 1),
            "ram_percent": round(vm.percent, 1),
        }
    except Exception as exc:  # psutil missing or unreadable
        notes.append(f"CPU/RAM unavailable: {type(exc).__name__}: {exc}")
        return {"cpu_percent": None, "ram_used_mib": None, "ram_total_mib": None, "ram_percent": None}


def _gpu_process(notes: list[str]) -> dict[str, Any] | None:
    try:
        import torch

        if not torch.cuda.is_available():
            notes.append("CUDA not available to this process")
            return None
        free, total = torch.cuda.mem_get_info()
        return {
            "name": torch.cuda.get_device_name(0),
            "process_allocated_mib": round(torch.cuda.memory_allocated() / MIB, 1),
            "process_reserved_mib": round(torch.cuda.memory_reserved() / MIB, 1),
            "total_mib": round(total / MIB, 1),
            "free_mib": round(free / MIB, 1),
        }
    except Exception as exc:
        notes.append(f"GPU (torch) unavailable: {type(exc).__name__}: {exc}")
        return None


def _gpu_whole(notes: list[str]) -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        notes.append("nvidia-smi not found; whole-GPU utilisation unavailable")
        return None
    try:
        result = subprocess.run(
            [exe, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        )
        first = result.stdout.strip().splitlines()[0]
        util, used, total = (float(part.strip()) for part in first.split(","))
        return {"utilisation_percent": util, "used_mib": used, "total_mib": total}
    except Exception as exc:
        notes.append(f"nvidia-smi failed: {type(exc).__name__}")
        return None


def system_stats() -> dict[str, Any]:
    notes: list[str] = []
    stats: dict[str, Any] = {}
    stats.update(_cpu_ram(notes))
    stats["gpu_process"] = _gpu_process(notes)
    stats["gpu_whole"] = _gpu_whole(notes)
    stats["notes"] = notes
    return stats
