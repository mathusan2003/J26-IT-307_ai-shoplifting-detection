"""Append GPU / CPU / RAM / virtual-memory samples to outputs/yolotunev1/logs/system_monitor.csv every 30 s."""
import csv, subprocess, sys, time
from pathlib import Path
import psutil

out = Path(__file__).resolve().parents[1] / "outputs" / "yolotunev1" / "logs" / "system_monitor.csv"
new = not out.exists()
with out.open("a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["time", "gpu_util_pct", "vram_used_mb", "vram_total_mb", "gpu_temp_c", "cpu_pct", "ram_used_gb", "ram_pct", "virtual_free_gb"])
    while True:
        try:
            g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip().split(", ")
        except Exception:
            g = ["", "", "", ""]
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), *g, psutil.cpu_percent(), round((vm.total - vm.available) / 1e9, 1), vm.percent, round((vm.available + sw.total - sw.used) / 1e9, 1)])
        fh.flush()
        time.sleep(30)
