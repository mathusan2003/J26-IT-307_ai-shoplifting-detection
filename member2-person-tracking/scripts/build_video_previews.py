"""Create 720p and 480p preview copies of dashboard videos whose shorter side is larger than 720 px.

Originals are opened read-only and never written. Each preview is encoded to a temporary
``.partial.mp4`` file by the bundled FFmpeg (imageio-ffmpeg, libx264, constant-rate-factor),
checked by decoding it, and only then renamed into place. A preview that already exists and passes
the same checks is skipped. Each video's errors are recorded on its own row and do not stop the others.

Encoder: libx264 via imageio-ffmpeg, CRF 26, preset medium, yuv420p, faststart. Frames are scaled
with Lanczos to the exact target size (aspect ratio kept, both sides even, never upscaled because
only sources larger than 720 px are converted). Frame order and timestamps are kept
(``-fps_mode passthrough``). Audio is dropped: the dashboard reads frames only, and the manifest
records whether the original has an audio track.

Usage (PowerShell, from the project folder):
  .venv\\Scripts\\python.exe scripts/build_video_previews.py            # convert and write manifest
  .venv\\Scripts\\python.exe scripts/build_video_previews.py --dry-run  # list only, writes nothing
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402

PREVIEW_ROOT = ROOT / "outputs" / "dashboard_video_previews"
MANIFEST = PREVIEW_ROOT / "video_manifest.csv"
LOG_DIR = ROOT / "outputs" / "dashboard_complete_upgrade_20261208" / "logs"
QUALITIES = {"720p": 720, "480p": 480}
LARGER_THAN = 720  # a source is converted only if its shorter side is larger than this
CRF = 26
PRESET = "medium"
FIELDS = [
    "source_name", "original_path", "quality", "preview_path", "status", "error", "warning",
    "original_resolution", "preview_resolution", "original_fps", "preview_fps",
    "original_frames", "preview_frames", "original_duration_s", "preview_duration_s",
    "original_size_bytes", "preview_size_bytes", "original_has_audio_track",
    "original_unchanged", "conversion_seconds", "checked_at",
]


def ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_")


def preview_path(source: Path, quality: str) -> Path:
    return PREVIEW_ROOT / quality / f"{safe_stem(source)}.mp4"


def probe(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"OpenCV could not open {path.name}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return {"w": w, "h": h, "fps": fps, "frames": frames}


def decode_count(path: Path) -> tuple[int, int, int]:
    """Decode every frame. Returns (frames_decoded, width, height). Raises if the file cannot be read."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"cannot open {path.name}")
    count, w, h = 0, 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if count == 0:
                h, w = frame.shape[:2]
            count += 1
    finally:
        cap.release()
    return count, w, h


def has_audio_track(path: Path) -> bool:
    """Cheap container check: an MP4 audio sample entry is named 'mp4a'. Read-only."""
    with path.open("rb") as handle:
        return b"mp4a" in handle.read()


def target_size(w: int, h: int, short_side: int) -> tuple[int, int]:
    """Scale so the shorter side equals short_side. Keeps aspect ratio; both sides even."""
    scale = short_side / min(w, h)
    nw = int(round(w * scale / 2.0)) * 2
    nh = int(round(h * scale / 2.0)) * 2
    return nw, nh


def is_valid_preview(path: Path, expect_size: tuple[int, int], expect_frames: int) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    try:
        count, w, h = decode_count(path)
    except Exception as exc:
        return False, f"unreadable: {exc}"
    if (w, h) != expect_size:
        return False, f"resolution {w}x{h} != {expect_size[0]}x{expect_size[1]}"
    if count != expect_frames:
        return False, f"frames {count} != {expect_frames}"
    return True, "ok"


def convert(source: Path, quality: str, short_side: int, info: dict[str, Any], source_frames: int, log) -> dict[str, Any]:
    """Encode one preview with the bundled FFmpeg (libx264). Raises on any failure."""
    out = preview_path(source, quality)
    out.parent.mkdir(parents=True, exist_ok=True)
    nw, nh = target_size(info["w"], info["h"], short_side)
    partial = out.with_suffix(".partial.mp4")
    if partial.exists():
        partial.unlink()
    cmd = [
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(source), "-map", "0:v:0", "-an",
        "-vf", f"scale={nw}:{nh}:flags=lanczos",
        "-fps_mode", "passthrough",
        "-c:v", "libx264", "-preset", PRESET, "-crf", str(CRF), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-progress", "pipe:1", "-nostats",
        str(partial),
    ]
    started = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    last_logged = 0
    frame_now = 0
    for line in proc.stdout:
        line = line.strip()
        if not line.startswith("frame="):
            continue
        try:
            frame_now = int(line.split("=", 1)[1])
        except ValueError:
            continue
        if frame_now - last_logged >= 300 and source_frames:
            last_logged = frame_now
            elapsed = time.perf_counter() - started
            rate = frame_now / max(elapsed, 1e-6)
            eta = (source_frames - frame_now) / rate
            log(f"{source.name} {quality}: {frame_now}/{source_frames} frames "
                f"({100.0 * frame_now / source_frames:.1f}%), elapsed {elapsed:.0f}s, ETA {eta:.0f}s, "
                f"ffmpeg pid {proc.pid}")
    stderr_text = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg exit {rc}: {stderr_text.strip()[-400:]}")
    ok, reason = is_valid_preview(partial, (nw, nh), source_frames)
    if not ok:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"preview failed validation: {reason}")
    os.replace(partial, out)
    return {"frames": source_frames, "seconds": round(time.perf_counter() - started, 2), "size": (nw, nh)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from src.live_session import discover_videos

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logfile = LOG_DIR / "video_conversion.log"

    def log(msg: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with logfile.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    sources = discover_videos()
    log(f"start: {len(sources)} dashboard sources, dry_run={args.dry_run}, pid={os.getpid()}, "
        f"encoder=libx264 CRF {CRF} preset {PRESET} via {ffmpeg_exe()}")
    rows: list[dict[str, Any]] = []
    total_jobs = sum(1 for s in sources for _ in QUALITIES)
    done = 0
    for source in sources:
        originals_before = source.stat()
        try:
            info = probe(source)
        except Exception as exc:
            for quality in QUALITIES:
                rows.append({"source_name": source.name, "original_path": str(source), "quality": quality,
                             "status": "probe_failed", "error": str(exc),
                             "checked_at": datetime.now().isoformat(timespec="seconds")})
            log(f"PROBE FAILED {source.name}: {exc}")
            done += len(QUALITIES)
            continue
        audio = has_audio_track(source)
        source_frames: int | None = None
        for quality, short_side in QUALITIES.items():
            done += 1
            base = {
                "source_name": source.name, "original_path": str(source), "quality": quality,
                "preview_path": str(preview_path(source, quality).relative_to(ROOT)),
                "original_resolution": f"{info['w']}x{info['h']}", "original_fps": round(info["fps"], 3),
                "original_frames": info["frames"],
                "original_duration_s": round(info["frames"] / info["fps"], 3) if info["fps"] else None,
                "original_size_bytes": originals_before.st_size, "original_has_audio_track": audio,
                "checked_at": datetime.now().isoformat(timespec="seconds"),
            }
            if min(info["w"], info["h"]) <= LARGER_THAN:
                rows.append({**base, "status": "skipped_not_larger_than_720p", "error": "", "warning": "",
                              "preview_path": "", "preview_resolution": "", "preview_fps": "",
                              "preview_frames": "", "preview_duration_s": "", "preview_size_bytes": "",
                              "original_unchanged": ""})
                log(f"[{done}/{total_jobs}] skip {source.name} {quality}: shorter side <= {LARGER_THAN}")
                continue
            expect = target_size(info["w"], info["h"], short_side)
            out = preview_path(source, quality)
            if args.dry_run:
                rows.append({**base, "status": "dry_run", "error": "", "warning": "",
                             "preview_resolution": f"{expect[0]}x{expect[1]}"})
                log(f"[{done}/{total_jobs}] dry-run {source.name} {quality} -> {expect[0]}x{expect[1]}")
                continue
            try:
                if source_frames is None:
                    source_frames = decode_count(source)[0]  # exact decoded count of the original, read-only
                    if source_frames != info["frames"]:
                        log(f"NOTE {source.name}: decoded {source_frames} frames, container metadata says {info['frames']}")
                valid, reason = is_valid_preview(out, expect, source_frames) if out.exists() else (False, "missing")
                if valid:
                    status, extra = "skipped_valid_existing", {}
                    log(f"[{done}/{total_jobs}] exists, valid: {out.name} ({quality})")
                else:
                    if out.exists():
                        log(f"[{done}/{total_jobs}] existing preview invalid ({reason}); rebuilding {out.name}")
                    log(f"[{done}/{total_jobs}] converting {source.name} -> {quality} {expect[0]}x{expect[1]}")
                    extra = convert(source, quality, short_side, info, source_frames, log)
                    status = "converted"
                pinfo = probe(out)
                preview_frames = decode_count(out)[0]
                preview_size = out.stat().st_size
                warning = ""
                if preview_size >= originals_before.st_size:
                    warning = "preview is not smaller than the original"
                    log(f"WARNING {source.name} {quality}: {warning}")
                row = {**base, "status": status, "error": "", "warning": warning,
                       "preview_resolution": f"{pinfo['w']}x{pinfo['h']}",
                       "preview_fps": round(pinfo["fps"], 3), "preview_frames": preview_frames,
                       "preview_duration_s": round(preview_frames / pinfo["fps"], 3) if pinfo["fps"] else None,
                       "preview_size_bytes": preview_size,
                       "conversion_seconds": extra.get("seconds", ""),
                       "original_unchanged": source.stat().st_size == originals_before.st_size
                       and source.stat().st_mtime == originals_before.st_mtime}
                rows.append(row)
                log(f"done {source.name} {quality}: {status}, {preview_frames} frames, {preview_size} bytes")
            except Exception as exc:
                tb = traceback.format_exc()
                rows.append({**base, "status": "failed", "error": f"{type(exc).__name__}: {exc}", "warning": "",
                             "preview_resolution": "", "preview_fps": "", "preview_frames": "",
                             "preview_duration_s": "", "preview_size_bytes": "", "original_unchanged": ""})
                log(f"FAILED {source.name} {quality}: {type(exc).__name__}: {exc}")
                with (LOG_DIR / "video_conversion_errors.txt").open("a", encoding="utf-8") as handle:
                    handle.write(f"--- {source.name} {quality}\n{tb}\n")

    if not args.dry_run:
        PREVIEW_ROOT.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        statuses = sorted({r["status"] for r in rows})
        (LOG_DIR / "video_conversion_summary.json").write_text(json.dumps(
            {"rows": len(rows), "statuses": {s: sum(1 for r in rows if r["status"] == s) for s in statuses}},
            indent=1), encoding="utf-8")
        log(f"manifest written: {MANIFEST}")
    failed = sum(1 for r in rows if r["status"] in ("failed", "probe_failed"))
    log(f"finished: rows={len(rows)} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
