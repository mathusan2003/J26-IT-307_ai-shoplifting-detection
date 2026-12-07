"""Validate outputs from scripts/run_detector_bytetrack_eval.py (read-only on the run folder).

For each video entry in summary.json it checks: JSON validity, frame count against source
metadata, frame indices and timestamps, box bounds and ordering, confidence range, that the
annotated MP4 opens with the expected frame count, and that the per-video metadata exists.
Writes validation.json and validation.md into the validation output directory (new files only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]


def check_video(run: Path, entry: dict[str, Any], name_of) -> dict[str, Any]:
    name = name_of(entry["video"])
    issues: list[str] = []
    result: dict[str, Any] = {"video": entry["video"], "status_in_run": entry.get("status"), "issues": issues}
    if entry.get("status") != "completed":
        issues.append(f"run status {entry.get('status')}: {entry.get('error', '')}")
        result["valid"] = False
        return result

    json_path = run / "json" / f"{name}_tracking.json"
    mp4_path = run / "videos" / f"{name}_tracked.mp4"
    meta_path = run / "metadata" / f"{name}_metadata.json"
    for p in (json_path, mp4_path, meta_path):
        if not p.is_file() or p.stat().st_size == 0:
            issues.append(f"missing or empty: {p.name}")
    if issues:
        result["valid"] = False
        return result

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        issues.append(f"invalid JSON: {exc}")
        result["valid"] = False
        return result
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    frames = data["frames"]
    fps = data["fps"]
    expected = int(meta["frame_count_metadata"])
    result["frames_json"] = len(frames)
    result["frames_expected"] = expected
    if len(frames) != expected:
        issues.append(f"frame count {len(frames)} != expected {expected}")

    w, h = int(meta["width"]), int(meta["height"])
    ids_seen = set()
    confs = []
    bad_box = 0
    bad_index = 0
    bad_time = 0
    for i, f in enumerate(frames):
        if f["frame_index"] != i:
            bad_index += 1
        if abs(f["timestamp_s"] - i / fps) > 0.01:
            bad_time += 1
        seen_in_frame = set()
        for t in f["tracks"]:
            x1, y1, x2, y2 = t["bbox"]
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                bad_box += 1
            if t["person_id"] in seen_in_frame:
                issues.append(f"duplicate person_id {t['person_id']} in frame {i}")
            seen_in_frame.add(t["person_id"])
            if not (0.0 <= t["confidence"] <= 1.0):
                issues.append(f"confidence out of range in frame {i}")
            ids_seen.add(t["person_id"])
            confs.append(t["confidence"])
    if bad_index:
        issues.append(f"{bad_index} frames with wrong frame_index")
    if bad_time:
        issues.append(f"{bad_time} frames with timestamp off by >10 ms")
    if bad_box:
        issues.append(f"{bad_box} boxes outside frame or inverted")
    if frames and not confs and expected > 0:
        issues.append("no tracked observations at all")

    cap = cv2.VideoCapture(str(mp4_path))
    opened = cap.isOpened()
    mp4_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else -1
    decoded = 0
    if opened:
        # Decode the whole file; frame count is the meaningful check for playback integrity.
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            decoded += 1
    cap.release()
    result.update({"mp4_opens": opened, "mp4_frames_metadata": mp4_frames, "mp4_frames_decoded": decoded,
                   "unique_ids_in_json": len(ids_seen)})
    if not opened:
        issues.append("annotated MP4 cannot be opened")
    elif decoded != expected:
        issues.append(f"MP4 decoded {decoded} frames, expected {expected}")
    result["valid"] = not issues
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New validation output directory")
    args = p.parse_args()
    run = args.run.resolve()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite validation output: {out}")
    out.mkdir(parents=True)

    import re

    def name_of(video_name: str) -> str:
        stem = Path(video_name).stem
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")

    entries = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    results = [check_video(run, e, name_of) for e in entries]
    (out / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    valid = sum(r["valid"] for r in results)
    lines = [f"# Output validation: {run.name}", "", f"- Entries: {len(results)}; valid: {valid}; "
             f"invalid: {len(results) - valid}", "",
             "| Video | Valid | Frames JSON/expected | MP4 decoded | Unique IDs | Issues |", "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['video']} | {r['valid']} | {r.get('frames_json', '-')}/{r.get('frames_expected', '-')} | "
                     f"{r.get('mp4_frames_decoded', '-')} | {r.get('unique_ids_in_json', '-')} | "
                     f"{'; '.join(r['issues']) or 'none'} |")
    (out / "validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"valid {valid}/{len(results)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
