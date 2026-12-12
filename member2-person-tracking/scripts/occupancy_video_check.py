"""Run the real pipeline (PersonDetector + ByteTracker + OccupancyCounter) on project clips.

No ground truth exists for these clips: this reports what the counter did (entries, exits, merges,
how the count related to visible boxes) and saves one annotated frame per clip. It is not accuracy.
"""
import json, sys, time
from collections import defaultdict, deque
from pathlib import Path
import cv2
from src.detector import PersonDetector
from src.occupancy import OccupancyCounter
from src.pipeline import load_tracker_settings, make_tracker
from src.visualize import draw_occupancy_hud, draw_tracks

MAX_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 600
vids = sys.argv[2:] or ["outputs/longer_store_input.mp4"] + sorted(str(p) for p in Path("data/remaining_videos").glob("*.mp4") if "1920_1080" in p.name)[:5]
out_dir = Path("outputs/occupancy_check"); out_dir.mkdir(exist_ok=True)
det = PersonDetector(imgsz=640)
results = {}
for v in vids:
    cap = cv2.VideoCapture(v)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(3)), int(cap.get(4))
    tracker = make_tracker(load_tracker_settings()); tracker.set_frame_size(w, h)
    occ = OccupancyCounter(); occ.set_frame_size(w, h)
    n = 0; series = []; vis_series = []; events = []; trails = defaultdict(lambda: deque(maxlen=48)); t0 = time.perf_counter(); snap_saved = False
    while n < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok: break
        dets = det.detect(frame)
        tracker.update(dets)
        records = tracker.status_records()
        ev = occ.update(n / fps, records, tracker.handover_ids)
        events += [(round(n / fps, 2), e["type"], e["track_id"], e["note"]) for e in ev]
        s = occ.snapshot()
        series.append(s["inside_now"]); vis_series.append(s["active_tracks"])
        if not snap_saved and n >= min(MAX_FRAMES - 1, 300):
            canvas = draw_tracks(frame.copy(), records, trails, 48, {})
            canvas = draw_occupancy_hud(canvas, s, f"t={n/fps:.1f}s")
            cv2.imwrite(str(out_dir / (Path(v).stem[:30] + ".jpg")), canvas); snap_saved = True
        n += 1
    cap.release()
    s = occ.snapshot()
    ids = set()
    results[Path(v).name] = {
        "frames": n, "seconds": round(n / fps, 1), "size": [w, h],
        "final": {k: s[k] for k in ("inside_now", "entered", "left", "active_tracks", "lost_tracks", "id_switch_merges", "reentries")},
        "peak_inside": max(series) if series else 0,
        "mean_visible_tracks": round(sum(vis_series) / max(1, len(vis_series)), 2),
        "max_single_frame_drop_in_inside": max([a - b for a, b in zip(series, series[1:])] + [0]),
        "exit_events": [e for e in events if e[1] == "exit"][:12],
        "exit_reasons": {r: sum(1 for e in events if e[1] == "exit" and e[3] == r) for r in {e[3] for e in events if e[1] == "exit"}},
        "process_fps": round(n / (time.perf_counter() - t0), 1),
    }
    print(Path(v).name, json.dumps(results[Path(v).name]["final"]), "peak", results[Path(v).name]["peak_inside"], flush=True)
Path("outputs/occupancy_check/occupancy_video_results.json").write_text(json.dumps(results, indent=2))
