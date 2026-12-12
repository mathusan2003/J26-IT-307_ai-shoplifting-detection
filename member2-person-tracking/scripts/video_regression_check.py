"""Run each model with ByteTrack on the same video frames; report detections, tracks, speed. No labels -> NOT accuracy."""
import json, sys, time, glob
from pathlib import Path
import numpy as np
from ultralytics import YOLO

MODELS = {"yolotunev1": "outputs/yolotunev1/weights/best.pt", "combinefinev1": "outputs/combinefinev1/weights/best.pt"}
vids = [v for v in sorted(glob.glob("data/remaining_videos/*.mp4")) if "1920_1080" in v or "hd_1920" in v][:6]
MAXF, STRIDE = 150, 2
out = {}
for name, w in MODELS.items():
    m = YOLO(w); res = {}
    for v in vids:
        m.predictor = None
        ids, dets, n, t0 = {}, [], 0, time.perf_counter()
        for r in m.track(v, stream=True, tracker="bytetrack.yaml", conf=0.25, iou=0.7, imgsz=640, vid_stride=STRIDE, persist=True, verbose=False):
            n += 1
            b = r.boxes
            dets.append(len(b))
            if b.id is not None:
                for i in b.id.int().tolist(): ids[i] = ids.get(i, 0) + 1
            if n >= MAXF: break
        dt = time.perf_counter() - t0
        res[Path(v).name] = {"frames": n, "mean_dets_per_frame": round(float(np.mean(dets)), 2), "unique_track_ids": len(ids),
                             "mean_track_len_frames": round(float(np.mean(list(ids.values()))), 1) if ids else 0,
                             "fps_end_to_end": round(n / dt, 1)}
    out[name] = res
Path("outputs/yolotunev1_and_combinefinev1").mkdir(exist_ok=True)
Path("outputs/yolotunev1_and_combinefinev1/video_regression.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
