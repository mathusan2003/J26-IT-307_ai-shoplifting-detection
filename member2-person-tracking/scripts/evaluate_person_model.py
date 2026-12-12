"""Evaluate a person-detection checkpoint on one split, identically for every model.

Outputs a JSON with: overall P/R/mAP50/mAP50-95 (Ultralytics val), crowd-density subsets,
GT-size buckets (recall at IoU 0.5 for conf>=0.25 predictions), and inference speed.

Usage:
  python scripts/evaluate_person_model.py --model outputs/yolotunev1/weights/best.pt \
      --images C:/Dataset/CrowdHuman/yolo/images/test --split-name crowdhuman_test \
      --out outputs/yolotunev1/eval_crowdhuman_test.json
  (--images may be a directory or a .txt list of image paths)
Never use this on a test split to pick/tune a model; run once per model per split.
"""
from __future__ import annotations
import argparse, json, os, sys, time, tempfile
from pathlib import Path
import numpy as np

os.environ.setdefault("PIN_MEMORY", "False")


def list_images(src: str) -> list[str]:
    p = Path(src)
    if p.is_dir():
        return sorted(str(x).replace("\\", "/") for x in p.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def label_path(img: str) -> Path:
    s = img.replace("\\", "/")
    s = s.replace("/images/", "/labels/")
    return Path(s).with_suffix(".txt")


def read_gt(img: str):
    lp = label_path(img)
    if not lp.exists():
        return np.zeros((0, 4))
    rows = [l.split() for l in lp.read_text().splitlines() if l.strip()]
    return np.array([[float(v) for v in r[1:5]] for r in rows]) if rows else np.zeros((0, 4))


def xywhn_to_xyxy(b, w, h):
    if len(b) == 0:
        return np.zeros((0, 4))
    x, y, bw, bh = b[:, 0] * w, b[:, 1] * h, b[:, 2] * w, b[:, 3] * h
    return np.stack([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2], 1)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def val_metrics(model, img_list: list[str], tag: str, imgsz: int, workdir: Path):
    lst = workdir / f"{tag}.txt"
    lst.write_text("\n".join(img_list), encoding="utf-8")
    yml = workdir / f"{tag}.yaml"
    yml.write_text(f"path: {workdir.as_posix()}\ntrain: {lst.as_posix()}\nval: {lst.as_posix()}\ntest: {lst.as_posix()}\nnames:\n  0: person\n", encoding="utf-8")
    r = model.val(data=str(yml), split="val", imgsz=imgsz, batch=8, workers=2, conf=0.001, iou=0.7,
                  plots=False, verbose=False, project=str(workdir / "val_runs"), name=tag, exist_ok=True)
    return {"images": len(img_list), "precision": float(r.box.mp), "recall": float(r.box.mr),
            "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
            "speed_ms": {k: float(v) for k, v in r.speed.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--split-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--crowd-threshold", type=int, default=15, help="GT persons per image counted as crowded")
    a = ap.parse_args()

    from ultralytics import YOLO
    import torch
    model = YOLO(a.model)
    imgs = list_images(a.images)
    gts = {i: read_gt(i) for i in imgs}
    counts = {i: len(g) for i, g in gts.items()}
    work = Path(a.out).with_suffix("").resolve()
    work.mkdir(parents=True, exist_ok=True)

    res = {"model": a.model, "split": a.split_name, "images_dir_or_list": a.images, "imgsz": a.imgsz,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "total_gt_boxes": int(sum(counts.values()))}
    res["overall"] = val_metrics(model, imgs, "overall", a.imgsz, work)

    crowded = [i for i in imgs if counts[i] >= a.crowd_threshold]
    sparse = [i for i in imgs if 1 <= counts[i] <= 5]
    res["crowd_threshold"] = a.crowd_threshold
    for tag, sub in (("crowded", crowded), ("sparse_1to5", sparse)):
        if len(sub) >= 10:
            res[tag] = val_metrics(model, sub, tag, a.imgsz, work)
        else:
            res[tag] = {"images": len(sub), "note": "too few images for a stable estimate"}

    # recall by GT box height (pixels in the evaluated image) at IoU 0.5, conf >= 0.25
    buckets = [("tiny<32px", 0, 32), ("small32-64px", 32, 64), ("medium64-128px", 64, 128), ("large>=128px", 128, 1e9)]
    tot = {b[0]: 0 for b in buckets}; hit = {b[0]: 0 for b in buckets}
    n_pred = 0
    t_all = []
    for k in range(0, len(imgs), 16):
        batch = imgs[k:k + 16]
        t0 = time.perf_counter()
        out = model.predict(batch, imgsz=a.imgsz, conf=0.25, iou=0.7, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
        t_all.append((time.perf_counter() - t0) / len(batch))
        for img, r in zip(batch, out):
            h, w = r.orig_shape
            g = xywhn_to_xyxy(gts[img], w, h)
            p = r.boxes.xyxy.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0, 4))
            n_pred += len(p)
            m = iou_matrix(g, p)
            for gi in range(len(g)):
                hh = g[gi, 3] - g[gi, 1] if True else 0
                # normalise to 640-long-edge scale so buckets match across image sizes
                hh = hh * (a.imgsz / max(w, h))
                for name, lo, hi in buckets:
                    if lo <= hh < hi:
                        tot[name] += 1
                        if m.shape[1] and m[gi].max() >= 0.5:
                            hit[name] += 1
    res["recall_by_gt_height_iou50_conf025"] = {n: {"gt": tot[n], "recall": (hit[n] / tot[n]) if tot[n] else None} for n in tot}
    res["predictions_at_conf025"] = n_pred
    res["predict_s_per_image_batch16_wallclock"] = float(np.mean(t_all[1:] if len(t_all) > 1 else t_all))

    # single-image latency (warm)
    one = imgs[0]
    model.predict(one, imgsz=a.imgsz, verbose=False)
    ts = []
    for i in imgs[:50]:
        t0 = time.perf_counter(); model.predict(i, imgsz=a.imgsz, verbose=False); ts.append(time.perf_counter() - t0)
    res["single_image_latency_ms_mean_p95"] = [float(np.mean(ts) * 1000), float(np.percentile(ts, 95) * 1000)]

    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())
