
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from ultralytics import YOLO


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(tempfile.gettempdir()) / "retailvision_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# A slightly more tolerant ByteTrack configuration for retail shelf videos.
# A longer track_buffer helps retain IDs during brief occlusions.
TRACKER_CONFIG = OUTPUT_DIR / "bytetrack_retail.yaml"
TRACKER_CONFIG.write_text(
    """# ByteTrack settings for retail shelf videos
tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.10
new_track_thresh: 0.30
track_buffer: 45
match_thresh: 0.80
fuse_score: True
""".lstrip(),
    encoding="utf-8",
)

MODEL_CONFIG = {
    "baseline": {
        "label": "Retail baseline · 45 images",
        "path": (
            PROJECT_ROOT / "runs" / "detect" / "runs" / "retail"
            / "baseline_clean" / "weights" / "best.pt"
        ),
        "description": "Original small-dataset baseline model",
        "class_name": "Product",
    },
    "sku110k": {
        "label": "SKU-110K · 1 epoch trial",
        "path": PROJECT_ROOT / "models" / "sku110k_best.pt",
        "description": "Generic shelf-object detector; not product-type classification",
        "class_name": "object",
    },
}

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = FastAPI(title="RetailVision Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_models: dict[str, YOLO] = {}


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def get_model(key: str) -> YOLO:
    if key not in MODEL_CONFIG:
        raise HTTPException(status_code=400, detail="Unknown model selection")

    path = MODEL_CONFIG[key]["path"]

    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Model weights not found: {path}",
        )

    if key not in _models:
        _models[key] = YOLO(str(path))

    return _models[key]


def validate_confidence(confidence: float):
    if not 0.05 <= confidence <= 0.95:
        raise HTTPException(
            status_code=400,
            detail="Confidence must be between 0.05 and 0.95",
        )


def get_scores(prediction):
    boxes = prediction.boxes
    if boxes is None:
        return []

    return [float(box.conf[0].item()) for box in boxes]


# --------------------------------------------------
# Health and models
# --------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "project_root": str(PROJECT_ROOT),
    }


@app.get("/api/models")
def list_models():
    models = []

    for key, item in MODEL_CONFIG.items():
        models.append({
            "key": key,
            "label": item["label"],
            "description": item["description"],
            "class_name": item["class_name"],
            "available": item["path"].is_file(),
        })

    return {"models": [m for m in models if m["available"]]}


# --------------------------------------------------
# IMAGE DETECTION
# --------------------------------------------------

@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    model_key: str = Form("sku110k"),
    confidence: float = Form(0.25),
):
    validate_confidence(confidence)

    suffix = Path(file.filename or "image.jpg").suffix.lower()

    if suffix not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format",
        )

    job_id = uuid.uuid4().hex
    input_path = OUTPUT_DIR / f"{job_id}_input{suffix}"
    output_path = OUTPUT_DIR / f"{job_id}_annotated.jpg"

    try:
        with input_path.open("wb") as target:
            shutil.copyfileobj(file.file, target)

        image = cv2.imread(str(input_path))

        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Could not read uploaded image",
            )

        model = get_model(model_key)

        prediction = model.predict(
            source=image,
            conf=confidence,
            verbose=False,
        )[0]

        annotated = prediction.plot()

        if not cv2.imwrite(str(output_path), annotated):
            raise HTTPException(
                status_code=500,
                detail="Could not save annotated image",
            )

        scores = get_scores(prediction)

        return {
            "job_id": job_id,
            "image_name": file.filename or "uploaded image",
            "model_key": model_key,
            "model_label": MODEL_CONFIG[model_key]["label"],
            "class_name": MODEL_CONFIG[model_key]["class_name"],
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "total_detections": len(scores),
            "average_confidence": (
                sum(scores) / len(scores) if scores else 0.0
            ),
            "image_url": f"/api/images/{job_id}",
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Image detection failed: {exc}",
        ) from exc
    finally:
        await file.close()
        input_path.unlink(missing_ok=True)


@app.get("/api/images/{job_id}")
def get_image(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid image ID")

    path = OUTPUT_DIR / f"{job_id}_annotated.jpg"

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Annotated image not found; run detection again",
        )

    return FileResponse(
        path,
        media_type="image/jpeg",
        filename="annotated-image.jpg",
    )


# --------------------------------------------------
# VIDEO DETECTION
# --------------------------------------------------

@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    model_key: str = Form("sku110k"),
    confidence: float = Form(0.25),
):
    validate_confidence(confidence)

    suffix = Path(file.filename or "clip.mp4").suffix.lower()

    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format",
        )

    job_id = uuid.uuid4().hex
    input_path = OUTPUT_DIR / f"{job_id}_input{suffix}"
    raw_path = OUTPUT_DIR / f"{job_id}_raw.mp4"
    final_path = OUTPUT_DIR / f"{job_id}_annotated.mp4"

    try:
        with input_path.open("wb") as target:
            shutil.copyfileobj(file.file, target)

        model = get_model(model_key)

        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Could not read uploaded video",
            )

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            cap.release()
            raise HTTPException(
                status_code=400,
                detail="Video has invalid dimensions",
            )

        writer = cv2.VideoWriter(
            str(raw_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        if not writer.isOpened():
            cap.release()
            raise HTTPException(
                status_code=500,
                detail="Could not create annotated video",
            )

        frame_index = 0
        frame_detections_total = 0
        confidence_sum = 0.0
        confidence_samples = 0
        unique_track_ids = set()
        current_frame_count = 0
        event_rows = []
        started_all = time.perf_counter()

        # Reset any tracker state left by a previous video upload.
        predictor = getattr(model, "predictor", None)
        if predictor is not None:
            for tracker in getattr(predictor, "trackers", []):
                if hasattr(tracker, "reset"):
                    tracker.reset()

        try:
            while True:
                ok, frame = cap.read()

                if not ok:
                    break

                started_frame = time.perf_counter()

                # Track objects across frames instead of counting every
                # frame-level detection as a new physical object.
                prediction = model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    imgsz=960,
                    conf=0.20,
                    iou=0.50,
                    agnostic_nms=True,
                    max_det=1000,
                    verbose=False,
                )[0]
                writer.write(prediction.plot())

                scores = get_scores(prediction)
                count = len(scores)
                current_frame_count = count
                frame_detections_total += count
                confidence_sum += sum(scores)
                confidence_samples += count
                frame_index += 1

                tracked_objects = []
                boxes = prediction.boxes
                ids = (
                    boxes.id.int().tolist()
                    if boxes is not None and boxes.id is not None
                    else [None] * count
                )
                xyxy = (
                    boxes.xyxy.int().tolist()
                    if boxes is not None and len(boxes) > 0
                    else []
                )
                class_ids = (
                    boxes.cls.int().tolist()
                    if boxes is not None and len(boxes) > 0
                    else []
                )
                names = prediction.names or {}

                for index, score in enumerate(scores):
                    track_id = ids[index] if index < len(ids) else None
                    if track_id is not None:
                        unique_track_ids.add(int(track_id))
                        object_id = f"OBJ-{int(track_id):03d}"
                    else:
                        # Low-confidence/unmatched detections can temporarily have no ID.
                        object_id = None

                    class_id = class_ids[index] if index < len(class_ids) else None
                    class_name = names.get(class_id, str(class_id)) if class_id is not None else MODEL_CONFIG[model_key]["class_name"]
                    bbox = xyxy[index] if index < len(xyxy) else None

                    tracked_objects.append({
                        "object_id": object_id,
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(float(score), 4),
                        "bbox": bbox,  # [x1, y1, x2, y2] pixel coordinates
                    })

                elapsed = time.perf_counter() - started_frame
                event_rows.append({
                    "frame": frame_index,
                    "timestamp_seconds": round(
                        (frame_index - 1) / fps, 2
                    ),
                    "detections": count,  # Backward-compatible field for the existing UI
                    "current_frame_count": count,
                    "tracked_objects": tracked_objects,
                    "average_confidence": round(
                        sum(scores) / count, 4
                    ) if count else 0.0,
                    "processing_fps": round(
                        1 / max(elapsed, 1e-9), 2
                    ),
                })
        finally:
            cap.release()
            writer.release()

        if frame_index == 0:
            raise HTTPException(
                status_code=400,
                detail="No readable frames found",
            )

        # Convert output to browser-compatible H.264 if available.
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

            conversion = subprocess.run(
                [
                    ffmpeg, "-y",
                    "-i", str(raw_path),
                    "-an",
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(final_path),
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )

            if (
                conversion.returncode != 0
                or not final_path.exists()
                or final_path.stat().st_size == 0
            ):
                shutil.copy2(raw_path, final_path)

        except Exception:
            shutil.copy2(raw_path, final_path)

        elapsed_all = time.perf_counter() - started_all

        return {
            "job_id": job_id,
            "video_name": file.filename or "uploaded video",
            "model_key": model_key,
            "model_label": MODEL_CONFIG[model_key]["label"],
            "class_name": MODEL_CONFIG[model_key]["class_name"],
            "frames_processed": frame_index,
            # Unique tracker IDs observed in this video, not the sum across frames.
            "total_detections": len(unique_track_ids),
            "unique_tracked_objects": len(unique_track_ids),
            "frame_detections_total": frame_detections_total,
            "current_frame_count": current_frame_count,
            "average_confidence": (
                confidence_sum / confidence_samples
                if confidence_samples else 0.0
            ),
            "processing_fps": frame_index / max(elapsed_all, 1e-9),
            "duration_seconds": frame_index / fps,
            "events": event_rows,
            "video_url": f"/api/videos/{job_id}",
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {exc}",
        ) from exc
    finally:
        await file.close()
        input_path.unlink(missing_ok=True)
        raw_path.unlink(missing_ok=True)


@app.get("/api/videos/{job_id}")
def get_video(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid video ID")

    path = OUTPUT_DIR / f"{job_id}_annotated.mp4"

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Annotated video not found; run detection again",
        )

    return FileResponse(
        path,
        media_type="video/mp4",
        filename="annotated-output.mp4",
    )
