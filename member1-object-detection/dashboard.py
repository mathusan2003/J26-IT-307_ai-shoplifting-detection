
from pathlib import Path
import tempfile
import time
import subprocess
import threading
import sys

import av
import cv2
import imageio_ffmpeg
import pandas as pd
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend.main import TRACKER_CONFIG, draw_detections, get_detections

MODEL_TRACK_LOCK = threading.Lock()


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Retail Detection Dashboard",
    page_icon="📹",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Choose which trained detector the dashboard should use.
MODEL_OPTIONS = {
    "Retail baseline (45-image dataset)": {
        "path": PROJECT_ROOT / "runs" / "detect" / "runs" / "retail"
                / "baseline_clean" / "weights" / "best.pt",
        "class_description": "Product",
        "precision": 0.36018,
        "recall": 0.31491,
        "map50": 0.19558,
        "map5095": 0.08671,
        "evaluation_note": "Baseline validation metrics from its 45-image retail dataset.",
    },
    "SKU-110K (11,743 images; 1-epoch trial)": {
        "path": Path(__file__).resolve().parent / "models" / "sku110k_best.pt",
        "class_description": "object",
        "precision": 0.7904,
        "recall": 0.6969,
        "map50": 0.75804,
        "map5095": 0.41472,
        "evaluation_note": "SKU-110K validation metrics: 588 images, 90,968 boxes, 1 epoch.",
    },
}


# =========================================================
# MODEL
# =========================================================

@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)


@st.cache_resource
def get_live_stats():
    return {
        "lock": threading.Lock(),
        "frames": 0,
        "detections": 0,
        "confidence_sum": 0.0,
        "fps": 0.0,
        "events": [],
        "error": None,
    }


st.title("AI Retail Object Detection Dashboard")
st.caption("Component 1 — YOLO-Based Product Detection")

selected_model_name = st.selectbox(
    "Select detection model",
    list(MODEL_OPTIONS.keys()),
    index=1,
    help="SKU-110K detects generic shelf objects; it does not classify product names or detect people as a separate class.",
)
selected_model = MODEL_OPTIONS[selected_model_name]
MODEL_PATH = selected_model["path"]

if not MODEL_PATH.exists():
    st.error(f"Model not found: {MODEL_PATH}")
    st.info("Check that the selected model weights exist at the path shown above.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Could not load YOLO model: {exc}")
    st.stop()

st.success(f"YOLO model loaded: {selected_model_name}")

st.subheader("Model validation summary")
metric_cols = st.columns(4)
metric_cols[0].metric("Precision", f"{selected_model['precision']:.1%}")
metric_cols[1].metric("Recall", f"{selected_model['recall']:.1%}")
metric_cols[2].metric("mAP@50", f"{selected_model['map50']:.1%}")
metric_cols[3].metric("mAP@50–95", f"{selected_model['map5095']:.1%}")
st.caption(selected_model["evaluation_note"])
st.warning(
    "The two models were trained/evaluated on different datasets and settings. "
    "These summary metrics are not a fair direct comparison. Live/video detection "
    "counts and confidence values below are calculated for the current input."
)
if selected_model_name.startswith("SKU-110K"):
    st.info(
        "SKU-110K model class: 'object'. It detects generic shelf items; it does not "
        "identify specific product types (such as milk or biscuits) and does not replace "
        "a person-detection model."
    )

mode = st.radio(
    "Select input mode",
    ["Recorded Video", "Live Webcam"],
    horizontal=True,
)


# =========================================================
# VIDEO CONVERSION
# =========================================================

def convert_to_h264(input_path, output_path):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i", str(input_path),
            "-an",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Video conversion failed:\n" + result.stderr[-2500:]
        )

    if not Path(output_path).exists():
        raise RuntimeError("Converted video was not created.")

    if Path(output_path).stat().st_size == 0:
        raise RuntimeError("Converted video is empty.")

    check = cv2.VideoCapture(str(output_path))
    try:
        if not check.isOpened():
            raise RuntimeError("Converted video cannot be opened.")

        ok, frame = check.read()
        if not ok or frame is None:
            raise RuntimeError("Converted video has no readable frames.")
    finally:
        check.release()


# =========================================================
# RECORDED VIDEO PROCESSING
# =========================================================

def process_video(input_path, raw_output_path, confidence):
    video = cv2.VideoCapture(str(input_path))

    if not video.isOpened():
        raise RuntimeError("Could not open uploaded video.")

    writer = None

    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            raise RuntimeError("Invalid video dimensions.")

        writer = cv2.VideoWriter(
            str(raw_output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        if not writer.isOpened():
            raise RuntimeError("Could not create video writer.")

        frame_count = 0
        total_detections = 0
        unique_track_ids = set()
        confidence_sum = 0.0
        class_counts = {}
        events = []
        model_predictor = getattr(model, "predictor", None)
        if model_predictor is not None:
            for tracker in getattr(model_predictor, "trackers", []):
                if hasattr(tracker, "reset"):
                    tracker.reset()

        start_time = time.perf_counter()
        progress = st.progress(0)
        status = st.empty()

        while True:
            ok, frame = video.read()
            if not ok:
                break

            frame_start = time.perf_counter()

            with MODEL_TRACK_LOCK:
                result = model.track(
                    source=frame,
                    persist=True,
                    tracker=str(TRACKER_CONFIG),
                    imgsz=960,
                    conf=confidence,
                    iou=0.50,
                    agnostic_nms=True,
                    max_det=1000,
                    verbose=False,
                )[0]
            detections = get_detections(
                result, width=width, height=height, include_track_id=True
            )
            annotated = draw_detections(
                frame, detections, show_track_ids=True
            )

            if annotated.shape[:2] != (height, width):
                annotated = cv2.resize(annotated, (width, height))

            writer.write(annotated)

            frame_scores = [item["confidence"] for item in detections]
            frame_detections = len(detections)
            total_detections += frame_detections
            confidence_sum += sum(frame_scores)
            for item in detections:
                if item["track_id"] is not None:
                    unique_track_ids.add(item["track_id"])
                class_name = item["class"]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

            frame_count += 1
            elapsed = time.perf_counter() - frame_start

            if frame_detections:
                events.append({
                    "Frame": frame_count,
                    "Timestamp (s)": round((frame_count - 1) / fps, 2),
                    "Detections": frame_detections,
                    "Avg confidence": round(
                        sum(frame_scores) / len(frame_scores), 3
                    ),
                    "Processing FPS": round(1 / max(elapsed, 1e-9), 2),
                })

            if total_frames > 0:
                progress.progress(
                    min(frame_count / total_frames, 1.0)
                )

            status.write(
                f"Processed {frame_count} / {total_frames} frames"
                if total_frames > 0
                else f"Processed {frame_count} frames"
            )

        if frame_count == 0:
            raise RuntimeError("No readable frames in this video.")

        total_time = time.perf_counter() - start_time

        return {
            "frames": frame_count,
            "detections": total_detections,
            "frame_detections_total": total_detections,
            "unique_tracked_objects": len(unique_track_ids),
            "confidence": (
                confidence_sum / total_detections
                if total_detections else 0.0
            ),
            "fps": frame_count / max(total_time, 1e-9),
            "classes": class_counts,
            "events": events,
        }

    finally:
        video.release()
        if writer is not None:
            writer.release()


# =========================================================
# RECORDED VIDEO MODE
# =========================================================

if mode == "Recorded Video":
    uploaded = st.file_uploader(
        "Upload a recorded video",
        type=["mp4", "avi", "mov", "mkv"],
        key="recorded_upload",
    )

    confidence = st.slider(
        "Detection confidence threshold",
        0.10, 0.90, 0.25, 0.05,
        key="recorded_confidence",
    )

    if uploaded is not None:
        st.caption(f"Selected file: {uploaded.name}")

        if st.button("Run Detection", type="primary"):
            input_path = None
            raw_path = None
            final_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded.name).suffix or ".mp4",
                ) as f:
                    f.write(uploaded.getvalue())
                    input_path = f.name

                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".mp4"
                ) as f:
                    raw_path = f.name

                final_path = str(
                    Path(raw_path).with_name(
                        Path(raw_path).stem + "_h264.mp4"
                    )
                )

                with st.spinner("Detecting objects in video..."):
                    metrics = process_video(
                        input_path, raw_path, confidence
                    )

                with st.spinner("Converting video for browser playback..."):
                    convert_to_h264(raw_path, final_path)

                metrics["output_path"] = final_path
                metrics["video_name"] = uploaded.name
                st.session_state["recorded_result"] = metrics
                st.success("Detection completed successfully.")

            except Exception as exc:
                st.error(f"Processing error: {exc}")

                if final_path and Path(final_path).exists():
                    Path(final_path).unlink(missing_ok=True)

            finally:
                for path in (input_path, raw_path):
                    if path and Path(path).exists():
                        Path(path).unlink(missing_ok=True)

    data = st.session_state.get("recorded_result")

    if data:
        st.divider()
        st.subheader("Recorded Video Results")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Frames processed", data["frames"])
        c2.metric("Unique tracked objects", data["unique_tracked_objects"])
        c3.metric("Frame detections total", data["frame_detections_total"])
        c4.metric("Average confidence", f'{data["confidence"]:.1%}')
        c5.metric("Processing FPS", f'{data["fps"]:.2f}')

        output_path = Path(data["output_path"])

        if output_path.exists():
            video_bytes = output_path.read_bytes()

            st.subheader("Annotated Video")
            st.video(video_bytes, format="video/mp4")

            st.download_button(
                "Download Annotated Video",
                data=video_bytes,
                file_name="annotated_output.mp4",
                mime="video/mp4",
            )
        else:
            st.warning("Output video not found. Run detection again.")

        st.subheader("Detected Object Classes")
        st.json(data["classes"])

        st.subheader("Detection Event Log")
        if data["events"]:
            df = pd.DataFrame(data["events"])
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.download_button(
                "Download Event Log CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="detection_event_log.csv",
                mime="text/csv",
            )
        else:
            st.info("No detections were recorded.")


# =========================================================
# LIVE WEBCAM MODE
# =========================================================

elif mode == "Live Webcam":
    st.info(
        "Allow camera permission when your browser asks. "
        "This mode detects the classes supported by your current model."
    )

    live_confidence = st.slider(
        "Live confidence threshold",
        0.10, 0.90, 0.25, 0.05,
        key="live_confidence",
    )

    stats = get_live_stats()

    def webcam_callback(frame):
        image = frame.to_ndarray(format="bgr24")
        started = time.perf_counter()

        try:
            with MODEL_TRACK_LOCK:
                result = model.track(
                    source=image,
                    persist=True,
                    tracker=str(TRACKER_CONFIG),
                    imgsz=960,
                    conf=live_confidence,
                    iou=0.50,
                    agnostic_nms=True,
                    max_det=1000,
                    verbose=False,
                )[0]
            height, width = image.shape[:2]
            detections = get_detections(
                result, width=width, height=height, include_track_id=True
            )
            annotated = draw_detections(
                image.copy(), detections, show_track_ids=True
            )
            scores = [item["confidence"] for item in detections]

            elapsed = time.perf_counter() - started
            current_fps = 1.0 / max(elapsed, 1e-9)

            with stats["lock"]:
                stats["frames"] += 1
                stats["detections"] = len(scores)
                stats["confidence_sum"] = sum(scores)
                stats["fps"] = current_fps

                if scores:
                    stats["events"].append({
                        "Frame": stats["frames"],
                        "Detections": len(scores),
                        "Avg confidence": round(
                            sum(scores) / len(scores), 3
                        ),
                        "Processing FPS": round(current_fps, 2),
                    })

                    # Keep the event log bounded.
                    stats["events"] = stats["events"][-200:]

                stats["error"] = None

            return av.VideoFrame.from_ndarray(
                annotated, format="bgr24"
            )

        except Exception as exc:
            with stats["lock"]:
                stats["error"] = str(exc)
            return av.VideoFrame.from_ndarray(
                image, format="bgr24"
            )

    webrtc_streamer(
        key="retail-live-webcam",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=webcam_callback,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )

    # Refresh the displayed metrics periodically while Streamlit is running.
    @st.fragment(run_every="1s")
    def show_live_metrics():
        with stats["lock"]:
            frames = stats["frames"]
            detections = stats["detections"]
            confidence_sum = stats["confidence_sum"]
            fps = stats["fps"]
            events = list(stats["events"])
            error = stats["error"]

        st.subheader("Live Detection Metrics")
        c1, c2, c3 = st.columns(3)

        c1.metric("Frames processed", frames)
        c2.metric("Current frame detections", detections)
        c3.metric("Processing FPS", f"{fps:.2f}")

        if detections:
            st.metric(
                "Current frame average confidence",
                f"{confidence_sum / detections:.1%}",
            )

        if error:
            st.error(f"Live detection error: {error}")

        st.subheader("Live Detection Event Log")
        if events:
            st.dataframe(
                pd.DataFrame(events),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Waiting for webcam detections...")

    show_live_metrics()


# =========================================================
# DISCLAIMER
# =========================================================

st.divider()
st.caption(
    "Frame detections count box observations across frames; unique tracked "
    "objects count assigned ByteTrack IDs. These counts do not represent "
    "actual shelf stock or confirm shoplifting."
)
