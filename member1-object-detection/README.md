# Component 1: Product/Object Detection

Component 1 detects visible retail objects in uploaded images and videos. It
does not detect people, infer intent, or establish that an item is merchandise
rather than a customer's personal belonging. Video mode can assign temporary
object track IDs with ByteTrack; those IDs are per-video tracker identities,
not persistent product identities.

## Current implementation

- FastAPI backend: `backend/main.py`
- React/Vite frontend: `frontend/`
- SKU-110K checkpoint: `models/sku110k_best.pt`
- Optional retail baseline checkpoint: `runs/detect/runs/retail/baseline_clean/weights/best.pt`
- Standalone JSON adapter: `src/detector.py` (defaults to root `yolov8n.pt`; it
  is separate from the FastAPI SKU-110K flow and filters explicit person,
  table, chair, and shelf class labels)
- ByteTrack settings are written to the temporary directory as
  `bytetrack_retail.yaml` and supplied to the video tracker.

Existing routes are retained: `GET /api/health`, `GET /api/models`,
`POST /api/detect/image`, `GET /api/images/{job_id}`,
`POST /api/detect/video`, `GET /api/videos/{job_id}`, and the session-scoped
`POST /api/detect/webcam` / `POST /api/detect/webcam/stop` endpoints. The frontend keeps
using the same upload routes, model list, annotated media URLs, and summary
fields. Image responses now also include `detections`, an array of `class_id`,
`class`, `confidence`, and `bbox` values. Video events retain `detections` and
`current_frame_count` as per-frame counts and include per-object `track_id`
and `object_id` (both null when the tracker did not assign an ID). Video
`unique_tracked_objects` counts distinct non-null tracker IDs. The legacy
video `total_detections` field continues to mean that same unique-ID count;
`frame_detections_total` is the sum of valid detections across frames.

The webcam client captures frames from its active browser camera stream in
sequence and posts them to `/api/detect/webcam` with a session ID and selected
model. The backend maintains a separate persistent ByteTrack model per active
session/model pair and expires idle sessions after 15 minutes; the client calls
the stop endpoint when webcam mode ends. The live camera preview overlays boxes
and only the corresponding assigned `ID n` text. Untracked detections get a
box without an ID label. Annotated image stills have no IDs because they are
not tracked; uploaded video annotations display assigned IDs only.

## Bounding boxes and tracking

All API boxes use pixel coordinates `[x1, y1, x2, y2]`, with the origin at the
top-left, `x2`/`y2` at the lower-right edge, and bounds clipped to
`0 <= x <= image width`, `0 <= y <= image height`. Invalid, non-finite, or
zero-area boxes are omitted. Confidence is in `[0, 1]`.

The video endpoint uses the selected confidence value and the configured
ByteTrack YAML. A missing tracker ID stays null and is excluded from unique
counts; it is not replaced with a fabricated stable ID. Tracker IDs may
fragment or switch during occlusion, so unique-ID counts are estimates and
need evaluation on representative labelled videos.

## Model and data limits

The SKU-110K conversion maps its one annotated class to `{0: "object"}`. It
provides shelf-object localization, not product-category classification.
Changing confidence, IoU, NMS, or tracker settings can tune box and association
behavior, but cannot reliably distinguish a phone sold on a shelf from a
similar phone carried by a customer, or infer whether an item is merchandise.
The standalone COCO adapter suppresses explicit `person`, `table`, `chair`,
and `shelf` class labels; that name filter cannot detect generic objects that
look like personal belongings or tell whether a bag is for sale.

The local retail-shelf annotations contain 45 images and `Product` and `Price`
rectangles only. SKU-110K has one `object` label across its train/validation/
test annotations. Neither provides category labels for phones, electronics,
groceries, drinks, fruit, shoes, watches, or bags; negative labels for personal
belongings/people/furniture/shadows; or cross-frame object identities. Accurate
category and merchandise-versus-belonging classification requires additional
representative labelled retail data. Tracking evaluation needs labelled video
sequences. No accuracy claim is made without that evaluation.

## Component 2 handoff

The existing shared contract and Component 2 JSON adapter expect `person`
detections, while this component is intentionally product/object-only.
Component 1 output must not be passed to the person tracker as if products were
people. Component 2's video mode already has a separate person-detection path.
The proposed integration is to run the two components on the same source,
align their independent outputs by `frame_id`, and pass only Component 2's
person detections/tracks into its person-tracking pipeline. Product detections
remain a separate per-frame stream for later analysis. This repository change
documents that boundary and does not modify Component 2.

## Setup and launch

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r member1-object-detection/backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --app-dir member1-object-detection --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd member1-object-detection/frontend
npm install
npm run dev
```

The frontend is available at `http://localhost:5173`. Set `VITE_API_URL` only
when the backend is not at `http://127.0.0.1:8000`.

## Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s member1-object-detection/tests -v
.\.venv\Scripts\python.exe -m compileall -q member1-object-detection/backend member1-object-detection/src member1-object-detection/tests
```

The tests use mocked model and video interfaces; they do not load weights or
start training.
