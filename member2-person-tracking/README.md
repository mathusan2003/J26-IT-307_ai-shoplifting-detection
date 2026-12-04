# Component 2 — Multi-Person Tracking

This isolated module tracks `person` detections from Member 1 and writes the
contract-compliant tracking sequence consumed by Member 3. It uses a
ByteTrack-style two-pass IoU association strategy plus a constant-velocity
Kalman filter for brief missed detections. It also includes independent retail
zone dwell and transition analytics.

## Status

- [x] YOLOv8 person-detection adapter (`src/detector.py`)
- [x] Two-pass tracker and motion prediction (`src/tracker.py`)
- [x] Polygon zone analytics (`src/zone_analytics.py`)
- [x] Contract-formatted JSON writer (`main.py`)
- [x] Unit tests for identity, zones, and evaluation metrics
- [x] MOT evaluation CLI for IDSW, IDF1, MOTA, occlusion recovery, and FPS helpers
- [x] OpenCV ID/trajectory overlay and annotated video export (`demo_track.py`)
- [ ] Run the evaluation on labelled retail test clips

## Local use

From this directory, provide one detection-frame object or a list of them:

```powershell
python -m pip install -r requirements.txt
python main.py tests/fixtures/sample_detections.json --output outputs/tracking_log.json
python demo_track.py --detections tests/fixtures/sample_detections.json --video path/to/clip.mp4 --output-video outputs/annotated.mp4 --output-json outputs/tracking_log.json
python -m unittest discover -s tests -v
python prepare_person_dataset.py
python train_detector.py
python demo_track.py --video Dataset/videos/not_shoplifting1.mp4 --weights models/yolov8n.pt --ultralytics-track --no-zones --output-video outputs/not_shoplifting1_tracked.mp4 --output-json outputs/not_shoplifting1_tracking.json
python main.py --video Dataset/videos/not_shoplifting1.mp4 --weights models/yolov8n.pt --output outputs/not_shoplifting1_tracking.json --output-video outputs/not_shoplifting1_tracked.mp4
```

## Dataset cleaning and pretrained baseline

Keep source footage in `data/raw_videos/`; the cleaning pipeline never deletes
or modifies those files. It recursively validates supported videos, checks
SHA-256 duplicates, and copies results to `data/cleaned_videos/` or
`data/rejected_videos/`:

```powershell
python src\clean_dataset.py
```

The default run decodes every frame and writes
`outputs/metrics/dataset_cleaning_report.csv`. Use
`--sample-only` only for a quick preliminary inventory; it does not provide
the same validation guarantee.

Run the pretrained YOLOv8 person detector with Ultralytics ByteTrack over all
cleaned videos:

```powershell
python src\run_tracking_dataset.py
```

This writes an annotated video, contract-shaped frame JSON, and frame-level
CSV for each input video under `outputs/videos/`, `outputs/json/`, and
`outputs/metrics/`. The default weights are `models/yolov8n.pt`; use
`--weights` to compare a fine-tuned checkpoint later. The generated
`person_id` values are tracker IDs, not real-world identities.

The default [zones.json](configs/zones.json) marks `Entrance` as
`start_zone` and `Checkout` as `end_zone`. The batch tracker draws all
configured polygons and adds `zone`, `start_zone`, `end_zone`, and
`reached_end_zone` fields to each track. Edit the polygon coordinates to match
each camera before running; the current coordinates assume a 1280x720 view.

ByteTrack is not a trainable detector model. Its behavior is controlled by
association thresholds and track-buffer settings in
[tracker_config.yaml](configs/tracker_config.yaml). Tune those settings and
evaluate on ground-truth annotations rather than attempting to train
ByteTrack from scratch.

The modular application is split into `config.py`, `kalman_filter.py`,
`ciou_matching.py`, `bytetrack.py`, and `retail_analytics.py`. Its defaults
are the specified `T_high=0.6`, `T_low=0.1`, `T_new=0.7`, CIoU distance
threshold `0.3`, and a 90-frame occlusion buffer. `main.py --video` runs
YOLOv8 class-0 inference, two-stage ByteTrack association, OpenCV dashboard
overlays, polygon zone analytics, and writes frame telemetry including
trajectories, zone, dwell, transitions, and occupancy. Use `--show` for the
live window; omit it for headless servers.

`train_detector.py` and `train_custom.py` start from `models/yolov8n.pt` and
select device `0` only when `torch.cuda.is_available()` is true; otherwise
they use CPU. `src/train_yolo.py` uses the same explicit device selection and
refuses to reuse its existing run directory or output checkpoint. Explicit
CUDA requests fail early when CUDA is unavailable. The detector scripts use
new Ultralytics run directories and keep `best.pt` and `last.pt`; optional
checkpoint exports refuse to overwrite existing files.

On 2026-12-01, the module `.venv` was verified with Python 3.12.10,
PyTorch 2.14.1+cu132, CUDA runtime 13.2, and an NVIDIA RTX 3050 6GB Laptop
GPU. A CUDA tensor operation and YOLO inference with `device=0` both succeeded.
Do not reinstall the older optional CUDA requirements over this verified
environment. Ground-truth training remains gated on human annotation
verification. An explicitly requested pseudo-label experiment can run on a
separate dataset and must be reported as AI-generated rather than
human-verified.

After the full audit finishes, rebuild detailed statistics and run the
dataset-quality gate before pseudo-label training:

```powershell
python scripts\summarize_full_person_audit.py --output outputs\ai_pseudo_audit_20261201
python scripts\validate_pseudo_dataset.py --dataset outputs\ai_pseudo_audit_20261201\experimental_dataset --audit-results outputs\ai_pseudo_audit_20261201\full_audit_results.jsonl
```

The validator exports box-overlay samples and a provenance manifest.
`train_pseudo_dataset.py` refuses to train unless `quality_report.json` reports
a pass.

After training, track only the existing `Dataset/videos/` files with the new
best checkpoint using
`python scripts\run_pseudo_bytetrack.py --weights outputs\ai_pseudo_audit_20261201\training\yolov8n_pseudo_20261201\weights\best.pt`.
Outputs go to a new `outputs/ai_pseudo_audit_20261201/bytetrack/` directory.
The report includes track-ID counts and throughput; ID-switch metrics require
ground-truth tracking labels and are not inferred from detector output.
After the tracking job finishes, verify the input/output pairs, tracking JSON,
frame counts, sampled video decoding, and export a representative contact sheet:

```powershell
python scripts\verify_bytetrack_outputs.py --video-dir Dataset\videos --output outputs\ai_pseudo_audit_20261201\bytetrack
```

The decode verification samples the first, middle, and last output frames; it is
not a full frame-by-frame codec check. Then create the consolidated report with
`python scripts\build_pseudo_experiment_report.py --experiment-root outputs\ai_pseudo_audit_20261201`.

All local Ultralytics entry points configure `YOLO_CONFIG_DIR` to the ignored
project-local `.ultralytics/` directory before importing Ultralytics. This
avoids depending on the user's Windows roaming settings file.

The optional `requirements-cuda.txt` records the earlier CUDA 12.8 setup and
is not a command to run over the currently verified CUDA 13.2 environment.
PyTorch wheels provide their CUDA runtime; the NVIDIA driver is required, but
a separate CUDA Toolkit installation is not.

`prepare_person_dataset.py` generates pseudo-labels from the local pretrained
model; those predictions are not ground truth. Review the labels before
training. Its random image-level split is not appropriate for adjacent frames
from the same sequence. Both dataset-preparation scripts now refuse to replace
an existing output directory; choose a fresh output and config path before
running them.
The source `Dataset/` images and videos are not training-ready merely because
they are in a directory.

For a conservative, GPU-backed pseudo-label audit of the local image folders,
run `python scripts/audit_full_person_dataset.py --batch-size 4 --device 0`
from this module's working directory. It compares `models/yolov8n.pt` with
`models/yolov8n_finetuned.pt`, validates YOLO labels, flags model disagreement,
and writes results, corrected-label suggestions, a camera-group split dataset,
and a report under `outputs/ai_pseudo_audit_20261201/`. The fine-tuned detector
is related to the base YOLOv8 model, so agreement is not independent
ground-truth verification. Only the core `cam multi-person` source can be
selected for the experimental dataset; other inputs are audited but excluded
when their sequence/provenance is insufficient. Empty-label images without
positive cross-model support are kept out of training, and the 64x64
`Shoplifting/` folder and videos are excluded. The resulting labels and all
training/validation/test metrics are AI-generated pseudo-label data, not
human-verified ground truth. This audit does not start training. If the
generated report shows all three splits are populated and you want to run the
pseudo-label experiment, use
`python scripts/train_pseudo_dataset.py --data outputs/ai_pseudo_audit_20261201/experimental_dataset/data.yaml`.
It requires the verified CUDA device, uses batch size 4 by default, and refuses
to overwrite an existing run. Its test metrics remain pseudo-label metrics,
not independent ground-truth performance.

`prepare_cam_multiperson.py` copies images from `Dataset/cam multi-person/`
and copies matching sibling `.txt` files when present; missing annotations
become empty label files. Verify class IDs, normalized coordinates, and box
correctness before use. Its default random frame-level split can leak
near-identical camera frames between train and validation, so use a
sequence-grouped split and a separate test set for evaluation.

The YOLO directory layout is:

```text
Dataset/yolo/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── (data.yaml is written to configs/data.yaml)
```

Each YOLO label row must use normalized `class_id x_center y_center width
height` values, with class `0` named `person`. Keep unreviewed pseudo-labels
clearly distinguished from ground truth. Dataset contents and generated
training outputs remain local and are ignored by Git.

`main.py` and `demo_track.py` emit only the fields currently approved in `docs/api-contract.md`:
`frame_id`, `tracks[].person_id`, `tracks[].bbox`, and `tracks[].center`.
Zone names can appear on the annotated video. They are not written into the shared handoff JSON.

`demo_track.py` maps video frame 0 to the first `frame_id` in the detection file unless you pass `--frame-id-start`. If `--detections` is omitted, it runs the optional YOLOv8 adapter on the video instead.

It also writes `outputs/tracking_outcomes.json` with every listed Component 2 outcome: persistent IDs, trajectories, per-frame coordinates, zone transitions, shelf visits, entry/exit, occupancy, timestamps, dwell, and track status (`active`, `temporarily_lost`, `terminated`). That file is for this module. The Member 3 handoff JSON stays contract-only.

For Ultralytics' built-in persistent ByteTrack, use `--ultralytics-track`.
This passes `conf=0.1`, `iou=0.5`, `classes=[0]`, and
`tracker=bytetrack.yaml` by default, so low-confidence person detections can
participate in occlusion recovery. It writes the same contract-compliant
`person_id`, `bbox`, and `center` fields as the custom tracker. Add `--show`
for the live OpenCV window; omit it for headless processing.

A contract-shaped detection sample lives at `tests/fixtures/sample_detections.json`.

## Evaluation

The live dashboard reports tracker diagnostics only. It does not calculate
MOTA, MOTP, IDF1, or ID switches without human-verified tracking ground truth.
The offline evaluator accepts one camera/sequence at a time and requires a
fully reviewed sequence assigned to the test split.

### Prepare and verify tracking annotations

Create a frame manifest for one source video, preserving its camera and
sequence identity:

```json
{
  "frames": [
    {"frame_id": 0, "image": "frames/video-01/000000.jpg"},
    {"frame_id": 1, "image": "frames/video-01/000001.jpg"}
  ]
}
```

Create an unreviewed template; it contains no candidate labels and never
promotes AI-generated boxes:

```powershell
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py template `
  path\to\frame_manifest.json outputs\ground_truth\video-01.json `
  --camera-id camera-01 --sequence-id video-01
```

Manually annotate each frame with `tracks` containing a persistent
`person_id`, absolute-pixel `bbox` (`[x1, y1, x2, y2]`), `review_status`,
`reviewer`, and timezone-aware ISO 8601 `reviewed_at`. Frames also require a
review status, reviewer, and timestamp, including verified empty frames.
Statuses are `UNREVIEWED`, `VERIFIED`, `CORRECTED`, or `REJECTED`; only
`VERIFIED`/`CORRECTED` annotations from a completely reviewed sequence are
eligible for evaluation. Keep frames from one video together and use
CVAT/Label Studio or another visual annotator to create the boxes and track
IDs before recording the human decisions in this schema.

Create one sequence manifest from all sequence annotation files and assign
whole camera/sequence groups, never individual frames:

```powershell
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py split `
  path\to\sequences.json --output outputs\ground_truth\split_manifest.json --seed 42
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py validate `
  outputs\ground_truth\video-01.json --for-evaluation
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py report `
  --sequences outputs\ground_truth\video-01.json
```

The split command produces an immutable assignment manifest; it does not move
or overwrite source files. Pass that manifest to evaluation. If predictions
are the current frame-list format, provide their camera and sequence IDs:

```powershell
.\.venv\Scripts\python.exe evaluate.py outputs\tracking_log.json `
  outputs\ground_truth\video-01.json `
  --camera-id camera-01 --sequence-id video-01 `
  --split-manifest outputs\ground_truth\split_manifest.json
```

An unavailable or invalid ground truth produces `status: unavailable` and
`metrics: null`, not zero-valued scores. With valid test annotations, the
report includes MOTA, MOTP (mean matched IoU), IDF1, ID precision/recall, ID
switches, false positives/negatives, and occlusion recovery. HOTA is explicitly
reported as unavailable because this evaluator does not implement it. The
`measure_fps` helper measures processing FPS separately after warm-up.

For direct frame detection, install `ultralytics` in the team's agreed
environment and place `yolov8n.pt` under `models/` (model weights are ignored
by Git). The provided zones target a 1280×720 view; calibrate
`configs/zones.json` for the actual camera before evaluation.

## Evaluation reporting

Use annotated clips with ground truth to report ID switches (IDSW), MOTA, and
IDF1. Measure FPS around the complete detector-to-tracker loop after a warmup,
and report hardware, input resolution, detector weights, and thresholds. The
target is at least 25 FPS.

### Cam multi-person fine-tune

`prepare_cam_multiperson.py` creates an 80/20 split (`seed=42`) and writes
`dataset.yaml` with class `0: person`. It copies sibling label files when
present and creates empty files only when a source image has no matching
annotation. Inspect the source labels and prevent sequence leakage before
training. The default split is frame-random, so use a separate
sequence-grouped preparation process before fine-tuning. Zip and train from
`train_cam_multiperson_colab.ipynb`, then save the download as
`models/yolov8n-cam-multiperson.pt`.

Use [ANNOTATION_REVIEW.md](ANNOTATION_REVIEW.md) and
`scripts/annotation_review_server.py` to review the existing sample visually.
The source and candidate labels remain unchanged; decisions and corrected
label copies are stored separately. Its 156 bulk-approved samples were not
individually visually confirmed; the 64 corrected image records lack reviewer
attribution and do not contain persistent tracking IDs. None is automatically
tracking ground truth. Run `tracking_ground_truth.py report` to view the
current verified-annotation and evaluation-readiness counts.

```powershell
python prepare_cam_multiperson.py
tar -a -cf yolo_cam_multiperson.zip -C Dataset yolo_cam_multiperson
```

`src/detector.py` preserves its existing default and search order:
`models/yolov8n-person-track.pt`, `models/yolov8n-cam-multiperson.pt`, then
`models/yolov8n.pt`. It now reads class names from the loaded checkpoint and
refuses inference unless exactly one class is named `person`; it does not
silently assume that class 0 is a person. The mismatched default is not
automatically replaced.

### Checkpoint class and provenance audit

Checkpoint metadata, recorded training arguments, dataset YAMLs, and sample
predictions were inspected. The dataset YAMLs declare `person`, but several
weights record `item`; that conflict makes them unsafe for the person adapter
until their metadata/provenance is resolved. No weights were modified.

| Checkpoint | Recorded class mapping | Provenance and disposition |
| --- | --- | --- |
| `models/yolov8n-person-track.pt` and identical backup | `0: item` | Training args point to `configs/data.yaml` (`person`), 3 epochs. Metadata conflict; now rejected by the adapter. |
| `models/yolov8n-cam-multiperson.pt` | `0: item` | Training args point to `Dataset/yolo_cam_multiperson/dataset.yaml` (`person`), 20 epochs. Metadata conflict; now rejected. |
| `runs/detect/person_bytetrack/weights/best.pt` | `0: item` | Same person-labelled dataset YAML; metadata conflict; now rejected. |
| `models/yolov8n_finetuned.pt` and identical backup | `0: person` | Args point to `training_dataset/data.yaml`; it uses the same `images` directory for train and validation and records 1 epoch. Class mapping is consistent, but this is not an independent validation checkpoint. |
| Pseudo-training `best.pt` / `last.pt` | `0: person` | Trained from the AI-generated experimental dataset; not ground-truth validated. |
| `models/yolov8n.pt` | COCO `0: person` | Consistent pretrained COCO metadata and sample predictions. Selected only as the explicit, known-class baseline; not a project-trained or benchmark-validated detector. |

On two manually inspected review images, the COCO checkpoint returned
person-labelled boxes; the fine-tuned and pseudo-trained checkpoints missed
visibly present people in at least one sample. The two conflicting checkpoints
also returned boxes over people while labelling them `item`. These spot checks
are qualitative only and do not establish precision, recall, or accuracy.

### Benchmark

No manually verified tracking test sequence is currently available, so no
ground-truth MOTA, MOTP, IDF1, ID precision/recall, or ID-switch benchmark is
reported. Existing tracker counters and pseudo-label reports are not
substitutes. FPS results from earlier runs are not directly comparable because
the models, pipelines, and test conditions differ.

When a verified test sequence is available, compare models on the same video,
camera, resolution, thresholds, tracker settings, warmup, and hardware:

```powershell
python demo_track.py --video Dataset/videos/not_shoplifting1.mp4 --weights models/yolov8n.pt --no-zones --output-video outputs/coco_baseline.mp4 --output-json outputs/coco_baseline.json
python evaluate.py outputs/coco_baseline.json outputs/ground_truth/video-01.json --camera-id camera-01 --sequence-id video-01 --split-manifest outputs/ground_truth/split_manifest.json
```
