# Person-detection annotation review workflow

The annotations currently stored beside `Dataset/cam multi-person` images are
structurally valid YOLO labels, but their provenance is undocumented and they
have not been human-certified. Treat them as candidate labels, not ground
truth. The deterministic sample export is a review aid; approving a sample
does not certify the remaining images.

## Open the review interface

The existing package is already exported at
`annotation_reviews/cam-review-seed42/`. From `member2-person-tracking/`, start
the local-only review server:

```powershell
.\.venv\Scripts\python.exe scripts\annotation_review_server.py
```

Open `http://127.0.0.1:8765/` in your browser. The server binds to loopback
only. Press `Ctrl+C` in its terminal when you finish. The page shows the original image beside an editable YOLO-box overlay, plus the
camera group, candidate/current box count, and saved review status. After the
AI audit has completed, human labels are cyan and independent model predictions
are dashed orange boxes with their confidence. Use the AI audit, manual status,
and camera-group filters to navigate; the default list contains pending samples
with the highest-priority items first.

To edit boxes, drag inside a box to move it, drag its lower-right handle to
resize it, or use **Draw person box** and drag on the annotated image to add
one. Select a box and choose **Delete selected box** to remove it. You can also
edit the YOLO text directly; every non-empty row must remain
`0 x_center y_center width height` with normalized coordinates. Empty text
represents no people and should only be used after visually verifying the
image.

Add your reviewer name and notes, then choose one status:

- **APPROVED** — candidate annotations match the image.
- **CORRECTED** — labels were changed or corrected. The changed text is saved
  under `corrections/`.
- **REJECTED** — unsuitable image or irrecoverably incorrect annotations.
- **NEEDS_REVIEW** — undecided; it remains marked for follow-up.

Each decision is saved immediately to `review_decisions.json`; changed labels
are saved separately as `corrections/review_NNNN.txt`. The generated candidate
files in `labels/`, images in `images/`, originals in `Dataset/`, and the
static manifest are not changed. Download decisions as JSON using the button
in the page. A changed label should normally be accompanied by `CORRECTED`;
the interface does not automatically infer your decision from the label edit.

## Run the AI-assisted audit

The local `models/yolov8n.pt` checkpoint is used on CPU; the audit does not
download a model, install dependencies, or require CUDA. From
`member2-person-tracking/`, run:

```powershell
.\.venv\Scripts\python.exe scripts\audit_annotation_quality.py
```

The audit verifies the existing decisions backup before inference, compares
person boxes using one-to-one IoU matching at 0.50, and saves resumable
predictions separately to `annotation_reviews/cam-review-seed42/ai_audit_results.json`.
It creates `ai_audit_report.md` with the 42 saved decisions, pending count,
priority and anomaly totals, sample-level recommendations, and camera-group
summary. If interrupted, rerun the command to continue from saved results.

Restart or refresh the local review page after the audit. Review the HIGH
priority items first, then use filters for possible missing labels, possible
extra or duplicate labels, empty labels with possible people, uncertain
detections, and likely-correct samples. Select a sample to see its AI counts,
match counts, duplicate-label count, priority, confidence, and both box sets.
The original candidate labels are shown read-only beside the current editable
corrected labels. The AI suggestion list exposes each prediction with a
confidence value and separate Accept/Reject actions. **Accept all
high-confidence suggestions** only includes unmatched predictions with
confidence at least 0.50; individual Accept is an explicit human confirmation
and is available for lower-confidence unmatched predictions too. Accepted
boxes are saved in `corrections/` and AI dispositions in
`ai_review_states.json`; they do not alter `review_decisions.json` or mark a
sample reviewed. Rejected AI predictions are tracked separately.

Use **Next pending** to skip samples with a saved status. A sample is only
counted as reviewed after you explicitly choose a status. APPROVED requires
the original candidate boxes to remain unchanged; CORRECTED requires a changed
label set; REJECTED is for unsuitable images; and NEEDS_REVIEW is for cases
that remain uncertain. If AI flags issues, the interface asks you to confirm
before APPROVED. The progress header breaks out reviewed, approved, corrected,
rejected, needs-review, pending, and confirmed AI boxes. **Download progress
report** exports the current camera-group summary.

Predictions are not ground truth; inspect the original image, especially for
posters, TVs, and displays. Manual decisions stay separate in
`review_decisions.json`, and the AI audit never auto-approves or auto-rejects.

Samples carrying the `bulk_ai_approved` marker were batch-approved without
individual visual inspection at the user's explicit direction. The interface
opens on these samples when any remain, shows a warning, and labels them as
unverified. Recheck the corrected label overlay against the original image.
Click APPROVED only after confirming the boxes and image are suitable; this
records that visual confirmation and removes the unverified marker. If boxes
need adjustment, save the corrected labels with CORRECTED instead.

The report reflects only the 220-image review sample and does not certify the
remaining dataset.

## Sequence-level tracking ground truth

The image review package above is not a tracking benchmark: it has no
persistent person IDs or video-frame sequences. Its 156 bulk-approved samples
were not individually visually confirmed. The 64 corrected image records are
also not sequence-level tracking labels. Keep these records separate from
tracking ground truth.

Create a frame manifest containing ordered frames from one source video and
create a new annotation template. Templates are unreviewed and contain no
auto-approved model predictions:

```powershell
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py template `
  path\to\frame_manifest.json outputs\ground_truth\video-01.json `
  --camera-id camera-01 --sequence-id video-01
```

In each frame, manually annotate a `tracks` list with `person_id` and an
absolute-pixel `bbox` (`[x1, y1, x2, y2]`). Keep the same positive integer
`person_id` for a person throughout that video sequence. Each frame and each
track annotation has a separate `review_status`, `reviewer`, and timezone-aware
ISO 8601 `reviewed_at` field. Allowed states are:

- `UNREVIEWED` — no human decision; cannot be used as ground truth.
- `VERIFIED` — visually checked and accepted without correction.
- `CORRECTED` — visually checked and corrected by the reviewer.
- `REJECTED` — annotation rejected; rejected tracks are excluded, and a
  rejected frame makes its sequence ineligible for evaluation.

Record a reviewer and timestamp for each final decision, including rejected
annotations and verified empty frames. Use a visual annotation tool to review
the source video; do not mark model-generated boxes `VERIFIED` without
individually checking them. The JSON is intentionally sequence-scoped, so ID
switch and MOT metrics are not carried across camera boundaries.

Assign whole camera/sequence groups to train, validation, or test, validate the
sequence, and report verified counts:

```powershell
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py split `
  path\to\sequences.json --output outputs\ground_truth\split_manifest.json --seed 42
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py validate `
  outputs\ground_truth\video-01.json --for-evaluation
.\.venv\Scripts\python.exe scripts\tracking_ground_truth.py report `
  --sequences outputs\ground_truth\video-01.json
```

The split command writes one assignment per complete camera/sequence group
without moving or modifying source frames. `report` also summarizes the legacy
image-review package separately and never upgrades those decisions into
tracking ground truth.

## Export a review sample

From `member2-person-tracking/`, create a fresh output directory (the exporter
never overwrites one):

```powershell
.\.venv\Scripts\python.exe scripts\export_annotation_review.py --output annotation_reviews\cam-review-seed42 --sample-size 220 --seed 42
```

The output contains:

- `images/`: copies of sampled source images.
- `labels/`: read-only candidate YOLO labels used by the interface.
- `overlays/`: numbered red-box visualizations of those labels.
- `review_manifest.csv`: camera group, box count, and package paths. Review
  decisions are stored separately as described above.

Never modify the originals under `Dataset/`. Review each row against the
original image; remove boxes on posters, reflections, mannequins, or other
non-person objects. Empty labels are valid only after a reviewer confirms that
the image contains no people.

This seeded sample is for assessing label quality and training the review
process. It is not a substitute for reviewing every label that will be used
for a ground-truth training or test set. Use an annotation tool such as CVAT
or Label Studio for full-set correction; import the images and candidate
labels, verify every image, and export a clean single-class YOLO dataset.

## Before training

1. Keep the 38 local videos out of training data. They may be used for tracking
   evaluation only.
2. Do not treat files in `Dataset/no one in camera` as negatives until a human
   confirms each contains no person; create empty labels only for confirmed
   negatives.
3. Exclude the 64x64 `Dataset/Shoplifting` thumbnails from person detection:
   they are too small for reliable person boxes. Review other unlabeled image
   folders and annotate useful person images before including them.
4. Split by source camera/sequence before copying images. Keep a camera
   sequence in only one of train, validation, or test; use a fixed seed and
   check exact duplicates across splits.
5. Require a separate human-reviewed test set. Never report pseudo-label
   agreement as ground-truth precision, recall, or mAP.
6. Preserve the existing `Dataset/`, `Dataset/yolo/`,
   `Dataset/yolo_cam_multiperson/`, checkpoints, and run directories. Prepare
   a new dataset/config destination; the preparation scripts refuse to
   overwrite existing directories or configs.
