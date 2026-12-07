// Tooltip text for the LIVE TRACKING DIAGNOSTICS panel.
// Every calculation below was checked against the backend code:
//   FPS                    src/live_session.py (EMA of 1000 / frame time in ms)
//   Active / Lost tracks   src/live_session.py (records with status active / temporarily_lost)
//   Detections             src/live_session.py (detections_now = len(detections) for this frame)
//   New track IDs          src/tracker.py (new_ids) and src/live_eval.py (running total)
//   Track restorations     src/tracker.py (_reenter -> restored_ids) and src/live_eval.py (running total)
//   Cross-camera handovers src/tracker.py (handover_ids) and src/live_eval.py (running total)
//   Association CIoU       src/tracker.py (match_ious) and src/utils.py (ciou), averaged in src/live_eval.py

export const METRIC_HELP = {
  fps: {
    name: "FPS (frames per second)",
    measures:
      "How many frames the live loop finishes each second. This is the processing rate of this dashboard, not the frame rate of the video file.",
    calc:
      "Smoothed value: 0.85 × previous FPS + 0.15 × (1000 ÷ time for this frame in ms). The frame time covers reading the frame, detection, tracking, drawing and JPEG encoding.",
    direction: "Higher is better for live monitoring. A value well below the video's own frame rate means frames are being skipped.",
    example: "If one frame takes 100 ms, the instant value is 1000 ÷ 100 = 10 FPS.",
    limitation: "Depends on the hardware and the selected model. It says nothing about accuracy.",
  },
  active_tracks: {
    name: "Active tracks",
    measures: "People whose track is currently matched to a detection in this frame.",
    calc: "Count of tracks with status 'active' in the current frame.",
    direction: "No single target. It should match the number of people you can see in the frame.",
    example: "Three people visible and all matched to a box → 3 active tracks.",
    limitation: "A person who is visible but missed by the detector is not counted here.",
  },
  lost_tracks: {
    name: "Lost tracks",
    measures:
      "Tracks the tracker is still holding after a missed detection. The person is not detected in this frame, but the track is kept for a short time.",
    calc: "Count of tracks with status 'temporarily_lost' in the current frame, using the tracker's missed-frame limit.",
    direction: "Lower is better. Many lost tracks usually mean occlusion or detector misses.",
    example: "A person walks behind a shelf for 2 frames → their track shows as lost during those frames.",
    limitation: "A lost track is kept on prediction only. It is not a verified detection.",
  },
  detections: {
    name: "Detections",
    measures: "Person boxes the detector produces for this frame, after the person-class and box-size filters.",
    calc: "Number of detection boxes in the current frame that pass the person-class filter and the box shape and size rules.",
    direction: "No single target. It should roughly match the people visible in the frame.",
    example: "Four boxes pass the filters in this frame → Detections = 4.",
    limitation: "Boxes that fail the shape or size rules (for example very small or very wide boxes) are not counted.",
  },
  new_track_ids: {
    name: "New track IDs",
    measures:
      "Identities the tracker has created since the session started. Each new ID is a person the tracker did not match to an existing track.",
    calc: "Running total of new track IDs created by the tracker, reset when the model or the source changes.",
    direction: "Lower is better for stable identity. A new ID for a person already tracked means the identity was lost.",
    example: "Five people enter one by one → 5 new IDs. If one person gets a second ID after being hidden, the total is 6.",
    limitation: "Some new IDs are correct (new people). The number alone cannot separate correct and incorrect new IDs without verified tracking labels.",
  },
  track_restorations: {
    name: "Track restorations",
    measures:
      "Earlier tracks that were re-matched to a person who reappeared, instead of starting a new ID.",
    calc: "Running total of parked tracks re-matched by overlap and appearance similarity, reset when the model or the source changes.",
    direction: "Higher is better when people are truly the same person. A high number with many false matches is not good.",
    example: "A person leaves the frame and returns; the tracker keeps the old ID → 1 restoration.",
    limitation: "Restorations are not verified against labels, so a wrong re-match is counted as a success.",
  },
  cross_camera_handovers: {
    name: "Cross-camera handovers",
    measures:
      "Restorations where the matched track came from a different clip in the same session. This only happens when the viewer switches between clips and the IDs are kept.",
    calc: "Running total of restored tracks whose stored camera ID differs from the current camera ID.",
    direction: "No direction is better. It is an event count.",
    example: "Clip A ends with person 3 parked; clip B starts and person 3 is re-matched → 1 handover.",
    limitation: "This is not identity matching across real cameras. It only compares clips played in this session.",
  },
  association_ciou: {
    name: "Association CIoU (diagnostic)",
    measures:
      "How closely the predicted box of each matched track agrees with the detection box it was matched to.",
    calc:
      "CIoU = IoU − (squared centre distance ÷ squared diagonal of the enclosing box) − α × v, where v measures the aspect-ratio difference. Negative values are set to 0. The average is taken over matched pairs in a frame, then over frames that had at least one match.",
    direction: "Higher is better. Values near 1 mean very close overlap; values near 0 mean weak agreement.",
    example: "Predicted box and detection overlap strongly with the same centre and shape → value close to 0.9.",
    limitation:
      "A diagnostic of matching agreement only. It is not an accuracy score and it is not a measure of identity correctness.",
  },

  // Phase 4: offline model comparison. Calculations match scripts/run_model_comparison.py.
  cmp_precision: {
    name: "Precision (pseudo-label test)",
    measures: "Share of detections that match a pseudo-label person box on the test split.",
    calc: "Ultralytics val, person class only, at the confidence where F1 peaks. Labels are AI-generated pseudo labels.",
    direction: "Higher is better, but read it with recall: a model can gain precision by finding fewer people.",
    example: "0.73 means about 73 of every 100 detections matched a pseudo-label box.",
    limitation: "Pseudo labels were not human-verified and the test split has only 12 images. This is not ground-truth accuracy.",
  },
  cmp_recall: {
    name: "Recall (pseudo-label test)",
    measures: "Share of pseudo-label person boxes that the model found on the test split.",
    calc: "Ultralytics val, person class only, at the confidence where F1 peaks. Labels are AI-generated pseudo labels.",
    direction: "Higher is better, but read it with precision.",
    example: "0.92 means about 92 of every 100 pseudo-labelled people were found.",
    limitation: "Pseudo labels were not human-verified and the test split has only 12 images. This is not ground-truth accuracy.",
  },
  cmp_map50: {
    name: "mAP50 (pseudo-label test)",
    measures: "Average precision where a detection counts as correct at IoU ≥ 0.50.",
    calc: "Ultralytics val; area under the precision-recall curve for person, averaged over classes that have labels.",
    direction: "Higher is better.",
    example: "0.84 means strong overlap-tolerant detection on the pseudo labels.",
    limitation: "Pseudo labels, not human-verified, 12 images. Not a measure of real-world accuracy.",
  },
  cmp_map50_95: {
    name: "mAP50-95 (pseudo-label test)",
    measures: "Average precision averaged over IoU thresholds from 0.50 to 0.95, which rewards tight boxes.",
    calc: "Ultralytics val; mean of the AP values at ten IoU thresholds (0.50, 0.55 … 0.95), person class only.",
    direction: "Higher is better.",
    example: "0.51 means boxes are often close but not always tight.",
    limitation: "Depends on pseudo-label box quality. Not ground-truth accuracy.",
  },
  cmp_inference_ms: {
    name: "Inference time (ms per image)",
    measures: "Time the model spends on one image during the offline validation pass.",
    calc: "Ultralytics speed['inference'] averaged over the test images. Excludes preprocessing and postprocessing.",
    direction: "Lower is better.",
    example: "11.8 ms means about 85 images per second for the model alone.",
    limitation: "Depends on GPU and load at the time. Measured on this machine only.",
  },
  cmp_fps: {
    name: "Processing FPS (recorded clip)",
    measures: "How fast the full tracking loop ran over the recorded clip.",
    calc: "Frames processed ÷ total loop time. The loop includes reading, detection, tracking, drawing and writing the output video.",
    direction: "Higher is better for live use. Not the video's own frame rate.",
    example: "24 FPS means the loop handled 24 frames per second.",
    limitation: "Includes output video writing, so it is slower than the live dashboard loop alone.",
  },
  cmp_gpu_peak: {
    name: "GPU memory peak (MiB)",
    measures: "The most GPU memory PyTorch used while this model ran in its own process.",
    calc: "torch.cuda.max_memory_allocated (allocated) and max_memory_reserved (reserved), in MiB.",
    direction: "Lower is better on a 6 GB card, since several models must not load at once.",
    example: "120 MiB allocated means the model used about 120 MiB at peak.",
    limitation: "Process-wide peak. Other programs on the GPU are not included.",
  },
  cmp_unique_ids: {
    name: "Unique track IDs (recorded clip)",
    measures: "How many different person IDs the tracker issued on the clip.",
    calc: "Count of distinct person_id values in the tracking output.",
    direction: "Lower is usually better when the clip has a fixed number of people, because extra IDs often mean identities split.",
    example: "7 IDs for a clip with 4 people suggests some identities were split.",
    limitation: "Without ground truth you cannot tell whether a new ID is a new person or a split one.",
  },
  cmp_max_people: {
    name: "Max simultaneous persons (recorded clip)",
    measures: "The most people the model detected in one frame.",
    calc: "Largest number of tracks in any single frame.",
    direction: "Compare with the number of people you expect on the clip.",
    example: "5 means at least one frame had five tracked people.",
    limitation: "A count, not a correctness score. It can be high because of false positives.",
  },
  cmp_interruptions: {
    name: "Track interruptions (recorded clip)",
    measures: "How often a tracked person disappeared for one or more frames and then came back under the same ID.",
    calc: "For each ID, count the gaps between consecutive frames where it appears; sum over all IDs.",
    direction: "Lower is better.",
    example: "3 means three gaps were found across all IDs.",
    limitation: "A proxy: a person who really left the frame also creates a gap.",
  },
  cmp_no_det_frames: {
    name: "No-detection frames (recorded clip)",
    measures: "Frames in which the model found no person.",
    calc: "Count of frames with zero tracks.",
    direction: "Lower is better only if the clip actually has people in every frame.",
    example: "12 means 12 frames had no detections.",
    limitation: "Frames with no people in the clip are counted too.",
  },
  // Phase 5: analytics. Calculations match src/analytics_history.py and src/system_monitor.py.
  an_first_seen: {
    name: "First / last seen (video time)",
    measures: "When a person ID first and last appeared in this run, in seconds of video time.",
    calc: "Video time = frame index ÷ frame rate. First = first frame where the tracker reported the ID as active or temporarily lost; last = the latest such frame.",
    direction: "Information only. Use it to find when someone entered or left.",
    example: "First 3.20 s and last 9.80 s means the ID was visible in that window.",
    limitation: "A gap inside the window is not shown here; see the frames-seen count and the timeline.",
  },
  an_duration: {
    name: "Track duration",
    measures: "How long an ID was tracked, from first to last seen.",
    calc: "Last seen minus first seen, in seconds of video time.",
    direction: "Information only.",
    example: "6.6 s means the ID spans 6.6 seconds of video.",
    limitation: "Includes any gaps. Frames seen is the count of frames with the ID.",
  },
  an_confidence: {
    name: "Confidence history and distribution",
    measures: "Detector confidence over time, and how confidences are spread across 0.0 to 1.0.",
    calc: "Per frame: the mean, minimum and maximum of the detector confidences that passed the current threshold. Distribution: every detection counted into 10 bins.",
    direction: "Higher confidence means the detector was more certain; it does not prove the detection is right.",
    example: "Mean 0.62 in a frame means the detections in that frame averaged 0.62.",
    limitation: "Only detections that passed the threshold are recorded, so the distribution starts at the threshold.",
  },
  an_threshold: {
    name: "Detector threshold",
    measures: "The minimum confidence a detection needs before it is passed to the tracker.",
    calc: "Applied to the detector on each frame. Changing it does not reload the model.",
    direction: "Higher removes more weak detections (fewer false alarms, more misses). Lower keeps more.",
    example: "0.35 keeps detections of 0.35 or higher.",
    limitation: "Only affects new detections from the time it is set. Earlier history is not re-filtered.",
  },
  an_gpu_process: {
    name: "GPU memory (this dashboard)",
    measures: "GPU memory used by the dashboard process (its detector and buffers).",
    calc: "torch.cuda.memory_allocated (allocated) and memory_reserved (reserved), in MiB.",
    direction: "Lower is better on a 6 GB card.",
    example: "240 MiB allocated means the dashboard holds about 240 MiB.",
    limitation: "Excludes other programs using the GPU.",
  },
  an_gpu_whole: {
    name: "GPU (whole card)",
    measures: "Utilisation and memory for the whole GPU, including other programs.",
    calc: "nvidia-smi utilization.gpu, memory.used and memory.total, read at each refresh. Shows a dash if nvidia-smi is unavailable.",
    direction: "Information only.",
    example: "35% and 1,200 of 6,144 MiB.",
    limitation: "A single reading, not an average. Other programs can change it.",
  },
};
