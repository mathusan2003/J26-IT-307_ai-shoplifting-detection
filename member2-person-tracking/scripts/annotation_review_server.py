"""Serve a local browser UI for reviewing and editing candidate YOLO labels."""
from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.ground_truth import review_package_summary, sequence_progress_summary

DEFAULT_PACKAGE = ROOT / "annotation_reviews" / "cam-review-seed42"
DEFAULT_SEQUENCE_ROOT = ROOT / "annotation_reviews" / "sequences"
REVIEW_STATUSES = {"APPROVED", "CORRECTED", "REJECTED", "NEEDS_REVIEW"}
REVIEW_ID_PATTERN = re.compile(r"^review_\d{4}$")
HIGH_CONFIDENCE_THRESHOLD = 0.5
MANIFEST_FIELDS = (
    "review_id",
    "source_image",
    "camera_group",
    "person_boxes",
    "label_copy",
    "overlay",
    "review_status",
    "reviewer",
    "notes",
)


def _decision_has_reviewer(decision: object) -> bool:
    if not isinstance(decision, dict) or decision.get("bulk_ai_approved"):
        return False
    reviewer = decision.get("reviewer")
    reviewed_at = decision.get("updated_at")
    if (
        decision.get("status") not in REVIEW_STATUSES
        or not isinstance(reviewer, str)
        or not reviewer.strip()
        or not isinstance(reviewed_at, str)
    ):
        return False
    try:
        timestamp = datetime.fromisoformat(reviewed_at)
    except ValueError:
        return False
    return timestamp.tzinfo is not None


def _is_verified_image_annotation(decision: object) -> bool:
    return (
        _decision_has_reviewer(decision)
        and isinstance(decision, dict)
        and decision.get("status") in {"APPROVED", "CORRECTED"}
    )


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Person annotation review</title>
<style>
:root { color-scheme: light; font-family: system-ui, Segoe UI, sans-serif; color: #17212b; background: #f3f5f7; }
* { box-sizing: border-box; }
body { margin: 0; }
header { position: sticky; top: 0; z-index: 3; background: #132d46; color: white; padding: 12px 18px; display: flex; gap: 18px; align-items: center; }
header h1 { font-size: 18px; margin: 0; white-space: nowrap; }
#progress { color: #d3e2ef; font-size: 13px; }
.layout { display: grid; grid-template-columns: 280px minmax(0, 1fr); min-height: calc(100vh - 48px); }
aside { background: white; border-right: 1px solid #d6dde4; padding: 12px; overflow: auto; height: calc(100vh - 48px); position: sticky; top: 48px; }
aside label, .field label { display: block; font-size: 12px; font-weight: 650; color: #465563; margin: 8px 0 4px; }
select, input, textarea, button { font: inherit; }
select, input, textarea { width: 100%; padding: 8px; border: 1px solid #bdc8d1; border-radius: 6px; background: white; }
#sample-list { margin-top: 10px; }
.sample { display: flex; justify-content: space-between; gap: 8px; width: 100%; border: 0; text-align: left; background: white; padding: 8px; border-radius: 5px; cursor: pointer; }
.sample:hover, .sample.active { background: #e8f2fb; }
.sample .muted { color: #647381; font-size: 12px; }
.badge { border-radius: 9px; font-size: 10px; padding: 2px 6px; background: #e3e7ea; white-space: nowrap; height: fit-content; }
.badge.APPROVED { background: #d5f3df; color: #12632e; }
.badge.CORRECTED { background: #fff0c2; color: #805300; }
.badge.REJECTED { background: #ffdada; color: #8d1717; }
.badge.NEEDS_REVIEW, .badge.PENDING { background: #e5e9ef; color: #415161; }
.badge.HIGH { background: #ffdada; color: #8d1717; }
.badge.MEDIUM { background: #fff0c2; color: #805300; }
.badge.LOW { background: #d5f3df; color: #12632e; }
main { padding: 14px 18px 30px; min-width: 0; }
.toolbar { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
button { cursor: pointer; border: 1px solid #b8c5ce; color: #182b3c; background: white; border-radius: 6px; padding: 7px 10px; }
button:hover { background: #edf3f7; }
button.primary { background: #1769aa; color: white; border-color: #1769aa; }
button.primary:hover { background: #0e568f; }
button.active-tool { outline: 2px solid #e29a28; }
#sample-title { font-weight: 700; margin-right: auto; }
.images { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 12px; }
.image-card { background: white; border: 1px solid #d6dde4; border-radius: 8px; padding: 9px; min-width: 0; }
.image-card h2 { font-size: 13px; margin: 0 0 7px; color: #465563; }
.image-wrap { width: 100%; min-height: 220px; height: min(60vh, 650px); background: #111820; display: flex; align-items: center; justify-content: center; overflow: hidden; }
.image-wrap img, .image-wrap canvas { max-width: 100%; max-height: 100%; object-fit: contain; }
#editor { touch-action: none; cursor: crosshair; }
.meta { display: flex; gap: 18px; flex-wrap: wrap; margin: 12px 0; color: #435261; font-size: 13px; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; padding: 8px 0 2px; font-size: 12px; color: #435261; }
.legend span::before { content: ""; display: inline-block; width: 14px; height: 4px; vertical-align: middle; margin-right: 6px; background: #00d9ff; }
.legend .ai::before { background: #ff8c00; }
.audit { margin: 12px 0; border-left: 4px solid #6f7e8d; }
.audit.HIGH { border-left-color: #c62828; }
.audit.MEDIUM { border-left-color: #d38c00; }
.audit.LOW { border-left-color: #218548; }
.audit-grid { display: flex; flex-wrap: wrap; gap: 8px 18px; font-size: 13px; }
.audit-warning { font-size: 12px; color: #6a4b08; margin: 8px 0 0; }
.suggestions { margin: 12px 0; }
.suggestion-list { display: grid; gap: 5px; max-height: 260px; overflow: auto; }
.suggestion-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: 8px; border-bottom: 1px solid #e5e9ed; padding: 6px 0; font-size: 12px; }
.suggestion-actions { display: flex; gap: 5px; }
.suggestion-actions button { padding: 4px 7px; font-size: 11px; }
.suggestion-row.uncertain { background: #fff8e6; }
.suggestion-row.accepted { background: #edfff2; }
.suggestion-row.rejected { opacity: .68; }
.label-compare { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.label-compare textarea { min-height: 100px; font: 12px Consolas, monospace; }
.label-compare textarea[readonly] { background: #f0f3f5; }
.progress-counts { display: flex; gap: 12px; flex-wrap: wrap; }
.below { display: grid; grid-template-columns: minmax(280px, 1fr) minmax(280px, 1fr); gap: 12px; }
.panel { background: white; border: 1px solid #d6dde4; border-radius: 8px; padding: 12px; }
.panel h2 { font-size: 15px; margin: 0 0 8px; }
#labels { min-height: 115px; font: 13px Consolas, monospace; resize: vertical; }
#notes { min-height: 72px; resize: vertical; }
.help { font-size: 12px; color: #62717f; line-height: 1.45; }
.actions { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 8px; }
.status-button { font-weight: 650; }
#message { min-height: 22px; color: #145c37; font-size: 13px; }
#message.error { color: #9c2020; }
@media (max-width: 900px) { .layout { grid-template-columns: 220px minmax(0,1fr); } .images { grid-template-columns: 1fr; } .image-wrap { height: 45vh; } }
@media (max-width: 620px) { .layout { display: block; } aside { position: static; height: 250px; border-right: 0; border-bottom: 1px solid #d6dde4; } main { padding: 10px; } .below { grid-template-columns: 1fr; } header { flex-wrap: wrap; } }
</style>
</head>
<body>
<header><h1>Person annotation review</h1><span id="progress">Loading review package…</span></header>
<div class="layout">
<aside>
  <label for="audit-filter">Review queue</label>
  <select id="audit-filter">
    <option value="NEEDS_HUMAN_REVIEW">Needs individual visual review</option>
    <option value="BULK_APPROVED">Bulk-approved — verify visually</option>
    <option value="PENDING_PRIORITY">Pending — highest priority first</option>
    <option value="ALL">All samples</option><option value="HIGH">High priority suspicious</option>
    <option value="MISSING">Possible missing annotations</option><option value="EXTRA">Possible false annotations</option>
    <option value="EMPTY_PEOPLE">Empty labels, possible people</option><option value="LIKELY_CORRECT">Likely correct — confirm</option>
    <option value="UNCERTAIN">Uncertain detections</option>
  </select>
  <label for="status-filter">Manual status</label>
  <select id="status-filter"><option value="ALL">All decisions</option><option>PENDING</option><option>APPROVED</option><option>CORRECTED</option><option>REJECTED</option><option>NEEDS_REVIEW</option></select>
  <label for="camera-filter">Camera group</label><select id="camera-filter"><option value="ALL">All camera groups</option></select>
  <div id="sample-list"></div>
</aside>
<main>
  <div class="toolbar">
    <button id="prev">← Previous</button><button id="next">Next →</button><button id="next-pending" class="primary">Next pending →</button>
    <strong id="sample-title">Choose a sample</strong>
    <button id="download">Download decisions JSON</button>
    <button id="download-report">Download progress report</button>
  </div>
  <div class="images">
    <section class="image-card"><h2>Original review image</h2><div class="image-wrap"><img id="original" alt="Original sample"></div></section>
    <section class="image-card"><h2>Editable YOLO boxes — click a box to select; drag inside to move; drag its lower-right handle to resize</h2><div class="image-wrap"><canvas id="editor"></canvas></div></section>
  </div>
  <div class="legend"><span>Human annotation / corrected label</span><span class="ai">AI prediction (confidence shown)</span></div>
  <div class="meta"><span>Camera group: <b id="camera">—</b></span><span>Current status: <b id="current-status">PENDING</b></span><span>Person boxes: <b id="box-count">0</b></span><span>Review ID: <b id="review-id">—</b></span></div>
  <section class="panel" style="margin:12px 0">
    <h2>Annotation progress</h2>
    <p class="help">Image samples are not tracking sequences. Only individually attributed image decisions count as verified; sequence readiness is reported separately.</p>
    <div class="meta progress-counts" id="progress-counts"></div>
    <div class="meta progress-counts" id="sequence-progress"></div>
    <p class="help">For persistent IDs and video-frame annotations, prepare a sequence template and open the <a href="http://127.0.0.1:8767/">sequence annotation interface</a>.</p>
  </section>
  <p id="bulk-approval-notice" class="audit-warning" hidden>This sample was bulk-approved at your request without individual visual confirmation. Inspect it before relying on APPROVED.</p>
  <section id="audit-panel" class="panel audit">
    <h2>Independent AI audit <span class="help">(review aid only; never ground truth)</span></h2>
    <div class="audit-grid">
      <span>AI predictions: <b id="ai-count">—</b></span><span>Existing boxes: <b id="audit-existing">—</b></span>
      <span>Matched (IoU ≥ 0.50): <b id="ai-matched">—</b></span><span>Possible missing: <b id="ai-missing">—</b></span>
      <span>Possible extra: <b id="ai-extra">—</b></span><span>Duplicate label boxes: <b id="ai-duplicate">—</b></span>
      <span>Uncertain predictions: <b id="ai-uncertain">—</b></span>
      <span>Audit confidence: <b id="ai-confidence">—</b></span><span>Priority: <b id="ai-priority">—</b></span>
    </div>
    <p class="audit-warning">The detector can miss small/occluded people or flag people depicted on posters, TVs and displays. Inspect the original image before deciding.</p>
  </section>
  <section class="panel suggestions">
    <h2>Confirm AI suggestions</h2>
    <p class="help">Bulk acceptance only includes unmatched predictions with confidence ≥ 0.50. Individual acceptance is your explicit confirmation, including for uncertain boxes. Reject or accept predictions one at a time; decisions are still saved separately.</p>
    <div id="ai-prediction-list" class="suggestion-list"></div>
  </section>
  <div class="below">
    <section class="panel">
      <h2>YOLO label editor</h2>
      <p class="help">One person per line: <code>0 x_center y_center width height</code>, normalized from 0 to 1. Edit here or use the box tools. Empty text is valid only when you confirm there are no people.</p>
      <div class="label-compare">
        <div><label for="original-labels">Original candidate labels (read-only)</label><textarea id="original-labels" readonly spellcheck="false"></textarea></div>
        <div><label for="labels">Current corrected labels (editable)</label><textarea id="labels" spellcheck="false" aria-label="Current corrected YOLO labels"></textarea></div>
      </div>
      <div class="actions"><button id="add-box">Draw person box</button><button id="delete-box">Delete selected box</button><button id="reset-labels">Discard unsaved label edits</button></div>
    </section>
    <section class="panel">
      <h2>Decision</h2>
      <div class="field"><label for="reviewer">Reviewer</label><input id="reviewer" autocomplete="name" placeholder="Your name or initials"></div>
      <div class="field"><label for="notes">Notes</label><textarea id="notes" placeholder="Missing person, false box on poster/display, unusable frame, etc."></textarea></div>
      <div class="actions">
        <button class="status-button" data-status="APPROVED">APPROVED</button>
        <button class="status-button" data-status="CORRECTED">CORRECTED</button>
        <button class="status-button" data-status="REJECTED">REJECTED</button>
        <button class="status-button" data-status="NEEDS_REVIEW">NEEDS_REVIEW</button>
      </div>
      <p class="help">Saving requires a reviewer label and writes an attributed decision to <code>review_decisions.json</code> and changed boxes to <code>corrections/</code>; candidate labels are never changed. AI boxes must be accepted one at a time.</p>
      <div id="message" role="status" aria-live="polite"></div>
    </section>
  </div>
</main>
</div>
<script>
const state = { samples: [], selected: null, current: null, selectedBox: -1, drag: null, addMode: false, decisions: {}, auditReady: false, aiReviewState: {accepted_indices: [], rejected_indices: []} };
const HIGH_CONFIDENCE_THRESHOLD = 0.5;
const $ = (id) => document.getElementById(id);
const canvas = $("editor"), ctx = canvas.getContext("2d");
function escapeHtml(text) { return String(text ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c])); }
function parseLabels(text) {
  const rows = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim(); if (!line) continue;
    const fields = line.split(/\s+/).map(Number);
    if (fields.length !== 5 || fields.some(v => !Number.isFinite(v))) throw new Error("Every non-empty label line must contain five numeric values.");
    const [cls, x, y, w, h] = fields;
    if (cls !== 0 || [x,y,w,h].some(v => v < 0 || v > 1) || w <= 0 || h <= 0 || x-w/2 < -1e-6 || y-h/2 < -1e-6 || x+w/2 > 1+1e-6 || y+h/2 > 1+1e-6) throw new Error("Person boxes must use class 0, normalized coordinates, and stay inside the image.");
    rows.push({cls, x, y, w, h});
  }
  return rows;
}
function formatLabels(rows) { return rows.map(b => `0 ${b.x.toFixed(6)} ${b.y.toFixed(6)} ${b.w.toFixed(6)} ${b.h.toFixed(6)}`).join("\n") + (rows.length ? "\n" : ""); }
function currentLabelText() { return $("labels").value; }
function drawEditor() {
  const image = $("original");
  if (!image.complete || !image.naturalWidth) return;
  canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height); ctx.drawImage(image, 0, 0);
  let boxes = [];
  try { boxes = parseLabels(currentLabelText()); } catch (_) { $("box-count").textContent = "invalid"; return; }
  $("box-count").textContent = String(boxes.length);
  const stroke = Math.max(2, Math.round(canvas.width / 700));
  boxes.forEach((b, i) => {
    const x = (b.x-b.w/2)*canvas.width, y = (b.y-b.h/2)*canvas.height, w = b.w*canvas.width, h = b.h*canvas.height;
    ctx.lineWidth = i === state.selectedBox ? stroke*2 : stroke;
    ctx.strokeStyle = i === state.selectedBox ? "#ffe23c" : "#00d9ff";
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = i === state.selectedBox ? "#ffe23c" : "#00d9ff";
    ctx.font = `${Math.max(14, stroke*5)}px sans-serif`; ctx.fillText(`LABEL ${i+1}`, x+3, Math.max(18,y-4));
    if (i === state.selectedBox) ctx.fillRect(x+w-stroke*5, y+h-stroke*5, stroke*10, stroke*10);
  });
  const audit = state.current.audit;
  if (audit) {
    ctx.save(); ctx.setLineDash([Math.max(6, stroke*4), Math.max(4, stroke*2)]);
    for (let i=0; i<audit.ai_predictions.length; i++) {
      const prediction = audit.ai_predictions[i], [x1,y1,x2,y2] = prediction.bbox_xyxy;
      const aiState = state.aiReviewState.accepted_indices.includes(i) ? "accepted" :
        state.aiReviewState.rejected_indices.includes(i) ? "rejected" : "pending";
      ctx.strokeStyle = aiState === "accepted" ? "#16a34a" : aiState === "rejected" ? "#89939b" : "#ff8c00";
      ctx.lineWidth = stroke*2;
      ctx.strokeRect(x1,y1,x2-x1,y2-y1);
      ctx.fillStyle = "#ff8c00"; ctx.font = `${Math.max(14, stroke*5)}px sans-serif`;
      ctx.fillText(`AI ${prediction.confidence.toFixed(2)}`, x1+3, Math.max(18,y1-4));
    }
    ctx.restore();
  }
}
function showMessage(text, error=false) { $("message").textContent = text; $("message").classList.toggle("error", error); }
function visibleSamples() {
  const status = $("status-filter").value, camera = $("camera-filter").value, filter = $("audit-filter").value;
  const filtered = state.samples.filter(s => {
    const decisionStatus = state.decisions[s.review_id]?.status || "PENDING";
    const audit = s.audit || {};
    if (status !== "ALL" && decisionStatus !== status) return false;
    if (camera !== "ALL" && s.camera_group !== camera) return false;
    if (filter === "PENDING_PRIORITY" && decisionStatus !== "PENDING") return false;
    if (filter === "BULK_APPROVED" && !state.decisions[s.review_id]?.bulk_ai_approved) return false;
    if (filter === "HIGH" && audit.review_priority !== "HIGH") return false;
    if (filter === "MISSING" && !audit.possible_missing_count) return false;
    if (filter === "EXTRA" && !audit.possible_extra_count && !audit.duplicate_annotation_count) return false;
    if (filter === "EMPTY_PEOPLE" && !audit.empty_annotation_possible_people) return false;
    if (filter === "LIKELY_CORRECT" && !audit.likely_correct) return false;
    if (filter === "UNCERTAIN" && !audit.uncertain_count) return false;
    return true;
  });
  const rank = {HIGH:0, MEDIUM:1, LOW:2};
  const flagged = sample =>
    (sample.audit?.possible_missing_count || 0) +
    (sample.audit?.possible_extra_count || 0) +
    (sample.audit?.duplicate_annotation_count || 0);
  return filtered.sort((a,b) =>
    (rank[a.audit?.review_priority || "MEDIUM"]-rank[b.audit?.review_priority || "MEDIUM"]) ||
    (flagged(b)-flagged(a)) ||
    a.review_id.localeCompare(b.review_id)
  );
}
function renderList() {
  const list = $("sample-list"); list.replaceChildren();
  for (const sample of visibleSamples()) {
    const status = state.decisions[sample.review_id]?.status || "PENDING";
    const priority = sample.audit?.review_priority || "—";
    const button = document.createElement("button"); button.className = "sample" + (state.selected === sample.review_id ? " active" : "");
    button.innerHTML = `<span><b>${escapeHtml(sample.review_id)}</b><br><span class="muted">${escapeHtml(sample.camera_group)} · ${sample.audit?.annotation_count ?? sample.person_boxes} labels / ${sample.audit?.ai_prediction_count ?? "—"} AI</span></span><span><span class="badge ${status}">${status}</span> <span class="badge ${priority}">${priority}</span></span>`;
    if (state.decisions[sample.review_id]?.bulk_ai_approved) {
      button.title = "Bulk-approved by AI workflow; not individually visually verified";
    }
    button.addEventListener("click", () => loadSample(sample.review_id)); list.append(button);
  }
}
async function loadSamples() {
  const response = await fetch("/api/samples"); if (!response.ok) throw new Error(await response.text());
  const payload = await response.json(); state.samples = payload.samples; state.decisions = payload.decisions;
  const cameras = [...new Set(state.samples.map(s => s.camera_group))].sort();
  for (const camera of cameras) { const option = document.createElement("option"); option.value = camera; option.textContent = camera; $("camera-filter").append(option); }
  $("progress").textContent = `${state.samples.length} samples · ${payload.reviewed} reviewed · ${payload.pending} pending · AI audit ${payload.audit_count}/${state.samples.length}`;
  state.auditReady = payload.audit_count === state.samples.length;
  $("audit-filter").disabled = !state.auditReady;
  if (Object.values(payload.decisions).some(decision => decision.bulk_ai_approved)) {
    $("audit-filter").value = "BULK_APPROVED";
  } else {
    $("audit-filter").value = "PENDING_PRIORITY";
  }
  updateProgress(payload);
  renderList();
  const firstVisible = visibleSamples()[0] || state.samples[0];
  if (firstVisible) await loadSample(firstVisible.review_id);
}
async function loadSample(id) {
  const response = await fetch(`/api/sample/${encodeURIComponent(id)}`); if (!response.ok) throw new Error(await response.text());
  state.current = await response.json(); state.selected = id; state.selectedBox = -1; state.addMode = false; state.drag = null;
  $("sample-title").textContent = `${id} · ${state.current.source_image}`;
  $("review-id").textContent = id; $("camera").textContent = state.current.camera_group;
  $("original").src = `/media/${encodeURIComponent(id)}`;
  $("labels").value = state.current.labels;
  $("original-labels").value = state.current.original_labels;
  state.aiReviewState = state.current.ai_review_state;
  const decision = state.decisions[id] || {};
  $("current-status").textContent = decision.status || "PENDING";
  $("bulk-approval-notice").hidden = !decision.bulk_ai_approved;
  $("reviewer").value = decision.reviewer || "";
  $("notes").value = decision.notes || "";
  const audit = state.current.audit;
  $("audit-panel").className = `panel audit ${audit?.review_priority || ""}`;
  $("ai-count").textContent = audit ? audit.ai_prediction_count : "not run";
  $("audit-existing").textContent = audit ? audit.annotation_count : state.current.person_boxes;
  $("ai-matched").textContent = audit ? audit.matched_count : "—";
  $("ai-missing").textContent = audit ? audit.possible_missing_indices.length : "—";
  $("ai-extra").textContent = audit ? audit.possible_extra_annotation_indices.length : "—";
  $("ai-duplicate").textContent = audit ? audit.duplicate_annotation_pairs.length : "—";
  $("ai-uncertain").textContent = audit ? audit.uncertain_prediction_indices.length : "—";
  $("ai-confidence").textContent = audit ? `${audit.audit_confidence.level} (${audit.audit_confidence.score.toFixed(2)})` : "—";
  $("ai-priority").textContent = audit ? audit.review_priority : "—";
  renderSuggestions(); showMessage(""); renderList(); drawEditor();
}
function updateProgress(payload) {
  const c = payload.status_counts;
  $("progress").textContent = `${state.samples.length} samples · ${payload.reviewed} reviewed · ${payload.pending} pending · AI audit ${payload.audit_count}/${state.samples.length}`;
  $("progress-counts").innerHTML =
    `<span>Reviewed: <b>${payload.reviewed}</b></span><span>Corrected: <b>${c.CORRECTED || 0}</b></span>`+
    `<span>Approved: <b>${c.APPROVED || 0}</b></span><span>Rejected: <b>${c.REJECTED || 0}</b></span>`+
    `<span>Needs review: <b>${c.NEEDS_REVIEW || 0}</b></span><span>Pending: <b>${payload.pending}</b></span>`+
    `<span>Bulk-approved, unverified: <b>${payload.bulk_approved_unverified}</b></span>`+
    `<span>AI boxes confirmed: <b>${payload.ai_boxes_accepted}</b></span>`;
}
function matchedPredictionIndices() {
  return new Set((state.current.audit?.matches || []).map(match => match.prediction_index));
}
function suggestedPredictionIndices() {
  const audit = state.current.audit;
  if (!audit) return [];
  const accepted = new Set(state.aiReviewState.accepted_indices);
  const rejected = new Set(state.aiReviewState.rejected_indices);
  const matched = matchedPredictionIndices();
  return audit.ai_predictions.map((_, index) => index).filter(i =>
  !matched.has(i) && audit.ai_predictions[i].confidence >= HIGH_CONFIDENCE_THRESHOLD &&
  !accepted.has(i) && !rejected.has(i)
  );
}
function renderSuggestions() {
  const list = $("ai-prediction-list"); list.replaceChildren();
  const audit = state.current?.audit;
  if (!audit) { $("high-count").textContent = "AI audit not available"; $("accept-high").disabled = true; return; }
  const matched = matchedPredictionIndices();
  const accepted = new Set(state.aiReviewState.accepted_indices);
  const rejected = new Set(state.aiReviewState.rejected_indices);
  const high = suggestedPredictionIndices();
  $("high-count").textContent = `${high.length} unmatched high-confidence suggestions`;
  $("accept-high").disabled = high.length === 0;
  audit.ai_predictions.forEach((prediction, index) => {
    const row = document.createElement("div");
    const isUncertain = prediction.confidence < HIGH_CONFIDENCE_THRESHOLD;
    const status = accepted.has(index) ? "accepted" : rejected.has(index) ? "rejected" :
      matched.has(index) ? "matched existing label" : isUncertain ? "uncertain (<0.50; human check)" : "unmatched suggestion";
    row.className = `suggestion-row ${accepted.has(index) ? "accepted" : rejected.has(index) ? "rejected" : isUncertain ? "uncertain" : ""}`;
    const label = document.createElement("span");
    label.textContent = `AI #${index+1} · confidence ${prediction.confidence.toFixed(2)} · ${status}`;
    row.append(label);
    const actions = document.createElement("div"); actions.className = "suggestion-actions";
    if (accepted.has(index)) {
      const undo = document.createElement("button"); undo.textContent = "Remove accepted box";
      undo.addEventListener("click", () => updateAIPrediction(index, "reject")); actions.append(undo);
    } else if (rejected.has(index)) {
      const undo = document.createElement("button"); undo.textContent = "Undo reject";
      undo.addEventListener("click", () => updateAIPrediction(index, "accept")); actions.append(undo);
    } else if (!matched.has(index)) {
      const accept = document.createElement("button"); accept.textContent = "Accept";
      accept.addEventListener("click", () => updateAIPrediction(index, "accept")); actions.append(accept);
      const reject = document.createElement("button"); reject.textContent = "Reject";
      reject.addEventListener("click", () => updateAIPrediction(index, "reject")); actions.append(reject);
    }
    row.append(actions); list.append(row);
  });
}
async function updateAIPrediction(index, action, indices=null) {
  try {
    const response = await fetch(`/api/sample/${encodeURIComponent(state.selected)}/ai-review`, {
      method: "PUT", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({action, prediction_index:index, prediction_indices:indices, labels:currentLabelText()})
    });
    const payload = await response.json(); if (!response.ok) throw new Error(payload.error || "Could not save AI review.");
    $("labels").value = payload.labels;
    state.aiReviewState = payload.ai_review_state;
    state.current.labels = payload.labels;
    renderSuggestions(); drawEditor();
    const summary = await fetch("/api/samples");
    if (!summary.ok) throw new Error(await summary.text());
    updateProgress(await summary.json());
    showMessage(payload.message);
  } catch (error) { showMessage(error.message, true); }
}
async function saveDecision(status) {
  if (!state.current) return;
  try {
    const labelRows = parseLabels(currentLabelText());
    const response = await fetch(`/api/sample/${encodeURIComponent(state.selected)}`, {
      method: "PUT", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({status, reviewer: $("reviewer").value.trim(), notes: $("notes").value, labels: formatLabels(labelRows)})
    });
    const payload = await response.json(); if (!response.ok) throw new Error(payload.error || "Save failed.");
    state.decisions[state.selected] = payload.decision;
    $("current-status").textContent = status; $("box-count").textContent = String(labelRows.length);
    $("bulk-approval-notice").hidden = !!payload.decision.bulk_ai_approved;
    const summary = await fetch("/api/samples");
    if (!summary.ok) throw new Error(await summary.text());
    const summaryPayload = await summary.json();
    updateProgress(summaryPayload);
    showMessage(`Saved ${status}${payload.corrected ? " and label correction" : ""}.`);
    renderList();
  } catch (error) { showMessage(error.message, true); }
}
function canvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {x:(event.clientX-rect.left)*canvas.width/rect.width,y:(event.clientY-rect.top)*canvas.height/rect.height};
}
function boxRect(box) { return {x:(box.x-box.w/2)*canvas.width,y:(box.y-box.h/2)*canvas.height,w:box.w*canvas.width,h:box.h*canvas.height}; }
canvas.addEventListener("pointerdown", event => {
  if (!state.current) return;
  let boxes; try { boxes = parseLabels(currentLabelText()); } catch (error) { showMessage(error.message,true); return; }
  const p = canvasPoint(event);
  if (state.addMode) { state.drag={mode:"add",start:p,end:p}; canvas.setPointerCapture(event.pointerId); drawEditor(); return; }
  for (let i=boxes.length-1;i>=0;i--) {
    const r=boxRect(boxes[i]), handle=Math.max(14,canvas.width/180);
    if (Math.abs(p.x-(r.x+r.w))<handle && Math.abs(p.y-(r.y+r.h))<handle) { state.selectedBox=i; state.drag={mode:"resize",index:i,anchor:{x:r.x,y:r.y}}; break; }
    if (p.x>=r.x && p.x<=r.x+r.w && p.y>=r.y && p.y<=r.y+r.h) { state.selectedBox=i; state.drag={mode:"move",index:i,offset:{x:p.x-r.x,y:p.y-r.y}}; break; }
  }
  if (!state.drag) state.selectedBox=-1;
  canvas.setPointerCapture(event.pointerId); drawEditor();
});
canvas.addEventListener("pointermove", event => {
  if (!state.drag) return;
  const p=canvasPoint(event);
  if (state.drag.mode==="add") state.drag.end=p;
  else {
    const boxes=parseLabels(currentLabelText()), drag=state.drag, r=boxRect(boxes[drag.index]);
    if (drag.mode==="move") {
      const x=Math.max(0,Math.min(canvas.width-r.w,p.x-drag.offset.x)), y=Math.max(0,Math.min(canvas.height-r.h,p.y-drag.offset.y));
      boxes[drag.index]={cls:0,x:(x+r.w/2)/canvas.width,y:(y+r.h/2)/canvas.height,w:r.w/canvas.width,h:r.h/canvas.height};
    } else {
      const x1=Math.min(drag.anchor.x,canvas.width-2),y1=Math.min(drag.anchor.y,canvas.height-2),x2=Math.min(canvas.width,Math.max(x1+2,p.x)),y2=Math.min(canvas.height,Math.max(y1+2,p.y));
      boxes[drag.index]={cls:0,x:(x1+x2)/2/canvas.width,y:(y1+y2)/2/canvas.height,w:(x2-x1)/canvas.width,h:(y2-y1)/canvas.height};
    }
    $("labels").value=formatLabels(boxes);
  }
  drawEditor();
});
canvas.addEventListener("pointerup", event => {
  if (!state.drag) return;
  const drag=state.drag;
  if (drag.mode==="add") {
    const p=canvasPoint(event), x1=Math.min(drag.start.x,p.x),y1=Math.min(drag.start.y,p.y),w=Math.abs(p.x-drag.start.x),h=Math.abs(p.y-drag.start.y);
    if (w>2 && h>2) {
      const boxes=parseLabels(currentLabelText()); boxes.push({cls:0,x:(x1+w/2)/canvas.width,y:(y1+h/2)/canvas.height,w:w/canvas.width,h:h/canvas.height});
      $("labels").value=formatLabels(boxes); state.selectedBox=boxes.length-1;
    }
    state.addMode=false; $("add-box").classList.remove("active-tool");
  }
  state.drag=null; drawEditor();
});
$("labels").addEventListener("input",drawEditor);
$("original").addEventListener("load",drawEditor);
$("prev").addEventListener("click",()=>moveSelection(-1));
$("next").addEventListener("click",()=>moveSelection(1));
function moveSelection(direction) {
  const items=visibleSamples(); const index=items.findIndex(s=>s.review_id===state.selected);
  if (items.length) loadSample(items[Math.max(0,Math.min(items.length-1,index+direction))].review_id);
}
function moveToNextPending() {
  const items = state.samples.filter(sample => !state.decisions[sample.review_id]);
  if (!items.length) return showMessage("No pending samples remain.");
  const index = items.findIndex(sample => sample.review_id === state.selected);
  loadSample(items[index < 0 ? 0 : (index + 1) % items.length].review_id);
}
$("status-filter").addEventListener("change",renderList); $("camera-filter").addEventListener("change",renderList); $("audit-filter").addEventListener("change",renderList);
$("next-pending").addEventListener("click", moveToNextPending);
$("accept-high").addEventListener("click", () => updateAIPrediction(null, "accept_many", suggestedPredictionIndices()));
$("download-report").addEventListener("click",()=>{window.location.href="/api/report/download";});
$("add-box").addEventListener("click",()=>{state.addMode=!state.addMode;$("add-box").classList.toggle("active-tool",state.addMode);showMessage(state.addMode?"Drag on the annotated image to draw a new person box.":"Box drawing cancelled.");});
$("delete-box").addEventListener("click",()=>{if(state.selectedBox<0)return showMessage("Select a box first.",true);const boxes=parseLabels(currentLabelText());boxes.splice(state.selectedBox,1);state.selectedBox=-1;$("labels").value=formatLabels(boxes);drawEditor();});
$("reset-labels").addEventListener("click",()=>{if(state.current){$("labels").value=state.current.labels;state.selectedBox=-1;drawEditor();showMessage("Unsaved label edits discarded.");}});
document.querySelectorAll(".status-button").forEach(button=>button.addEventListener("click",()=>{
  if (button.dataset.status === "APPROVED" && state.current.audit) {
    const audit = state.current.audit;
    const flagged = audit.possible_missing_indices.length + audit.possible_extra_annotation_indices.length +
      audit.duplicate_annotation_pairs.length + audit.uncertain_prediction_indices.length;
    if (flagged && !confirm("AI flagged possible issues. Only approve if you visually confirmed the existing labels are complete and correct. Continue?")) return;
  }
  saveDecision(button.dataset.status);
}));
$("download").addEventListener("click",()=>{window.location.href="/api/decisions/download";});
loadSamples().catch(error=>{showMessage(error.message,true);$("progress").textContent="Could not load review package";});
</script>
</body>
</html>"""


def _read_label_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def validate_label_text(text: str) -> list[list[float]]:
    rows: list[list[float]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Line {line_number}: expected 5 YOLO fields")
        try:
            values = [float(field) for field in fields]
        except ValueError as exc:
            raise ValueError(f"Line {line_number}: YOLO fields must be numeric") from exc
        if not all(value == value and abs(value) != float("inf") for value in values):
            raise ValueError(f"Line {line_number}: YOLO fields must be finite")
        class_id, x_center, y_center, width, height = values
        if class_id != 0:
            raise ValueError(f"Line {line_number}: person class ID must be 0")
        if any(value < 0 or value > 1 for value in (x_center, y_center, width, height)):
            raise ValueError(f"Line {line_number}: coordinates must be normalized to [0, 1]")
        if width <= 0 or height <= 0:
            raise ValueError(f"Line {line_number}: box width and height must be positive")
        if (
            x_center - width / 2 < -1e-6
            or y_center - height / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center + height / 2 > 1 + 1e-6
        ):
            raise ValueError(f"Line {line_number}: box extends outside image")
        rows.append(values)
    return rows


class ReviewStore:
    def __init__(self, package: Path):
        self.package = package.resolve()
        manifest_path = self.package / "review_manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Review manifest not found: {manifest_path}")
        with manifest_path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
                raise ValueError(f"Unexpected review manifest fields in {manifest_path}")
            self.samples = {}
            for row in reader:
                review_id = row["review_id"]
                if not REVIEW_ID_PATTERN.fullmatch(review_id) or review_id in self.samples:
                    raise ValueError(f"Invalid or duplicate review ID in manifest: {review_id}")
                image_path = self._sample_image_path(row)
                label_path = self._package_path(row["label_copy"])
                if not image_path.is_file() or not label_path.is_file():
                    raise FileNotFoundError(f"Missing review image or label for {review_id}")
                _read_label_text(label_path)
                self.samples[review_id] = row
        self.decisions_path = self.package / "review_decisions.json"
        self.audit_path = self.package / "ai_audit_results.json"
        self.ai_review_states_path = self.package / "ai_review_states.json"
        self.corrections_dir = self.package / "corrections"
        self.lock = RLock()

    def _package_path(self, relative: str) -> Path:
        path = (self.package / relative).resolve()
        if self.package not in path.parents:
            raise ValueError(f"Path escapes review package: {relative}")
        return path

    def _sample_image_path(self, row: dict[str, str]) -> Path:
        image_suffix = Path(row["source_image"]).suffix.lower()
        if image_suffix not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Unsupported source image extension for {row['review_id']}: {image_suffix}")
        return self._package_path(f"images/{row['review_id']}{image_suffix}")

    def _load_decisions(self) -> dict[str, dict[str, str]]:
        if not self.decisions_path.is_file():
            return {}
        data = json.loads(self.decisions_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("review_decisions.json must contain a JSON object")
        return data

    def _load_audit(self) -> dict[str, dict[str, object]]:
        if not self.audit_path.is_file():
            return {}
        payload = json.loads(self.audit_path.read_text(encoding="utf-8"))
        results = payload.get("results")
        if not isinstance(results, dict):
            raise ValueError("ai_audit_results.json must contain a results object")
        return results

    def _load_ai_review_states(self) -> dict[str, dict[str, Any]]:
        if not self.ai_review_states_path.is_file():
            return {}
        data = json.loads(self.ai_review_states_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("ai_review_states.json must contain a JSON object")
        for review_id, state in data.items():
            if review_id not in self.samples or not isinstance(state, dict):
                raise ValueError(f"Invalid AI review state for {review_id}")
            accepted = state.get("accepted_indices", [])
            rejected = state.get("rejected_indices", [])
            if (
                not isinstance(accepted, list)
                or not isinstance(rejected, list)
                or any(type(index) is not int or index < 0 for index in accepted + rejected)
                or set(accepted) & set(rejected)
            ):
                raise ValueError(f"Invalid AI review indexes for {review_id}")
        return data

    def list_samples(self) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], int]:
        decisions = self._load_decisions()
        audit = self._load_audit()
        ai_states = self._load_ai_review_states()
        samples = []
        for review_id, row in self.samples.items():
            decision = decisions.get(review_id, {})
            audit_row = audit.get(review_id, {})
            matched_audit_predictions = {
                int(match["prediction_index"])
                for match in audit_row.get("matches", [])
                if isinstance(match, dict) and "prediction_index" in match
            }
            samples.append(
                {
                    "review_id": review_id,
                    "source_image": row["source_image"],
                    "camera_group": row["camera_group"],
                    "person_boxes": row["person_boxes"],
                    "review_status": decision.get("status", "PENDING"),
                    "audit": {
                        "review_priority": audit_row.get("review_priority"),
                        "annotation_count": audit_row.get("annotation_count"),
                        "ai_prediction_count": audit_row.get("ai_prediction_count"),
                        "possible_missing_count": len(audit_row.get("possible_missing_indices", [])),
                        "possible_extra_count": len(audit_row.get("possible_extra_annotation_indices", [])),
                        "duplicate_annotation_count": len(audit_row.get("duplicate_annotation_pairs", [])),
                        "uncertain_count": sum(
                            float(prediction.get("confidence", 0.0)) < HIGH_CONFIDENCE_THRESHOLD
                            and index not in matched_audit_predictions
                            for index, prediction in enumerate(audit_row.get("ai_predictions", []))
                        ),
                        "empty_annotation_possible_people": audit_row.get("empty_annotation_possible_people", False),
                        "likely_correct": audit_row.get("likely_correct", False),
                        "accepted_ai_count": len(ai_states.get(review_id, {}).get("accepted_indices", [])),
                    }
                    if audit_row
                    else None,
                }
            )
        reviewed = sum(item["review_status"] != "PENDING" for item in samples)
        return samples, decisions, reviewed

    def get_sample(self, review_id: str) -> dict[str, object]:
        row = self._get_row(review_id)
        candidate = self._package_path(row["label_copy"])
        correction = self.corrections_dir / f"{review_id}.txt"
        label_path = correction if correction.is_file() else candidate
        original_labels = _read_label_text(candidate)
        labels = _read_label_text(label_path)
        validate_label_text(labels)
        audit = self._load_audit().get(review_id)
        ai_states = self._load_ai_review_states()
        return {
            "review_id": review_id,
            "source_image": row["source_image"],
            "camera_group": row["camera_group"],
            "person_boxes": len(validate_label_text(labels)),
            "labels": labels,
            "original_labels": original_labels,
            "image_url": f"/media/{review_id}",
            "corrected": correction.is_file(),
            "audit": audit,
            "ai_review_state": ai_states.get(review_id, {"accepted_indices": [], "rejected_indices": []}),
        }

    def get_image(self, review_id: str) -> Path:
        row = self._get_row(review_id)
        return self._sample_image_path(row)

    def save_decision(
        self,
        review_id: str,
        status: str,
        reviewer: str,
        notes: str,
        labels: str,
    ) -> tuple[dict[str, str], int, bool]:
        self._get_row(review_id)
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Unsupported review status: {status}")
        if len(reviewer) > 200 or len(notes) > 5000 or len(labels) > 100_000:
            raise ValueError("Reviewer, notes, or labels exceed the allowed length")
        validate_label_text(labels)
        candidate = self._package_path(self.samples[review_id]["label_copy"])
        candidate_text = _read_label_text(candidate)
        candidate_boxes = validate_label_text(candidate_text)
        label_boxes = validate_label_text(labels)
        with self.lock:
            decisions = self._load_decisions()
        previous_decision = decisions.get(review_id, {})
        existing_correction = self.corrections_dir / f"{review_id}.txt"
        previously_saved_boxes = (
            validate_label_text(_read_label_text(existing_correction))
            if existing_correction.is_file()
            else candidate_boxes
        )
        if (
            status == "APPROVED"
            and label_boxes != candidate_boxes
            and not (
                previous_decision.get("bulk_ai_approved")
                and label_boxes == previously_saved_boxes
            )
        ):
            raise ValueError("APPROVED requires unchanged candidate labels unless confirming the saved bulk-approved correction.")
        if status == "CORRECTED" and label_boxes == candidate_boxes:
            raise ValueError("CORRECTED requires at least one confirmed label change.")
        correction = self.corrections_dir / f"{review_id}.txt"
        corrected = label_boxes != candidate_boxes
        manually_confirmed_bulk_approval = (
            status == "APPROVED" and bool(previous_decision.get("bulk_ai_approved"))
        )
        decision = {
            "status": status,
            "reviewer": reviewer.strip(),
            "notes": notes.strip(),
            "updated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if manually_confirmed_bulk_approval:
            decision["notes"] = (
                f"{decision['notes']} | " if decision["notes"] else ""
            ) + "Individually visually confirmed after bulk AI approval."
            decision["bulk_ai_approved"] = False
            decision["individual_visual_confirmation"] = True
        with self.lock:
            has_correction = correction.is_file()
            if corrected or has_correction:
                self.corrections_dir.mkdir(parents=True, exist_ok=True)
                self._atomic_write(correction, labels)
            decision["corrected"] = corrected
            decision["label_file"] = (
                f"corrections/{review_id}.txt" if corrected or has_correction else self.samples[review_id]["label_copy"]
            )
            decisions[review_id] = decision
            self._atomic_write(
                self.decisions_path,
                json.dumps(decisions, ensure_ascii=False, indent=2) + "\n",
            )
        _, _, reviewed = self.list_samples()
        return decision, reviewed, corrected

    def review_ai_predictions(
        self,
        review_id: str,
        action: str,
        prediction_index: int | None,
        prediction_indices: list[int] | None,
        labels: str,
    ) -> tuple[str, dict[str, Any], str]:
        row = self._get_row(review_id)
        validate_label_text(labels)
        if len(labels) > 100_000:
            raise ValueError("Labels exceed the allowed length")
        audit = self._load_audit().get(review_id)
        if not audit:
            raise ValueError(f"No AI audit is available for {review_id}")
        predictions = audit.get("ai_predictions")
        if not isinstance(predictions, list):
            raise ValueError(f"AI predictions are invalid for {review_id}")
        if action == "accept_many":
            indices = prediction_indices
            if not isinstance(indices, list) or not indices:
                raise ValueError("There are no high-confidence suggestions to accept.")
        elif action in {"accept", "reject"}:
            indices = [prediction_index]
            if type(prediction_index) is not int:
                raise ValueError("A prediction index is required.")
        else:
            raise ValueError(f"Unsupported AI review action: {action}")
        if any(type(index) is not int or index < 0 or index >= len(predictions) for index in indices):
            raise ValueError("Prediction index is outside the AI prediction list.")
        if len(set(indices)) != len(indices):
            raise ValueError("Prediction indexes must be unique.")

        matched = {
            int(match["prediction_index"])
            for match in audit.get("matches", [])
            if isinstance(match, dict) and "prediction_index" in match
        }
        if any(index in matched for index in indices):
            raise ValueError("Matched predictions already correspond to an existing annotation.")
        if action == "accept_many" and any(
            float(predictions[index]["confidence"]) < HIGH_CONFIDENCE_THRESHOLD for index in indices
        ):
            raise ValueError(f"Bulk acceptance only permits confidence >= {HIGH_CONFIDENCE_THRESHOLD:.2f}.")

        image_path = self._sample_image_path(row)
        from PIL import Image

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        candidate = self._package_path(row["label_copy"])
        candidate_text = _read_label_text(candidate)
        current_boxes = validate_label_text(labels)
        ai_states = self._load_ai_review_states()
        current_state = ai_states.get(review_id, {"accepted_indices": [], "rejected_indices": []})
        accepted = set(current_state.get("accepted_indices", []))
        rejected = set(current_state.get("rejected_indices", []))

        def normalized_prediction(index: int) -> list[float]:
            x1, y1, x2, y2 = (float(value) for value in predictions[index]["bbox_xyxy"])
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid AI box at prediction {index}")
            return [
                0.0,
                (x1 + x2) / (2 * image_width),
                (y1 + y2) / (2 * image_height),
                (x2 - x1) / image_width,
                (y2 - y1) / image_height,
            ]

        with self.lock:
            accepted_this_action = 0
            for index in indices:
                box = normalized_prediction(index)
                if action in {"accept", "accept_many"}:
                    if index in accepted:
                        continue
                    if index in rejected:
                        rejected.remove(index)
                    current_boxes.append(box)
                    accepted.add(index)
                    accepted_this_action += 1
                else:
                    if index in accepted:
                        match_index = next(
                            (
                                i
                                for i, current in enumerate(current_boxes)
                                if all(abs(float(current[j]) - box[j]) <= 1e-5 for j in range(5))
                            ),
                            None,
                        )
                        if match_index is None:
                            raise ValueError(
                                f"Accepted prediction {index + 1} was edited; remove its label manually before rejecting it."
                            )
                        current_boxes.pop(match_index)
                        accepted.remove(index)
                    rejected.add(index)

            updated_labels = self._format_label_rows(current_boxes)
            correction = self.corrections_dir / f"{review_id}.txt"
            if validate_label_text(updated_labels) != validate_label_text(candidate_text) or correction.is_file():
                self.corrections_dir.mkdir(parents=True, exist_ok=True)
                self._atomic_write(correction, updated_labels)
            current_state = {
                "accepted_indices": sorted(accepted),
                "rejected_indices": sorted(rejected),
                "updated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            ai_states[review_id] = current_state
            self._atomic_write(
                self.ai_review_states_path,
                json.dumps(ai_states, ensure_ascii=False, indent=2) + "\n",
            )
        message = (
            f"Saved {accepted_this_action} confirmed AI box(es) to the separate correction file; "
            "the sample decision remains unchanged."
            if action in {"accept", "accept_many"}
            else "AI prediction rejected; the sample decision remains unchanged."
        )
        return updated_labels, current_state, message

    def bulk_accept_and_approve_pending(self, reviewer: str = "User-directed AI batch") -> dict[str, int]:
        decisions = self._load_decisions()
        audit = self._load_audit()
        ai_states = self._load_ai_review_states()
        pending_ids = [
            review_id
            for review_id in self.samples
            if decisions.get(review_id, {}).get("status", "PENDING") == "PENDING"
        ]
        if not pending_ids:
            return {"samples_approved": 0, "ai_boxes_added": 0, "already_decided_preserved": len(decisions)}

        updated_decisions = dict(decisions)
        total_added = 0
        timestamp = __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds")
        for review_id in pending_ids:
            audit_record = audit.get(review_id)
            if audit_record is None:
                raise ValueError(f"No AI audit is available for {review_id}; no bulk approval was written")
            sample = self.get_sample(review_id)
            current_state = ai_states.get(review_id, {"accepted_indices": [], "rejected_indices": []})
            accepted = set(current_state.get("accepted_indices", []))
            rejected = set(current_state.get("rejected_indices", []))
            matched = {
                int(match["prediction_index"])
                for match in audit_record.get("matches", [])
                if isinstance(match, dict) and "prediction_index" in match
            }
            high_confidence = [
                index
                for index, prediction in enumerate(audit_record.get("ai_predictions", []))
                if float(prediction.get("confidence", 0.0)) >= HIGH_CONFIDENCE_THRESHOLD
                and index not in matched
                and index not in accepted
                and index not in rejected
            ]
            labels = sample["labels"]
            if high_confidence:
                labels, _, _ = self.review_ai_predictions(
                    review_id,
                    "accept_many",
                    None,
                    high_confidence,
                    str(labels),
                )
                total_added += len(high_confidence)

            candidate = self._package_path(self.samples[review_id]["label_copy"])
            candidate_boxes = validate_label_text(_read_label_text(candidate))
            corrected = validate_label_text(labels) != candidate_boxes
            correction = self.corrections_dir / f"{review_id}.txt"
            updated_decisions[review_id] = {
                "status": "APPROVED",
                "reviewer": reviewer,
                "notes": (
                    "Bulk-approved at the user's explicit request after accepting unmatched AI predictions "
                    f"with confidence >= {HIGH_CONFIDENCE_THRESHOLD:.2f}. "
                    "This sample was not individually visually verified."
                ),
                "updated_at": timestamp,
                "corrected": corrected,
                "label_file": (
                    f"corrections/{review_id}.txt"
                    if corrected or correction.is_file()
                    else self.samples[review_id]["label_copy"]
                ),
                "bulk_ai_approved": True,
                "bulk_ai_confidence_threshold": HIGH_CONFIDENCE_THRESHOLD,
                "individual_visual_confirmation": False,
            }

        with self.lock:
            self._atomic_write(
                self.decisions_path,
                json.dumps(updated_decisions, ensure_ascii=False, indent=2) + "\n",
            )
        return {
            "samples_approved": len(pending_ids),
            "ai_boxes_added": total_added,
            "already_decided_preserved": len(decisions),
        }

    @staticmethod
    def _format_label_rows(rows: list[list[float]]) -> str:
        return "".join(
            "0 " + " ".join(f"{float(value):.6f}" for value in row[1:]) + "\n"
            for row in rows
        )

    def completion_report(self) -> str:
        decisions = self._load_decisions()
        ai_states = self._load_ai_review_states()
        audit = self._load_audit()
        counts = Counter(decision.get("status", "PENDING") for decision in decisions.values())
        pending = len(self.samples) - len(decisions)
        bulk_approved = sum(bool(decision.get("bulk_ai_approved")) for decision in decisions.values())
        accepted_count = sum(
            len(state.get("accepted_indices", [])) for state in ai_states.values()
        )
        unresolved_uncertain = []
        for review_id, record in audit.items():
            resolved = set(ai_states.get(review_id, {}).get("accepted_indices", []))
            resolved.update(ai_states.get(review_id, {}).get("rejected_indices", []))
            matched = {
                int(match["prediction_index"])
                for match in record.get("matches", [])
                if isinstance(match, dict) and "prediction_index" in match
            }
            uncertain = {
                index
                for index, prediction in enumerate(record.get("ai_predictions", []))
                if float(prediction.get("confidence", 0.0)) < HIGH_CONFIDENCE_THRESHOLD
                and index not in matched
            } - resolved
            if uncertain:
                unresolved_uncertain.append(review_id)

        grouped: dict[str, list[str]] = {}
        for review_id, row in self.samples.items():
            grouped.setdefault(row["camera_group"], []).append(review_id)
        lines = [
            "# Annotation review progress report",
            "",
            f"- Total samples: {len(self.samples)}",
            f"- Reviewed samples: {len(decisions)}",
            f"- Approved: {counts['APPROVED']}",
            f"- Corrected: {counts['CORRECTED']}",
            f"- Rejected: {counts['REJECTED']}",
            f"- Needs review: {counts['NEEDS_REVIEW']}",
            f"- Pending: {pending}",
            f"- Remaining samples with unresolved uncertain predictions: {len(unresolved_uncertain)}",
            f"- Confirmed AI-suggested missing boxes added: {accepted_count}",
            f"- Bulk-approved without individual visual confirmation: {bulk_approved}",
            f"- Bulk acceptance threshold: confidence >= {HIGH_CONFIDENCE_THRESHOLD:.2f}",
            "",
            "## Camera-group results",
            "",
            "| Camera group | Samples | Approved | Corrected | Rejected | Needs review | Pending | Confirmed boxes added |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for group, review_ids in sorted(grouped.items()):
            group_counts = Counter(
                decisions.get(review_id, {}).get("status", "PENDING") for review_id in review_ids
            )
            group_accepted = sum(
                len(ai_states.get(review_id, {}).get("accepted_indices", []))
                for review_id in review_ids
            )
            lines.append(
                f"| {group} | {len(review_ids)} | {group_counts['APPROVED']} | "
                f"{group_counts['CORRECTED']} | {group_counts['REJECTED']} | "
                f"{group_counts['NEEDS_REVIEW']} | {group_counts['PENDING']} | {group_accepted} |"
            )
        lines.extend(
            [
                "",
                "Bulk status actions were applied at the user's explicit direction. Bulk-approved samples "
                "are recorded as not individually visually verified. AI predictions and unresolved "
                "uncertainty are review aids, not ground truth.",
                "",
            ]
        )
        return "\n".join(lines)

    def download_decisions(self) -> bytes:
        decisions = self._load_decisions()
        return json.dumps(
            {"package": self.package.name, "sample_count": len(self.samples), "decisions": decisions},
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")

    def _get_row(self, review_id: str) -> dict[str, str]:
        if not REVIEW_ID_PATTERN.fullmatch(review_id) or review_id not in self.samples:
            raise KeyError(f"Unknown review ID: {review_id}")
        return self.samples[review_id]

    @staticmethod
    def _atomic_write(path: Path, contents: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                file.write(contents)
                file.flush()
                os.fsync(file.fileno())
            temporary_path.replace(path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


class ReviewHandler(BaseHTTPRequestHandler):
    store: ReviewStore

    def log_message(self, format: str, *args: object) -> None:
        print(f"[review-ui] {self.address_string()} {format % args}")

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/samples":
            samples, decisions, reviewed = self.store.list_samples()
            audit_count = sum(sample["audit"] is not None for sample in samples)
            status_counts = Counter(decision.get("status", "PENDING") for decision in decisions.values())
            ai_review_states = self.store._load_ai_review_states()
            accepted_ai_count = sum(
                len(state.get("accepted_indices", [])) for state in ai_review_states.values()
            )
            self._send_json(
                200,
                {
                    "samples": samples,
                    "decisions": decisions,
                    "reviewed": reviewed,
                    "pending": len(samples) - reviewed,
                    "audit_count": audit_count,
                    "status_counts": dict(status_counts),
                    "ai_boxes_accepted": accepted_ai_count,
                    "bulk_approved_unverified": sum(
                        bool(decision.get("bulk_ai_approved")) for decision in decisions.values()
                    ),
                },
            )
            return
        if parsed.path == "/api/report/download":
            body = self.store.completion_report().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="annotation_review_progress.md"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/decisions/download":
            body = self.store.download_decisions()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="review_decisions.json"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/api/sample/"):
            review_id = unquote(parsed.path.removeprefix("/api/sample/"))
            try:
                self._send_json(200, self.store.get_sample(review_id))
            except KeyError as exc:
                self._send_error_json(404, str(exc))
            return
        if parsed.path.startswith("/media/"):
            review_id = unquote(parsed.path.removeprefix("/media/"))
            try:
                image = self.store.get_image(review_id)
                content_type = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
                body = image.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except KeyError as exc:
                self._send_error_json(404, str(exc))
            return
        self._send_error_json(404, "Not found")

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        if not parsed.path.startswith("/api/sample/"):
            self._send_error_json(404, "Not found")
            return
        suffix = unquote(parsed.path.removeprefix("/api/sample/"))
        if suffix.endswith("/ai-review"):
            review_id = suffix.removesuffix("/ai-review")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 150_000:
                    raise ValueError("Request body must be between 1 byte and 150 KB")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Request JSON must be an object")
                labels, ai_review_state, message = self.store.review_ai_predictions(
                    review_id,
                    str(payload.get("action", "")),
                    payload.get("prediction_index"),
                    payload.get("prediction_indices"),
                    str(payload.get("labels", "")),
                )
                self._send_json(
                    200,
                    {
                        "labels": labels,
                        "ai_review_state": ai_review_state,
                        "message": message,
                    },
                )
            except KeyError as exc:
                self._send_error_json(404, str(exc))
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_error_json(400, str(exc))
            return
        review_id = suffix
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 150_000:
                raise ValueError("Request body must be between 1 byte and 150 KB")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request JSON must be an object")
            decision, reviewed, corrected = self.store.save_decision(
                review_id,
                str(payload.get("status", "")),
                str(payload.get("reviewer", "")),
                str(payload.get("notes", "")),
                str(payload.get("labels", "")),
            )
            self._send_json(
                200,
                {
                    "decision": decision,
                    "reviewed": reviewed,
                    "corrected": corrected,
                },
            )
        except KeyError as exc:
            self._send_error_json(404, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(400, str(exc))


def run_server(package: Path, port: int = 8765) -> None:
    store = ReviewStore(package)

    class Handler(ReviewHandler):
        pass

    Handler.store = store
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Review package: {store.package}")
    print(f"Open http://127.0.0.1:{port}/ in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping annotation review server.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    run_server(args.package, args.port)


if __name__ == "__main__":
    main()
