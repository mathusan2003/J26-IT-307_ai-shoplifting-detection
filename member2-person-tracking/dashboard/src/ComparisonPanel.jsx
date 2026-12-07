import { useCallback, useEffect, useState } from "react";
import MetricLabel from "./MetricLabel.jsx";

const dash = (value, digits = null) => {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "number" && digits !== null) return value.toFixed(digits);
  return String(value);
};

function EntryRow({ entry }) {
  if (entry.status === "unreadable") {
    return (
      <tr>
        <td>{entry.folder}</td>
        <td colSpan={11} className="warn">Could not read this result: {entry.error}</td>
      </tr>
    );
  }
  const offline = entry.offline || {};
  const track = entry.tracking || {};
  const gpu = entry.gpu_memory || {};
  const statusClass = entry.status === "completed" ? "ok" : "warn";
  return (
    <tr>
      <td>
        <b>{entry.model?.file || entry.folder}</b>
        <div className="muted-small">{entry.model?.path}</div>
        <div className={statusClass}>{entry.status}</div>
        {entry.errors?.length > 0 && (
          <div className="model-error">{entry.errors.join(" · ")}</div>
        )}
      </td>
      <td>{dash(offline.precision, 3)}</td>
      <td>{dash(offline.recall, 3)}</td>
      <td>{dash(offline.mAP50, 3)}</td>
      <td>{dash(offline.mAP50_95, 3)}</td>
      <td>{dash(offline.inference_ms_per_image, 1)}</td>
      <td>{dash(track.processing_fps, 1)}</td>
      <td>{dash(track.unique_track_ids)}</td>
      <td>{dash(track.max_simultaneous_persons)}</td>
      <td>{dash(track.track_interruptions)}</td>
      <td>{dash(track.frames_no_detections)}</td>
      <td>{dash(gpu.allocated_peak_mib, 0)}</td>
    </tr>
  );
}

export default function ComparisonPanel() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(() => {
    setLoading(true);
    fetch("/api/comparisons")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((payload) => {
        setData(payload);
        setError(null);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const entries = data?.entries || [];
  const trackingVideo = entries.find((e) => e.tracking?.video)?.tracking?.video;

  return (
    <div className="card comparison-card">
      <div className="card-head">
        <h3>MODEL COMPARISON (OFFLINE)</h3>
        <button type="button" className="model-load" onClick={load} disabled={loading}>
          {loading ? "Loading…" : "Refresh"}
        </button>
      </div>
      <p className="value-lead">
        Each row was produced by one separate run of one model. The dashboard only reads saved results. It never starts a model.
      </p>

      <div className="comparison-basis">
        <p><b>Offline metrics:</b> {data?.offline_label_basis || "Loading…"}</p>
        <p><b>Recorded clip{trackingVideo ? ` (${trackingVideo})` : ""}:</b> {data?.tracking_label_basis || "Loading…"}</p>
        <p className="muted-small">
          Not computed: IDF1, HOTA, MOTA and true ID switches. They need tracking ground truth, and none exists for these clips.
        </p>
      </div>

      {error && <div className="model-error">Could not load comparison results: {error}</div>}

      {!error && data && entries.length === 0 && (
        <div className="comparison-empty">
          <p>No comparison results are saved yet.</p>
          <p className="muted-small">To create one, run this in PowerShell (one model per command):</p>
          <code className="comparison-command">{data.run_command}</code>
        </div>
      )}

      {entries.length > 0 && (
        <div className="comparison-scroll">
          <table className="comparison-table">
            <thead>
              <tr>
                <th>Model</th>
                <th><MetricLabel metric="cmp_precision">Precision</MetricLabel></th>
                <th><MetricLabel metric="cmp_recall">Recall</MetricLabel></th>
                <th><MetricLabel metric="cmp_map50">mAP50</MetricLabel></th>
                <th><MetricLabel metric="cmp_map50_95">mAP50-95</MetricLabel></th>
                <th><MetricLabel metric="cmp_inference_ms">Inference ms</MetricLabel></th>
                <th><MetricLabel metric="cmp_fps">FPS</MetricLabel></th>
                <th><MetricLabel metric="cmp_unique_ids">Unique IDs</MetricLabel></th>
                <th><MetricLabel metric="cmp_max_people">Max people</MetricLabel></th>
                <th><MetricLabel metric="cmp_interruptions">Interruptions</MetricLabel></th>
                <th><MetricLabel metric="cmp_no_det_frames">No-det frames</MetricLabel></th>
                <th><MetricLabel metric="cmp_gpu_peak">GPU peak MiB</MetricLabel></th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry) => (
                <EntryRow key={entry.folder} entry={entry} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
