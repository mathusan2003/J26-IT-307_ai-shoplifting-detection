import { useState } from "react";
import { formatDuration, formatWhen, getJson, postJson, usePoll } from "./api.js";

const SETTING_LABELS = {
  confirm_frames: ["Frames before an alert opens", "Consecutive bad frames needed. Higher = fewer false alarms, slower alerts."],
  clear_frames: ["Frames before an alert closes", "Consecutive good frames needed to clear an alert."],
  baseline_frames: ["Learning frames", "Frames used to learn what this camera normally looks like."],
  frozen_seconds: ["Frozen feed after (seconds)", "Identical frames for this long = frozen video."],
  disconnect_seconds: ["Connection lost after (seconds)", "No frame for this long = connection lost."],
  instability_failures: ["Unstable after (read failures)", "Failures inside the window below."],
  instability_window_s: ["Instability window (seconds)", ""],
  dark_mean: ["Dark image brightness (0-255)", "Mean brightness below this = poor visibility."],
  covered_std: ["Covered lens: contrast below", "Uniform image threshold."],
  covered_edge_fraction: ["Covered lens: edge share below", ""],
  blocked_flat_fraction: ["Partly blocked: share of lost detail", "Share of normally detailed areas that became flat."],
  blur_ratio: ["Blur: sharpness below this share of normal", ""],
  view_shift_fraction: ["View changed: shift above (share of width)", ""],
};

function Evidence({ name }) {
  const [open, setOpen] = useState(false);
  if (!name) return <span className="muted-small">none</span>;
  return (
    <>
      <button type="button" className="link-btn" onClick={() => setOpen(!open)}>{open ? "hide" : "view"}</button>
      {open && <div><img className="evidence" alt="Evidence snapshot" src={`/api/cameras/health/snapshot/${encodeURIComponent(name)}`} /></div>}
    </>
  );
}

function Thresholds() {
  const [info, setInfo] = useState(null);
  const [values, setValues] = useState({});
  const [message, setMessage] = useState("");

  async function load() {
    const data = await getJson("/api/cameras/health/settings");
    setInfo(data);
    setValues(data.settings);
  }

  async function save() {
    setMessage("");
    try {
      const changed = {};
      for (const key of Object.keys(info.settings)) if (values[key] !== info.settings[key]) changed[key] = values[key];
      const result = await postJson("/api/cameras/health/settings", { values: changed });
      setInfo({ ...info, settings: result.settings });
      setValues(result.settings);
      setMessage("Saved. New thresholds apply immediately.");
    } catch (err) {
      setMessage(err.message);
    }
  }

  return (
    <details className="expander" onToggle={(e) => { if (e.target.open && !info) load().catch((err) => setMessage(err.message)); }}>
      <summary>Camera obstruction settings (advanced)</summary>
      {info && (
        <div className="settings-grid">
          <label className="check-row"><input type="checkbox" checked={!!values.enabled} onChange={(e) => setValues({ ...values, enabled: e.target.checked })} /> Camera health monitoring enabled</label>
          {Object.entries(SETTING_LABELS).map(([key, [label, hint]]) => (
            <label key={key}>
              <span>{label}</span>
              <input type="number" step="any" value={values[key] ?? ""} min={info.limits[key]?.[0]} max={info.limits[key]?.[1]}
                onChange={(e) => setValues({ ...values, [key]: Number(e.target.value) })} />
              <small>{hint} Allowed {info.limits[key]?.[0]}–{info.limits[key]?.[1]}; default {info.defaults[key]}.</small>
            </label>
          ))}
          <div className="settings-actions">
            <button type="button" onClick={save}>Save thresholds</button>
            <button type="button" className="secondary" onClick={() => setValues(info.defaults)}>Restore defaults (then Save)</button>
            {message && <span className="muted-small">{message}</span>}
          </div>
        </div>
      )}
      {!info && message && <p className="bad-text">{message}</p>}
    </details>
  );
}

export default function CameraHealthPage() {
  const { data: cams } = usePoll("/api/cameras", 3000);
  const { data: events } = usePoll("/api/cameras/health/events?limit=100", 3000);
  const { data: summary } = usePoll("/api/shop/summary", 2000);
  const status = summary?.camera;
  return (
    <section className="page admin-page">
      <h1>CAMERA HEALTH</h1>
      <div className="card">
        <h3>Camera status now</h3>
        <div className={`status-banner ${status?.status === "offline" ? "bad" : status?.status === "warning" ? "warn" : "ok"}`}>
          {status?.camera_label ? `${status.camera_label.toUpperCase()} - ${status.message}` : "No camera is being watched"}
        </div>
        <table className="simple-table">
          <thead><tr><th>Camera</th><th>Status</th><th>Active alerts</th></tr></thead>
          <tbody>
            {(cams?.cameras || []).map((c) => (
              <tr key={c.id}><td>{c.name}<br /><small>{c.id}</small></td><td>{c.status}{c.watching ? " (watching)" : ""}</td><td>{c.active_events}</td></tr>
            ))}
          </tbody>
        </table>
        <p className="muted-small">Only the camera being processed is monitored. The dashboard processes one camera at a time.</p>
      </div>
      <div className="card">
        <h3>Event history</h3>
        {events?.events?.length ? (
          <table className="simple-table">
            <thead><tr><th>Started</th><th>Alert</th><th>Severity</th><th>Duration</th><th>Status</th><th>Detail</th><th>Evidence</th></tr></thead>
            <tbody>
              {events.events.map((e) => (
                <tr key={e.id}>
                  <td>{formatWhen(e.started_at)}</td>
                  <td>{e.title}</td>
                  <td className={e.severity === "critical" ? "bad-text" : "warn-text"}>{e.severity}</td>
                  <td>{formatDuration(e.duration_s)}</td>
                  <td>{e.status}</td>
                  <td><small>{e.detail}</small></td>
                  <td><Evidence name={e.snapshot} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <p className="muted-small">No camera events recorded.</p>}
        <p className="muted-small">Alerts say that the view is unusable, not who or what caused it. Checks use several consecutive frames to avoid false alarms.</p>
      </div>
      <div className="card"><Thresholds /></div>
    </section>
  );
}
