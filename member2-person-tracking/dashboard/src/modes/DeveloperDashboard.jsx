import { useEffect, useState } from "react";
import AdminSettings from "./AdminSettings.jsx";
import { getJson, postJson, usePoll } from "./api.js";

const TABS = [
  ["info", "Developer & Project"],
  ["model", "AI Model"],
  ["pipeline", "Pipeline"],
  ["tracking", "Tracking"],
  ["performance", "Performance"],
  ["evaluation", "Evaluation & Research"],
  ["about", "About This AI System"],
  ["access", "Access"],
];

function Badge({ kind, children }) {
  return <span className={`badge b-${String(kind).replace(/\s+/g, "-")}`}>{children}</span>;
}

function KV({ rows }) {
  return (
    <dl className="kv">
      {rows.map(([k, v]) => (
        <div key={k}><dt>{k}</dt><dd>{v === null || v === undefined ? "Not recorded" : v === "" ? "None" : String(v)}</dd></div>
      ))}
    </dl>
  );
}

// ---------------------------------------------------------------- A. developer and project
function InfoTab() {
  const [info, setInfo] = useState(null);
  const [form, setForm] = useState({});
  const [message, setMessage] = useState("");
  useEffect(() => { getJson("/api/system-info/overview").then((d) => { setInfo(d); setForm(d.settings); }).catch((e) => setMessage(e.message)); }, []);
  if (!info) return <p className="muted-small">{message || "Loading…"}</p>;
  const labels = {
    developer_name: "Developer name", project_title: "Project title", project_description: "Project description",
    component: "Component", development_status: "Development status", software_version: "Software version",
    development_date: "Development date", credits: "Project credits",
  };
  async function save(event) {
    event.preventDefault();
    try {
      const result = await postJson("/api/system-info/project", { values: form });
      setInfo({ ...info, settings: result.settings, display: Object.fromEntries(Object.entries(result.settings).map(([k, v]) => [k, v || "Not set"])) });
      setMessage("Saved.");
    } catch (err) { setMessage(err.message); }
  }
  return (
    <div className="dev-grid">
      <section className="card">
        <h3>Developer information</h3>
        <KV rows={Object.keys(labels).map((k) => [labels[k], info.display[k]])} />
      </section>
      <section className="card">
        <h3>Edit project information</h3>
        <form onSubmit={save} className="settings-grid">
          {Object.keys(labels).map((k) => (
            <label key={k}><span>{labels[k]}</span>
              {k === "project_description" || k === "credits"
                ? <textarea rows="3" value={form[k] || ""} onChange={(e) => setForm({ ...form, [k]: e.target.value })} />
                : <input value={form[k] || ""} onChange={(e) => setForm({ ...form, [k]: e.target.value })} />}
            </label>
          ))}
          <div className="settings-actions"><button type="submit">Save</button>{message && <span className="muted-small">{message}</span>}</div>
        </form>
      </section>
      <section className="card">
        <h3>Technologies in use (installed versions)</h3>
        <KV rows={Object.entries(info.technologies)} />
      </section>
    </div>
  );
}

// ---------------------------------------------------------------- B. AI model
function ModelTab() {
  const { data, error } = usePoll("/api/system-info/model", 8000);
  if (error) return <p className="bad-text">{error.message}</p>;
  if (!data) return <p className="muted-small">Reading model registry and checkpoint metadata…</p>;
  return (
    <div>
      <p className="muted-small">{data.note}</p>
      {data.models.map((m) => (
        <details key={m.checkpoint_path} className="expander card" open={m.is_active}>
          <summary>
            {m.display_name} {m.is_active && <Badge kind="active">In use now</Badge>}{" "}
            <Badge kind={m.source_type}>{m.source_type === "pretrained" ? "Pretrained" : m.source_type === "project-trained" ? "Project-trained" : "Source unknown"}</Badge>{" "}
            <Badge kind={m.compatible ? "ok" : "bad"}>{m.compatible ? "Compatible" : "Incompatible"}</Badge>
          </summary>
          <KV rows={[
            ["Architecture", m.architecture], ["Checkpoint file", m.checkpoint_file], ["Checkpoint path", m.checkpoint_path],
            ["File size (MB)", m.size_mb], ["Classes", `${m.class_count} (${Object.values(m.class_names || {}).slice(0, 6).join(", ")}${(m.class_count || 0) > 6 ? ", …" : ""})`],
            ["Person class ID", m.person_class_id], ["Input image size", m.input_image_size],
            ["Saved with Ultralytics", m.ultralytics_version_that_saved_it], ["Compatibility", m.compatibility_reason],
            ["Model source", m.source_note], ["Training dataset config", m.training_dataset], ["Training date", m.training_date],
            ["Training configuration", typeof m.training_configuration === "object" ? JSON.stringify(m.training_configuration) : m.training_configuration],
          ]} />
          {m.metadata_error && <p className="bad-text">Could not read checkpoint metadata: {m.metadata_error}</p>}
        </details>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------- C/D. pipeline and tracking
function PipelineTab() {
  const { data, error } = usePoll("/api/system-info/pipeline", 15000);
  if (error) return <p className="bad-text">{error.message}</p>;
  if (!data) return <p className="muted-small">Loading…</p>;
  const flow = data.stages.filter((s) => s.status === "implemented");
  const other = data.stages.filter((s) => s.status !== "implemented");
  const t = data.tracking;
  return (
    <div className="dev-grid">
      <section className="card">
        <h3>Detection and tracking pipeline</h3>
        <div className="flow">
          {flow.map((s, i) => (
            <div key={s.stage}>
              <div className="flow-node"><strong>{s.stage}</strong><Badge kind="implemented">implemented</Badge><small>{s.detail}</small></div>
              {i < flow.length - 1 && <div className="flow-arrow" aria-hidden="true">↓</div>}
            </div>
          ))}
        </div>
      </section>
      <section className="card">
        <h3>Not implemented, experimental or planned</h3>
        {other.map((s) => (
          <div key={s.stage} className="flow-node dim"><strong>{s.stage}</strong><Badge kind={s.status}>{s.status}</Badge><small>{s.detail}</small></div>
        ))}
        <h3>Tracking details</h3>
        <KV rows={[
          ["Algorithm", t.algorithm], ["Configuration file", t.configuration_file], ["Association", t.association_method],
          ["Kalman filter", t.kalman_filter], ["Track persistence", JSON.stringify(t.track_persistence)],
          ["Occlusion recovery", t.occlusion_recovery], ["Re-identification", t.reid_status], ["Cross-camera handover", t.cross_camera_handover],
        ]} />
        <details className="expander"><summary>Tracker configuration values</summary>
          <KV rows={Object.entries(typeof t.configuration === "object" ? t.configuration : {})} />
        </details>
      </section>
    </div>
  );
}

function TrackingTab() {
  const { data } = usePoll("/api/state", 1000);
  const { data: pipeline } = usePoll("/api/system-info/pipeline", 20000);
  const occ = data?.occupancy;
  const t = pipeline?.tracking;
  return (
    <div className="dev-grid">
      <section className="card">
        <h3>Live tracking state</h3>
        {occ ? <KV rows={[
          ["People inside now", occ.inside_now], ["Entered this session", occ.entered], ["Left this session", occ.left],
          ["Active track IDs", (occ.active_ids || []).join(", ") || "None"], ["Lost / occluded IDs", (occ.lost_ids || []).join(", ") || "None"],
          ["ID-switch merges", occ.id_switch_merges], ["Re-entries", occ.reentries], ["Handover entries", occ.handover_entries],
        ]} /> : <p className="muted-small">Waiting for live data…</p>}
      </section>
      <section className="card">
        <h3>Tracker</h3>
        {t ? <KV rows={[["Algorithm", t.algorithm], ["Association", t.association_method], ["Kalman filter", t.kalman_filter], ["Re-identification", t.reid_status], ["Cross-camera handover", t.cross_camera_handover]]} /> : null}
        {data?.tracking_diagnostics && <KV rows={[["New track IDs", data.tracking_diagnostics.new_track_ids], ["Track restorations", data.tracking_diagnostics.restored_tracks], ["Handovers", data.tracking_diagnostics.cross_camera_handovers], ["Mean association CIoU", data.tracking_diagnostics.mean_association_ciou]]} />}
      </section>
    </div>
  );
}

// ---------------------------------------------------------------- E. performance
function PerformanceTab() {
  const { data, error } = usePoll("/api/system-info/performance", 2000);
  if (error) return <p className="bad-text">{error.message}</p>;
  if (!data) return <p className="muted-small">Loading…</p>;
  const s = data.system || {};
  const gpu = s.gpu_whole || {};
  const proc = s.gpu_process || {};
  return (
    <div className="dev-grid">
      <section className="card">
        <h3>Live pipeline</h3>
        <KV rows={[["FPS", data.fps], ["Processing latency (ms)", data.latency_ms], ["Model inference time (ms)", data.model_inference_ms],
          ["Video resolution", data.video_resolution], ["Current camera", data.camera], ["Source", data.source]]} />
      </section>
      <section className="card">
        <h3>System resources</h3>
        <KV rows={[["CPU usage (%)", s.cpu_percent], ["RAM usage (%)", s.ram_percent],
          ["RAM used / total (MiB)", s.ram_used_mib != null ? `${s.ram_used_mib} / ${s.ram_total_mib}` : null],
          ["CUDA available", data.cuda.available === null ? "Not recorded" : data.cuda.available ? "Yes" : "No"],
          ["GPU", proc.name || data.cuda.device], ["GPU utilisation (%)", gpu.utilisation_percent],
          ["GPU memory used / total (MiB)", gpu.used_mib != null ? `${gpu.used_mib} / ${gpu.total_mib}` : null],
          ["GPU memory, this process (MiB)", proc.process_allocated_mib], ["PyTorch", data.cuda.torch_version]]} />
        {(s.notes || []).length > 0 && <p className="muted-small">{s.notes.join(" ")}</p>}
      </section>
    </div>
  );
}

// ---------------------------------------------------------------- F. evaluation
function EvaluationTab() {
  const { data, error } = usePoll("/api/system-info/evaluation", 20000);
  if (error) return <p className="bad-text">{error.message}</p>;
  if (!data) return <p className="muted-small">Loading…</p>;
  const gt = data.tracking_ground_truth;
  return (
    <div>
      <section className="card">
        <h3>Detection results</h3>
        <table className="simple-table">
          <thead><tr><th>Model</th><th>Split</th><th>Images</th><th>Precision</th><th>Recall</th><th>mAP50</th><th>mAP50-95</th><th>Label trust</th></tr></thead>
          <tbody>
            {data.detection_results.map((r) => (
              <tr key={r.file} className={r.trust.startsWith("USER-ATTESTED") ? "unverified-row" : ""}>
                <td>{r.model}</td><td>{r.split}</td><td>{r.images ?? "—"}</td>
                <td>{r.available ? r.precision : "n/a"}</td><td>{r.available ? r.recall : "n/a"}</td>
                <td>{r.available ? r["mAP50"] : "n/a"}</td><td>{r.available ? r["mAP50-95"] : "n/a"}</td>
                <td><small>{r.available ? r.trust : "Report file not found"}</small></td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted-small">Rows marked user-attested use AI pseudo-labels that were not checked image by image. They are not accuracy figures.</p>
      </section>
      <section className="card">
        <h3>Tracking ground truth</h3>
        <KV rows={[["Ground-truth evaluation available", gt.available ? "Yes" : "No"], ["MOTA / MOTP / IDF1 / HOTA", gt.available ? "see tracking evaluation" : "Not computed (no verified ground truth)"]]} />
        <p className="muted-small">{gt.message}</p><p className="muted-small">{gt.note}</p>
      </section>
      <section className="card">
        <h3>Reports</h3>
        <ul>{data.reports.map((r) => <li key={r.file}>{r.name} — <code>{r.file}</code> {r.available ? "" : "(missing)"}</li>)}</ul>
        <h3>Saved model comparisons</h3>
        <p className="muted-small">{data.comparisons.offline_label_basis}</p>
        <p className="muted-small">{data.comparisons.entries.length} comparison entr{data.comparisons.entries.length === 1 ? "y" : "ies"} saved in <code>{data.comparisons.results_path}</code>.</p>
      </section>
    </div>
  );
}

// ---------------------------------------------------------------- G. about
function AboutTab() {
  const [info, setInfo] = useState(null);
  useEffect(() => { getJson("/api/system-info/overview").then(setInfo).catch(() => {}); }, []);
  const d = info?.display || {};
  return (
    <div className="about">
      <section className="about-hero">
        <h2>ABOUT THIS AI SYSTEM</h2>
        <p>{d.project_title}{d.software_version && d.software_version !== "Not set" ? ` · version ${d.software_version}` : ""}</p>
        <p>{d.project_description}</p>
        <p><strong>Developer:</strong> {d.developer_name} · <strong>Component:</strong> {d.component}</p>
        {d.credits && d.credits !== "Not set" && <p><strong>Credits:</strong> {d.credits}</p>}
      </section>
      <div className="dev-grid">
        <section className="card"><h3>What it does and why</h3>
          <p>It watches CCTV video and tells a shop owner how many people are in the camera view, how many came in and left, and whether a camera has stopped being usable. It was built to give small shops automatic monitoring without manual watching.</p></section>
        <section className="card"><h3>How video is processed</h3>
          <p>Each frame is read from the camera or a video file, resized for the detector, and passed through the pipeline: detect people, track them, count entries and exits, and check the camera's own image quality.</p></section>
        <section className="card"><h3>How people are detected and tracked</h3>
          <p>A YOLO neural network draws a box around every person. A ByteTrack-style tracker with a Kalman filter links boxes across frames so each person keeps one ID, even when briefly hidden.</p></section>
        <section className="card"><h3>How occupancy is calculated</h3>
          <p>A person is counted when a new tracking ID stays visible for a few frames. They are removed only after they are confirmed to have left the picture (seen at the frame edge, then gone) or have been missing mid-frame for a long time. Hiding behind someone does not reduce the count.</p></section>
        <section className="card"><h3>How camera obstruction is detected</h3>
          <p>Frame-quality checks look for a flat covered image, large lost areas, blur, a shifted picture, frozen video, darkness and lost connection, each confirmed over several frames. The system reports that a view looks blocked; it cannot know why.</p></section>
        <section className="card"><h3>Technologies</h3>
          <KV rows={Object.entries(info?.technologies || {})} /></section>
        <section className="card"><h3>What it can do now</h3>
          <ul><li>Detect and track people in video files and the laptop webcam</li><li>Count people inside, entered and left, per camera</li><li>Raise camera health alerts and keep a history</li><li>Daily, weekly and monthly visitor reports (CSV/PDF)</li></ul></section>
        <section className="card"><h3>What it cannot do yet</h3>
          <ul><li>No live IP/RTSP camera input, and one camera is processed at a time</li><li>No learned ReID; cross-camera identity is experimental</li><li>No verified tracking accuracy (no human-verified tracking ground truth)</li><li>Crowded scenes can over- or under-count; counts are estimates</li><li>Two shared logins (Admin, Developer), not per-person accounts</li></ul></section>
      </div>
    </div>
  );
}

export default function DeveloperDashboard({ authInfo, onAuthChanged }) {
  const [tab, setTab] = useState("info");
  return (
    <div className="dev-root">
      <header className="dev-head">
        <h1>SYSTEM INFORMATION</h1>
        <p className="muted-small">Developer view · read from the installed models, configuration files and live state. Nothing here is invented.</p>
      </header>
      <nav className="dev-tabs" aria-label="System information sections">
        {TABS.map(([id, label]) => <button key={id} type="button" className={tab === id ? "active" : ""} onClick={() => setTab(id)}>{label}</button>)}
      </nav>
      <div className="dev-body">
        {tab === "info" && <InfoTab />}
        {tab === "model" && <ModelTab />}
        {tab === "pipeline" && <PipelineTab />}
        {tab === "tracking" && <TrackingTab />}
        {tab === "performance" && <PerformanceTab />}
        {tab === "evaluation" && <EvaluationTab />}
        {tab === "about" && <AboutTab />}
        {tab === "access" && <AdminSettings role="developer" authInfo={authInfo} onAuthChanged={onAuthChanged} />}
      </div>
    </div>
  );
}
