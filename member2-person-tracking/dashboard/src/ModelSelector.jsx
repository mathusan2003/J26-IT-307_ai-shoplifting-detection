import { useEffect, useState } from "react";

const STATUS_TEXT = {
  pending: "Selected. Loads when tracking resumes.",
  loading: "Loading detector…",
  ready: "Ready",
};

function classSummary(names) {
  const entries = Object.entries(names || {});
  if (!entries.length) return "none";
  const shown = entries.slice(0, 8).map(([id, name]) => `${id}: ${name}`).join(", ");
  return entries.length > 8 ? `${shown} … (+${entries.length - 8} more)` : shown;
}

function archLabel(model) {
  if (!model.architecture_family || !model.architecture_scale) return "architecture not identified";
  return `${model.architecture_family}${model.architecture_scale}`;
}

function optionLabel(model) {
  const state = model.compatible ? `person = class ${model.person_class_id}` : "incompatible";
  const size = model.size_mb != null ? `${model.size_mb} MB` : "size —";
  return `${model.display_name || model.file} · ${archLabel(model)} · ${size} · ${state}`;
}

export default function ModelSelector({ active, onSwitched }) {
  const [models, setModels] = useState([]);
  const [architectures, setArchitectures] = useState([]);
  const [listError, setListError] = useState(null);
  const [loadingList, setLoadingList] = useState(true);
  const [architecture, setArchitecture] = useState("");
  const [selected, setSelected] = useState("");
  const [switching, setSwitching] = useState(false);
  const [switchError, setSwitchError] = useState(null);
  const [showDetails, setShowDetails] = useState(false);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetch("/api/models").then((res) => res.json()),
      fetch("/api/architectures").then((res) => res.json()).catch(() => ({ architectures: [] })),
    ])
      .then(([modelPayload, archPayload]) => {
        if (cancelled) return;
        setModels(modelPayload.models || []);
        setArchitectures(archPayload.architectures || []);
        setLoadingList(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setListError(`Could not read model list: ${err}`);
        setLoadingList(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const chosenArch = architectures.find((a) => a.id === architecture) || null;
  // Checkpoints shown under the chosen architecture. With no architecture chosen, all are shown.
  const visibleModels = chosenArch
    ? models.filter((m) => m.architecture_family === chosenArch.family && m.architecture_scale === chosenArch.scale)
    : models;
  const chosen = models.find((m) => m.path === selected) || null;
  const activePath = active?.path || "";
  const activeStatus = active?.status || "pending";
  const archBlocked = chosenArch && chosenArch.availability !== "Available locally" && visibleModels.length === 0;

  async function loadSelected() {
    if (!chosen || !chosen.compatible) return;
    setSwitching(true);
    setSwitchError(null);
    try {
      const response = await fetch("/api/model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ weights: chosen.path, architecture: chosenArch ? chosenArch.label : null }),
      });
      const payload = await response.json();
      if (!response.ok) {
        setSwitchError(payload.error || "Model was not loaded.");
      } else if (onSwitched) {
        onSwitched(payload);
      }
    } catch (err) {
      setSwitchError(`Model switch failed: ${err}`);
    } finally {
      setSwitching(false);
    }
  }

  return (
    <div className="card model-card" aria-live="polite">
      <div className="card-head">
        <h3>PERSON TRACKING MODEL</h3>
      </div>

      <div className="model-step">
        <span className="model-step-label">1. YOLO architecture / version</span>
        <select
          className="model-select"
          aria-label="Select YOLO architecture"
          value={architecture}
          disabled={loadingList || switching}
          onChange={(event) => {
            setArchitecture(event.target.value);
            setSelected("");
          }}
        >
          <option value="">Any (the checkpoint decides)</option>
          {architectures.map((a) => (
            <option key={a.id} value={a.id}>
              {a.label} · {a.availability === "Available locally" ? "available locally" : "Download required"}
            </option>
          ))}
        </select>
        {chosenArch && (
          <small className="model-arch-note">
            {chosenArch.availability === "Available locally"
              ? `${chosenArch.label}: ${chosenArch.local_size_mb} MB local weights. ${chosenArch.gpu_note}`
              : `${chosenArch.label}: Download required (about ${chosenArch.approx_size_mb} MB). Not downloaded. Needs your approval.`}
            {chosenArch.status_note ? ` ${chosenArch.status_note}` : ""}
          </small>
        )}
      </div>

      <div className="model-step">
        <span className="model-step-label">2. Available model checkpoint</span>
        <div className="model-row">
          <select
            className="model-select"
            aria-label="Select YOLO checkpoint"
            value={selected}
            disabled={loadingList || switching || !!listError}
            onChange={(event) => setSelected(event.target.value)}
          >
            <option value="">
              {loadingList
                ? "Reading checkpoints…"
                : archBlocked
                  ? "No local checkpoint for this architecture"
                  : `Select YOLO model (${visibleModels.length} shown)`}
            </option>
            {visibleModels.map((model) => (
              <option key={model.path} value={model.path} disabled={!model.compatible}>
                {optionLabel(model)}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="primary model-load"
            disabled={!chosen || !chosen.compatible || switching}
            onClick={loadSelected}
          >
            {switching ? "Switching…" : "Load model"}
          </button>
        </div>
      </div>

      <div className="model-step">
        <span className="model-step-label">3. Detection mode</span>
        <div className="model-mode">
          <label><input type="radio" name="detection-mode" checked readOnly /> Person Detection (active)</label>
          <label className="model-mode-off" title="Not implemented: non-person boxes would enter ByteTrack and break the person tracking contract.">
            <input type="radio" name="detection-mode" disabled /> All Supported Classes (not available yet)
          </label>
        </div>
      </div>

      <div className="model-active">
        <span>4. Active model</span>
        <b title={activePath}>{active?.file || "none"}</b>
        <small className={`model-status ${activeStatus}`}>{STATUS_TEXT[activeStatus] || activeStatus}</small>
      </div>
      {active?.error && <p className="model-error">{active.error}</p>}
      {switchError && <p className="model-error">{switchError}</p>}
      {listError && <p className="model-error">{listError}</p>}

      <button type="button" className="model-details-toggle" onClick={() => setShowDetails((v) => !v)} aria-expanded={showDetails}>
        {showDetails ? "Hide model details" : "Model details"}
      </button>

      {showDetails && (
        <dl className="model-details">
          {(() => {
            const m = chosen || (active && active.path ? active : null);
            if (!m) return <p className="hint">Select a model to see its details.</p>;
            return (
              <>
                <div><dt>File</dt><dd>{m.file}</dd></div>
                <div><dt>Path</dt><dd>{m.path}</dd></div>
                <div><dt>Size</dt><dd>{m.size_mb != null ? `${m.size_mb} MB` : "—"}</dd></div>
                <div><dt>Architecture</dt><dd>{archLabel(m)} · {m.architecture || "—"} ({m.task || "—"})</dd></div>
                <div><dt>Class count</dt><dd>{m.class_count ?? "—"}</dd></div>
                <div><dt>Class names</dt><dd>{classSummary(m.class_names)}</dd></div>
                <div><dt>Person class ID</dt><dd>{m.person_class_id ?? "none"}</dd></div>
                <div><dt>Compatibility</dt><dd className={m.compatible ? "ok" : "danger"}>{m.reason || (m.compatible ? "Compatible" : "Incompatible")}</dd></div>
              </>
            );
          })()}
        </dl>
      )}
    </div>
  );
}
