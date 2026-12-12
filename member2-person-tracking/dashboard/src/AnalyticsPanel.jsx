import { useEffect, useState } from "react";
import MetricLabel from "./MetricLabel.jsx";

// Phase 5 analytics. Every number comes from the backend (/api/analytics, /api/system).
// Nothing is estimated here. Live diagnostics only, not ground-truth accuracy.

const THRESHOLD_MIN = 0.05;
const THRESHOLD_MAX = 0.9;

const fmt = (value, digits = 1) =>
  value === null || value === undefined || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits);

function Timeline({ tracks, span }) {
  if (!tracks.length) return <p className="muted-small">No tracks recorded in this run yet.</p>;
  const width = 600;
  const rowHeight = 16;
  const labelWidth = 48;
  const height = tracks.length * rowHeight + 8;
  const maxTime = Math.max(span || 0, ...tracks.map((t) => t.last_seen_s), 0.001);
  const scale = (t) => labelWidth + (t / maxTime) * (width - labelWidth - 8);
  return (
    <svg className="analytics-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Person ID timeline">
      {tracks.slice(0, 60).map((track, i) => {
        const x1 = scale(track.first_seen_s);
        const x2 = scale(track.last_seen_s);
        const y = i * rowHeight + 4;
        return (
          <g key={track.person_id}>
            <text x={2} y={y + 10} fontSize="10" fill="#475569">ID {track.person_id}</text>
            <rect x={x1} y={y} width={Math.max(2, x2 - x1)} height={rowHeight - 5} rx="3" fill="#2563eb" />
          </g>
        );
      })}
    </svg>
  );
}

function Sparkline({ series }) {
  const points = series.filter((s) => s.mean_confidence !== null && s.mean_confidence !== undefined);
  if (points.length < 2) return <p className="muted-small">Not enough detections yet for a history line.</p>;
  const width = 600;
  const height = 80;
  const xs = points.map((_, i) => (i / (points.length - 1)) * (width - 8) + 4);
  const ys = points.map((p) => height - 4 - p.mean_confidence * (height - 8));
  const line = xs.map((x, i) => `${x.toFixed(1)},${ys[i].toFixed(1)}`).join(" ");
  return (
    <svg className="analytics-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Mean confidence history">
      <line x1="4" x2={width - 4} y1={height - 4 - 0.5 * (height - 8)} y2={height - 4 - 0.5 * (height - 8)} stroke="#cbd5e1" strokeDasharray="4 4" />
      <polyline points={line} fill="none" stroke="#0f766e" strokeWidth="1.6" />
    </svg>
  );
}

function Histogram({ bins }) {
  const max = Math.max(1, ...bins.map((b) => b.count));
  return (
    <div className="analytics-hist" aria-label="Confidence distribution">
      {bins.map((b) => (
        <div key={b.low} className="analytics-hist-col" title={`${b.low.toFixed(1)}–${b.high.toFixed(1)}: ${b.count}`}>
          <div className="analytics-hist-bar" style={{ height: `${(b.count / max) * 100}%` }} />
          <small>{b.low.toFixed(1)}</small>
        </div>
      ))}
    </div>
  );
}

export default function AnalyticsPanel() {
  const [data, setData] = useState(null);
  const [system, setSystem] = useState(null);
  const [error, setError] = useState(null);
  const [draft, setDraft] = useState(0.2);
  const [draftTouched, setDraftTouched] = useState(false);
  const [thresholdMsg, setThresholdMsg] = useState(null);

  // Show the server's threshold until the user moves the slider.
  useEffect(() => {
    if (!draftTouched && typeof data?.threshold === "number") setDraft(data.threshold);
  }, [data?.threshold, draftTouched]);

  useEffect(() => {
    let cancelled = false;
    async function poll() {
      try {
        const [analytics, stats] = await Promise.all([
          fetch("/api/analytics?series_limit=600").then((r) => {
            if (!r.ok) throw new Error(`analytics HTTP ${r.status}`);
            return r.json();
          }),
          fetch("/api/system").then((r) => r.json()),
        ]);
        if (cancelled) return;
        setData(analytics);
        setSystem(stats);
        setError(null);
      } catch (err) {
        if (!cancelled) setError(err.message);
      }
    }
    poll();
    const timer = setInterval(poll, 2000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  async function applyThreshold() {
    setThresholdMsg("Applying…");
    try {
      const res = await fetch("/api/threshold", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ value: Number(draft) }),
      });
      const payload = await res.json();
      if (!res.ok) {
        setThresholdMsg(payload.error || `Rejected (HTTP ${res.status})`);
        return;
      }
      setThresholdMsg(`Applied: ${payload.threshold.toFixed(2)}`);
      setDraftTouched(false);
    } catch (err) {
      setThresholdMsg(`Could not apply: ${err.message}`);
    }
  }

  const tracks = data?.tracks || [];
  const occ = data?.occupancy || {};
  const events = (data?.events || []).slice(0, 15);
  const gpu = system?.gpu_process;
  const whole = system?.gpu_whole;
  const appliedText = data?.threshold === null || data?.threshold === undefined
    ? "mode default (clip 0.20 · webcam 0.45)"
    : data.threshold.toFixed(2);

  return (
    <div className="card analytics-card">
      <h3>TRACKING ANALYTICS</h3>
      <p className="value-lead">
        Recorded by the live loop for this run. Live diagnostics only, not ground-truth accuracy.
        {data ? ` Status: ${data.status}.` : ""}
      </p>
      {error && <div className="model-error">Could not load analytics: {error}</div>}
      {data?.history_error && (
        <div className="model-error">Analytics recording error (tracking continues): {data.history_error}</div>
      )}

      <h4 className="analytics-h">Person ID timeline</h4>
      <Timeline tracks={tracks} span={data?.video_span_s} />

      <h4 className="analytics-h">
        <MetricLabel metric="an_first_seen">Track table</MetricLabel>
      </h4>
      {tracks.length ? (
        <div className="comparison-scroll">
          <table className="comparison-table">
            <thead>
              <tr>
                <th>ID</th><th>First seen (s)</th><th>Last seen (s)</th>
                <th><MetricLabel metric="an_duration">Duration (s)</MetricLabel></th>
                <th>Frames</th><th>Zones</th>
              </tr>
            </thead>
            <tbody>
              {tracks.slice(0, 50).map((t) => (
                <tr key={t.person_id}>
                  <td>{t.person_id}</td><td>{fmt(t.first_seen_s, 2)}</td><td>{fmt(t.last_seen_s, 2)}</td>
                  <td>{fmt(t.duration_s, 2)}</td><td>{t.frames_seen}</td><td>{t.zones || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="muted-small">No tracks yet.</p>
      )}
      {data?.tracks_not_recorded > 0 && (
        <p className="muted-small">{data.tracks_not_recorded} further tracks were not recorded (limit reached).</p>
      )}

      <h4 className="analytics-h">
        <MetricLabel metric="an_confidence">Confidence history</MetricLabel>
      </h4>
      <Sparkline series={data?.confidence_series || []} />
      <p className="muted-small">
        Showing the latest {data?.confidence_series?.length ?? 0} of {data?.series_total ?? 0} frames. Dashed line: 0.5.
      </p>
      <Histogram bins={data?.confidence_distribution || Array.from({ length: 10 }, (_, i) => ({ low: i / 10, high: (i + 1) / 10, count: 0 }))} />

      <h4 className="analytics-h">
        <MetricLabel metric="an_threshold">Detector threshold</MetricLabel>
      </h4>
      <div className="analytics-threshold">
        <input
          type="range"
          min={THRESHOLD_MIN}
          max={THRESHOLD_MAX}
          step="0.01"
          value={draft}
          onChange={(e) => {
            setDraft(Number(e.target.value));
            setDraftTouched(true);
          }}
          aria-label="Detector confidence threshold"
        />
        <span className="analytics-threshold-value">{Number(draft).toFixed(2)}</span>
        <button type="button" className="model-load" onClick={applyThreshold} disabled={!draftTouched}>
          Apply
        </button>
      </div>
      <p className="muted-small">
        Current setting: {appliedText}. {thresholdMsg ? `Last request: ${thresholdMsg}.` : ""} Changing it affects new detections only; the model is not reloaded.
      </p>

      <h4 className="analytics-h">Camera-view occupancy</h4>
      <table className="comparison-table">
        <thead><tr><th>Inside now</th><th>Peak inside</th><th>Entered</th><th>Left</th></tr></thead>
        <tbody>
          <tr><td>{occ.inside_now ?? 0}</td><td>{occ.peak_inside ?? 0}</td><td>{occ.entered ?? 0}</td><td>{occ.left ?? 0}</td></tr>
        </tbody>
      </table>
      <p className="muted-small">
        Counted automatically from tracking IDs: a person is counted once when they enter the camera view and removed only after they are confirmed to have left it (occlusion does not reduce the count).
      </p>

      <h4 className="analytics-h">Event history</h4>
      {events.length ? (
        <ul className="analytics-events">
          {events.map((e, i) => (
            <li key={`${e.time}-${i}`}><small>{e.time}</small> {e.text}</li>
          ))}
        </ul>
      ) : (
        <p className="muted-small">No events yet.</p>
      )}

      <h4 className="analytics-h">System</h4>
      <div className="analytics-system">
        <div><small>CPU</small><b>{system?.cpu_percent === null || system?.cpu_percent === undefined ? "—" : `${fmt(system.cpu_percent, 0)}%`}</b></div>
        <div><small>RAM</small><b>{system?.ram_used_mib ? `${fmt(system.ram_used_mib / 1024, 1)} / ${fmt(system.ram_total_mib / 1024, 1)} GB` : "—"}</b></div>
        <div>
          <small><MetricLabel metric="an_gpu_process">GPU memory (this dashboard)</MetricLabel></small>
          <b>{gpu ? `${fmt(gpu.process_allocated_mib, 0)} MiB allocated · ${fmt(gpu.process_reserved_mib, 0)} reserved` : "—"}</b>
        </div>
        <div>
          <small><MetricLabel metric="an_gpu_whole">GPU (whole card)</MetricLabel></small>
          <b>{whole ? `${fmt(whole.utilisation_percent, 0)}% · ${fmt(whole.used_mib, 0)} / ${fmt(whole.total_mib, 0)} MiB` : "—"}</b>
        </div>
      </div>
      {system?.notes?.length > 0 && <p className="muted-small">{system.notes.join(" · ")}</p>}

      <h4 className="analytics-h">Export</h4>
      <div className="analytics-export">
        <a href="/api/analytics/export.csv?table=tracks" download>Tracks CSV</a>
        <a href="/api/analytics/export.csv?table=confidence" download>Confidence CSV</a>
        <a href="/api/analytics/export.csv?table=events" download>Events CSV</a>
        <a href="/api/analytics/export.pdf" download>Report PDF</a>
      </div>
    </div>
  );
}
