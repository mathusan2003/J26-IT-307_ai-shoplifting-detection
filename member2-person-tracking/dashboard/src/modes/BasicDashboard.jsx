import { useState } from "react";
import Icon from "./Icons.jsx";
import ReportsPanel from "./ReportsPanel.jsx";
import { formatDuration, formatWhen, postJson, usePoll } from "./api.js";

const TABS = [["home", "Home", "home"], ["cameras", "Cameras", "camera"], ["alerts", "Alerts", "alert"], ["reports", "Reports", "report"]];
const STATUS_TEXT = { online: "Online", warning: "Needs attention", offline: "Offline", standby: "Not being watched", paused: "Paused", idle: "No camera selected" };

function StatCard({ icon, label, value, tone }) {
  return (
    <div className={`stat-card ${tone || ""}`}>
      <Icon name={icon} size={30} />
      <div>
        <div className="stat-label">{label}</div>
        <div className="stat-value">{value}</div>
      </div>
    </div>
  );
}

function HourlyBars({ hours }) {
  const max = Math.max(1, ...hours);
  const first = hours.findIndex((v) => v > 0);
  const start = first === -1 ? 8 : Math.max(0, Math.min(first, 8));
  const slice = hours.slice(start, 22);
  return (
    <div className="bars hourly" role="img" aria-label="Visitors by hour today">
      {slice.map((value, i) => (
        <div key={start + i} className="bar-col" title={`${start + i}:00 – ${value} visitors`}>
          <span className="bar-val">{value || ""}</span>
          <div className="bar" style={{ height: `${(value / max) * 100}%` }} />
          <small>{start + i}</small>
        </div>
      ))}
    </div>
  );
}

function CameraChooser({ cameras, onPick }) {
  return (
    <div className="camera-list">
      {cameras.map((cam) => (
        <button key={cam.id} type="button" className={`camera-pill ${cam.watching ? "current" : ""} s-${cam.status}`} onClick={() => onPick(cam.id)}>
          <Icon name="camera" size={18} />
          <span className="cam-name">{cam.name}</span>
          <span className="cam-state">{STATUS_TEXT[cam.status] || cam.status}</span>
        </button>
      ))}
    </div>
  );
}

export default function BasicDashboard() {
  const [tab, setTab] = useState("home");
  const [streamKey, setStreamKey] = useState(0);
  const [message, setMessage] = useState("");
  const { data: summary, error } = usePoll("/api/shop/summary", 1000);
  const { data: cameraData } = usePoll("/api/cameras", 4000);
  const cameras = cameraData?.cameras || summary?.cameras || [];
  const status = summary?.camera?.status;
  const tone = status === "offline" ? "bad" : status === "warning" ? "warn" : "ok";

  async function pickCamera(id) {
    setMessage("");
    try {
      await postJson("/api/control", { action: "open", source: id });
      await postJson("/api/control", { action: "resume" });
      setStreamKey((k) => k + 1);
    } catch (err) {
      setMessage(err.message);
    }
  }

  async function playPause(action) {
    try { await postJson("/api/control", { action }); } catch (err) { setMessage(err.message); }
  }

  const watching = cameras.find((c) => c.watching);
  const live = (
    <section className="basic-card live-box">
      <div className="live-head">
        <h2>Live camera</h2>
        <span className={`status-chip ${tone}`}>{watching ? `${watching.name}: ${STATUS_TEXT[watching.status] || ""}` : "No camera selected"}</span>
      </div>
      <div className="live-frame">
        {watching ? <img alt="Live camera view" src={`/stream.mjpg?k=${streamKey}`} /> : <div className="live-empty">Choose a camera below to start watching.</div>}
        {summary && (
          <div className="live-count"><Icon name="people" size={20} /> {summary.people_inside_now} people inside</div>
        )}
      </div>
      <div className="live-controls">
        <button type="button" onClick={() => playPause("resume")} disabled={!watching}>Play</button>
        <button type="button" className="secondary" onClick={() => playPause("pause")} disabled={!watching}>Pause</button>
      </div>
      <CameraChooser cameras={cameras} onPick={pickCamera} />
      {message && <p className="bad-text">{message}</p>}
    </section>
  );

  return (
    <div className="basic">
      <nav className="basic-tabs" aria-label="Sections">
        {TABS.map(([id, label, icon]) => (
          <button key={id} type="button" className={tab === id ? "active" : ""} onClick={() => setTab(id)}>
            <Icon name={icon} size={20} /> {label}
          </button>
        ))}
      </nav>
      {error && !summary && <p className="bad-text basic-pad">Cannot reach the monitoring system. {error.message}</p>}

      {tab === "home" && summary && (
        <div className="basic-pad">
          <div className="stat-grid">
            <StatCard icon="people" label="PEOPLE INSIDE NOW" value={summary.people_inside_now} tone="main" />
            <StatCard icon="enter" label="VISITORS TODAY" value={summary.entered_today} />
            <StatCard icon="leave" label="PEOPLE LEFT TODAY" value={summary.left_today} />
            <StatCard icon={status === "online" ? "check" : "alert"} label="CAMERA STATUS" value={summary.camera_overall} tone={tone} />
          </div>
          {summary.obstruction_alerts.length > 0 ? (
            <div className="alert-banner">
              {summary.obstruction_alerts.map((a, i) => (
                <div key={i}><Icon name="alert" size={22} /> <strong>{a.camera}:</strong> {a.message} <small>since {formatWhen(a.since)}</small></div>
              ))}
            </div>
          ) : (
            <div className="ok-banner"><Icon name="check" size={20} /> Camera is working normally</div>
          )}
          {summary.playing_demo_clip && (
            <p className="muted-small">You are watching a recorded demo clip. Visitor totals include repeats of the clip.</p>
          )}
          <div className="two-col">
            {live}
            <div className="side-col">
              <section className="basic-card">
                <h2>Today's shop activity</h2>
                <HourlyBars hours={summary.hourly_entered_today} />
                <p className="muted-small">
                  Visitors who came in each hour.
                  {summary.busiest_today.people ? ` Busiest moment: ${summary.busiest_today.people} people at ${summary.busiest_today.time}.` : ""}
                </p>
              </section>
              <section className="basic-card">
                <h2>Recent important events</h2>
                {summary.recent_events.length ? (
                  <ul className="event-list">
                    {summary.recent_events.map((e) => (
                      <li key={e.id} className={e.severity === "critical" ? "bad" : "warn"}>
                        <Icon name={e.kind === "obstruction" ? "alert" : "camera"} size={18} />
                        <div><strong>{e.message}</strong><small>{e.camera_label} · {formatWhen(e.started_at)} · {formatDuration(e.duration_s)}{e.status === "active" ? " · still happening" : ""}</small></div>
                      </li>
                    ))}
                  </ul>
                ) : <p className="muted-small">Nothing unusual has happened.</p>}
              </section>
            </div>
          </div>
        </div>
      )}

      {tab === "cameras" && <div className="basic-pad">{live}</div>}

      {tab === "alerts" && summary && (
        <div className="basic-pad">
          <section className="basic-card">
            <h2>Camera alerts</h2>
            {summary.obstruction_alerts.length ? summary.obstruction_alerts.map((a, i) => (
              <div key={i} className="alert-banner"><Icon name="alert" size={22} /> <strong>{a.camera}:</strong> {a.message}</div>
            )) : <div className="ok-banner"><Icon name="check" size={20} /> Camera is working normally</div>}
            <p className="muted-small">The system warns when a camera view may be blocked, the image is unclear, the connection is lost, or the picture changes unexpectedly. It cannot tell why it happened.</p>
            <h3>Recent events</h3>
            <ul className="event-list">
              {summary.recent_events.map((e) => (
                <li key={e.id} className={e.severity === "critical" ? "bad" : "warn"}>
                  <Icon name="alert" size={18} />
                  <div><strong>{e.message}</strong><small>{e.camera_label} · {formatWhen(e.started_at)} · {formatDuration(e.duration_s)}</small></div>
                </li>
              ))}
              {!summary.recent_events.length && <li className="plain">No events yet.</li>}
            </ul>
          </section>
        </div>
      )}

      {tab === "reports" && <div className="basic-pad"><section className="basic-card"><h2>Reports</h2><ReportsPanel /></section></div>}
    </div>
  );
}
