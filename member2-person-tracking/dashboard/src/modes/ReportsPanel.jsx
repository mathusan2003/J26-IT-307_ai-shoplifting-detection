import { useState } from "react";
import { formatDuration, formatWhen, usePoll } from "./api.js";

const PERIODS = [["day", "Today"], ["week", "This week"], ["month", "This month"]];

function Bars({ rows }) {
  const max = Math.max(1, ...rows.map((r) => r.entered));
  return (
    <div className="bars" role="img" aria-label="Visitors per day">
      {rows.map((row) => (
        <div key={row.date} className="bar-col" title={`${row.date}: ${row.entered} visitors`}>
          <span className="bar-val">{row.entered || ""}</span>
          <div className="bar" style={{ height: `${(row.entered / max) * 100}%` }} />
          <small>{row.date.slice(5)}</small>
        </div>
      ))}
    </div>
  );
}

function EventTable({ rows, empty }) {
  if (!rows.length) return <p className="muted-small">{empty}</p>;
  return (
    <table className="simple-table">
      <thead><tr><th>When</th><th>Camera</th><th>What happened</th><th>How long</th></tr></thead>
      <tbody>
        {rows.map((e) => (
          <tr key={e.id}>
            <td>{formatWhen(e.started_at)}</td>
            <td>{e.camera_label}</td>
            <td className={e.severity === "critical" ? "bad-text" : "warn-text"}>{e.message}{e.status === "active" ? " (still happening)" : ""}</td>
            <td>{formatDuration(e.duration_s)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function ReportsPanel() {
  const [period, setPeriod] = useState("week");
  const { data, error } = usePoll(`/api/shop/reports?period=${period}`, 5000);
  const visitors = data?.visitors;
  return (
    <div className="reports">
      <div className="period-tabs">
        {PERIODS.map(([id, label]) => (
          <button key={id} type="button" className={period === id ? "active" : ""} onClick={() => setPeriod(id)}>{label}</button>
        ))}
      </div>
      {error && <p className="bad-text">Could not load the report. {error.message}</p>}
      {visitors && (
        <>
          <div className="big-stats">
            <div><b>{visitors.visitors}</b><small>Visitors</small></div>
            <div><b>{visitors.left}</b><small>People left</small></div>
            <div><b>{visitors.average_per_day}</b><small>Average per day</small></div>
            <div><b>{visitors.busiest_day ? visitors.busiest_day.slice(5) : "—"}</b><small>Busiest day</small></div>
          </div>
          <h3>Visitors per day</h3>
          <Bars rows={visitors.rows} />
          <div className="export-row">
            <a className="btn" href={`/api/shop/reports/export.csv?period=${period}&table=visitors`}>Download visitors (CSV)</a>
            <a className="btn" href={`/api/shop/reports/export.csv?period=${period}&table=camera_status`}>Camera status (CSV)</a>
            <a className="btn" href={`/api/shop/reports/export.csv?period=${period}&table=obstructions`}>Obstructions (CSV)</a>
            <a className="btn primary" href={`/api/shop/reports/export.pdf?period=${period}`}>Download report (PDF)</a>
          </div>
          <h3>Camera status history</h3>
          <EventTable rows={data.camera_status_history} empty="No camera problems in this period." />
          <h3>Camera obstruction history</h3>
          <EventTable rows={data.obstruction_history} empty="No camera obstruction in this period." />
        </>
      )}
    </div>
  );
}
