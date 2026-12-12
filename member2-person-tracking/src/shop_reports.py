"""Shop-owner reports: visitors (day/week/month), camera status history, camera obstruction history.

Plain-language CSV and PDF exports. Only counts and camera events appear here: no model names,
tracking IDs or technical metrics.
"""
from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any

from .camera_health import OBSTRUCTION_TYPES


def visitor_report(history, period: str) -> dict[str, Any]:
    return history.summary(period)


def camera_history(store, period_days: int, obstruction_only: bool = False, limit: int = 200) -> list[dict[str, Any]]:
    from datetime import timedelta

    since = (datetime.now() - timedelta(days=period_days)).isoformat(timespec="seconds")
    rows = store.query(since_iso=since, obstruction_only=obstruction_only, limit=limit)
    return [public_event(r) for r in rows]


def public_event(event: dict[str, Any]) -> dict[str, Any]:
    """The fields a shop owner may see: no snapshot file names, thresholds or internal detail."""
    return {k: event.get(k) for k in ("id", "camera_label", "message", "severity", "status", "started_at", "ended_at", "duration_s")} | {
        "kind": "obstruction" if event.get("type") in OBSTRUCTION_TYPES else "status"}


def visitors_csv(summary: dict[str, Any]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Date", "Visitors (entered)", "People left", "Busiest moment (people inside)", "Busiest time"])
    for row in summary["rows"]:
        writer.writerow([row["date"], row["entered"], row["left"], row["peak_inside"], row["peak_time"] or ""])
    writer.writerow([])
    writer.writerow(["Total visitors", summary["visitors"], summary["left"]])
    return out.getvalue()


def events_csv(events: list[dict[str, Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Camera", "What happened", "How serious", "Started", "Ended", "Duration (s)", "Still active"])
    for e in events:
        writer.writerow([e["camera_label"], e["message"], e["severity"], e["started_at"], e["ended_at"] or "",
                         e["duration_s"], "yes" if e["status"] == "active" else "no"])
    return out.getvalue()


def report_pdf(summary: dict[str, Any], status_events: list[dict[str, Any]], obstructions: list[dict[str, Any]]) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = io.BytesIO()
    title = {"day": "Today", "week": "Last 7 days", "month": "Last 30 days"}[summary["period"]]
    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, f"Shop visitor report - {title}", fontsize=16, weight="bold")
        fig.text(0.07, 0.92, f"Created {datetime.now():%Y-%m-%d %H:%M}", fontsize=9, color="#475569")
        fig.text(0.07, 0.88, f"Visitors: {summary['visitors']}    People left: {summary['left']}    "
                             f"Average per day: {summary['average_per_day']}", fontsize=11)
        ax = fig.add_axes([0.1, 0.55, 0.85, 0.28])
        dates = [r["date"][5:] for r in summary["rows"]]
        ax.bar(dates, [r["entered"] for r in summary["rows"]], color="#2563eb")
        ax.set_ylabel("Visitors")
        step = max(1, len(dates) // 10)
        ax.set_xticks(range(0, len(dates), step))
        ax.set_xticklabels(dates[::step], rotation=45, ha="right", fontsize=7)
        def fmt(e):
            return f"{e['started_at'][:16]}  {e['camera_label']}: {e['message']} ({e['duration_s']} s)"

        lines = ["Camera status history"] + ([fmt(e) for e in status_events[:14]] or ["No camera problems recorded."])
        lines += ["", "Camera obstruction history"] + ([fmt(e) for e in obstructions[:14]] or ["No obstruction recorded."])
        for i, line in enumerate(lines):
            fig.text(0.07, 0.48 - i * 0.0165, line[:105], fontsize=8, weight="bold" if line in ("Camera status history", "Camera obstruction history") else None)
        pdf.savefig(fig)
        plt.close(fig)
    return buffer.getvalue()
