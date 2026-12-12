"""Persisted visitor counts per day and hour (for the shop owner's today/week/month reports).

Fed by the automatic occupancy counter: every confirmed entry or exit adds one. Totals survive
restarts, source switches and session resets (the live occupancy counter itself resets on those).
Clips that are replayed in a loop count again each pass, so use a live camera for real daily totals.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable


def _empty_day() -> dict[str, Any]:
    return {"entered": 0, "left": 0, "hourly_entered": [0] * 24, "hourly_left": [0] * 24,
            "peak_inside": 0, "peak_time": None}


class VisitorHistory:
    def __init__(self, path: str | Path | None = None, now: Callable[[], datetime] = datetime.now) -> None:
        self.path = Path(path) if path else None
        self._now = now
        self._lock = threading.Lock()
        self._last_save = 0.0
        self._dirty = False
        self.days: dict[str, dict[str, Any]] = {}
        if self.path and self.path.is_file():
            try:
                self.days = json.loads(self.path.read_text(encoding="utf-8")).get("days", {})
            except (OSError, ValueError):
                self.days = {}

    # ------------------------------------------------------------------ writing
    def _day(self) -> tuple[dict[str, Any], int]:
        now = self._now()
        return self.days.setdefault(now.date().isoformat(), _empty_day()), now.hour

    def record_enter(self, count: int = 1) -> None:
        with self._lock:
            day, hour = self._day()
            day["entered"] += count
            day["hourly_entered"][hour] += count
            self._touch()

    def record_exit(self, count: int = 1) -> None:
        with self._lock:
            day, hour = self._day()
            day["left"] += count
            day["hourly_left"][hour] += count
            self._touch()

    def observe_inside(self, inside_now: int) -> None:
        with self._lock:
            day, _ = self._day()
            if inside_now > day["peak_inside"]:
                day["peak_inside"] = int(inside_now)
                day["peak_time"] = self._now().strftime("%H:%M")
                self._touch()

    def _touch(self) -> None:
        self._dirty = True
        if time.monotonic() - self._last_save > 2.0:
            self._save()

    def _save(self) -> None:
        if not self.path or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"days": self.days}), encoding="utf-8")
        os.replace(tmp, self.path)
        self._last_save, self._dirty = time.monotonic(), False

    def flush(self) -> None:
        with self._lock:
            self._save()

    # ------------------------------------------------------------------ reading
    def today(self) -> dict[str, Any]:
        with self._lock:
            key = self._now().date().isoformat()
            day = dict(self.days.get(key) or _empty_day())
        day["date"] = key
        return day

    def rows(self, days: int) -> list[dict[str, Any]]:
        """One row per calendar day for the last ``days`` days (today last), zeros where nothing happened."""
        with self._lock:
            today = self._now().date()
            out = []
            for offset in range(days - 1, -1, -1):
                d = today - timedelta(days=offset)
                src = self.days.get(d.isoformat()) or _empty_day()
                out.append({"date": d.isoformat(), "entered": src["entered"], "left": src["left"],
                            "peak_inside": src["peak_inside"], "peak_time": src["peak_time"]})
            return out

    def summary(self, period: str) -> dict[str, Any]:
        n = {"day": 1, "week": 7, "month": 30}.get(period)
        if n is None:
            raise ValueError("period must be day, week or month")
        rows = self.rows(n)
        entered = sum(r["entered"] for r in rows)
        busiest = max(rows, key=lambda r: r["entered"]) if rows else None
        return {"period": period, "days": n, "rows": rows, "visitors": entered,
                "left": sum(r["left"] for r in rows),
                "average_per_day": round(entered / n, 1),
                "busiest_day": busiest["date"] if busiest and busiest["entered"] else None}
